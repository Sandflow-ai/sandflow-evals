"""Single-turn multimodal chat with the checkpoint's own chat template."""
import hashlib
from time import monotonic

from PIL import Image

from sandflow_evals.benchmarks.cadbench import prompt
from .api import CODE3D_PROMPTS

IMAGE_INSTRUCTION = "Recreate the object shown in the reference images."


def benchmark_prompt(benchmark, modality, description, paths):
    if benchmark == "cadbench":
        if modality == "multiview":
            paths = [paths[0].with_name("multiview.png")]
        return prompt.SYSTEM, prompt.USER, paths
    mode = "image" if paths else "text"
    system = (CODE3D_PROMPTS / f"{mode}_to_3d_system_prompt.txt").read_text()
    return system, IMAGE_INSTRUCTION if paths else description, paths


class VLLMChat:
    def __init__(self, model, *, benchmark, modality, revision, snapshot=None, max_seqs=1,
                 max_tokens=32768, tensor_parallel_size=1, enforce_eager=True):
        from transformers import AutoImageProcessor
        from vllm import LLM
        from vllm import SamplingParams

        if not revision:
            raise ValueError("vllm-chat requires a pinned model revision")
        self.revision = revision
        self.benchmark = benchmark
        self.modality = modality
        self.execution = "cadquery" if benchmark == "cadbench" else "blender"
        reference = str(snapshot) if snapshot else model
        pin = {} if snapshot else {"revision": revision, "tokenizer_revision": revision}
        self.image_processor = AutoImageProcessor.from_pretrained(reference, **({} if snapshot else {"revision": revision}))
        self.engine = LLM(model=reference, dtype="bfloat16", max_model_len=40960,
                          tensor_parallel_size=tensor_parallel_size,
                          limit_mm_per_prompt={"image": 4, "video": 0}, max_num_seqs=max_seqs,
                          max_num_batched_tokens=4096, skip_mm_profiling=True,
                          enforce_eager=enforce_eager, seed=0, **pin)
        self.tokenizer = self.engine.get_tokenizer()
        self.template_sha256 = hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest()
        self.sampling = SamplingParams(temperature=0, max_tokens=max_tokens, seed=0)

    def request(self, system, user, paths, *, thinking=False, images_first=False, capture=None,
                reasoning_effort=None):
        from torchvision.transforms.functional import pil_to_tensor, to_pil_image
        from transformers.image_utils import SizeDict

        content = [{"type": "image"} for _ in paths]
        instruction = {"type": "text", "text": user}
        content = [*content, instruction] if images_first else [instruction, *content]
        messages = [{"role": "user", "content": content}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        settings = {"enable_thinking": thinking}
        if reasoning_effort is not None:
            settings["reasoning_effort"] = reasoning_effort
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **settings)
        tokens = self.tokenizer.encode(rendered, add_special_tokens=False)
        request = {"prompt_token_ids": tokens}
        images = []
        processor = self.image_processor
        mm_settings = {}
        for path in paths:
            with Image.open(path) as source:
                rgba = source.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            if processor.__class__.__name__.startswith("Qwen2VLImageProcessor"):
                size = processor.size if isinstance(processor.size, SizeDict) else SizeDict(**processor.size)
                resized = processor.resize(pil_to_tensor(image), size=size, resample=processor.resample,
                                           factor=processor.patch_size * processor.merge_size)
                image = to_pil_image(resized)
                mm_settings["do_resize"] = False
            images.append(image)
        if images:
            request["multi_modal_data"] = {"image": images}
            request["mm_processor_kwargs"] = mm_settings
        if capture:
            capture(rendered, paths, images, tokens, self.sampling, messages, settings, mm_settings)
        return request, rendered

    def completions(self, prompts):
        requests, rendered = zip(*prompts, strict=True)
        start = monotonic()
        results = self.engine.generate(list(requests), self.sampling, use_tqdm=False)
        latency = monotonic() - start
        for result, rendered_prompt in zip(results, rendered, strict=True):
            output, = result.outputs
            receipt = dict(input_tokens=len(result.prompt_token_ids), output_tokens=len(output.token_ids),
                           prompt_token_ids=list(result.prompt_token_ids), output_token_ids=list(output.token_ids),
                           finish=output.finish_reason, stop_reason=output.stop_reason,
                           latency_s=latency, batch_size=len(requests))
            yield output.text, rendered_prompt, receipt

    def completion(self, system, user, paths, **options):
        return next(self.completions([self.request(system, user, paths, **options)]))

    def generate(self, cases):
        for _, description, paths, _ in cases:
            yield self.completion(*benchmark_prompt(self.benchmark, self.modality, description, paths),
                                  thinking=False, images_first=self.benchmark == "cadbench")
