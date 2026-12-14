"""Greedy vLLM generation with the prompt format of the dust-research-v1 model card."""
import hashlib
import json
from pathlib import Path
import random
from time import monotonic

from PIL import Image

from sandflow_evals.inputs.photo_resize import resize_photo

VISION = "<|vision_start|><|image_pad|><|vision_end|>"
SYSTEM = "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
HEADER = {"task": "generate", "lang": "sand3d", "version": "1.x.x", "form": "parts", "joints": False}


def prompt(item, description, paths, head, *, image_instruction=""):
    order = list(range(len(paths)))
    random.Random(item).shuffle(order)
    user = json.dumps(head, separators=(",", ":"), ensure_ascii=False)
    if paths:
        user += "\n\n" + "\n".join(VISION for _ in paths)
        if image_instruction:
            user += "\n\n" + image_instruction.strip()
    elif description:
        user += "\n\n" + description.strip()
    parts = (SYSTEM, f"<|im_start|>user\n{user}<|im_end|>\n", "<|im_start|>assistant\n")
    return parts, [paths[index] for index in order]


def weights_digest(snapshot):
    """Fingerprint local weights, so a quantized copy never carries the revision it came from."""
    digest = hashlib.sha256()
    for shard in sorted(Path(snapshot).glob("*.safetensors")):
        with shard.open("rb") as stream:
            digest.update(shard.name.encode())
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return "sha256:" + digest.hexdigest()


class HuggingFace:
    execution = "sand3d"

    def __init__(self, model, *, revision=None, snapshot=None, max_seqs=8, skip_mm_profiling=False):
        from huggingface_hub import model_info
        from transformers import AutoProcessor
        from vllm import LLM

        self.header = dict(HEADER)
        self.revision = weights_digest(snapshot) if snapshot else revision or model_info(model).sha
        reference = str(snapshot) if snapshot else model
        pin = {} if snapshot else {"revision": self.revision}
        self.processor = AutoProcessor.from_pretrained(reference, **pin)
        self.engine = LLM(model=reference, dtype="bfloat16", max_model_len=35840,
                          limit_mm_per_prompt={"image": 4}, max_num_seqs=max_seqs, seed=0,
                          skip_mm_profiling=skip_mm_profiling, **pin)

    def generate(self, cases, *, capture=None):
        from vllm import SamplingParams

        tokenizer = self.processor.tokenizer
        requests, expected, prompts, headers = [], [], [], []
        sampling = SamplingParams(temperature=0, max_tokens=32768)
        for case in cases:
            item, description, paths, _ = case
            head = getattr(case, "header", self.header)
            chunks, ordered = prompt(item, description, paths, head,
                                     image_instruction=getattr(case, "image_instruction", ""))
            ids = [tokenizer.encode(chunk, add_special_tokens=False) for chunk in chunks]
            request = {"prompt_token_ids": sum(ids, [])}
            images = []
            if ordered:
                for path in ordered:
                    with Image.open(path) as source:
                        rgba = source.convert("RGBA")
                        rgb = Image.new("RGB", rgba.size, "white")
                        rgb.paste(rgba, mask=rgba.getchannel("A"))
                        images.append(resize_photo(rgb))
                request["multi_modal_data"] = {"image": images}
                ids[1] = self.processor(text=[chunks[1]], images=images, return_tensors="pt")["input_ids"][0].tolist()
            expected.append(sum(ids, []))
            requests.append(request)
            prompts.append(chunks)
            headers.append(head)
            if capture:
                capture(chunks, ordered, images, request["prompt_token_ids"], sampling)
        start = monotonic()
        batch = self.engine.generate(requests, sampling)
        elapsed = monotonic() - start
        for result, tokens, chunks, head in zip(batch, expected, prompts, headers, strict=True):
            text = "".join(chunks)
            if list(result.prompt_token_ids) != tokens:
                raise ValueError("vLLM prompt tokens differ from processor output")
            output = result.outputs[0]
            receipt = dict(header=head, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                           input_tokens=len(tokens), output_tokens=len(output.token_ids),
                           temperature=0, finish=output.finish_reason)
            if capture:
                receipt.update(prompt_token_ids=tokens, output_token_ids=list(output.token_ids),
                               stop_reason=output.stop_reason, latency_s=elapsed)
            yield output.text, text, receipt
