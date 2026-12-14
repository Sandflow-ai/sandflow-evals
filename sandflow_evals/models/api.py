"""Use the official provider adapters or an OpenAI-compatible chat endpoint."""
import base64
from copy import deepcopy
import hashlib
import json
import io
import mimetypes
import os
from pathlib import Path
import time
from types import SimpleNamespace

from sandflow_evals.benchmarks.cadbench import prompt
from sandflow_evals.vendor.code3d.core import providers

KEYS = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
CODE3D_PROMPTS = Path(providers.__file__).resolve().parents[1] / "prompts"


def write_request(directory, body, images):
    """Archive the JSON payload using content-addressed references to the original bytes."""
    directory.mkdir(parents=True, exist_ok=True)
    inputs = directory / "inputs"
    inputs.mkdir(exist_ok=True)
    record = deepcopy(body)
    parts = record["messages"][1]["content"]
    attachments = [part for part in parts if part["type"] == "image_url"]
    for index, (part, (path, data)) in enumerate(zip(attachments, images, strict=True), 1):
        name = f"{index:02d}-{path.name}"
        (inputs / name).write_bytes(data)
        part["image_url"]["url"] = {"file": f"inputs/{name}", "sha256": hashlib.sha256(data).hexdigest()}
    user = "".join(part["text"] for part in parts if part["type"] == "text")
    system = record["messages"][0]["content"]
    if isinstance(system, list):
        system = "".join(part["text"] for part in system if part["type"] == "text")
    (directory / "system.txt").write_text(system)
    (directory / "user.txt").write_text(user)
    if not images:
        (inputs / "text.txt").write_text(user)
    (directory / "request.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


class APIModel:
    def __init__(self, model, *, benchmark, modality, provider=None, thinking="minimal",
                 base_url=None, api_key=None, reasoning=None, temperature=0, max_output_tokens=32768):
        self.revision = None  # Provider aliases do not always expose an immutable revision.
        self.benchmark = benchmark
        self.modality = modality
        self.execution = "cadquery" if benchmark == "cadbench" else "blender"
        self.settings = SimpleNamespace(model=model, thinking=thinking, temperature=temperature,
                                        max_output_tokens=max_output_tokens)
        self.expected_vendor = None
        self.base_url = base_url
        self.reasoning = reasoning
        if base_url:
            self.routing = provider
            self.api_key = api_key
        else:
            provider = provider or ("gemini" if model.startswith("gemini") else
                                    "anthropic" if model.startswith("claude") else "openai")
            self.settings.provider = provider
            self.settings.api_key = api_key if api_key is not None else os.environ[KEYS[provider]]
            self.context = providers.build_provider_ctx(self.settings)

    def prompt(self, description, paths):
        if self.benchmark == "cadbench":
            if paths and self.modality == "multiview":
                paths = [paths[0].with_name("multiview.png")]
            return prompt.SYSTEM, prompt.USER, paths
        else:
            mode = "image" if paths else "text"
            system = (CODE3D_PROMPTS / f"{mode}_to_3d_system_prompt.txt").read_text()
        instruction = "Recreate the object shown in the reference images." if paths else description
        return system, instruction, paths

    def image_bytes(self, path):
        if self.benchmark != "cadbench":
            return path.read_bytes()
        from PIL import Image

        with Image.open(path) as image, io.BytesIO() as encoded:
            image.convert("RGB").save(encoded, format="PNG")
            return encoded.getvalue()

    def chat(self, system, instruction, paths, *, directory=None, images_first=False, system_as_parts=False, connect_retries=0):
        """Send one completion and preserve the response even for rejected requests."""
        import requests

        images = [(path, self.image_bytes(path)) for path in paths]
        parts = [{"type": "image_url", "image_url": {
            "url": f"data:{image_mime(path)};base64,{base64.b64encode(data).decode('ascii')}"
        }} for path, data in images]
        parts.insert(len(parts) if images_first else 0, {"type": "text", "text": instruction})
        system_content = [{"type": "text", "text": system}] if system_as_parts else system
        body = {
            "model": self.settings.model,
            "messages": [{"role": "system", "content": system_content}, {"role": "user", "content": parts}],
            "max_tokens": self.settings.max_output_tokens,
        }
        if self.settings.temperature is not None:
            body["temperature"] = self.settings.temperature
        if self.reasoning is not None:
            body["reasoning"] = self.reasoning
        if self.routing is not None:
            body["provider"] = self.routing
        if directory is not None:
            write_request(directory, body, images)

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        start = time.monotonic()
        status = None
        raw = None
        transport_error = None
        try:
            with requests.Session() as session:
                if connect_retries:
                    from urllib3.util import Retry

                    retries = Retry(total=connect_retries, connect=connect_retries, read=0, status=0, other=0)
                    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retries))
                with session.post(self.base_url.rstrip("/") + "/chat/completions", headers=headers,
                                  json=body, timeout=(20, 300), allow_redirects=False) as response:
                    status = response.status_code
                    raw = response.content
            if self.api_key and self.api_key.encode() in raw:
                raw = None
                raise ValueError("Response contains the authentication credential")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                payload = {"error": {"message": "Expected a JSON object"}}
        except (ValueError, requests.RequestException) as exc:
            if isinstance(exc, (requests.Timeout, requests.ConnectionError,
                                requests.exceptions.ChunkedEncodingError)):
                transport_error = type(exc).__name__
            payload = {"error": {"message": type(exc).__name__}}

        usage = payload.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        choice = (payload.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if isinstance(content, list):
            reasoning = reasoning or "".join(
                block.get("thinking", "") for block in content if block.get("type") == "thinking"
            )
            content = "".join(block.get("text", "") for block in content if block.get("type") == "text")
        if not reasoning:
            reasoning = "".join(block.get("text") or block.get("summary") or ""
                                for block in message.get("reasoning_details") or [])
        receipt = {
            "id": payload.get("id"), "model": payload.get("model"), "provider": payload.get("provider"),
            "system_fingerprint": payload.get("system_fingerprint"), "http_status": status,
            "error": payload.get("error") or choice.get("error"), "reasoning": self.reasoning,
            "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"), "cost_usd": usage.get("cost"),
            "latency_s": time.monotonic() - start, "finish_reason": choice.get("finish_reason"),
            "native_finish_reason": choice.get("native_finish_reason"), "usage": usage,
        }
        if transport_error:
            receipt["transport_error"] = transport_error
        if directory is not None:
            if raw is not None:
                (directory / "response.json").write_bytes(raw)
            (directory / "response.txt").write_text(content)
            if reasoning:
                (directory / "reasoning.txt").write_text(reasoning)
            (directory / "generation.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
        return content, receipt

    def generate(self, cases):
        for _, description, paths, _ in cases:
            system, instruction, paths = self.prompt(description, paths)
            if self.base_url:
                cad = self.benchmark == "cadbench"
                response, usage = self.chat(system, instruction, paths, images_first=cad, system_as_parts=cad)
                if self.expected_vendor and (usage["http_status"] != 200 or usage["error"]
                        or (usage["provider"] or "").casefold() != self.expected_vendor.casefold()):
                    usage["refused"] = True
            else:
                content = [{"type": "text", "text": instruction}]
                content += [{"type": "image", "mime": image_mime(path), "data": self.image_bytes(path)}
                            for path in paths]
                if self.benchmark == "cadbench":
                    content.append(content.pop(0))
                response, usage = providers.call_provider(self.context, self.settings, system, content)
            yield response, system + "\n\n" + instruction, usage


def image_mime(path):
    return mimetypes.guess_type(path.name)[0] or "image/png"
