"""Model source registration. Extensions register their loaders explicitly."""
from .api import APIModel
from .openrouter import load as load_openrouter
from .hf import HuggingFace
from .vllm_chat import VLLMChat


def load_hf(model, *, benchmark, modality, **kwargs):
    return HuggingFace(model, **kwargs)


SOURCES = {"openrouter": load_openrouter, "hf": load_hf, "api": APIModel, "vllm-chat": VLLMChat}
API_SOURCES = {"api", "openrouter"}


def model_source(source, **kwargs):
    prefix, name = source.split(":", 1)
    return SOURCES[prefix](name, **kwargs)
