"""Pinned provider routes for the published systems."""
import json
from pathlib import Path
from dataclasses import dataclass
import os

from sandflow_evals.models.api import APIModel

BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class Endpoint:
    slug: str
    vendor: str
    revision: str
    reasoning: dict
    temperature: int | None
    weights_commit: str | None = None


ENDPOINTS = {name: Endpoint(**route) for name, route in json.loads(
    (Path(__file__).resolve().parents[1] / "data/openrouter-routes.json").read_text()
).items()}


def load(model, *, benchmark, modality, endpoint=None, api_key=None):
    endpoint = endpoint or ENDPOINTS[model]
    api = APIModel(
        model, benchmark=benchmark, modality=modality, base_url=BASE_URL,
        api_key=api_key or os.environ["OPENROUTER_API_KEY"], reasoning=endpoint.reasoning,
        temperature=endpoint.temperature,
        provider={"only": [endpoint.slug], "order": [endpoint.slug],
                  "allow_fallbacks": False, "require_parameters": True},
    )
    api.expected_vendor = endpoint.vendor
    api.revision = endpoint.revision
    return api
