from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MODEL_7B_ID = "qwen2.5:7b-instruct-q4_K_M"
MODEL_7B_HF_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_7B_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

MODEL_1_5B_ID = "qwen2.5:1.5b-instruct-q4_K_M"
MODEL_1_5B_HF_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_1_5B_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    hf_repo: str
    revision: str
    license: str
    quantization: str
    context_window: int


PINNED_MODELS: dict[str, ModelSpec] = {
    MODEL_7B_ID: ModelSpec(
        model_id=MODEL_7B_ID,
        hf_repo=MODEL_7B_HF_REPO,
        revision=MODEL_7B_REVISION,
        license="Apache-2.0",
        quantization="Q4_K_M",
        context_window=32768,
    ),
    MODEL_1_5B_ID: ModelSpec(
        model_id=MODEL_1_5B_ID,
        hf_repo=MODEL_1_5B_HF_REPO,
        revision=MODEL_1_5B_REVISION,
        license="Apache-2.0",
        quantization="Q4_K_M",
        context_window=32768,
    ),
}


def resolve_model_revision(model_id: str) -> str:
    spec = PINNED_MODELS.get(model_id)
    return spec.revision if spec is not None else MODEL_7B_REVISION


@dataclass(frozen=True)
class Settings:
    jwt_hmac_key: str
    backend: Literal["ollama", "llamacpp"]
    ollama_base_url: str
    llamacpp_base_url: str
    default_model: str
    state_db: Path
    den63_override_approved: bool = False
    den63_override_providers: tuple[str, ...] = ()
    allowed_local_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "::1", "ollama", "llama-cpp", "vllm")

    @classmethod
    def from_env(cls) -> Settings:
        raw_backend = os.getenv("DEN_LLM_GATEWAY_BACKEND", "ollama").strip().lower()
        backend: Literal["ollama", "llamacpp"] = "llamacpp" if raw_backend == "llamacpp" else "ollama"
        override_raw = os.getenv("DEN_LLM_DEN63_OVERRIDE_APPROVED", "false").strip().lower() == "true"
        providers_raw = tuple(
            p.strip().lower()
            for p in os.getenv("DEN_LLM_DEN63_OVERRIDE_PROVIDERS", "").split(",")
            if p.strip()
        )
        return cls(
            jwt_hmac_key=os.getenv("DEN_LLM_JWT_HMAC_KEY", "").strip(),
            backend=backend,
            ollama_base_url=os.getenv("DEN_LLM_OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
            llamacpp_base_url=os.getenv("DEN_LLM_LLAMACPP_BASE_URL", "http://127.0.0.1:8080").rstrip("/"),
            default_model=os.getenv("DEN_LLM_DEFAULT_MODEL", MODEL_7B_ID).strip() or MODEL_7B_ID,
            state_db=Path(os.getenv("DEN_LLM_STATE_DB", "./.runtime/outbox.sqlite3")).expanduser(),
            den63_override_approved=override_raw,
            den63_override_providers=providers_raw,
        )
