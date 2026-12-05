from __future__ import annotations

import time
from typing import Any

import httpx

from .ports import InferenceResult

MAX_RESPONSE_BYTES = 2_000_000


class LocalBackendError(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.code = "LOCAL_BACKEND_ERROR"
        self.detail = detail


class OllamaInferenceAdapter:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout_sec = timeout_sec

    def backend_name(self) -> str:
        return "ollama"

    def _client(self, target_url: str | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=(target_url or self._base_url).rstrip("/"),
            transport=self._transport,
            timeout=self._timeout_sec,
        )

    def is_ready(self) -> bool:
        try:
            with self._client() as client:
                resp = client.get("/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        endpoint_url: str | None = None,
    ) -> InferenceResult:
        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        try:
            with self._client(endpoint_url) as client:
                resp = client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            raise LocalBackendError(f"Ollama runtime unreachable: {exc}") from exc

        if resp.status_code >= 400 or len(resp.content) > MAX_RESPONSE_BYTES:
            raise LocalBackendError(f"Ollama returned invalid status {resp.status_code}")

        data = resp.json()
        msg = data.get("message") or {}
        content = str(msg.get("content") or data.get("response") or "")
        wall_ms = max(1, int((time.perf_counter() - started) * 1000))
        ttft_ns = data.get("prompt_eval_duration")
        total_ns = data.get("total_duration")
        ttft_ms = max(0, int(ttft_ns // 1_000_000)) if isinstance(ttft_ns, int) else wall_ms
        total_ms = max(ttft_ms, int(total_ns // 1_000_000)) if isinstance(total_ns, int) else wall_ms
        return InferenceResult(
            content=content,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            ttft_ms=ttft_ms,
            total_latency_ms=total_ms,
            finish_reason=str(data.get("done_reason") or "stop"),
        )


class LlamaCppInferenceAdapter:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        transport: httpx.BaseTransport | None = None,
        timeout_sec: float = 30.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._timeout_sec = timeout_sec

    def backend_name(self) -> str:
        return "llamacpp"

    def _client(self, target_url: str | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=(target_url or self._base_url).rstrip("/"),
            transport=self._transport,
            timeout=self._timeout_sec,
        )

    def is_ready(self) -> bool:
        try:
            with self._client() as client:
                resp = client.get("/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        endpoint_url: str | None = None,
    ) -> InferenceResult:
        started = time.perf_counter()
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        try:
            with self._client(endpoint_url) as client:
                resp = client.post("/v1/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise LocalBackendError(f"llama.cpp server unreachable: {exc}") from exc

        if resp.status_code >= 400 or len(resp.content) > MAX_RESPONSE_BYTES:
            raise LocalBackendError(f"llama.cpp returned invalid status {resp.status_code}")

        data = resp.json()
        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        content = str((first.get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        elapsed_ms = max(1, int((time.perf_counter() - started) * 1000))
        return InferenceResult(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            ttft_ms=elapsed_ms,
            total_latency_ms=elapsed_ms,
            finish_reason=str(first.get("finish_reason") or "stop"),
        )
