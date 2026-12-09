"""OpenAI-compatible Chat Completions adapter (LM Studio, Ollama, OpenAI, Gemini)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import httpx
from rules.prompts import build_llm_messages

from benchmark_core.protocol import (
    BenchmarkTask,
    Prediction,
    SudokuModelAdapter,
    extract_grid_from_text,
)


def _normalize_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must be a non-empty HTTP(S) URL.")
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ValueError("base_url must start with http:// or https://.")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _extract_message_text(data: dict[str, Any]) -> str | None:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts) if parts else None
    return None


class OpenAICompatibleLLMAdapter(SudokuModelAdapter):
    """Evaluate any OpenAI-compatible Chat Completions endpoint with rule-aware prompts."""

    adapter_type = "openai_compatible_llm"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        prompt_style: str = "standard",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        concurrency: int = 4,
        extra_headers: dict[str, str] | None = None,
        model_name: str | None = None,
    ) -> None:
        if not model or not str(model).strip():
            raise ValueError("OpenAICompatibleLLMAdapter requires a non-empty `model` name.")
        if float(timeout_s) <= 0:
            raise ValueError("timeout_s must be positive.")

        self.endpoint_url = _normalize_completions_url(base_url)
        self.model = str(model).strip()
        self._api_key = str(api_key or "").strip()
        self.prompt_style = str(prompt_style or "standard")
        self.temperature = float(temperature)
        self.max_tokens = max(1, int(max_tokens))
        self.timeout_s = float(timeout_s)
        self.concurrency = max(1, int(concurrency))
        self.model_name = model_name or f"LLM: {self.model}"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if extra_headers:
            for k, v in extra_headers.items():
                headers[str(k)] = str(v)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        hostname = (urlparse(self.endpoint_url).hostname or "").lower()
        is_local = hostname in ("127.0.0.1", "localhost", "::1")
        self._client = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(self.timeout_s),
            trust_env=not is_local,
        )

    def solve_one(self, task: BenchmarkTask) -> Prediction:
        messages = build_llm_messages(task.puzzle, task.rule_ids, style=self.prompt_style)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        t0 = time.perf_counter()
        try:
            response = self._client.post(self.endpoint_url, json=payload)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            body_preview = exc.response.text[:300] if exc.response is not None else ""
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=latency_ms,
                parse_ok=False,
                error=f"HTTP {exc.response.status_code}: {body_preview}",
            )
        except (httpx.HTTPError, ValueError) as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return Prediction(
                puzzle_id=task.puzzle_id,
                predicted_grid=None,
                latency_ms=latency_ms,
                parse_ok=False,
                error=f"LLM request failed: {exc}",
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_content = _extract_message_text(data) if isinstance(data, dict) else None
        grid = extract_grid_from_text(raw_content)
        return Prediction(
            puzzle_id=task.puzzle_id,
            predicted_grid=grid,
            latency_ms=latency_ms,
            parse_ok=grid is not None,
            raw_output=raw_content,
            error=None if grid is not None else "Could not parse 81-char grid from LLM response",
        )

    def solve_batch(self, tasks: Sequence[BenchmarkTask]) -> list[Prediction]:
        if self.concurrency <= 1 or len(tasks) <= 1:
            return [self.solve_one(task) for task in tasks]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(tasks))) as pool:
            return list(pool.map(self.solve_one, tasks))

    def close(self) -> None:
        self._client.close()
