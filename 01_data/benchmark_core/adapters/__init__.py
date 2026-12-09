"""Adapter registry, UI form schemas, factory, and secret redaction."""

from __future__ import annotations

from typing import Any

from benchmark_core.adapters.baselines import (
    ExactBacktrackingAdapter,
    LogicOnlyAdapter,
    RandomLegalAdapter,
)
from benchmark_core.adapters.cli_adapter import CLISubprocessAdapter
from benchmark_core.adapters.file_adapter import (
    PredictionsFileAdapter,
    parse_predictions_bytes,
)
from benchmark_core.adapters.llm_api_adapter import OpenAICompatibleLLMAdapter
from benchmark_core.adapters.python_adapter import PythonScriptAdapter
from benchmark_core.protocol import SudokuModelAdapter

_SECRET_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "authorization",
)

ADAPTER_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "exact_backtracking",
        "label": "Exact Backtracking (Baseline)",
        "category": "baseline",
        "description": "Rule-aware bitmask + singles + MRV exact solver (100% sanity ceiling).",
        "default_model_name": "Exact Backtracking",
        "fields": [],
    },
    {
        "type": "logic_only",
        "label": "Logic-Only Singles (Baseline)",
        "category": "baseline",
        "description": "Pure Naked + Hidden Singles propagation without search.",
        "default_model_name": "Logic-Only Singles",
        "fields": [],
    },
    {
        "type": "random_legal",
        "label": "Random Legal Candidates (Baseline)",
        "category": "baseline",
        "description": "Fills blanks randomly from rule-valid initial candidates (lower bound).",
        "default_model_name": "Random Legal Candidates",
        "fields": [
            {
                "name": "seed",
                "label": "Random Seed",
                "type": "int",
                "required": False,
                "default": 42,
            },
        ],
    },
    {
        "type": "openai_compatible_llm",
        "label": "OpenAI-Compatible LLM API",
        "category": "external",
        "description": "LM Studio, Ollama, OpenAI, or Gemini via Chat Completions API.",
        "default_model_name": "",
        "fields": [
            {
                "name": "base_url",
                "label": "Base URL",
                "type": "text",
                "required": True,
                "default": "http://127.0.0.1:1234/v1",
                "placeholder": "http://127.0.0.1:1234/v1",
            },
            {
                "name": "model",
                "label": "Model ID",
                "type": "text",
                "required": True,
                "default": "",
                "placeholder": "gpt-4o-mini / qwen2.5-7b-instruct",
            },
            {
                "name": "api_key",
                "label": "API Key (redacted before storage)",
                "type": "password",
                "required": False,
                "default": "",
                "placeholder": "Optional for local LM Studio / Ollama",
            },
            {
                "name": "prompt_style",
                "label": "Prompt Style",
                "type": "select",
                "required": False,
                "default": "standard",
                "options": ["standard", "compact", "cot"],
            },
            {
                "name": "temperature",
                "label": "Temperature",
                "type": "float",
                "required": False,
                "default": 0.0,
            },
            {
                "name": "max_tokens",
                "label": "Max Tokens",
                "type": "int",
                "required": False,
                "default": 512,
            },
            {
                "name": "concurrency",
                "label": "Concurrency",
                "type": "int",
                "required": False,
                "default": 4,
            },
            {
                "name": "timeout_s",
                "label": "Timeout (s)",
                "type": "float",
                "required": False,
                "default": 60.0,
            },
        ],
    },
    {
        "type": "cli_subprocess",
        "label": "CLI Subprocess Solver",
        "category": "external",
        "description": (
            "Runs an external solver executable via stdin/stdout (JSONL or plain 81-char)."
        ),
        "default_model_name": "",
        "fields": [
            {
                "name": "command",
                "label": "Command",
                "type": "text",
                "required": True,
                "default": "",
                "placeholder": "python /path/to/solver.py",
            },
            {
                "name": "mode",
                "label": "I/O Protocol",
                "type": "select",
                "required": False,
                "default": "jsonl",
                "options": ["jsonl", "plain"],
            },
            {
                "name": "timeout_s",
                "label": "Timeout (s)",
                "type": "float",
                "required": False,
                "default": 30.0,
            },
        ],
    },
    {
        "type": "python_script",
        "label": "Custom Python Script",
        "category": "external",
        "description": (
            "Loads a Python file exposing solve(puzzle, rules), "
            "solve(puzzle), or solve_batch(tasks)."
        ),
        "default_model_name": "",
        "fields": [
            {
                "name": "script_path",
                "label": "Script Path",
                "type": "text",
                "required": True,
                "default": "",
                "placeholder": "/path/to/my_solver.py",
            },
            {
                "name": "callable_name",
                "label": "Callable Name (optional)",
                "type": "text",
                "required": False,
                "default": "",
                "placeholder": "solve or solve_batch",
            },
        ],
    },
    {
        "type": "predictions_file",
        "label": "Predictions File (.jsonl / .json / .csv)",
        "category": "external",
        "description": "Scores precomputed predictions from a local file.",
        "default_model_name": "",
        "fields": [
            {
                "name": "file_path",
                "label": "Predictions File Path",
                "type": "text",
                "required": True,
                "default": "",
                "placeholder": "/path/to/predictions.jsonl",
            },
        ],
    },
]


def _is_secret_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in _SECRET_KEY_SUBSTRINGS)


def _redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: ("***" if _is_secret_key(str(k)) and v not in (None, "") else _redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    return value


def sanitize_adapter_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Return a deep copy of adapter config with secrets redacted to '***'."""
    if not config:
        return {}
    return dict(_redact_value(dict(config)))


def create_adapter(
    adapter_type: str,
    config: dict[str, Any] | None = None,
    model_name: str | None = None,
) -> SudokuModelAdapter:
    """Instantiate a concrete SudokuModelAdapter from its type name and config dict."""
    cfg = dict(config or {})
    cleaned_name = (
        model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
    )

    if adapter_type == "exact_backtracking":
        return ExactBacktrackingAdapter(model_name=cleaned_name)
    if adapter_type == "logic_only":
        return LogicOnlyAdapter(model_name=cleaned_name)
    if adapter_type == "random_legal":
        return RandomLegalAdapter(
            seed=int(cfg.get("seed", 42)),
            model_name=cleaned_name,
        )
    if adapter_type == "cli_subprocess":
        return CLISubprocessAdapter(
            command=cfg.get("command", ""),
            mode=str(cfg.get("mode", "jsonl")),
            timeout_s=float(cfg.get("timeout_s", 30.0)),
            cwd=cfg.get("cwd") or None,
            model_name=cleaned_name,
        )
    if adapter_type == "python_script":
        return PythonScriptAdapter(
            script_path=cfg.get("script_path", ""),
            callable_name=cfg.get("callable_name") or None,
            model_name=cleaned_name,
        )
    if adapter_type == "openai_compatible_llm":
        return OpenAICompatibleLLMAdapter(
            base_url=str(cfg.get("base_url", "")),
            model=str(cfg.get("model", "")),
            api_key=str(cfg.get("api_key", "")),
            prompt_style=str(cfg.get("prompt_style", "standard")),
            temperature=float(cfg.get("temperature", 0.0)),
            max_tokens=int(cfg.get("max_tokens", 512)),
            timeout_s=float(cfg.get("timeout_s", 60.0)),
            concurrency=int(cfg.get("concurrency", 4)),
            extra_headers=cfg.get("extra_headers"),
            model_name=cleaned_name,
        )
    if adapter_type == "predictions_file":
        return PredictionsFileAdapter(
            predictions_by_id=cfg.get("predictions_by_id"),
            file_path=cfg.get("file_path"),
            model_name=cleaned_name,
        )

    valid = ", ".join(schema["type"] for schema in ADAPTER_SCHEMAS)
    raise ValueError(f"Unknown adapter_type '{adapter_type}'. Valid types: {valid}")


__all__ = [
    "ADAPTER_SCHEMAS",
    "CLISubprocessAdapter",
    "ExactBacktrackingAdapter",
    "LogicOnlyAdapter",
    "OpenAICompatibleLLMAdapter",
    "PredictionsFileAdapter",
    "PythonScriptAdapter",
    "RandomLegalAdapter",
    "create_adapter",
    "parse_predictions_bytes",
    "sanitize_adapter_config",
]
