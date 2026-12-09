"""FastAPI server for Diffusion Sudoku dataset audit, puzzle inspection, and benchmarking."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from benchmark_core.adapters import ADAPTER_SCHEMAS, parse_predictions_bytes
from benchmark_core.runner import BenchmarkRunner
from benchmark_core.store import RunStore
from dataset_pipeline.storage import DatasetStore, default_artifacts_dir
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rules.prompts import VALID_PROMPT_STYLES, build_llm_messages
from rules.registry import (
    DEFAULT_RULE_FAMILIES,
    EDGE_CHANNEL_NAMES,
    HYPER_WINDOWS,
    OOD_RULE_COMBO,
    RULE_ORDER,
    RULE_SPECS,
    compile_rule_graph,
    rule_ids_to_key,
)
from solver_generator.board import compute_candidates

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB safety guard


class StartRunRequest(BaseModel):
    """Payload for starting an asynchronous benchmark run."""

    adapter_type: str = Field(..., min_length=1)
    model_name: str | None = None
    adapter_config: dict[str, Any] = Field(default_factory=dict)
    split: str | None = "test"
    rule_key: str | None = None
    difficulty: str | None = None
    is_ood_rules: bool | None = None
    limit: int = Field(default=50, ge=0)
    stratified: bool = True
    seed: int = 42


def _normalize_audit_report(report: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize dataset_report.json / DatasetStore.get_audit_report() into a stable UI payload."""
    if not report:
        return {"exists": False}

    # Extract leakage overlap regardless of minor key nesting variations
    leakage = report.get("leakage") if isinstance(report.get("leakage"), dict) else {}
    overlap = report.get("leakage_overlap_count")
    if overlap is None:
        overlap = leakage.get("total_overlap")
    if overlap is None:
        overlap = leakage.get("cross_split_overlap")
    if overlap is None:
        overlap = sum(
            int(v)
            for k, v in leakage.items()
            if isinstance(v, (int, float)) and "overlap" in k
        )

    by_rule_raw = report.get("by_rule") or report.get("rule_distribution") or {}
    ood_count = report.get("ood_puzzles")
    if ood_count is None:
        ood_count = 0
        for rk, val in by_rule_raw.items():
            cnt = int(val.get("count", 0)) if isinstance(val, dict) else int(val)
            is_ood = (
                bool(val.get("is_ood_rules"))
                if isinstance(val, dict)
                else str(rk).count("+") >= 2
            )
            if is_ood:
                ood_count += cnt

    splits_raw = report.get("splits") or report.get("by_split") or {}
    splits_norm: dict[str, dict[str, Any]] = {
        split_name: (val if isinstance(val, dict) else {"count": int(val)})
        for split_name, val in splits_raw.items()
    }

    return {
        "exists": True,
        "profile": report.get("profile"),
        "total_puzzles": int(report.get("total_puzzles", 0)),
        "ood_puzzles": int(ood_count),
        "leakage_overlap_count": int(overlap or 0),
        "leakage": leakage,
        "splits": splits_norm,
        "by_rule": by_rule_raw,
        "by_difficulty": report.get("by_difficulty") or report.get("difficulty_distribution") or {},
        "clue_histogram": report.get("clue_histogram") or {},
        "digit_balance": report.get("digit_balance") or {},
        "raw_report": report,
    }


def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, default=str)}\n\n"


def create_app(artifacts_dir: str | Path | None = None) -> FastAPI:
    """Build and configure the FastAPI explorer application."""
    base_dir = Path(artifacts_dir) if artifacts_dir is not None else default_artifacts_dir()
    base_dir.mkdir(parents=True, exist_ok=True)

    dataset_store = DatasetStore(base_dir / "dataset.sqlite")
    run_store = RunStore(base_dir / "runs.sqlite")
    runner = BenchmarkRunner(dataset_store=dataset_store, run_store=run_store)

    app = FastAPI(
        title="Diffusion Sudoku Explorer",
        version="0.1.0",
        description="Local dataset audit, rule-aware puzzle inspector, and benchmark suite.",
    )
    app.state.artifacts_dir = base_dir
    app.state.dataset_store = dataset_store
    app.state.run_store = run_store
    app.state.runner = runner

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(index_path)

    @app.get("/api/rules")
    def get_rules() -> dict[str, Any]:
        default_keys = [rule_ids_to_key(fam) for fam in DEFAULT_RULE_FAMILIES]
        ood_key = rule_ids_to_key(OOD_RULE_COMBO)
        if ood_key not in default_keys:
            default_keys.append(ood_key)
        return {
            "rule_order": list(RULE_ORDER),
            "rules": [RULE_SPECS[r].to_dict() for r in RULE_ORDER],
            "edge_channel_names": list(EDGE_CHANNEL_NAMES),
            "hyper_windows": [list(w) for w in HYPER_WINDOWS],
            "default_rule_keys": default_keys,
            "ood_rule_key": ood_key,
        }

    @app.get("/api/dataset/stats")
    def get_dataset_stats() -> dict[str, Any]:
        if not dataset_store.exists():
            return {"exists": False}
        report = dataset_store.get_audit_report()
        return _normalize_audit_report(report)

    @app.get("/api/dataset/puzzles")
    def list_dataset_puzzles(
        split: str | None = None,
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        min_clues: Annotated[int | None, Query(ge=0, le=81)] = None,
        max_clues: Annotated[int | None, Query(ge=0, le=81)] = None,
        search: str | None = None,
        sort_by: str = "id",
        sort_dir: str = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        if not dataset_store.exists():
            return {"items": [], "total": 0, "page": page, "page_size": page_size}
        try:
            records, total = dataset_store.query_puzzles(
                split=split or None,
                rule_key=rule_key or None,
                difficulty=difficulty or None,
                is_ood_rules=is_ood_rules,
                min_clues=min_clues,
                max_clues=max_clues,
                search=search or None,
                sort_by=sort_by,
                sort_dir=sort_dir,
                page=page,
                page_size=page_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "items": [rec.to_dict() for rec in records],
            "total": int(total),
            "page": page,
            "page_size": page_size,
        }

    @app.get("/api/dataset/puzzles/{puzzle_id}")
    def get_dataset_puzzle(
        puzzle_id: str,
        prompt_style: str = "standard",
    ) -> dict[str, Any]:
        if prompt_style not in VALID_PROMPT_STYLES:
            valid = ", ".join(VALID_PROMPT_STYLES)
            raise HTTPException(
                status_code=400,
                detail=f"Invalid prompt_style {prompt_style!r}. Expected one of: {valid}.",
            )
        if not dataset_store.exists():
            raise HTTPException(status_code=404, detail="Dataset has not been built yet.")
        record = dataset_store.get_puzzle(puzzle_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Puzzle '{puzzle_id}' not found.")

        compiled = compile_rule_graph(record.rule_ids)
        candidates = compute_candidates(record.puzzle, record.rule_ids)
        peers = [list(p) for p in compiled.peers]
        channel_edge_counts = {
            name: int(compiled.edge_tensor[idx].sum())
            for idx, name in enumerate(EDGE_CHANNEL_NAMES)
        }
        diffusion_encoding = {
            "rule_mask": [int(v) for v in compiled.rule_mask.tolist()],
            "rule_mask_int": int(compiled.rule_mask_int),
            "active_edge_count": int(compiled.active_edge_count),
            "edge_tensor_shape": list(compiled.edge_tensor.shape),
            "channel_edge_counts": channel_edge_counts,
        }
        llm_messages = build_llm_messages(record.puzzle, record.rule_ids, style=prompt_style)

        return {
            "puzzle": record.to_dict(),
            "candidates": candidates,
            "peers": peers,
            "diffusion_encoding": diffusion_encoding,
            "llm_messages": llm_messages,
        }

    @app.get("/api/benchmark/adapters")
    def list_benchmark_adapters() -> dict[str, Any]:
        return {"adapters": ADAPTER_SCHEMAS}

    @app.post("/api/benchmark/runs")
    def start_benchmark_run(req: StartRunRequest) -> dict[str, Any]:
        if not dataset_store.exists():
            raise HTTPException(status_code=400, detail="Dataset not found. Build dataset first.")
        try:
            started = runner.start_async(
                adapter_type=req.adapter_type,
                adapter_config=req.adapter_config,
                model_name=req.model_name,
                split=req.split or "test",
                rule_key=req.rule_key or None,
                difficulty=req.difficulty or None,
                is_ood_rules=req.is_ood_rules,
                limit=req.limit,
                stratified=req.stratified,
                seed=req.seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if isinstance(started, str):
            snap = runner.get_job_snapshot(started) or {"run_id": started, "status": "running"}
            return snap
        return dict(started)

    @app.post("/api/benchmark/runs/upload")
    async def upload_benchmark_predictions(
        file: Annotated[UploadFile, File(...)],
        model_name: Annotated[str, Form()] = "Uploaded Predictions",
        split: Annotated[str, Form()] = "test",
    ) -> dict[str, Any]:
        if not dataset_store.exists():
            raise HTTPException(status_code=400, detail="Dataset not found. Build dataset first.")

        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded predictions file exceeds 50 MiB limit.",
            )

        filename = file.filename or "predictions.jsonl"
        try:
            predictions_by_id = parse_predictions_bytes(content, filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        puzzle_ids = list(predictions_by_id.keys())
        matched = dataset_store.get_puzzles_by_ids(puzzle_ids)
        if not matched:
            raise HTTPException(
                status_code=400,
                detail="None of the uploaded puzzle_ids exist in the dataset.",
            )

        matched_ids = list(matched.keys()) if isinstance(matched, dict) else [r.id for r in matched]
        try:
            result = runner.run_sync(
                adapter_type="predictions_file",
                adapter_config={
                    "predictions_by_id": predictions_by_id,
                    "filename": filename,
                },
                model_name=model_name.strip() or f"Upload: {filename}",
                split=split or "custom",
                puzzle_ids=matched_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result

    @app.get("/api/benchmark/runs/{run_id}/stream")
    async def stream_benchmark_run(run_id: str) -> StreamingResponse:
        if runner.get_job_snapshot(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        async def _event_generator():
            last_signature: tuple[Any, ...] | None = None
            while True:
                current = runner.get_job_snapshot(run_id)
                if current is None:
                    break

                status = current.get("status", "running")
                sig = (
                    status,
                    current.get("completed_tasks"),
                    current.get("total_tasks"),
                    current.get("error"),
                )
                if sig != last_signature:
                    is_terminal = status in ("completed", "failed", "cancelled")
                    event_name = "done" if is_terminal else "progress"
                    yield _sse_event(event_name, current)
                    last_signature = sig

                if status in ("completed", "failed", "cancelled"):
                    break
                await asyncio.sleep(0.1)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/benchmark/runs/{run_id}/cancel")
    def cancel_benchmark_run(run_id: str) -> dict[str, Any]:
        cancelled = runner.cancel_run(run_id)
        if not cancelled and run_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return {"run_id": run_id, "cancelled": bool(cancelled)}

    @app.get("/api/benchmark/runs")
    def list_benchmark_runs() -> dict[str, Any]:
        runs = run_store.list_runs()
        return {"runs": runs}

    @app.get("/api/benchmark/runs/{run_id}")
    def get_benchmark_run(run_id: str) -> dict[str, Any]:
        run = run_store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run

    @app.delete("/api/benchmark/runs/{run_id}")
    def delete_benchmark_run(run_id: str) -> dict[str, Any]:
        deleted = run_store.delete_run(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return {"deleted": True, "run_id": run_id}

    @app.get("/api/benchmark/runs/{run_id}/predictions")
    def list_run_predictions(
        run_id: str,
        outcome: str | None = None,
        rule_key: str | None = None,
        difficulty: str | None = None,
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        if run_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        try:
            items, total = run_store.query_predictions(
                run_id=run_id,
                outcome=outcome or None,
                rule_key=rule_key or None,
                difficulty=difficulty or None,
                page=page,
                page_size=page_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Enrich predictions with ground-truth puzzle/solution/rule_ids from DatasetStore
        puzzle_ids = [item["puzzle_id"] for item in items if item.get("puzzle_id")]
        truth_map: dict[str, Any] = {}
        if puzzle_ids and dataset_store.exists():
            raw_truth = dataset_store.get_puzzles_by_ids(puzzle_ids)
            if isinstance(raw_truth, dict):
                truth_map = raw_truth
            else:
                truth_map = {rec.id: rec for rec in raw_truth}

        enriched: list[dict[str, Any]] = []
        for item in items:
            row = dict(item)
            rec = truth_map.get(row.get("puzzle_id"))
            if rec is not None:
                rec_dict = rec.to_dict() if hasattr(rec, "to_dict") else dict(rec)
                row["puzzle"] = rec_dict.get("puzzle")
                row["solution"] = rec_dict.get("solution")
                row["rule_ids"] = rec_dict.get("rule_ids")
                row.setdefault("rule_key", rec_dict.get("rule_key"))
                row.setdefault("difficulty", rec_dict.get("difficulty"))
                row.setdefault("is_ood_rules", rec_dict.get("is_ood_rules"))
                row["split"] = rec_dict.get("split")
                row["num_clues"] = rec_dict.get("num_clues")
            enriched.append(row)

        return {
            "items": enriched,
            "total": int(total),
            "page": page,
            "page_size": page_size,
        }

    return app


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `sudoku-explorer` (strictly binds 127.0.0.1)."""
    parser = argparse.ArgumentParser(description="Run the local Diffusion Sudoku Explorer UI.")
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind on 127.0.0.1 (default: 8000).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Path to artifacts directory containing dataset.sqlite and runs.sqlite.",
    )
    args = parser.parse_args(argv)

    app = create_app(artifacts_dir=args.artifacts_dir)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
