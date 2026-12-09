"""Synchronous and background benchmark orchestration with progress and cancellation."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from dataset_pipeline.storage import DatasetStore

from benchmark_core.adapters import create_adapter
from benchmark_core.metrics import EvaluatedItem, aggregate_metrics, evaluate_prediction
from benchmark_core.protocol import BenchmarkTask, SudokuModelAdapter
from benchmark_core.store import RunStore, utc_now_iso


@dataclass
class _ActiveJob:
    run_id: str
    model_name: str
    adapter_type: str
    status: str
    total_tasks: int
    completed_tasks: int = 0
    metrics: dict[str, Any] | None = None
    error: str | None = None
    finished_at: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> dict[str, Any]:
        progress = (
            round(self.completed_tasks / self.total_tasks, 4) if self.total_tasks > 0 else 1.0
        )
        overall = (self.metrics or {}).get("overall") or {}
        solved = int(overall.get("solved_count", 0))
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "adapter_type": self.adapter_type,
            "status": self.status,
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "total": self.total_tasks,
            "completed": self.completed_tasks,
            "solved": solved,
            "progress": progress,
            "metrics": self.metrics,
            "error": self.error,
            "finished_at": self.finished_at,
        }


class BenchmarkRunner:
    """Executes benchmark runs synchronously or asynchronously against a DatasetStore."""

    def __init__(self, dataset_store: DatasetStore, run_store: RunStore) -> None:
        self.dataset_store = dataset_store
        self.run_store = run_store
        self._lock = threading.Lock()
        self._jobs: dict[str, _ActiveJob] = {}

    def select_tasks(
        self,
        *,
        split: str | None = "test",
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        limit: int = 100,
        stratified: bool = True,
        seed: int = 42,
        puzzle_ids: Sequence[str] | None = None,
    ) -> list[BenchmarkTask]:
        """Select evaluation tasks from the dataset store."""
        if not self.dataset_store.exists():
            raise ValueError(
                f"Dataset not found at {self.dataset_store.db_path}. "
                "Build the dataset first with `sudoku-build-data`."
            )

        if puzzle_ids is not None:
            records_map = self.dataset_store.get_puzzles_by_ids(list(puzzle_ids))
            if isinstance(records_map, dict):
                ordered = [records_map[pid] for pid in puzzle_ids if pid in records_map]
            else:
                ordered = list(records_map)
            return [BenchmarkTask.from_puzzle_record(rec) for rec in ordered]

        records = self.dataset_store.sample_for_benchmark(
            split=split,
            rule_key=rule_key,
            difficulty=difficulty,
            is_ood_rules=is_ood_rules,
            limit=int(limit),
            stratified=stratified,
            seed=seed,
        )
        return [BenchmarkTask.from_puzzle_record(rec) for rec in records]

    def _prepare_run(
        self,
        *,
        adapter_type: str,
        adapter_config: dict[str, Any] | None,
        model_name: str | None,
        adapter: SudokuModelAdapter | None,
        split: str | None,
        rule_key: str | None,
        difficulty: str | None,
        is_ood_rules: bool | None,
        limit: int,
        stratified: bool,
        seed: int,
        puzzle_ids: Sequence[str] | None,
    ) -> tuple[SudokuModelAdapter, list[BenchmarkTask], dict[str, Any], _ActiveJob]:
        tasks = self.select_tasks(
            split=split,
            rule_key=rule_key,
            difficulty=difficulty,
            is_ood_rules=is_ood_rules,
            limit=limit,
            stratified=stratified,
            seed=seed,
            puzzle_ids=puzzle_ids,
        )
        if not tasks:
            raise ValueError("No puzzles matched the requested benchmark selection filters.")

        resolved_adapter = (
            adapter
            if adapter is not None
            else create_adapter(adapter_type, adapter_config, model_name=model_name)
        )
        resolved_model_name = (
            model_name.strip()
            if isinstance(model_name, str) and model_name.strip()
            else resolved_adapter.model_name
        )
        filters = {
            "rule_key": rule_key,
            "difficulty": difficulty,
            "is_ood_rules": is_ood_rules,
            "limit": int(limit),
            "stratified": bool(stratified),
            "seed": int(seed),
            "puzzle_ids_count": len(puzzle_ids) if puzzle_ids is not None else None,
        }
        run_record = self.run_store.create_run(
            model_name=resolved_model_name,
            adapter_type=adapter_type,
            adapter_config=adapter_config,
            split=split,
            filters=filters,
            total_tasks=len(tasks),
            status="queued",
        )
        job = _ActiveJob(
            run_id=run_record["run_id"],
            model_name=resolved_model_name,
            adapter_type=adapter_type,
            status="queued",
            total_tasks=len(tasks),
        )
        with self._lock:
            self._jobs[job.run_id] = job
        return resolved_adapter, tasks, run_record, job

    def _execute_job(
        self,
        adapter: SudokuModelAdapter,
        tasks: list[BenchmarkTask],
        job: _ActiveJob,
        batch_size: int = 16,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        run_id = job.run_id
        started_at = utc_now_iso()
        with self._lock:
            job.status = "running"
        self.run_store.update_run(run_id, status="running", started_at=started_at)

        evaluated: list[EvaluatedItem] = []
        step = max(1, int(batch_size))

        try:
            for start in range(0, len(tasks), step):
                if job.cancel_event.is_set():
                    break
                batch = tasks[start : start + step]
                preds = adapter.solve_batch(batch)
                if len(preds) != len(batch):
                    raise RuntimeError(
                        f"Adapter '{adapter.adapter_type}' returned {len(preds)} predictions "
                        f"for a batch of {len(batch)} tasks."
                    )

                batch_items = [
                    evaluate_prediction(task, pred)
                    for task, pred in zip(batch, preds, strict=True)
                ]
                evaluated.extend(batch_items)
                self.run_store.save_predictions_batch(run_id, batch_items)

                partial_metrics = aggregate_metrics(evaluated)
                completed = len(evaluated)
                with self._lock:
                    job.completed_tasks = completed
                    job.metrics = partial_metrics
                    snap = job.snapshot()
                self.run_store.update_run(
                    run_id,
                    completed_tasks=completed,
                    metrics=partial_metrics,
                )
                if progress_cb is not None:
                    progress_cb(snap)

            final_metrics = aggregate_metrics(evaluated)
            final_status = "cancelled" if job.cancel_event.is_set() else "completed"
            finished_at = utc_now_iso()
            with self._lock:
                job.status = final_status
                job.completed_tasks = len(evaluated)
                job.metrics = final_metrics
                job.finished_at = finished_at
            self.run_store.update_run(
                run_id,
                status=final_status,
                completed_tasks=len(evaluated),
                metrics=final_metrics,
                finished_at=finished_at,
            )
        except Exception as exc:  # noqa: BLE001
            finished_at = utc_now_iso()
            err_msg = f"{type(exc).__name__}: {exc}"
            partial_metrics = aggregate_metrics(evaluated) if evaluated else None
            with self._lock:
                job.status = "failed"
                job.error = err_msg
                job.metrics = partial_metrics
                job.finished_at = finished_at
            self.run_store.update_run(
                run_id,
                status="failed",
                completed_tasks=len(evaluated),
                metrics=partial_metrics,
                error=err_msg,
                finished_at=finished_at,
            )
        finally:
            with contextlib.suppress(Exception):
                adapter.close()

        final_record = self.run_store.get_run(run_id)
        return final_record if final_record is not None else job.snapshot()

    def run_sync(
        self,
        adapter_type: str,
        adapter_config: dict[str, Any] | None = None,
        model_name: str | None = None,
        *,
        adapter: SudokuModelAdapter | None = None,
        split: str | None = "test",
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        limit: int = 100,
        stratified: bool = True,
        seed: int = 42,
        puzzle_ids: Sequence[str] | None = None,
        batch_size: int = 16,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run a benchmark synchronously and return the persisted run record."""
        resolved_adapter, tasks, _, job = self._prepare_run(
            adapter_type=adapter_type,
            adapter_config=adapter_config,
            model_name=model_name,
            adapter=adapter,
            split=split,
            rule_key=rule_key,
            difficulty=difficulty,
            is_ood_rules=is_ood_rules,
            limit=limit,
            stratified=stratified,
            seed=seed,
            puzzle_ids=puzzle_ids,
        )
        return self._execute_job(
            resolved_adapter,
            tasks,
            job,
            batch_size=batch_size,
            progress_cb=progress_cb,
        )

    def start_async(
        self,
        adapter_type: str,
        adapter_config: dict[str, Any] | None = None,
        model_name: str | None = None,
        *,
        adapter: SudokuModelAdapter | None = None,
        split: str | None = "test",
        rule_key: str | None = None,
        difficulty: str | None = None,
        is_ood_rules: bool | None = None,
        limit: int = 100,
        stratified: bool = True,
        seed: int = 42,
        puzzle_ids: Sequence[str] | None = None,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Start a benchmark run on a background thread and return the initial run record."""
        resolved_adapter, tasks, run_record, job = self._prepare_run(
            adapter_type=adapter_type,
            adapter_config=adapter_config,
            model_name=model_name,
            adapter=adapter,
            split=split,
            rule_key=rule_key,
            difficulty=difficulty,
            is_ood_rules=is_ood_rules,
            limit=limit,
            stratified=stratified,
            seed=seed,
            puzzle_ids=puzzle_ids,
        )
        thread = threading.Thread(
            target=self._execute_job,
            args=(resolved_adapter, tasks, job, batch_size, None),
            name=f"sudoku-bench-{job.run_id}",
            daemon=True,
        )
        thread.start()
        return run_record

    def get_job_snapshot(self, run_id: str) -> dict[str, Any] | None:
        """Return live progress snapshot for an active run, or persisted summary from RunStore."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is not None:
                return job.snapshot()

        stored = self.run_store.get_run(run_id)
        if stored is None:
            return None
        total = int(stored["total_tasks"])
        completed = int(stored["completed_tasks"])
        overall = (stored.get("metrics") or {}).get("overall") or {}
        return {
            "run_id": stored["run_id"],
            "model_name": stored["model_name"],
            "adapter_type": stored["adapter_type"],
            "status": stored["status"],
            "total_tasks": total,
            "completed_tasks": completed,
            "total": total,
            "completed": completed,
            "solved": int(overall.get("solved_count", 0)),
            "progress": round(completed / total, 4) if total > 0 else 1.0,
            "metrics": stored["metrics"],
            "error": stored["error"],
            "finished_at": stored["finished_at"],
        }

    def cancel_run(self, run_id: str) -> bool:
        """Request cancellation of a queued or running background benchmark job."""
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None or job.status in ("completed", "failed", "cancelled"):
                return False
            job.cancel_event.set()
            return True
