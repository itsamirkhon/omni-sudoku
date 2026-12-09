"""End-to-end FastAPI TestClient tests for the Diffusion Sudoku Explorer UI & API."""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any

import pytest
from dataset_pipeline.builder import BuildConfig, build_dataset
from explorer_ui.server import create_app
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def built_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a tiny real dataset in a temporary artifacts directory for fast E2E testing."""
    out_dir = tmp_path_factory.mktemp("explorer_artifacts")
    config = BuildConfig(
        profile="test_tiny",
        seed=7,
        use_hf_classic=False,
        classic_count=4,
        variant_counts={
            "classic+diagonal": 3,
            "classic+anti_king": 3,
            "classic+anti_knight": 3,
            "classic+hyper": 3,
        },
        ood_count=3,
    )
    build_dataset(config, output_dir=out_dir)
    return out_dir


@pytest.fixture(scope="module")
def client(built_artifacts_dir: Path) -> TestClient:
    app = create_app(artifacts_dir=built_artifacts_dir)
    return TestClient(app)


def test_empty_artifacts_graceful(tmp_path: Path) -> None:
    """Explorer boots cleanly even before `sudoku-build-data` has run."""
    empty_app = create_app(artifacts_dir=tmp_path)
    empty_client = TestClient(empty_app)

    stats_resp = empty_client.get("/api/dataset/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["exists"] is False

    puzzles_resp = empty_client.get("/api/dataset/puzzles")
    assert puzzles_resp.status_code == 200
    assert puzzles_resp.json()["total"] == 0
    assert puzzles_resp.json()["items"] == []

    run_resp = empty_client.post(
        "/api/benchmark/runs",
        json={"adapter_type": "exact_backtracking", "limit": 2},
    )
    assert run_resp.status_code == 400


def test_index_and_static_assets_modern_standards(client: TestClient) -> None:
    """Verify index HTML, CSS modern features, and zero innerHTML in JS."""
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert '<meta name="color-scheme" content="dark light">' in html
    assert 'focusgroup="tablist nomemory"' in html
    assert 'hidden="until-found"' in html
    assert 'tabindex="0" role="region"' in html

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    css = css_resp.text
    assert "color-scheme: dark light;" in css
    assert "light-dark(" in css
    assert '[hidden]:not([hidden="until-found"])' in css
    assert "@container (width < 560px)" in css

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    js = js_resp.text
    assert "innerHTML" not in js
    assert "outerHTML" not in js
    assert "insertAdjacentHTML" not in js
    assert "beforematch" in js


def test_rules_endpoint(client: TestClient) -> None:
    resp = client.get("/api/rules")
    assert resp.status_code == 200
    data = resp.json()
    assert data["rule_order"] == ["classic", "diagonal", "anti_king", "anti_knight", "hyper"]
    assert len(data["rules"]) == 5
    assert len(data["edge_channel_names"]) == 9
    assert len(data["hyper_windows"]) == 4
    assert "classic+diagonal+anti_king" in data["default_rule_keys"]


def test_dataset_stats_and_browser_endpoints(client: TestClient) -> None:
    stats = client.get("/api/dataset/stats")
    assert stats.status_code == 200
    s = stats.json()
    assert s["exists"] is True
    assert s["total_puzzles"] > 0
    assert s["leakage_overlap_count"] == 0
    assert s["by_rule"]
    assert s["by_difficulty"]
    assert s["clue_histogram"]
    assert s["digit_balance"]

    # Query puzzles with pagination & filters
    page_resp = client.get("/api/dataset/puzzles", params={"page": 1, "page_size": 5})
    assert page_resp.status_code == 200
    page_data = page_resp.json()
    assert page_data["total"] == s["total_puzzles"]
    assert 1 <= len(page_data["items"]) <= 5

    ood_resp = client.get("/api/dataset/puzzles", params={"is_ood_rules": "true"})
    assert ood_resp.status_code == 200
    ood_items = ood_resp.json()["items"]
    assert len(ood_items) > 0
    assert all(item["is_ood_rules"] is True for item in ood_items)

    # Single puzzle detail inspection
    sample_id = ood_items[0]["id"]
    detail_resp = client.get(f"/api/dataset/puzzles/{sample_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["puzzle"]["id"] == sample_id
    assert len(detail["candidates"]) == 81
    assert len(detail["peers"]) == 81
    enc = detail["diffusion_encoding"]
    assert len(enc["rule_mask"]) == 5
    assert enc["active_edge_count"] > 0
    assert set(enc["channel_edge_counts"].keys()) == {
        "self",
        "same_row",
        "same_col",
        "same_box",
        "main_diag",
        "anti_diag",
        "hyper_window",
        "anti_king",
        "anti_knight",
    }
    assert len(detail["llm_messages"]) == 2
    assert detail["llm_messages"][0]["role"] == "system"
    assert detail["llm_messages"][1]["role"] == "user"

    # Boundary errors
    assert client.get("/api/dataset/puzzles/does_not_exist").status_code == 404
    bad_style_resp = client.get(
        f"/api/dataset/puzzles/{sample_id}",
        params={"prompt_style": "bogus"},
    )
    assert bad_style_resp.status_code == 400


def test_adapters_async_run_sse_and_delete(client: TestClient) -> None:
    adapters_resp = client.get("/api/benchmark/adapters")
    assert adapters_resp.status_code == 200
    adapter_types = {a["type"] for a in adapters_resp.json()["adapters"]}
    assert {
        "exact_backtracking",
        "logic_only",
        "random_legal",
        "openai_compatible_llm",
        "cli_subprocess",
        "python_script",
    }.issubset(adapter_types)

    # Start async run on test split
    start_resp = client.post(
        "/api/benchmark/runs",
        json={
            "adapter_type": "exact_backtracking",
            "model_name": "E2E Exact Solver",
            "split": "test",
            "limit": 4,
            "stratified": True,
            "seed": 11,
        },
    )
    assert start_resp.status_code == 200
    started = start_resp.json()
    run_id = started["run_id"]

    # Stream SSE until terminal `done` event
    events: list[tuple[str, dict[str, Any]]] = []
    with client.stream("GET", f"/api/benchmark/runs/{run_id}/stream") as stream:
        assert stream.status_code == 200
        assert "text/event-stream" in stream.headers.get("content-type", "")
        cur_event = "message"
        for line in stream.iter_lines():
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                events.append((cur_event, payload))

    assert len(events) >= 1
    last_event, last_payload = events[-1]
    assert last_event == "done"
    assert last_payload["status"] == "completed"

    # Poll briefly if SQLite write is finalizing
    run_data = client.get(f"/api/benchmark/runs/{run_id}").json()
    for _ in range(10):
        if run_data["status"] == "completed":
            break
        time.sleep(0.05)
        run_data = client.get(f"/api/benchmark/runs/{run_id}").json()

    assert run_data["status"] == "completed"
    assert run_data["metrics"]["overall"]["exact_board_solve_rate"] == 1.0

    # Appears in list_runs
    runs_list = client.get("/api/benchmark/runs").json()["runs"]
    assert any(r["run_id"] == run_id for r in runs_list)

    # Unknown cancel returns 404
    assert client.post("/api/benchmark/runs/nonexistent_run/cancel").status_code == 404

    # Delete run and confirm removal
    del_resp = client.delete(f"/api/benchmark/runs/{run_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get(f"/api/benchmark/runs/{run_id}").status_code == 404
    assert client.delete(f"/api/benchmark/runs/{run_id}").status_code == 404


def test_upload_predictions_and_filtered_enriched_predictions(client: TestClient) -> None:
    # Fetch 2 puzzles to craft a mixed predictions file (1 perfect, 1 clue violation + conflict)
    puzzles = client.get("/api/dataset/puzzles", params={"page": 1, "page_size": 2}).json()["items"]
    assert len(puzzles) == 2
    p_good, p_bad = puzzles[0], puzzles[1]

    # Break a clue and create row duplicates on p_bad
    broken_grid = "1" * 81
    jsonl_lines = [
        json.dumps(
            {
                "puzzle_id": p_good["id"],
                "predicted_grid": p_good["solution"],
                "latency_ms": 12.5,
            }
        ),
        json.dumps(
            {
                "puzzle_id": p_bad["id"],
                "predicted_grid": broken_grid,
                "raw_output": f"<script>alert(1)</script>\n{broken_grid}",
                "latency_ms": 20.0,
            }
        ),
    ]
    jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")

    up_resp = client.post(
        "/api/benchmark/runs/upload",
        data={"model_name": "Uploaded Mixed Model", "split": "custom"},
        files={"file": ("preds.jsonl", jsonl_bytes, "application/x-ndjson")},
    )
    assert up_resp.status_code == 200
    run = up_resp.json()
    run_id = run["run_id"]
    assert run["metrics"]["overall"]["count"] == 2
    assert run["metrics"]["overall"]["exact_board_solve_rate"] == 0.5
    assert run["metrics"]["overall"]["clue_preservation_rate"] == 0.5

    # Filter predictions: solved vs failed vs clue_violation
    solved_resp = client.get(
        f"/api/benchmark/runs/{run_id}/predictions",
        params={"outcome": "solved"},
    )
    assert solved_resp.status_code == 200
    solved_items = solved_resp.json()["items"]
    assert len(solved_items) == 1
    assert solved_items[0]["puzzle_id"] == p_good["id"]
    assert solved_items[0]["puzzle"] == p_good["puzzle"]
    assert solved_items[0]["solution"] == p_good["solution"]
    assert solved_items[0]["rule_ids"] == p_good["rule_ids"]

    failed_resp = client.get(
        f"/api/benchmark/runs/{run_id}/predictions",
        params={"outcome": "clue_violation"},
    )
    assert failed_resp.status_code == 200
    failed_items = failed_resp.json()["items"]
    assert len(failed_items) == 1
    assert failed_items[0]["puzzle_id"] == p_bad["id"]
    assert failed_items[0]["clues_preserved"] is False
    assert len(failed_items[0]["conflicts"]) > 0
    assert "<script>" in (failed_items[0]["raw_output"] or "")

    # Invalid outcome returns 400
    invalid_outcome_resp = client.get(
        f"/api/benchmark/runs/{run_id}/predictions",
        params={"outcome": "invalid"},
    )
    assert invalid_outcome_resp.status_code == 400

    # Also test CSV upload path
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["puzzle_id", "predicted_grid", "latency_ms"])
    writer.writeheader()
    writer.writerow(
        {
            "puzzle_id": p_good["id"],
            "predicted_grid": p_good["solution"],
            "latency_ms": "5.0",
        }
    )
    csv_resp = client.post(
        "/api/benchmark/runs/upload",
        data={"model_name": "Uploaded CSV Model", "split": "test"},
        files={"file": ("preds.csv", buf.getvalue().encode("utf-8"), "text/csv")},
    )
    assert csv_resp.status_code == 200
    csv_run_id = csv_resp.json()["run_id"]
    assert csv_resp.json()["metrics"]["overall"]["exact_board_solve_rate"] == 1.0

    # Cleanup runs
    assert client.delete(f"/api/benchmark/runs/{run_id}").status_code == 200
    assert client.delete(f"/api/benchmark/runs/{csv_run_id}").status_code == 200
