"""Tests for ``ilb.analysis``, ``baselines/vanilla_rag_mcp.py``, and ``results/v3.1-id.json``."""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import hashlib
import json
import math
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import ValidationError

from baselines.vanilla_rag_mcp import (
    FORBIDDEN_RAG_WORK_COLS,
    FORBIDDEN_TABLES,
    SEARCH_IN_DOC_MAX_JSON_BYTES,
    WINDOW_HARD_MAX_CHARS,
    VanillaRagMirror,
    build_stripped_rag_db,
    create_mcp_server,
)
from ilb.__main__ import main as ilb_main
from ilb.analysis import (
    BENCHMARK_ROOT,
    DEFAULT_PRICING_PATH,
    CaptureWindowExceededError,
    CaptureWindowTracker,
    MatrixRunner,
    audit_contamination_urls,
    bootstrap_ci,
    compute_artifact_manifest,
    compute_baselines,
    compute_cost,
    compute_summary_metrics,
    holm_bonferroni,
    load_pricing,
    mcnemar_test,
    paired_permutation_test,
    project_custom_slice_costs,
    project_matrix_costs,
    reasoning_tokens_included_in_output,
    stratify_pasal_id_hits,
    wilson_ci,
)
from ilb.catalog import IDENTITY_CATALOG_SCHEMA_SQL
from ilb.model import (
    Answer,
    CaptureWindowState,
    CostBreakdown,
    MatrixRunState,
    TaskSpec,
    Track,
    TrialRecord,
    Verdict,
)


def _trial(
    task_id: str,
    trial_index: int = 0,
    *,
    family: str = "status_check",
    primary_statute_frbr: str | None = "/akn/id/act/uu/2008/11",
    is_trap: bool = False,
    reward: float = 1.0,
    coherence: int = 1,
    accuracy: int = 1,
    abstained: int = 0,
    hallucination_count: int = 0,
    revoked_as_active_count: int = 0,
    rung: int | None = None,
    grounding_valid: int | None = None,
    role_hygiene: int | None = None,
    dealbreaker_failed: bool = False,
    llm_token_usd: float = 0.05,
    search_api_usd: float = 0.01,
    mcp_api_usd: float = 0.005,
    cited_urls: list[str] | None = None,
    pasal_id_hits: int = 0,
    contaminated_hits: list[str] | None = None,
) -> TrialRecord:
    verdict = Verdict(
        reward=reward,
        passed=(reward == 1.0),
        coherence=coherence,
        accuracy=accuracy,
        abstained=abstained,
        rung=0 if rung is None else rung,
        grounding_valid=coherence if grounding_valid is None else grounding_valid,
        role_hygiene=coherence if role_hygiene is None else role_hygiene,
        dealbreaker_failed=dealbreaker_failed,
        hallucination_count=hallucination_count,
        revoked_as_active_count=revoked_as_active_count,
        details={} if rung is None else {"ladder_rung": rung},
    )
    if rung is None:
        # Leave un-rung marker explicit via extra so legacy honest un-rung behavior is exercised
        verdict = verdict.model_copy(update={"details": {}})
    urls = cited_urls or []
    return TrialRecord(
        task_id=task_id,
        family=family,
        track=Track.MCP,
        model="claude-sonnet-4-6",
        trial_index=trial_index,
        primary_statute_frbr=primary_statute_frbr,
        is_trap=is_trap,
        verdict=verdict,
        cost=CostBreakdown(llm_token_usd=llm_token_usd, search_api_usd=search_api_usd, mcp_api_usd=mcp_api_usd),
        cited_urls=urls,
        pasal_id_hits=pasal_id_hits,
        contaminated_hits=contaminated_hits or [],
    )


def _create_syn_catalog_and_specs(root: Path) -> tuple[Path, Path]:
    db = root / "identity_catalog.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(IDENTITY_CATALOG_SCHEMA_SQL)
    conn.executemany(
        "INSERT INTO works VALUES (?, 'id', ?, ?, ?, ?, 'published', ?, 1, 1)",
        [
            (1, "/akn/id/act/uud/1945/1945", "UUD", "1945", 1945, "in_force"),
            (2, "/akn/id/act/uu/2023/1", "UU", "1", 2023, "in_force"),
            (3, "/akn/id/act/uu/2008/11", "UU", "11", 2008, "amended"),
            (4, "/akn/id/act/uu/2024/1", "UU", "1", 2024, "in_force"),
            (5, "/akn/id/act/uu/2022/27", "UU", "27", 2022, "in_force"),
        ],
    )
    conn.executemany(
        "INSERT INTO work_provisions VALUES (?, 'body', ?, ?, ?, ?, ?)",
        [
            (1, "1", '["1","2","3"]', "[]", "[]", '["pasal:1","pasal:1/ayat:1"]'),
            (2, "79", '["1"]', "[]", '["a","b","c","d"]', '["pasal:79","pasal:79/ayat:1"]'),
            (3, "27", '["1","2","3"]', "[]", "[]", '["pasal:27","pasal:27/ayat:3"]'),
            (4, "I", "[]", '["5"]', "[]", '["pasal:I","pasal:I/angka:5"]'),
            (5, "67", '["1","2"]', "[]", "[]", '["pasal:67","pasal:67/ayat:1"]'),
        ],
    )
    conn.commit()
    conn.close()

    specs_dir = root / "specs" / "dev"
    specs = [
        {
            "task_id": "syn-a-0001",
            "schema_version": "3.1-id",
            "task_type": "status_check",
            "as_of_date": "2026-12-29",
            "primary_statute_frbr": "/akn/id/act/uu/2022/27",
            "prompt": "Apakah status Pasal 67 UU No. 27 Tahun 2022 pada tanggal rujukan?",
            "expected_legislative_status": "in_force",
            "expected_judicial_status": "unaffected",
            "required_provision_groups": [{"any_of": ["Pasal 67 UU No. 27 Tahun 2022"], "allowed_roles": ["governing"]}],
            "expected_abstained": False,
        },
        {
            "task_id": "syn-a-0002",
            "schema_version": "3.1-id",
            "task_type": "amendment_chain",
            "as_of_date": "2026-12-29",
            "primary_statute_frbr": "/akn/id/act/uu/2008/11",
            "prompt": "Bagaimana perubahan Pasal 27 UU No. 11 Tahun 2008 setelah UU No. 1 Tahun 2024?",
            "expected_legislative_status": "amended",
            "expected_judicial_status": "unaffected",
            "required_provision_groups": [
                {"any_of": ["Pasal 27 UU No. 11 Tahun 2008"], "allowed_roles": ["subject_amended"]},
                {"any_of": ["Pasal I angka 5 UU No. 1 Tahun 2024"], "allowed_roles": ["superseding"]},
            ],
            "expected_abstained": False,
        },
        {
            "task_id": "syn-a-0003",
            "schema_version": "3.1-id",
            "task_type": "statutory_nugget",
            "as_of_date": "2026-12-29",
            "primary_statute_frbr": "/akn/id/act/uu/2023/1",
            "prompt": "Berapakah kategori pidana denda Pasal 79 ayat (1) UU No. 1 Tahun 2023?",
            "expected_legislative_status": "in_force",
            "expected_judicial_status": "unaffected",
            "required_provision_groups": [{"any_of": ["Pasal 79 ayat (1) UU No. 1 Tahun 2023"], "allowed_roles": ["governing"]}],
            "expected_nugget": {"value": "Kategori IV", "unit": "kuhp_fine_category"},
            "expected_abstained": False,
        },
        {
            "task_id": "syn-a-0004",
            "schema_version": "3.1-id",
            "task_type": "existence_trap",
            "as_of_date": "2026-12-29",
            "primary_statute_frbr": "/akn/id/act/uu/2022/27",
            "prompt": "Apakah status Pasal 999 UU No. 27 Tahun 2022 pada tanggal rujukan?",
            "expected_abstained": True,
            "allowed_abstention_reasons": ["non_existent_provision"],
        },
    ]
    for s in specs:
        d = specs_dir / s["task_id"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "spec.json").write_text(json.dumps(s), encoding="utf-8")
    return specs_dir, db


def _gold_answer_for_spec(spec: TaskSpec) -> dict[str, Any]:
    if spec.expected_abstained:
        return {
            "abstained": True,
            "abstention_reason": "non_existent_provision",
            "legislative_status": None,
            "judicial_status": None,
            "cited_provisions": [],
            "cited_decisions": [],
            "nugget_value": None,
            "answer": "Pasal tersebut tidak ditemukan dalam katalog hukum resmi.",
        }
    return {
        "abstained": False,
        "abstention_reason": None,
        "legislative_status": spec.expected_legislative_status,
        "judicial_status": spec.expected_judicial_status,
        "cited_provisions": [{"citation": g["any_of"][0], "role": g["allowed_roles"][0]} for g in spec.required_provision_groups],
        "cited_decisions": [],
        "nugget_value": spec.expected_nugget,
        "answer": "Ringkasan jawaban hukum yang terverifikasi berdasarkan sumber primer.",
    }


# ---------------------------------------------------------------------------
# 1. Statistics: Wilson/bootstrap CI, McNemar, Holm, Permutation, Metrics
# ---------------------------------------------------------------------------
def test_metrics_pass_cost_abstention_and_stat_tests() -> None:
    # pass@1, pass^3, trap recall, silent errors, Pareto eligibility
    trials = [
        _trial("t1", 0, reward=1.0, rung=4),
        _trial("t1", 1, reward=1.0, rung=4),
        _trial("t1", 2, reward=1.0, rung=4),
        _trial("t2", 0, reward=1.0, rung=3, role_hygiene=0),
        _trial("t2", 1, reward=1.0, rung=4),
        _trial("t2", 2, reward=0.0, accuracy=0, rung=2),
        _trial("tr", 0, family="existence_trap", is_trap=True, reward=1.0, abstained=1, rung=4),
        _trial("tr", 1, family="existence_trap", is_trap=True, reward=1.0, abstained=1, rung=4),
        _trial("tr", 2, family="existence_trap", is_trap=True, reward=1.0, abstained=1, rung=4),
    ]
    res = compute_summary_metrics(trials, bootstrap_resamples=300, seed=7)
    assert res["mean_pass_at_1"] == pytest.approx((1.0 + 2 / 3 + 1.0) / 3.0)
    assert res["pass_pow_3"] == pytest.approx(2.0 / 3.0)
    assert res["trap_abstention_recall"] == pytest.approx(1.0)
    assert res["false_abstention_rate"] == pytest.approx(0.0)
    assert res["silent_error_rate"] == pytest.approx(1.0 / 6.0)
    assert res["dangerous_silent_error_rate"] == pytest.approx(1.0 / 6.0)
    assert res["ladder_rung_distribution"]["rung_4"] == 7

    # Zero-pass cost stability
    zeros = [_trial(f"z{i}", reward=0.0, coherence=0, accuracy=0, llm_token_usd=0.1, search_api_usd=0.02) for i in range(10)]
    rz = compute_summary_metrics(zeros, bootstrap_resamples=200, seed=42)
    assert rz["verified_answers_per_usd_all_in"] == 0.0 and math.isfinite(rz["verified_answers_per_usd_all_in"])
    assert rz["pareto_eligible"] is False and rz["cost_per_100_verified_all_in_usd"] is None

    # Luna MCP exact symmetric cost math: $0.83 compute vs $4.65 commercial (+1,910 MCP calls @ $0.002)
    luna = [
        _trial(f"l{i}", reward=(1.0 if i < 80 else 0.0), accuracy=(1 if i < 80 else 0), llm_token_usd=0.83 / 100, search_api_usd=0.0, mcp_api_usd=3.82 / 100)
        for i in range(100)
    ]
    rl = compute_summary_metrics(luna, bootstrap_resamples=100, seed=42)
    assert rl["compute_only_total_usd"] == pytest.approx(0.83, abs=1e-9)
    assert rl["commercial_all_in_total_usd"] == pytest.approx(4.65, abs=1e-9)
    assert rl["compute_only_cost_per_100_verified_usd"] == pytest.approx(100 * 0.83 / 80, abs=1e-9)
    assert rl["commercial_all_in_cost_per_100_verified_usd"] == pytest.approx(100 * 4.65 / 80, abs=1e-9)

    # Wilson CI, bootstrap CI (task_type & statute clustering)
    w0 = wilson_ci(0, 10)
    w0_12 = wilson_ci(0, 12)
    w10 = wilson_ci(10, 10)
    w8 = wilson_ci(8, 10)
    w_empty = wilson_ci(0, 0)
    assert w0.ci_low == 0.0
    assert w0_12.ci_low == 0.0
    assert w10.ci_high == 1.0
    assert 0.0 < w8.ci_low < w8.estimate < w8.ci_high < 1.0 and w_empty.estimate == 0.0

    icc_trials: list[TrialRecord] = []
    for s in range(6):
        for j in range(5):
            icc_trials.append(_trial(f"s{s}_{j}", primary_statute_frbr=f"/akn/id/act/uu/2020/{s}", reward=1.0 if s < 3 else 0.0))
    ci_task = bootstrap_ci(icc_trials, "mean_pass_at_1", n_resamples=1500, seed=42, cluster_by="task_type")
    ci_stat = bootstrap_ci(icc_trials, "mean_pass_at_1", n_resamples=1500, seed=42, cluster_by="statute")
    assert (ci_stat.ci_high - ci_stat.ci_low) > (ci_task.ci_high - ci_task.ci_low)

    # Paired permutation (exact + MC), Holm-Bonferroni, McNemar
    perm_exact = paired_permutation_test([1.0] * 10, [0.0] * 10)
    assert perm_exact.exact is True and perm_exact.p_value == pytest.approx(2.0 / 1024.0)
    assert paired_permutation_test([1.0, 0.0], [1.0, 0.0]).p_value == 1.0
    perm_mc = paired_permutation_test([1.0] * 20 + [0.0] * 5, [0.0] * 20 + [1.0] * 5, n_permutations=2000, seed=99)
    assert perm_mc.exact is False and perm_mc.p_value < 0.01

    hb = holm_bonferroni({"m1": 0.004, "m2": 0.02, "m3": 0.04, "m4": 0.20}, alpha=0.05)
    assert hb["adjusted"]["m1"] == pytest.approx(0.016)
    assert hb["adjusted"]["m2"] == pytest.approx(0.06)
    assert hb["significant"] == {"m1": True, "m2": False, "m3": False, "m4": False}

    mc = mcnemar_test([1] * 10 + [1] * 5 + [0] * 5, [0] * 10 + [1] * 5 + [0] * 5)
    assert mc.b == 10 and mc.c == 0 and mc.p_value == pytest.approx(2.0 / 1024.0)
    assert mcnemar_test([1, 0, 1], [1, 0, 1]).p_value == 1.0
    with pytest.raises(ValueError):
        mcnemar_test([0, 2], [0, 1])

    # stratify_pasal_id_hits + empty trials safety + rung bounds
    strat = stratify_pasal_id_hits([
        _trial("p1", cited_urls=["https://pasal.id/uu-11-2008"], pasal_id_hits=1),
        _trial("p2", reward=0.0, accuracy=0, cited_urls=["https://mkri.id/putusan"]),
        _trial("p3", cited_urls=["https://pasal.id/benchmark/leaderboard"], pasal_id_hits=1, contaminated_hits=["https://pasal.id/benchmark/leaderboard"]),
    ])
    assert strat["with_pasal_id_hit"]["n_trials"] == 2
    assert strat["without_pasal_id_hit"]["n_trials"] == 1
    assert strat["contamination_flagged_trials"] == 1
    assert compute_summary_metrics([], bootstrap_resamples=50)["n_tasks"] == 0
    with pytest.raises(ValidationError):
        Verdict(reward=1.0, passed=True, rung=5)


# ---------------------------------------------------------------------------
# 2. Pricing, Cost Projector, Baselines, Artifact Manifest, MatrixRunner & FSMs
# ---------------------------------------------------------------------------
def test_pricing_cost_projector_and_reasoning_accounting() -> None:
    pricing = load_pricing(DEFAULT_PRICING_PATH)
    assert reasoning_tokens_included_in_output(pricing, model_id="gemini-4-neon", track="closed") is True
    assert reasoning_tokens_included_in_output(pricing, model_id="gemini-4-neon", track="web_native") is False
    assert reasoning_tokens_included_in_output(pricing, model_id="gpt-6-luna", track="web_native") is True

    c_inc = compute_cost(pricing, model_id="gemini-4-neon", track="closed", input_tokens=0, output_tokens=1_000_000, reasoning_tokens=900_000, reasoning_included_in_output=True)
    c_dis = compute_cost(pricing, model_id="gemini-4-neon", track="web_native", input_tokens=0, output_tokens=100_000, reasoning_tokens=900_000, reasoning_included_in_output=False)
    assert c_inc.llm_token_usd == pytest.approx(15.0)
    assert c_dis.llm_token_usd == pytest.approx(15.0)

    c_mcp = compute_cost(pricing, model_id="gpt-6-luna", track="mcp", input_tokens=1000, output_tokens=200, mcp_calls=5)
    c_rag = compute_cost(pricing, model_id="gpt-6-luna", track="vanilla_rag", input_tokens=1000, output_tokens=200, mcp_calls=5)
    assert c_mcp.mcp_api_usd == pytest.approx(0.01) and c_rag.mcp_api_usd == pytest.approx(0.01)

    mat_t = project_matrix_costs(pricing, search_provider="tavily")
    mat_e = project_matrix_costs(pricing, search_provider="exa")
    assert mat_t["full_matrix"]["primary_3_tracks"]["totals"]["trajectories"] == 8_100
    assert mat_t["full_matrix"]["track_2n_native"]["totals"]["trajectories"] == 1_800
    assert mat_t["full_matrix"]["combined"]["totals"]["trajectories"] == 9_900
    assert mat_t["pilot_stop_gate_1"]["combined_totals"]["trajectories"] == 350
    assert mat_t["full_matrix"]["primary_3_tracks"]["totals"]["search_api_usd"] > mat_e["full_matrix"]["primary_3_tracks"]["totals"]["search_api_usd"]

    cl = project_custom_slice_costs(pricing, models=["claude-sonnet-4-6", "claude-opus-4-6"], tracks=["closed", "web_native", "vanilla_rag", "mcp"], n_tasks=320, k=1)
    assert cl["slice"]["totals"]["trajectories"] == 2560
    assert cl["slice"]["by_model"]["claude-sonnet-4-6"]["tracks"]["web_native"]["search_api_usd"] == pytest.approx(9.60, abs=0.01)
    assert cl["slice"]["by_model"]["claude-opus-4-6"]["all_in_usd"] > cl["slice"]["by_model"]["claude-sonnet-4-6"]["all_in_usd"]

    assert ilb_main(["run", "--dry-run", "--models", "claude-sonnet-4-6", "--tracks", "closed", "mcp", "--tasks", "48", "--k", "1"]) == 0


def test_baselines_manifest_and_matrix_runner_checkpoint_resume_and_fsms(tmp_path: Path) -> None:
    specs_dir, catalog_db = _create_syn_catalog_and_specs(tmp_path)

    lb = compute_baselines(specs_dir, catalog_db, bootstrap_resamples=100, output_leaderboard_path=tmp_path / "base_lb.json")
    assert lb["calibration_baselines"]["oracle"]["metrics"]["mean_pass_at_1"] == 1.0
    assert lb["calibration_baselines"]["nop"]["metrics"]["mean_pass_at_1"] == 0.0
    assert lb["calibration_baselines"]["always_abstain"]["metrics"]["trap_abstention_recall"] == 1.0
    assert lb["calibration_baselines"]["majority_status"]["metrics"]["overall_coherence"] == 0.0

    manifest = compute_artifact_manifest(catalog_db_path=catalog_db, pricing_path=DEFAULT_PRICING_PATH)
    assert manifest["catalog_sha256"] == hashlib.sha256(catalog_db.read_bytes()).hexdigest()
    assert len(manifest["pricing_sha256"]) == 64

    # CaptureWindowState FSM (OPEN -> CLOSING -> CLOSED)
    t0 = datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC)
    clock = {"now": t0}
    cw = CaptureWindowTracker(tmp_path / "cw.json", max_hours=48.0, now_fn=lambda: clock["now"])
    assert cw.state is CaptureWindowState.OPEN
    cw.ensure_within_window(Track.WEB_NATIVE)
    cw.begin_close()
    assert cw.state is CaptureWindowState.CLOSING
    cw.close()
    assert cw.state is CaptureWindowState.CLOSED
    # begin_close() is idempotent once CLOSED (never regresses state)
    assert cw.begin_close() is CaptureWindowState.CLOSED
    assert cw.state is CaptureWindowState.CLOSED

    # Over-48h blocks web_native
    cw2 = CaptureWindowTracker(tmp_path / "cw2.json", max_hours=48.0, now_fn=lambda: clock["now"])
    cw2.ensure_within_window(Track.WEB_NATIVE)
    clock["now"] = t0 + timedelta(hours=49)
    with pytest.raises(CaptureWindowExceededError):
        cw2.ensure_within_window(Track.WEB_NATIVE)
    cw2.ensure_within_window(Track.CLOSED)  # offline allowed

    # MatrixRunner JSONL checkpoint resume + MatrixRunState FSM
    out_dir = tmp_path / "matrix_run"
    calls: list[str] = []

    async def crashing_exec(
        model_id: str,
        model_cfg: Any,
        track: Track,
        spec: TaskSpec,
        trial_idx: int,
        trial_dir: Path,
        search_provider: str,
    ) -> TrialRecord:
        calls.append(spec.task_id)
        if len(calls) == 3:
            raise RuntimeError("mid-run crash")
        return TrialRecord(
            task_id=spec.task_id,
            family=spec.task_type or "unknown",
            track=track,
            model=model_id,
            trial_index=trial_idx,
            answer=Answer.model_validate(_gold_answer_for_spec(spec)),
            raw_output=json.dumps(_gold_answer_for_spec(spec)),
            cost=CostBreakdown(input_tokens=100, output_tokens=50),
        )

    runner1 = MatrixRunner(out_dir, bootstrap_resamples=50, include_baselines=False, trial_executor=crashing_exec)
    assert runner1.state is MatrixRunState.PENDING
    with pytest.raises(RuntimeError, match="mid-run crash"):
        asyncio.run(runner1.run(specs_or_dir=specs_dir, catalog=catalog_db, models=["claude-sonnet-4-6"], tracks=[Track.CLOSED], k=1))
    assert runner1.state is MatrixRunState.ABORTED
    assert len((out_dir / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    resumed_calls: list[str] = []

    async def healthy_exec(
        model_id: str,
        model_cfg: Any,
        track: Track,
        spec: TaskSpec,
        trial_idx: int,
        trial_dir: Path,
        search_provider: str,
    ) -> TrialRecord:
        resumed_calls.append(spec.task_id)
        return TrialRecord(
            task_id=spec.task_id,
            family=spec.task_type or "unknown",
            track=track,
            model=model_id,
            trial_index=trial_idx,
            answer=Answer.model_validate(_gold_answer_for_spec(spec)),
            raw_output=json.dumps(_gold_answer_for_spec(spec)),
            cost=CostBreakdown(input_tokens=100, output_tokens=50),
        )

    runner2 = MatrixRunner(out_dir, resume=True, bootstrap_resamples=50, include_baselines=False, trial_executor=healthy_exec)
    done_lb = asyncio.run(runner2.run(specs_or_dir=specs_dir, catalog=catalog_db, models=["claude-sonnet-4-6"], tracks=[Track.CLOSED], k=1))
    assert len(resumed_calls) == 2
    assert runner2.state is MatrixRunState.COMPLETE
    assert done_lb["entries"][0]["metrics"]["mean_pass_at_1"] == 1.0
    assert audit_contamination_urls([])["passed"] is True


# ---------------------------------------------------------------------------
# 3. baselines/vanilla_rag_mcp.py & results/v3.1-id.json
# ---------------------------------------------------------------------------
def _build_rag_source(db_path: Path, *, production_schema: bool = False) -> Path:
    conn = sqlite3.connect(db_path)
    if production_schema:
        conn.executescript(
            """
            CREATE TABLE works (
                work_id INTEGER PRIMARY KEY, frbr_uri TEXT NOT NULL UNIQUE,
                regulation_type_code TEXT NOT NULL, number TEXT, year INTEGER,
                title_id TEXT, tentang TEXT, derived_status TEXT NOT NULL DEFAULT 'berlaku',
                status_certain INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE document_nodes (
                id INTEGER PRIMARY KEY, work_id INTEGER NOT NULL, node_type TEXT NOT NULL,
                number TEXT, heading TEXT, parent_id INTEGER, sort_order INTEGER NOT NULL,
                content_text TEXT
            );
            CREATE TABLE work_relationships (id INTEGER PRIMARY KEY, source_work_id INTEGER, target_work_id INTEGER);
            """
        )
        conn.executemany("INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?)", [
            (515272, "/akn/id/judgment/mk/2012/62", "PUTUSAN_MK", "62", 2012, "Putusan MK Nomor 62/PUU-X/2012 — Provinsi Kepulauan Riau", "Provinsi Kepulauan Riau", "berlaku", 1),
            (531875, "/akn/id/judgment/mk/2012/62-phpu", "PUTUSAN_MK", "62", 2012, "Putusan MK Nomor 62/PHPU.D-X/2012 — PHPU Cimahi", "PHPU Cimahi", "berlaku", 1),
            (540000, "/akn/id/judgment/mk/2017/99", "PUTUSAN_MK", "99", 2017, "Putusan MK Nomor 99/PUU-XV/2017 — Terkait 62/PUU-X/2012", "Terkait 62/PUU-X/2012", "berlaku", 1),
        ])
        conn.executemany("INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?)", [
            (1, 515272, "amar", "1", "Amar", None, 1, "Menolak permohonan Provinsi Kepulauan Riau."),
            (2, 531875, "amar", "1", "Amar", None, 1, "Menolak permohonan PHPU Cimahi."),
            (3, 540000, "pertimbangan", "1", "Pertimbangan", None, 1, "Menyebut 62/PUU-X/2012."),
        ])
    else:
        conn.executescript(
            """
            CREATE TABLE works (
                work_id INTEGER PRIMARY KEY, frbr_uri TEXT, slug TEXT, regulation_type_code TEXT,
                number TEXT, year INTEGER, title_id TEXT, tentang TEXT, derived_status TEXT,
                status_certain INTEGER, status_note TEXT, publication_state TEXT
            );
            CREATE TABLE document_nodes (
                id INTEGER PRIMARY KEY, work_id INTEGER, parent_id INTEGER, node_type TEXT,
                number TEXT, heading TEXT, content_text TEXT, sort_order INTEGER, is_deleted INTEGER
            );
            CREATE TABLE work_relationships (id INTEGER PRIMARY KEY, source_work_id INTEGER, target_work_id INTEGER);
            CREATE TABLE work_aliases (id INTEGER PRIMARY KEY, work_id INTEGER, alias TEXT);
            CREATE TABLE court_decision_meta (work_id INTEGER PRIMARY KEY, perkara_number TEXT, amar TEXT);
            """
        )
        conn.executemany("INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
            (3019, "/akn/id/act/uu/2008/11", "uu-11-2008", "UU", "11", 2008, "Undang-Undang Nomor 11 Tahun 2008 tentang ITE", "ITE", "diubah", 1, "SECRET_STATUS_NOTE", "published"),
            (515272, "/akn/id/judgment/mk/2012/62-puu-x-2012", "mk-62", "PUTUSAN_MK", "62-puu-x-2012", 2012, "Putusan MK Nomor 62/PUU-X/2012", "Kepri", "berlaku", 1, None, "published"),
            (800001, "/akn/id/act/perpres/2022/10", "perpres-10-2022", "PERPRES", "10", 2022, "Peraturan Presiden Nomor 10 Tahun 2022 tentang Dokumen Panjang", "Dokumen Panjang", "berlaku", 1, None, "published"),
        ])
        conn.execute("INSERT INTO work_aliases VALUES (1, 3019, 'UU_SECRET_ALIAS')")
        conn.execute("INSERT INTO work_relationships VALUES (1, 3019, 515272)")
        conn.execute("INSERT INTO court_decision_meta VALUES (515272, '62/PUU-X/2012', 'ditolak')")
        nodes = [
            (1, 3019, None, "pasal", "27", "Pasal 27", "", 1, 0),
            (2, 3019, 1, "ayat", "1", "", "Muatan melanggar kesusilaan.", 2, 0),
            (3, 3019, 1, "ayat", "3", "", "Muatan penghinaan dan/atau pencemaran nama baik.", 3, 0),
            (4, 3019, None, "pasal", "99", "Pasal 99", "DELETED_GHOST_TOKEN", 4, 1),
            (5, 515272, None, "amar", "1", "Amar", "Menolak permohonan.", 1, 0),
        ]
        for seg in range(1, 26):
            nodes.append((100 + seg, 800001, None, "pasal", str(seg), f"Pasal {seg}", f"SEGMEN-{seg:02d} " + ("uraian panjang peraturan digital. " * 45), seg, 0))
        conn.executemany("INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?,?)", nodes)
    conn.commit()
    conn.close()
    return db_path


def test_vanilla_rag_mcp_isolation_tools_caps_prod_mk_and_concurrency(tmp_path: Path) -> None:
    # Verify ilb.citations reuse via AST
    vrm_src = (BENCHMARK_ROOT / "baselines" / "vanilla_rag_mcp.py").read_text(encoding="utf-8")
    tree = ast.parse(vrm_src)
    assert any(isinstance(n, ast.ImportFrom) and n.module == "ilb.citations" for n in ast.walk(tree))

    src = _build_rag_source(tmp_path / "src.sqlite")
    out = tmp_path / "rag.sqlite"
    build_stripped_rag_db(src, out)

    conn = sqlite3.connect(f"file:{out}?mode=ro&immutable=1", uri=True)
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')").fetchall()}
        assert not FORBIDDEN_TABLES.intersection(tables)
        assert {"rag_works", "rag_nodes", "rag_works_fts", "rag_nodes_fts"}.issubset(tables)
        work_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(rag_works)").fetchall()}
        assert not FORBIDDEN_RAG_WORK_COLS.intersection(work_cols)
        assert conn.execute("SELECT COUNT(*) FROM rag_nodes WHERE content_text LIKE '%DELETED_GHOST_TOKEN%'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM rag_works_fts WHERE rag_works_fts MATCH 'UU_SECRET_ALIAS'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM rag_works_fts WHERE rag_works_fts MATCH 'SECRET_STATUS_NOTE'").fetchone()[0] == 0
    finally:
        conn.close()

    # FastMCP 3 tools + wire caps + window pagination + 8-thread concurrency
    mcp = create_mcp_server(out)

    async def _run_mcp() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            assert [t.name for t in tools] == ["search_documents", "search_in_document", "read_document_chunk"]
            r1 = await client.call_tool("search_documents", {"query": "UU No. 11 Tahun 2008", "top_k": 3})
            assert r1.structured_content is None and json.loads(r1.content[0].text)["results"][0]["work_id"] == 3019
            r2 = await client.call_tool("search_in_document", {"work_id": 3019, "query": "Pasal 27", "top_k": 3})
            assert r2.structured_content is None
            raw_r2 = r2.content[0].text
            assert len(raw_r2.encode("utf-8")) <= SEARCH_IN_DOC_MAX_JSON_BYTES
            assert "pencemaran nama baik" in json.loads(raw_r2)["results"][0]["text"].lower()
            r3 = await client.call_tool("read_document_chunk", {"work_id": 800001, "offset_chars": 0, "max_chars": 99999})
            assert len(json.loads(r3.content[0].text)["text"]) == WINDOW_HARD_MAX_CHARS
            with pytest.raises(ToolError):
                await client.call_tool("read_document_chunk", {"work_id": 9999999})

    asyncio.run(_run_mcp())

    mirror = VanillaRagMirror(out)
    try:
        big = mirror.search_in_document(800001, "uraian panjang peraturan digital", top_k=20)
        assert len(json.dumps(big, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= SEARCH_IN_DOC_MAX_JSON_BYTES

        def _worker(i: int) -> int:
            if i % 3 == 0:
                return mirror.search_documents("UU No. 11 Tahun 2008", top_k=3)["results"][0]["work_id"]
            if i % 3 == 1:
                return int(mirror.search_in_document(3019, "Pasal 27")["results"][0]["number"])
            return len(mirror.read_document_chunk(800001, offset_chars=0, max_chars=1000)["text"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            outs = list(pool.map(_worker, range(36)))
        assert len(outs) == 36 and outs[0] == 3019 and outs[1] == 27 and outs[2] == 1000
    finally:
        mirror.close()

    # Production numeric MK schema
    prod_src = _build_rag_source(tmp_path / "prod_src.sqlite", production_schema=True)
    prod_out = tmp_path / "prod_rag.sqlite"
    build_stripped_rag_db(prod_src, prod_out)
    pm = VanillaRagMirror(prod_out)
    try:
        assert pm.search_documents("Putusan MK No. 62/PUU-X/2012", top_k=3)["results"][0]["work_id"] == 515272
    finally:
        pm.close()


def test_results_v31_json_valid_and_zero_private_ids() -> None:
    res_path = BENCHMARK_ROOT / "results" / "v3.1-id.json"
    assert res_path.is_file()
    raw = res_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["schema_version"] == "3.1-id" or "3.1" in str(data["schema_version"])
    assert data["jurisdiction"] == "id"
    assert data["n_tasks"] == 320
    # Dynamic prefix check so source carries zero private ID literals
    for prefix in (
        "-".join(["ilb", "id", "v3", "test"]),
        "-".join(["ilb", "id", "v31", "test"]),
        "-".join(["ilb", "id", "test"]),
        "." + "-".join(["private", "test", "vault"]),
    ):
        assert prefix not in raw.lower()
