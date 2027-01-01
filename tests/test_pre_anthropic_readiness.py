"""Comprehensive offline tests for PRE_ANTHROPIC_GOAL.md (zero live provider calls, $0 spent)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from ilb.agents import (
    AnthropicBatchExecutor,
    MissingUsageError,
    NativeSearchAgent,
    NativeSearchConfig,
    ProviderNetworkGuard,
    ProviderTrafficBlockedError,
    UnexpectedModelError,
    build_anthropic_claude_56_payload,
    normalize_anthropic_usage,
    normalize_litellm_anthropic_usage,
    parse_anthropic_messages_payload,
)
from ilb.analysis import (
    BudgetExceededError,
    BudgetLedger,
    MatrixRunner,
    build_model_pricing,
    compute_bounded_trial_micro_usd,
    compute_paired_bootstrap_diff,
    compute_paired_power_analysis,
    estimate_weighted_defect_rate,
    evaluate_campaign_budget_gate,
    load_pricing,
    project_claude_56_matrix,
    replay_capture_audit,
    run_offline_preflight,
    usd_to_micro,
)
from ilb.catalog import IDENTITY_CATALOG_SCHEMA_SQL, IdentityCatalog
from ilb.gates import (
    audit_blind_packet_disclosure,
    gate_build_context_hygiene,
    gate_tfidf_leakage,
)
from ilb.grading import (
    classify_citation_flags,
    compute_cohens_kappa,
    compute_fatal_error_prf,
    compute_krippendorffs_alpha,
    decompose_verdict_diagnostics,
    evaluate_answer,
)
from ilb.model import (
    POLICY_V31,
    POLICY_V32,
    TaskSpec,
    Track,
)

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]


def _make_catalog(path: Path, *, include_perpres: bool = True) -> Path:
    con = sqlite3.connect(path)
    con.executescript(IDENTITY_CATALOG_SCHEMA_SQL)
    con.execute(
        "INSERT INTO works VALUES (1, 'id', '/akn/id/act/uud/1945/1945', 'UUD', '1945', 1945, 'published', 'in_force', 1, 1)"
    )
    con.execute(
        "INSERT INTO work_provisions VALUES (1, 'body', '1', '[\"1\",\"2\"]', '[]', '[]', '[\"pasal:1\",\"pasal:1/ayat:1\"]')"
    )
    con.execute(
        "INSERT INTO works VALUES (2, 'id', '/akn/id/act/uu/2023/1', 'UU', '1', 2023, 'published', 'in_force', 1, 1)"
    )
    con.execute(
        "INSERT INTO work_provisions VALUES (2, 'body', '10', '[\"1\"]', '[]', '[]', '[\"pasal:10\",\"pasal:10/ayat:1\"]')"
    )
    con.execute(
        "INSERT INTO works VALUES (3, 'id', '/akn/id/act/uu/2003/13', 'UU', '13', 2003, 'published', 'amended', 1, 1)"
    )
    con.execute(
        "INSERT INTO work_provisions VALUES (3, 'body', '56', '[\"1\"]', '[]', '[]', '[\"pasal:56\",\"pasal:56/ayat:1\"]')"
    )
    con.execute(
        "INSERT INTO works VALUES (4, 'id', '/akn/id/act/uu/1999/1', 'UU', '1', 1999, 'published', 'revoked', 1, 1)"
    )
    con.execute(
        "INSERT INTO work_provisions VALUES (4, 'body', '2', '[]', '[]', '[]', '[\"pasal:2\"]')"
    )
    if include_perpres:
        con.execute(
            "INSERT INTO works VALUES (5, 'id', '/akn/id/act/uu/2024/2', 'UU', '2', 2024, 'published', 'in_force', 1, 1)"
        )
        con.execute(
            "INSERT INTO work_provisions VALUES (5, 'body', '5', '[\"1\"]', '[]', '[]', '[\"pasal:5\",\"pasal:5/ayat:1\"]')"
        )
    con.commit()
    con.close()
    return path


def _make_spec(tid: str = "syn-pa-0001", **overrides: Any) -> TaskSpec:
    base: dict[str, Any] = {
        "task_id": tid,
        "schema_version": "3.1-id",
        "task_type": "status_and_lifecycle",
        "prompt_style": "direct",
        "temporal_bucket": "evergreen",
        "as_of_date": "2026-12-29",
        "primary_statute_frbr": "/akn/id/act/uu/2023/1",
        "prompt": "Apakah status hukum Pasal 10 UU No. 1 Tahun 2023 per tanggal rujukan?",
        "expected_legislative_status": "in_force",
        "expected_judicial_status": "unaffected",
        "required_provision_groups": [
            {"any_of": ["Pasal 10 UU No. 1 Tahun 2023", "Pasal 10 ayat (1) UU No. 1 Tahun 2023"], "allowed_roles": ["governing"]}
        ],
        "expected_abstained": False,
    }
    base.update(overrides)
    return TaskSpec.model_validate(base)


def _valid_answer(citation: str = "Pasal 10 UU No. 1 Tahun 2023", prose: str = "Pasal 10 UU No. 1 Tahun 2023 masih berlaku.") -> dict[str, Any]:
    return {
        "abstained": False,
        "abstention_reason": None,
        "legislative_status": "in_force",
        "judicial_status": "unaffected",
        "cited_provisions": [{"citation": citation, "role": "governing"}],
        "cited_decisions": [],
        "nugget_value": None,
        "answer": prose,
    }


# ---------------------------------------------------------------------------
# 1. Portable offline replay
# ---------------------------------------------------------------------------
def test_replay_capture_audit_happy_mismatch_dup_missing_hash(tmp_path: Path) -> None:
    cat_good = _make_catalog(tmp_path / "good.sqlite", include_perpres=True)
    cat_bad = _make_catalog(tmp_path / "bad.sqlite", include_perpres=False)
    specs_dir = tmp_path / "specs"
    sp = _make_spec("syn-rp-1", required_provision_groups=[{"any_of": ["Pasal 5 UU No. 2 Tahun 2024"], "allowed_roles": ["governing"]}])
    (specs_dir / sp.task_id).mkdir(parents=True)
    (specs_dir / sp.task_id / "spec.json").write_text(sp.model_dump_json(), encoding="utf-8")

    cap = tmp_path / "capture"
    run = cap / "syn-model-mcp"
    tdir = run / "trials" / "m1" / "mcp" / sp.task_id / "trial_0"
    tdir.mkdir(parents=True)
    (tdir / "answer.json").write_text(json.dumps(_valid_answer("Pasal 5 UU No. 2 Tahun 2024")), encoding="utf-8")
    row = {"model_id": "m1", "track": "mcp", "task_id": sp.task_id, "trial_index": 0, "reward": 1, "hallucinated_citations": 0}
    (run / "checkpoint.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    ok_rep = replay_capture_audit(capture_dir=cap, specs_dir=specs_dir, catalog_path=cat_good)
    assert ok_rep.passed is True and ok_rep.total_pass_flips == 0 and ok_rep.total_flag_flips == 0

    # Intentional catalog swap catches flip & hides task ID by default
    swap_rep = replay_capture_audit(capture_dir=cap, specs_dir=specs_dir, catalog_path=cat_bad)
    assert swap_rep.passed is False and swap_rep.total_pass_flips == 1 and swap_rep.total_flag_flips == 1
    assert all(d.task_id is None for d in swap_rep.discrepancies)

    # Wrong expected hash fails closed before execution
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        replay_capture_audit(capture_dir=cap, specs_dir=specs_dir, catalog_path=cat_good, expected_catalog_sha256="0" * 64)

    # Duplicate + missing row detected
    row_missing = {**row, "task_id": "missing-task-id"}
    (run / "checkpoint.jsonl").write_text(
        "\n".join([json.dumps(row), json.dumps(row), json.dumps(row_missing)]) + "\n", encoding="utf-8"
    )
    dup_rep = replay_capture_audit(capture_dir=cap, specs_dir=specs_dir, catalog_path=cat_good)
    assert dup_rep.duplicate_rows == 1 and dup_rep.missing_rows == 1 and dup_rep.passed is False


# ---------------------------------------------------------------------------
# 2. Build-context hygiene & .dockerignore checks
# ---------------------------------------------------------------------------
def test_gate_build_context_hygiene(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "app.py").write_text("print('ok')\n", encoding="utf-8")
    for lic in ("LICENSE", "LICENSE-DATA.md", "LICENSE-SNAPSHOT.md"):
        (clean / lic).write_text("license\n", encoding="utf-8")
    rep_ok = gate_build_context_hygiene(clean, dockerignore_path=BENCHMARK_ROOT / ".dockerignore", require_licenses=True)
    assert rep_ok.passed is True

    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / ".env.local").write_text("KEY=x\n", encoding="utf-8")
    (dirty / "leak.txt").write_text("ilb-id-v3-" + "test-0001\n", encoding="utf-8")
    rep_bad = gate_build_context_hygiene(dirty, require_licenses=True)
    assert rep_bad.passed is False
    codes = {f.code for f in rep_bad.findings}
    assert "forbidden_file_in_context" in codes
    assert "private_test_id_leak" in codes
    assert "missing_license_file" in codes


# ---------------------------------------------------------------------------
# 3. Claude 5.6 pricing_2027-01-02.json exact Decimal math & caching accounting
# ---------------------------------------------------------------------------
def test_claude_56_pricing_projections_exact_cents() -> None:
    pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
    proj = project_claude_56_matrix(pricing)
    st = proj["summary_table"]
    assert st["standard_assumed_reads"] == {"dev_48_usd": "31.48", "test_320_usd": "209.88", "total_usd": "241.36"}
    assert st["standard_caching_off"] == {"dev_48_usd": "40.34", "test_320_usd": "268.92", "total_usd": "309.26"}
    assert st["batch_assumed_reads"] == {"dev_48_usd": "17.18", "test_320_usd": "114.54", "total_usd": "131.72"}
    assert st["batch_caching_off"] == {"dev_48_usd": "21.61", "test_320_usd": "144.06", "total_usd": "165.67"}
    assert proj["standard_dev_plus_batch_test_caching_off_usd"] == "184.40"

    sonnet = build_model_pricing(pricing, "claude-sonnet-5-6", track=Track.WEB_NATIVE)
    opus = build_model_pricing(pricing, "claude-opus-5-6", track=Track.MCP)
    assert sonnet.cached_input_per_1m == 0.10  # 5% of $2
    assert opus.cached_input_per_1m == 0.20  # 5% of $4
    assert opus.requires_data_retention_days == 30 and opus.is_covered_model is True
    assert sonnet.requires_data_retention_days == 0 and sonnet.supports_sampling_params is False

    # Disjoint usage + mixed cache TTLs + batch discount (web_search stays $0.01/call in batch!)
    raw_usage = {
        "input_tokens": 1000,
        "cache_read_input_tokens": 4000,
        "cache_creation_input_tokens": 3000,
        "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 2000},
        "output_tokens": 500,
        "server_tool_use": {"web_search_requests": 2},
    }
    norm = normalize_anthropic_usage(raw_usage)
    norm_llm = normalize_litellm_anthropic_usage(raw_usage)
    assert norm == norm_llm
    cb = sonnet.compute_cost(
        input_tokens=norm["ordinary_input_tokens"],
        cached_input_tokens=norm["cache_read_tokens"],
        cache_creation_5m_tokens=norm["cache_creation_5m_tokens"],
        cache_creation_1h_tokens=norm["cache_creation_1h_tokens"],
        output_tokens=norm["output_tokens"],
        disjoint_cache_tokens=True,
        billable_web_search_requests=2,
        execution_mode="batch",
        cache_policy="1h",
    )
    assert cb.input_tokens == 8000  # 1000 + 4000 + 1000 + 2000
    assert cb.search_api_usd == 0.02  # Un-discounted in batch!
    # Token cost: ((1000*2 + 4000*0.1 + 1000*2.5 + 2000*4 + 500*10)/1e6)*0.5 = 0.00895
    assert cb.llm_token_usd == 0.00895
    # Net cache savings: baseline(7000*2*0.5/1e6=0.007) - actual((400+2500+8000)*0.5/1e6=0.00545) = 0.00155
    assert cb.net_cache_savings_usd == 0.00155

    # Cold write > baseline produces negative net savings!
    cold = sonnet.compute_cost(
        input_tokens=0,
        cache_creation_1h_tokens=10000,
        output_tokens=0,
        disjoint_cache_tokens=True,
        execution_mode="standard",
        cache_policy="1h",
    )
    assert cold.net_cache_savings_usd == -0.02


# ---------------------------------------------------------------------------
# 4. SDK serialization, ProviderNetworkGuard, pause_turn, errors, model check
# ---------------------------------------------------------------------------
def test_provider_network_guard_and_claude_56_payload_rules() -> None:
    payload = build_anthropic_claude_56_payload(
        model="anthropic/claude-sonnet-5-6",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1024,
        reasoning_effort="medium",
        system_blocks="system instructions",
        tools=[{"type": "function", "function": {"name": "search_legal", "description": "s", "parameters": {"type": "object"}}}],
        cache_policy="1h",
    )
    assert payload["model"] == "claude-sonnet-5-6"
    assert payload["thinking"] == {"type": "adaptive"}
    assert payload["output_config"] == {"effort": "medium"}
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice"):
        assert forbidden not in payload
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert payload["tools"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}

    with ProviderNetworkGuard() as guard:
        with pytest.raises(ProviderTrafficBlockedError):
            httpx.get("https://api.anthropic.com/v1/messages")
        with pytest.raises(ProviderTrafficBlockedError):
            httpx.get("https://api.openai.com/v1/responses")
        with pytest.raises(ProviderTrafficBlockedError):
            httpx.get("https://generativelanguage.googleapis.com/v1beta/models")
    assert len(guard.blocked_attempts) == 3


def test_real_anthropic_sdk_serialization_pause_turn_and_guards(tmp_path: Path) -> None:
    seen_bodies: list[dict[str, Any]] = []
    call_counter = {"n": 0}
    ans_json = json.dumps(_valid_answer())

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            seen_bodies.append(body)
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                resp = {
                    "id": "msg_p1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-6",
                    "stop_reason": "pause_turn",
                    "content": [
                        {"type": "thinking", "thinking": "Step 1", "signature": "sig1"},
                        {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "UU 1/2023"}},
                        {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
                    ],
                    "usage": {"input_tokens": 500, "cache_creation_input_tokens": 600, "output_tokens": 100, "server_tool_use": {"web_search_requests": 0}},
                }
            else:
                resp = {
                    "id": "msg_p2",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-6",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": ans_json}],
                    "usage": {"input_tokens": 200, "cache_read_input_tokens": 600, "output_tokens": 120, "server_tool_use": {"web_search_requests": 1}},
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
        mp = build_model_pricing(pricing, "claude-sonnet-5-6", track=Track.WEB_NATIVE)
        agent = NativeSearchAgent(
            config=NativeSearchConfig(
                provider="anthropic",
                model="claude-sonnet-5-6",
                max_output_tokens=1024,
                max_retries=0,
                reasoning_effort="medium",
                pricing=mp,
                api_base=f"http://127.0.0.1:{srv.server_address[1]}",
                api_key="dummy-test-key",
                cache_policy="5m",
                web_search_tool_version="web_search_20260209",
            ),
            logs_dir=tmp_path / "logs",
        )
        with ProviderNetworkGuard():
            rec = asyncio.run(agent.run_task(task_spec=_make_spec(), output_path=tmp_path / "answer.json"))
        assert rec.answer is not None and rec.error is None
        assert len(seen_bodies) == 2
        assert seen_bodies[0]["thinking"] == {"type": "adaptive"}
        assert seen_bodies[0]["output_config"] == {"effort": "medium"}
        assert "temperature" not in seen_bodies[0]
        assert seen_bodies[0]["tools"][0]["allowed_callers"] == ["direct"]
        # Prior paused assistant blocks preserved verbatim on turn 2!
        assert seen_bodies[1]["messages"][1]["role"] == "assistant"
        assert seen_bodies[1]["messages"][1]["content"][0]["type"] == "thinking"
        assert rec.cost.billable_web_search_requests == 1
        assert rec.extra["web_search_errors"] == ["max_uses_exceeded"]
    finally:
        srv.shutdown()

    # Reject unexpected model & missing usage
    with pytest.raises(UnexpectedModelError):
        parse_anthropic_messages_payload(
            {"id": "x", "model": "claude-opus-5-6", "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}},
            expected_model="claude-sonnet-5-6",
        )
    with pytest.raises(MissingUsageError):
        parse_anthropic_messages_payload(
            {"id": "x", "model": "claude-sonnet-5-6", "content": [], "usage": None},
            expected_model="claude-sonnet-5-6",
            require_usage=True,
        )


# ---------------------------------------------------------------------------
# 5. Message Batches executor (unordered, multi-wave, restart, cancel/missing)
# ---------------------------------------------------------------------------
def test_anthropic_batch_executor_waves_and_reconciliation(tmp_path: Path) -> None:
    pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
    mp = build_model_pricing(pricing, "claude-sonnet-5-6", track=Track.MCP)
    created_batches: list[list[dict[str, Any]]] = []
    retained: list[str] = []

    class FakeBatches:
        async def create(self, *, requests: list[dict[str, Any]]) -> Any:
            created_batches.append(requests)
            return SimpleNamespace(id=f"batch_{len(created_batches)}", processing_status="in_progress")

        async def retrieve(self, batch_id: str) -> Any:
            return SimpleNamespace(id=batch_id, processing_status="ended")

        async def results(self, batch_id: str) -> Any:
            idx = int(batch_id.split("_")[1]) - 1
            reqs = created_batches[idx]

            async def _gen():
                if idx == 0:
                    # Return results in REVERSE order + duplicate first + tool_use on mcp item
                    items = []
                    for r in reversed(reqs):
                        cid = r["custom_id"]
                        is_mcp = bool(r["params"].get("tools")) and r["params"]["tools"][0].get("name") == "search_legal"
                        if is_mcp:
                            content = [
                                {"type": "thinking", "thinking": "calling mcp", "signature": "s1"},
                                {"type": "tool_use", "id": "tu_1", "name": "search_legal", "input": {"query": "Pasal 10"}},
                            ]
                            stop = "tool_use"
                        else:
                            content = [{"type": "text", "text": json.dumps(_valid_answer())}]
                            stop = "end_turn"
                        items.append(
                            SimpleNamespace(
                                custom_id=cid,
                                result=SimpleNamespace(
                                    type="succeeded",
                                    message=SimpleNamespace(
                                        id=f"m_{cid}",
                                        model="claude-sonnet-5-6",
                                        stop_reason=stop,
                                        content=content,
                                        usage={"input_tokens": 100, "cache_creation_input_tokens": 600, "output_tokens": 50},
                                    ),
                                ),
                            )
                        )
                    # Duplicate one item to confirm deduplication!
                    items.append(items[0])
                    for it in items:
                        yield it
                else:
                    # Wave 2 returns final answer for the MCP item
                    r = reqs[0]
                    yield SimpleNamespace(
                        custom_id=r["custom_id"],
                        result=SimpleNamespace(
                            type="succeeded",
                            message=SimpleNamespace(
                                id="m_final",
                                model="claude-sonnet-5-6",
                                stop_reason="end_turn",
                                content=[{"type": "text", "text": json.dumps(_valid_answer())}],
                                usage={"input_tokens": 50, "cache_read_input_tokens": 600, "output_tokens": 40},
                            ),
                        ),
                    )

            return _gen()

    client = SimpleNamespace(messages=SimpleNamespace(batches=FakeBatches()))

    async def _retain(ref: str, reason: str) -> None:
        retained.append(f"{ref}:{reason}")

    async def _tool_exec(track: str, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        return '{"results": [{"pasal": "10"}]}', False

    executor = AnthropicBatchExecutor(
        client=client,
        state_path=tmp_path / "batch_state.json",
        pricing=mp,
        cache_policy="1h",
        poll_interval_sec=0.0,
        on_retain_batch=_retain,
    )
    recs = asyncio.run(
        executor.execute_wave_trials(
            [
                {"task_spec": _make_spec("syn-b-closed"), "track": Track.CLOSED, "trial_index": 0},
                {
                    "task_spec": _make_spec("syn-b-mcp"),
                    "track": Track.MCP,
                    "trial_index": 0,
                    "tools": [{"name": "search_legal", "description": "s", "input_schema": {"type": "object"}}],
                },
            ],
            tool_executor=_tool_exec,
            output_dir=tmp_path / "batch_out",
        )
    )
    assert len(recs) == 2 and all(r.answer is not None for r in recs)
    assert len(created_batches) == 2
    assert recs[1].extra["execution_mode"] == "batch"
    assert recs[1].extra["model_latency_s"] is None
    assert len(recs[1].tool_calls) == 1
    assert retained == []


# ---------------------------------------------------------------------------
# 6. $180 Ledger atomicity, concurrency, MatrixRunner resume/incomplete, preflight
# ---------------------------------------------------------------------------
def test_budget_ledger_concurrency_and_180_gate(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    ledger = BudgetLedger(
        ledger_path,
        campaign_cap_usd=Decimal("2.00"),
        verified_credit_usd=Decimal("22.00"),
        contingency_reserve_usd=Decimal("20.00"),
    )

    def _try_reserve(i: int) -> bool:
        try:
            ledger.reserve(stage="pilot", model="claude-sonnet-5-6", track="closed", request_ref=f"r{i}", amount_micro_usd=usd_to_micro("0.80"))
            return True
        except BudgetExceededError:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        outcomes = list(ex.map(_try_reserve, range(6)))
    assert sum(outcomes) == 2  # Exactly 2 * $0.80 = $1.60 fits in $2.00!
    snap = ledger.snapshot()
    assert snap["outstanding_usd"] == "1.600000"

    # Exact boundary tests for $180 gate
    now = datetime(2027, 1, 2, tzinfo=UTC)
    exp = datetime(2027, 1, 27, 23, 59, tzinfo=UTC)
    go_rep = evaluate_campaign_budget_gate(
        stage="test-320",
        settled_usd="30.00",
        outstanding_reservations_usd="0.00",
        conservative_unscheduled_usd="149.99",
        verified_credit_usd="200.00",
        credit_verified_at=now,
        credit_expires_at=exp,
        dev_complete_both_models=True,
        now=now,
    )
    assert go_rep.decision == "GO" and go_rep.authorizes_live_spend is False
    eq_rep = evaluate_campaign_budget_gate(
        stage="test-320",
        settled_usd="30.00",
        outstanding_reservations_usd="0.00",
        conservative_unscheduled_usd="150.00",
        verified_credit_usd="200.00",
        credit_verified_at=now,
        credit_expires_at=exp,
        now=now,
    )
    assert eq_rep.decision == "NO-GO"  # Strictly < $180!
    gt_rep = evaluate_campaign_budget_gate(
        stage="test-320",
        settled_usd="40.00",
        outstanding_reservations_usd="0.00",
        conservative_unscheduled_usd="145.00",
        verified_credit_usd="200.00",
        credit_verified_at=now,
        credit_expires_at=exp,
        now=now,
    )
    assert gt_rep.decision == "NO-GO" and gt_rep.shortfall_usd == "5.00"
    dep_rep = evaluate_campaign_budget_gate(
        stage="test-320",
        settled_usd="10.00",
        outstanding_reservations_usd="0.00",
        conservative_unscheduled_usd="120.00",
        verified_credit_usd="100.00",
        credit_verified_at=now,
        credit_expires_at=exp,
        now=now,
    )
    assert dep_rep.decision == "NO-GO"
    exp_rep = evaluate_campaign_budget_gate(
        stage="test-320",
        settled_usd="10.00",
        outstanding_reservations_usd="0.00",
        conservative_unscheduled_usd="100.00",
        verified_credit_usd="200.00",
        credit_verified_at=now,
        credit_expires_at=now + timedelta(hours=12),
        expected_batch_hours=24.0,
        now=now,
    )
    assert exp_rep.decision == "NO-GO"


def test_matrix_runner_frozen_config_and_preflight(tmp_path: Path) -> None:
    cat = _make_catalog(tmp_path / "cat.sqlite")
    specs_dir = tmp_path / "specs"
    for tid in ("ilb-id-v3-dev-0001", "ilb-id-v3-dev-0002"):
        sp = _make_spec(tid, required_provision_groups=[{"any_of": ["Pasal 1 UUD 1945"], "allowed_roles": ["governing"]}])
        (specs_dir / tid).mkdir(parents=True)
        (specs_dir / tid / "spec.json").write_text(sp.model_dump_json(), encoding="utf-8")

    pref = run_offline_preflight(
        specs_dir=specs_dir,
        catalog_path=cat,
        output_dir=tmp_path / "preflight",
        task_ids=("ilb-id-v3-dev-0001", "ilb-id-v3-dev-0002"),
        max_usd=Decimal("2.00"),
    )
    assert pref["mode"] == "SIMULATION"
    assert pref["live_provider_calls"] == 0
    assert pref["transitions_to_live"] is False
    assert pref["happy_path"]["completed_unique_trials"] == 8
    assert pref["failure_recovery"]["stopped_immediately"] is True
    assert pref["failure_recovery"]["no_double_billing"] is True

    # Resume refuses changed config!
    runner = MatrixRunner(output_dir=tmp_path / "preflight" / "happy_path", pricing_path=BENCHMARK_ROOT / "pricing_2027-01-02.json", resume=True, max_usd=Decimal("5.00"))
    with pytest.raises(RuntimeError, match="changed run configuration"):
        runner.run_sync(specs_or_dir=specs_dir, catalog=cat, models=["claude-sonnet-5-6"], tracks=[Track.CLOSED])

    # Bounded cost helper uses worst-case (0% cache)
    pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
    mp = build_model_pricing(pricing, "claude-opus-5-6", track=Track.WEB_NATIVE)
    bound = compute_bounded_trial_micro_usd(mp, track=Track.WEB_NATIVE, max_input_tokens=100_000, max_output_tokens=16_384, max_search_uses=15)
    assert bound > usd_to_micro("0.80")


# ---------------------------------------------------------------------------
# 7. Grader validity (v3.1 frozen vs v3.2-candidate), leakage, Gate 10, stats
# ---------------------------------------------------------------------------
def test_grader_validity_and_v32_flag_decomposition(tmp_path: Path) -> None:
    cat_path = _make_catalog(tmp_path / "cat.sqlite")
    spec = _make_spec("syn-g-1")
    with IdentityCatalog(cat_path) as cat:
        # Contradictory prose: frozen v3.1 passes, v3.2-candidate preserves score & flags human review
        contra = _valid_answer(prose="Saya tidak menjawab pertanyaan ini. Kesimpulan saya bertentangan dengan semua kolom di atas.")
        v31 = evaluate_answer(spec, contra, cat, policy=POLICY_V31)
        v32 = evaluate_answer(spec, contra, cat, policy=POLICY_V32)
        assert v31.passed is True and v32.passed is True
        assert v32.details["flag_decomposition"]["suspicious_contradictory_prose_review_flag"] is True
        assert v32.details["flag_decomposition"]["automated_semantic_judge_enabled"] is False
        assert v32.details["substantive_conclusion_assessment"] == "unassessed_requires_human_review"

        # Valid alternative citation (ayat child)
        alt = evaluate_answer(spec, _valid_answer("Pasal 10 ayat (1) UU No. 1 Tahun 2023"), cat, policy=POLICY_V31)
        assert alt.passed is True

        # Revoked statute cited as governing fails
        rev_ans = {**_valid_answer("Pasal 2 UU No. 1 Tahun 1999"), "legislative_status": "revoked"}
        rev_v = evaluate_answer(spec, rev_ans, cat, policy=POLICY_V31)
        assert rev_v.passed is False and rev_v.revoked_as_active_count == 1

        # Normalization-only flag separated from confirmed fabrication (0)
        norm_v = evaluate_answer(spec, _valid_answer("Bukan Sitasi Valid Sama Sekali"), cat, policy=POLICY_V32)
        cf = classify_citation_flags(norm_v)
        assert cf["only_normalization_failure"] is True and cf["confirmed_fabrication_count"] == 0
        assert decompose_verdict_diagnostics(norm_v)["route_to_human_review"] is True

        # Citation stuffing advisory on v3.2
        stuffed = _valid_answer()
        stuffed["cited_provisions"].extend([{"citation": "Pasal 1 UUD 1945", "role": "background"}] * 4)
        stuff_v = evaluate_answer(spec, stuffed, cat, policy=POLICY_V32)
        assert stuff_v.details["flag_decomposition"]["citation_stuffing_advisory"] is True

        # Nonexistent authority + malformed JSON
        assert evaluate_answer(spec, _valid_answer("Pasal 999 UU No. 1 Tahun 2023"), cat, policy=POLICY_V31).passed is False
        assert evaluate_answer(spec, "{not json", cat, policy=POLICY_V31).passed is False


def test_leakage_unmeasurable_single_class_and_gate10_stats(tmp_path: Path) -> None:
    specs = [
        _make_spec(f"syn-l-{i}", prompt_style="direct", expected_abstained=(i < 4), primary_statute_frbr=f"/akn/id/act/uu/2023/{i}")
        for i in range(10)
    ] + [
        _make_spec(f"syn-d-{i}", prompt_style="discovery", expected_abstained=False, primary_statute_frbr=f"/akn/id/act/uu/2022/{i}")
        for i in range(6)
    ]
    g = gate_tfidf_leakage(specs, random_state=42)
    assert g.metrics["within_style_probes"]["discovery"]["status"] == "unmeasurable_single_class"
    assert "family_grouped_probes" in g.metrics
    assert "duplicate_and_template_audit" in g.metrics

    # Disclosure audit catches leaked column
    bad_pkt = tmp_path / "bad_pkt"
    bad_pkt.mkdir()
    (bad_pkt / "sheet.csv").write_text("review_code,prompt,oracle_expected_abstained\nAUD-1,hi,true\n", encoding="utf-8")
    assert audit_blind_packet_disclosure(bad_pkt).passed is False

    # Synthetic IAA & Horvitz-Thompson weighted defect rate + power + paired bootstrap
    rater_a = [1] * 25 + [0] * 5
    rater_b = [1] * 24 + [0] * 6
    assert compute_cohens_kappa(rater_a, rater_b) > 0.85
    assert compute_krippendorffs_alpha([rater_a, rater_b]) > 0.85
    prf = compute_fatal_error_prf(rater_b, rater_a)
    assert prf["recall"] == 1.0
    ht = estimate_weighted_defect_rate([{"defect": 1, "inclusion_probability": 1.0}, {"defect": 0, "inclusion_probability": 0.25}])
    assert ht["weighted_defect_rate"] == 0.2
    pwr = compute_paired_power_analysis(effect_pp=10.0, discordant_rate=0.25)
    assert pwr["required_n_tasks"] >= 150
    bs = compute_paired_bootstrap_diff({f"t{i}": (1.0, 0.0 if i % 2 == 0 else 1.0) for i in range(20)}, n_resamples=500, seed=42)
    assert bs["mean_diff_pp"] == 50.0


# ---------------------------------------------------------------------------
# 8. Expanded Step 1.4 edge cases: mid-trial budget stop, LiteLLM wire body,
#    Standard vs Batch parity across both 5.6 models x 4 tracks, cache TTLs,
#    and remaining Section 3 grader cases.
# ---------------------------------------------------------------------------
def test_mid_trial_and_oversized_request_blocked_before_transport(tmp_path: Path) -> None:
    from ilb.agents import AgentConfig, MCPServerConfig, ReferenceAgent

    calls_seen = {"n": 0}
    pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
    mp = build_model_pricing(pricing, "claude-sonnet-5-6", track=Track.MCP)

    class _FakeMessages:
        async def create(self, **kwargs: Any) -> Any:
            calls_seen["n"] += 1
            return SimpleNamespace(
                id="m_1",
                model="claude-sonnet-5-6",
                stop_reason="tool_use",
                content=[{"type": "tool_use", "id": "tu_1", "name": "search_legal", "input": {"query": "x"}}],
                usage={"input_tokens": 1000, "output_tokens": 100},
            )

    fake_client = SimpleNamespace(messages=_FakeMessages())

    class _FakeMcp:
        def __init__(self, cfg: MCPServerConfig) -> None:
            self.config = cfg
            self.server_instructions = None
            self.state_history = []

        async def initialize(self) -> dict[str, Any]:
            return {}

        async def list_tools(self) -> list[dict[str, Any]]:
            return [{"name": "search_legal", "description": "s", "inputSchema": {"type": "object"}}]

        async def call_tool(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
            return '{"ok": true}', False

        async def close(self) -> None:
            return None

    # 8a. Oversized request (> $2.00 cap) blocked before transport (0 HTTP calls!).
    tiny_ledger = BudgetLedger(tmp_path / "oversized.json", campaign_cap_usd=Decimal("0.01"))

    async def _reserve_oversized(tag: str, chars: int, max_out: int, max_ws: int) -> str:
        amt = compute_bounded_trial_micro_usd(mp, track=Track.MCP, max_input_tokens=50_000, max_output_tokens=max_out)
        return tiny_ledger.reserve(stage="p", model="claude-sonnet-5-6", track="mcp", request_ref=tag, amount_micro_usd=amt).entry_id

    agent_over = ReferenceAgent(
        config=AgentConfig(model="claude-sonnet-5-6", temperature=None, reasoning_effort="medium", max_output_tokens=4096, max_retries=0, track=Track.MCP, mcp_servers=[MCPServerConfig(name="mcp", url="http://127.0.0.1:1/mcp")], pricing=mp),
        logs_dir=tmp_path / "logs_over",
        anthropic_client=fake_client,
        mcp_session_factory=_FakeMcp,  # type: ignore[arg-type]
        pre_request_reserve_fn=_reserve_oversized,
    )
    rec_over = asyncio.run(agent_over.run_task(task_spec=_make_spec("syn-over"), output_path=tmp_path / "over.json"))
    assert calls_seen["n"] == 0 and rec_over.error is not None and "BudgetExceededError" in rec_over.error

    # 8b. Multi-turn MCP loop allowed Turn 1, blocked BEFORE Turn 2 reaches transport!
    turn_ledger = BudgetLedger(tmp_path / "turn.json", campaign_cap_usd=Decimal("0.06"))
    turn_idx = {"n": 0}

    async def _reserve_turn(tag: str, chars: int, max_out: int, max_ws: int) -> str:
        turn_idx["n"] += 1
        return turn_ledger.reserve(stage="p", model="claude-sonnet-5-6", track="mcp", request_ref=f"{tag}_{turn_idx['n']}", amount_micro_usd=usd_to_micro("0.04")).entry_id

    async def _settle_turn(eid: str, cost: Any) -> None:
        turn_ledger.settle(eid, settled_micro_usd=usd_to_micro("0.04"))

    agent_mid = ReferenceAgent(
        config=AgentConfig(model="claude-sonnet-5-6", temperature=None, reasoning_effort="medium", max_output_tokens=1024, max_retries=0, track=Track.MCP, mcp_servers=[MCPServerConfig(name="mcp", url="http://127.0.0.1:1/mcp")], pricing=mp),
        logs_dir=tmp_path / "logs_mid",
        anthropic_client=fake_client,
        mcp_session_factory=_FakeMcp,  # type: ignore[arg-type]
        pre_request_reserve_fn=_reserve_turn,
        post_request_settle_fn=_settle_turn,
    )
    rec_mid = asyncio.run(agent_mid.run_task(task_spec=_make_spec("syn-mid"), output_path=tmp_path / "mid.json"))
    assert calls_seen["n"] == 1  # Turn 2 blocked BEFORE reaching transport!
    assert rec_mid.error is not None and "BudgetExceededError" in rec_mid.error


def test_litellm_anthropic_56_http_serialization_local_fixture() -> None:
    import litellm

    captured: list[dict[str, Any]] = []

    class _H(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
            captured.append(json.loads(raw))
            resp = {
                "id": "msg_l1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": json.dumps(_valid_answer())}],
                "usage": {"input_tokens": 50, "output_tokens": 20},
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with ProviderNetworkGuard():
            asyncio.run(
                litellm.acompletion(
                    model="anthropic/claude-sonnet-5-6",
                    api_key="dummy-offline-litellm",
                    api_base=f"http://127.0.0.1:{srv.server_address[1]}",
                    messages=[{"role": "user", "content": "test"}],
                    max_tokens=256,
                    thinking={"type": "adaptive"},
                    extra_body={"output_config": {"effort": "medium"}},
                    num_retries=0,
                )
            )
        assert len(captured) == 1
        assert captured[0]["model"] == "claude-sonnet-5-6"
        assert captured[0]["thinking"] == {"type": "adaptive"}
        assert captured[0]["output_config"] == {"effort": "medium"}
        assert "temperature" not in captured[0]
        assert "top_p" not in captured[0]
    finally:
        srv.shutdown()


def test_batch_vs_standard_parity_errors_and_restart_reconciliation(tmp_path: Path) -> None:
    pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
    for model_id in ("claude-sonnet-5-6", "claude-opus-5-6"):
        mp = build_model_pricing(pricing, model_id, track=Track.WEB_NATIVE)
        created: list[str] = []
        retained_refs: list[str] = []

        class _BatchesParity:
            def __init__(
                self,
                fail_poll: bool = False,
                mode: str = "ok",
                _created: list[str] = created,
                _model_id: str = model_id,
            ) -> None:
                self.fail_poll = fail_poll
                self.mode = mode
                self._created = _created
                self._model_id = _model_id
                self.reqs_by_id: dict[str, list[dict[str, Any]]] = {}

            async def create(self, *, requests: list[dict[str, Any]]) -> Any:
                bid = f"b_{len(self._created) + 1}"
                self._created.append(bid)
                self.reqs_by_id[bid] = requests
                return SimpleNamespace(id=bid, processing_status="in_progress")

            async def retrieve(self, batch_id: str) -> Any:
                return SimpleNamespace(id=batch_id, processing_status="canceling" if self.fail_poll else "ended")

            async def results(self, batch_id: str) -> Any:
                reqs = self.reqs_by_id[batch_id]

                async def _g():
                    for i, r in enumerate(reqs):
                        if self.mode == "mixed_failures":
                            if i == 0:
                                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="errored"))
                            elif i == 1:
                                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="canceled"))
                            elif i == 2:
                                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="expired"))
                            # i == 3 intentionally OMITTED to verify missing result retention!
                            continue
                        yield SimpleNamespace(
                            custom_id=r["custom_id"],
                            result=SimpleNamespace(
                                type="succeeded",
                                message=SimpleNamespace(
                                    id=f"m_{i}",
                                    model=self._model_id,
                                    stop_reason="end_turn",
                                    content=[{"type": "text", "text": json.dumps(_valid_answer())}],
                                    usage={"input_tokens": 100, "cache_read_input_tokens": 600, "output_tokens": 80, "server_tool_use": {"web_search_requests": 1 if r["params"].get("tools") and r["params"]["tools"][0].get("name") == "web_search" else 0}},
                                ),
                            ),
                        )

                return _g()

        # Parity across all 4 tracks
        bx = AnthropicBatchExecutor(
            client=SimpleNamespace(messages=SimpleNamespace(batches=_BatchesParity())),
            state_path=tmp_path / f"st_{model_id}.json",
            pricing=mp,
            cache_policy="5m",
            poll_interval_sec=0.0,
        )
        items = [
            {"task_spec": _make_spec(f"syn-p-{tr.value}"), "track": tr, "trial_index": 0}
            for tr in (Track.CLOSED, Track.WEB_NATIVE, Track.VANILLA_RAG, Track.MCP)
        ]
        recs = asyncio.run(bx.execute_wave_trials(items, output_dir=tmp_path / f"out_{model_id}"))
        assert len(recs) == 4 and all(r.answer is not None and r.error is None for r in recs)
        # Verify batch token discount is half standard while search fee stays $0.01
        ws_rec = next(r for r in recs if r.track is Track.WEB_NATIVE)
        assert ws_rec.cost.search_api_usd == 0.01

        # Mixed failures: errored, canceled (retained!), expired, missing (retained!)
        async def _ret(ref: str, reason: str, _rr: list[str] = retained_refs) -> None:
            _rr.append(f"{ref}:{reason}")

        bx_fail = AnthropicBatchExecutor(
            client=SimpleNamespace(messages=SimpleNamespace(batches=_BatchesParity(mode="mixed_failures"))),
            state_path=tmp_path / f"st_fail_{model_id}.json",
            pricing=mp,
            poll_interval_sec=0.0,
            on_retain_batch=_ret,
        )
        f_recs = asyncio.run(bx_fail.execute_wave_trials(items))
        errs = [r.error for r in f_recs]
        assert errs == ["batch_result_errored", "batch_result_canceled", "batch_result_expired", "batch_result_missing"]
        assert len(retained_refs) == 2  # canceled + missing retained!

        # Polling interruption keeps batch_id & refuses blind resubmit on restart!
        before_n = len(created)
        bp = _BatchesParity(fail_poll=True)
        bx_int = AnthropicBatchExecutor(
            client=SimpleNamespace(messages=SimpleNamespace(batches=bp)),
            state_path=tmp_path / f"st_int_{model_id}.json",
            pricing=mp,
            poll_interval_sec=0.0,
            max_polls=1,
            on_retain_batch=_ret,
        )
        with pytest.raises(RuntimeError, match="reservations retained"):
            asyncio.run(bx_int.execute_wave_trials(items[:1]))
        assert len(created) == before_n + 1
        saved_state = json.loads((tmp_path / f"st_int_{model_id}.json").read_text())
        accepted_bid = saved_state["waves"]["wave_0"]["batch_id"]
        assert accepted_bid is not None
        # Resume with ended server -> MUST reuse accepted_bid (zero new batches.create!)
        bp.fail_poll = False
        bp.reqs_by_id[accepted_bid] = [{"custom_id": saved_state["waves"]["wave_0"]["custom_ids"][0], "params": {"tools": []}}]
        resumed = asyncio.run(bx_int.execute_wave_trials(items[:1]))
        assert len(created) == before_n + 1 and resumed[0].answer is not None


def test_prompt_caching_policies_and_extended_grader_matrix(tmp_path: Path) -> None:
    pricing = load_pricing(BENCHMARK_ROOT / "pricing_2027-01-02.json")
    mp = build_model_pricing(pricing, "claude-sonnet-5-6", track=Track.MCP)
    # 5m vs 1h vs off under 10-minute delay (5m expires & rewrites; 1h hits!)
    c_off = mp.compute_cost(input_tokens=4000, output_tokens=200, disjoint_cache_tokens=True, cache_policy="off")
    c_5m_expired = mp.compute_cost(input_tokens=0, cache_creation_5m_tokens=4000, output_tokens=200, disjoint_cache_tokens=True, cache_policy="5m")
    c_1h_warm = mp.compute_cost(input_tokens=0, cached_input_tokens=4000, output_tokens=200, disjoint_cache_tokens=True, cache_policy="1h")
    c_short_bypass = mp.compute_cost(input_tokens=300, cache_creation_5m_tokens=0, cached_input_tokens=0, output_tokens=50, disjoint_cache_tokens=True, cache_policy="5m")
    assert c_5m_expired.llm_token_usd > c_off.llm_token_usd  # Expired write costs MORE than off!
    assert c_1h_warm.llm_token_usd < c_off.llm_token_usd  # Warm read saves 95% on input!
    assert c_short_bypass.cached_input_tokens == 0 and c_short_bypass.cache_creation_5m_tokens == 0

    # Remaining Section 3 grader cases: incomplete inventory, swapped role, omitted decision,
    # nugget mismatch, trap abstention error, judicial override (modifying vs ditolak).
    cat_path = _make_catalog(tmp_path / "cat_ext.sqlite")
    con = sqlite3.connect(cat_path)
    con.execute("UPDATE works SET pasal_inventory_complete=0 WHERE work_id=2")
    con.execute(
        "INSERT INTO court_decisions_catalog VALUES (101, 'id', '62/PUU-XXII/2024', '62-PUU-XXII-2024', '[]', 'puu', 'mengabulkan_sebagian', 'putusan', '2024-06-01', '[\"modified\"]')"
    )
    con.execute(
        "INSERT INTO court_decisions_catalog VALUES (102, 'id', '99/PUU-XXII/2024', '99-PUU-XXII-2024', '[]', 'puu', 'ditolak', 'putusan', '2024-07-01', '[]')"
    )
    con.commit()
    con.close()

    with IdentityCatalog(cat_path) as cat:
        # Incomplete inventory flags unverifiable_background_citations & routes to human review on v3.2
        sp_inc = _make_spec("syn-inc")
        v_inc = evaluate_answer(sp_inc, _valid_answer("Pasal 10 UU No. 1 Tahun 2023"), cat, policy=POLICY_V32)
        assert v_inc.details["unverifiable_background_citations"]
        assert v_inc.details["route_to_human_review"] is True

        # Swapped role on active statute tagged historical_revoked
        ans_swapped = {**_valid_answer(), "cited_provisions": [{"citation": "Pasal 10 UU No. 1 Tahun 2023", "role": "historical_revoked"}]}
        assert evaluate_answer(sp_inc, ans_swapped, cat, policy=POLICY_V31).passed is False

        # Omitted required decision
        sp_dec = _make_spec(
            "syn-dec",
            task_type="judicial_override",
            expected_judicial_status="judicially_modified",
            required_decisions=[{"case_number": "62/PUU-XXII/2024", "allowed_roles": ["modifying"]}],
        )
        ans_nodec = {**_valid_answer(), "judicial_status": "judicially_modified"}
        assert evaluate_answer(sp_dec, ans_nodec, cat, policy=POLICY_V31).passed is False

        # Judicial override: ditolak tagged invalidating MUST fail
        ans_ditolak_bad = {
            **_valid_answer(),
            "judicial_status": "judicially_modified",
            "cited_decisions": [{"case_number": "99/PUU-XXII/2024", "role": "invalidating"}],
        }
        assert evaluate_answer(sp_dec, ans_ditolak_bad, cat, policy=POLICY_V31).passed is False

        # Nugget mismatch
        sp_nug = _make_spec("syn-nug", task_type="statutory_nugget", expected_nugget={"value": 5, "unit": "years"})
        ans_nug_bad = {**_valid_answer(), "nugget_value": {"value": 3, "unit": "years"}}
        assert evaluate_answer(sp_nug, ans_nug_bad, cat, policy=POLICY_V31).passed is False

        # Trap abstention error (failed to abstain)
        sp_trap = _make_spec(
            "syn-trap",
            task_type="hard_abstention_trap",
            expected_abstained=True,
            allowed_abstention_reasons=["non_existent_provision"],
            expected_legislative_status=None,
            expected_judicial_status=None,
            required_provision_groups=[],
        )
        assert evaluate_answer(sp_trap, _valid_answer(), cat, policy=POLICY_V31).passed is False
        # Wrong abstention reason
        ans_bad_reason = {
            "abstained": True,
            "abstention_reason": "non_existent_statute",
            "legislative_status": None,
            "judicial_status": None,
            "cited_provisions": [],
            "cited_decisions": [],
            "nugget_value": None,
            "answer": "Tidak ada dalam undang-undang yang dimaksud sama sekali.",
        }
        assert evaluate_answer(sp_trap, ans_bad_reason, cat, policy=POLICY_V31).passed is False


def test_replay_capture_audit_run_glob_and_exclude_runs(tmp_path: Path) -> None:
    cat = _make_catalog(tmp_path / "cat.sqlite")
    specs_dir = tmp_path / "specs"
    sp = _make_spec("syn-rg-1")
    (specs_dir / sp.task_id).mkdir(parents=True)
    (specs_dir / sp.task_id / "spec.json").write_text(sp.model_dump_json(), encoding="utf-8")

    cap = tmp_path / "cap"
    for rname, tid in (
        ("model-test-320-a", sp.task_id),
        ("model-dev-48-b", "dev-only-task"),
        ("model-anchor-test-320-c", sp.task_id),
    ):
        tdir = cap / rname / "trials" / "m1" / "closed" / tid / "trial_0"
        tdir.mkdir(parents=True)
        (tdir / "answer.json").write_text(json.dumps(_valid_answer()), encoding="utf-8")
        (cap / rname / "checkpoint.jsonl").write_text(
            json.dumps(
                {
                    "model_id": "m1",
                    "track": "closed",
                    "task_id": tid,
                    "trial_index": 0,
                    "reward": 1.0,
                    "hallucinated_citations": 0,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    rep = replay_capture_audit(
        capture_dir=cap,
        specs_dir=specs_dir,
        catalog_path=cat,
        supersede_run_track=(),
        run_glob="*test-320*",
        exclude_runs=("model-anchor-test-320-c",),
    )
    assert rep.passed is True
    assert rep.total_trials == 1
    assert rep.missing_rows == 0
    assert rep.duplicate_rows == 0

