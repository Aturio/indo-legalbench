"""Unit tests for ``ilb.agents``: FSMs, MCP streamable HTTP, Tier 0 Bug A/B/C fixes, and ``TrialRecord``."""

from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from ilb.agents import (
    AGENT_PHASE_TRANSITIONS,
    MCP_SESSION_TRANSITIONS,
    AgentConfig,
    MCPServerConfig,
    McpSession,
    NativeSearchAgent,
    NativeSearchConfig,
    ReferenceAgent,
    _is_transient_error,
    detect_contamination_urls,
    parse_answer_json,
    parse_google_genai_payload,
)
from ilb.model import AgentPhase, Answer, McpSessionState, Track, TrialRecord

SAMPLE_VALID_ANSWER: dict[str, Any] = {
    "abstained": False,
    "abstention_reason": None,
    "legislative_status": "amended",
    "judicial_status": "judicially_modified",
    "cited_provisions": [
        {"citation": "Pasal 56 UU No. 13 Tahun 2003", "role": "subject_amended"},
        {"citation": "Pasal 81 angka 12 UU No. 6 Tahun 2023", "role": "superseding"},
    ],
    "cited_decisions": [{"case_number": "Putusan MK No. 168/PUU-XXI/2023", "role": "modifying"}],
    "nugget_value": None,
    "answer": "Pasal 56 UU 13/2003 telah diubah oleh UU 6/2023 dan dimaknai bersyarat oleh MK.",
}


def _litellm_resp(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    cached_tokens: int = 20,
    completion_tokens: int = 50,
    reasoning_tokens: int = 10,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-syn",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


# ---------------------------------------------------------------------------
# 1. McpSessionState & AgentPhase FSMs + Streamable-HTTP SSE & Retries
# ---------------------------------------------------------------------------
def test_agent_phase_and_mcp_session_fsm_tables() -> None:
    assert AgentPhase.INIT in AGENT_PHASE_TRANSITIONS
    assert AgentPhase.RECOVERY_RETRY in AGENT_PHASE_TRANSITIONS[AgentPhase.PROMPTED]
    assert AgentPhase.FINAL_ANSWER in AGENT_PHASE_TRANSITIONS[AgentPhase.RECOVERY_RETRY]
    assert AGENT_PHASE_TRANSITIONS[AgentPhase.DONE] == frozenset()
    assert AGENT_PHASE_TRANSITIONS[AgentPhase.FAILED] == frozenset()

    assert McpSessionState.INITIALIZED in MCP_SESSION_TRANSITIONS[McpSessionState.DISCONNECTED]
    assert McpSessionState.TOOLS_READY in MCP_SESSION_TRANSITIONS[McpSessionState.INITIALIZED]
    assert MCP_SESSION_TRANSITIONS[McpSessionState.CLOSED] == frozenset()


def test_mcp_session_legal_illegal_transitions_sse_and_retries() -> None:
    attempts = {"initialize": 0, "tools/list": 0, "tools/call": 0}
    seen_session_ids: list[str | None] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_session_ids.append(request.headers.get("mcp-session-id"))
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        req_id = body.get("id")
        if method == "initialize":
            attempts["initialize"] += 1
            if attempts["initialize"] == 1:
                raise httpx.ReadError("transient read error")
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-xyz"},
                json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2025-03-26"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            attempts["tools/list"] += 1
            if attempts["tools/list"] == 1:
                raise httpx.WriteError("transient write error")
            return httpx.Response(
                200,
                json={"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "search_legal", "description": "Search", "inputSchema": {"type": "object"}}]}},
            )
        if method == "tools/call":
            attempts["tools/call"] += 1
            payload = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": '{"ok": true}'}], "isError": False}}
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=f"event: message\ndata: {json.dumps(payload)}\n\n")
        return httpx.Response(404)

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            sess = McpSession(
                MCPServerConfig(name="pasal-mcp", url="http://pasal-mcp:8000/mcp"),
                http_client=client,
                max_retries=3,
                base_backoff_sec=0.1,
                sleep_fn=fake_sleep,
            )
            assert sess.state is McpSessionState.DISCONNECTED
            with pytest.raises(RuntimeError):
                await sess.list_tools()
            with pytest.raises(RuntimeError):
                await sess.call_tool("search_legal", {"query": "x"})

            await sess.initialize()
            assert sess.state is McpSessionState.INITIALIZED
            # Repeated initialize() is idempotent while INITIALIZED
            assert await sess.initialize() == {}
            assert sess.state is McpSessionState.INITIALIZED

            tools = await sess.list_tools()
            assert len(tools) == 1 and sess.state is McpSessionState.TOOLS_READY
            text, is_err = await sess.call_tool("search_legal", {"query": "Pasal 56"})
            assert is_err is False and json.loads(text) == {"ok": True}

            await sess.close()
            assert sess.state is McpSessionState.CLOSED
            with pytest.raises(RuntimeError):
                await sess.initialize()
            with pytest.raises(RuntimeError):
                await sess.list_tools()
            with pytest.raises(RuntimeError):
                await sess.call_tool("search_legal", {})
            assert sess.state_history == [
                McpSessionState.DISCONNECTED,
                McpSessionState.INITIALIZED,
                McpSessionState.TOOLS_READY,
                McpSessionState.CLOSED,
            ]

    asyncio.run(_run())
    assert attempts == {"initialize": 2, "tools/list": 2, "tools/call": 1}
    assert sleeps == [0.1, 0.1]
    assert "sess-xyz" in seen_session_ids[1:]


def test_is_transient_error_subclasses() -> None:
    for err in (
        httpx.ReadError("peer closed"),
        httpx.WriteError("broken pipe"),
        httpx.ConnectError("reset"),
        httpx.NetworkError("network"),
    ):
        assert _is_transient_error(err) is True
    assert _is_transient_error(ValueError("fatal")) is False


# ---------------------------------------------------------------------------
# 2. ReferenceAgent (Closed, MCP tool cap, retries, timeout, Bug C recovery)
# ---------------------------------------------------------------------------
def test_reference_agent_closed_mcp_cap_retries_and_errors(tmp_path: Path) -> None:
    # Closed track -> zero tools, TrialRecord spine
    captured: list[dict[str, Any]] = []

    async def closed_fn(**kwargs: Any) -> dict[str, Any]:
        captured.append(kwargs)
        return _litellm_resp(content=json.dumps(SAMPLE_VALID_ANSWER), prompt_tokens=200, cached_tokens=50, completion_tokens=80, reasoning_tokens=25)

    cfg = AgentConfig(model="openai/gpt-6-luna", track=Track.CLOSED, max_output_tokens=24_000)
    assert cfg.forward_mcp_instructions is False
    agent = ReferenceAgent(cfg, logs_dir=tmp_path / "closed", completion_fn=closed_fn)
    rec = asyncio.run(agent.run_task(instruction="Evaluate UU 13/2003", output_path=tmp_path / "a.json", task_id="syn-ag-001"))
    assert isinstance(rec, TrialRecord)
    assert "tools" not in captured[0]
    assert rec.tool_calls == []
    assert rec.answer is not None and rec.answer.legislative_status == "amended"
    assert rec.cost.reasoning_tokens == 25
    assert rec.trajectory_path is not None and Path(rec.trajectory_path).is_file()

    # MCP track max_tool_calls=15 cap
    exec_count = 0
    saw_disabled = False

    def mcp_handler(request: httpx.Request) -> httpx.Response:
        nonlocal exec_count
        body = json.loads(request.content.decode("utf-8"))
        m, req_id = body["method"], body.get("id")
        if m == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {}})
        if m == "notifications/initialized":
            return httpx.Response(202)
        if m == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "search_legal", "description": "Search", "inputSchema": {"type": "object"}}]}})
        if m == "tools/call":
            exec_count += 1
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": '{"ok":true}'}], "isError": False}})
        return httpx.Response(404)

    turn = 0

    async def greedy_fn(**kwargs: Any) -> dict[str, Any]:
        nonlocal turn, saw_disabled
        turn += 1
        if "tools" in kwargs:
            return _litellm_resp(
                content="",
                tool_calls=[{"id": f"tc_{turn}_{j}", "type": "function", "function": {"name": "search_legal", "arguments": "{}"}} for j in range(4)],
                finish_reason="tool_calls",
            )
        saw_disabled = True
        return _litellm_resp(content=json.dumps(SAMPLE_VALID_ANSWER))

    async def _run_cap() -> TrialRecord:
        async with httpx.AsyncClient(transport=httpx.MockTransport(mcp_handler)) as http:
            mcp_agent = ReferenceAgent(
                AgentConfig(model="openai/gpt-6-luna", track=Track.MCP, max_tool_calls=15, mcp_servers=[MCPServerConfig(name="pasal-mcp", url="http://pasal-mcp:8000/mcp")]),
                logs_dir=tmp_path / "cap",
                completion_fn=greedy_fn,
                mcp_session_factory=lambda s: McpSession(s, http_client=http),
            )
            return await mcp_agent.run_task(instruction="Cap test", output_path=tmp_path / "cap.json", task_id="syn-ag-002")

    rec_cap = asyncio.run(_run_cap())
    assert exec_count == 15
    assert sum(not tc.is_error for tc in rec_cap.tool_calls) == 15
    assert any(tc.is_error for tc in rec_cap.tool_calls)
    assert saw_disabled is True

    # Retry 429/503 with exponential backoff; do not retry 400
    retry_attempts = 0
    retry_sleeps: list[float] = []

    class E429(Exception):
        status_code = 429

    class E503(Exception):
        status_code = 503

    class E400(Exception):
        status_code = 400

    async def flaky_fn(**kwargs: Any) -> dict[str, Any]:
        nonlocal retry_attempts
        retry_attempts += 1
        if retry_attempts == 1:
            raise E429("rate")
        if retry_attempts == 2:
            raise E503("down")
        return _litellm_resp(content=json.dumps(SAMPLE_VALID_ANSWER))

    async def sleep_rec(s: float) -> None:
        retry_sleeps.append(s)

    rec_ok = asyncio.run(
        ReferenceAgent(AgentConfig(model="openai/gpt-6-luna", max_retries=3, base_backoff_sec=1.5), logs_dir=tmp_path / "ret", completion_fn=flaky_fn, sleep_fn=sleep_rec)
        .run_task(instruction="Retry", output_path=tmp_path / "ret.json", task_id="syn-ag-003")
    )
    assert retry_attempts == 3 and retry_sleeps == [1.5, 3.0] and rec_ok.error is None

    bad_attempts = 0

    async def bad_fn(**kwargs: Any) -> dict[str, Any]:
        nonlocal bad_attempts
        bad_attempts += 1
        raise E400("bad")

    rec_400 = asyncio.run(
        ReferenceAgent(AgentConfig(model="openai/gpt-6-luna"), logs_dir=tmp_path / "b400", completion_fn=bad_fn, sleep_fn=sleep_rec)
        .run_task(instruction="400", output_path=tmp_path / "400.json", task_id="syn-ag-004")
    )
    assert bad_attempts == 1 and rec_400.error is not None

    # Length truncation & timeout
    async def trunc_fn(**kwargs: Any) -> dict[str, Any]:
        return _litellm_resp(content='{"abstained": false', finish_reason="length")

    rec_trunc = asyncio.run(
        ReferenceAgent(AgentConfig(model="openai/gpt-6-luna"), logs_dir=tmp_path / "tr", completion_fn=trunc_fn)
        .run_task(instruction="Trunc", output_path=tmp_path / "tr.json", task_id="syn-ag-005")
    )
    assert rec_trunc.finish_reason == "length" and rec_trunc.answer is None

    async def slow_fn(**kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return _litellm_resp(content=json.dumps(SAMPLE_VALID_ANSWER))

    rec_to = asyncio.run(
        ReferenceAgent(AgentConfig(model="openai/gpt-6-luna", timeout_sec=0.05), logs_dir=tmp_path / "to", completion_fn=slow_fn)
        .run_task(instruction="Slow", output_path=tmp_path / "to.json", task_id="syn-ag-006")
    )
    assert rec_to.finish_reason == "timeout"


def test_tier0_bug_c_closed_single_recovery_retry_no_orphan_tool_msg(tmp_path: Path) -> None:
    seen_roles: list[list[str]] = []
    calls = 0

    async def recover_once(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        seen_roles.append([m["role"] for m in kwargs["messages"]])
        assert "tools" not in kwargs
        if calls == 1:
            return _litellm_resp(
                content="",
                tool_calls=[{"id": "call_phantom", "type": "function", "function": {"name": "default_shell", "arguments": "{}"}}],
                finish_reason="tool_calls",
            )
        return _litellm_resp(content=json.dumps(SAMPLE_VALID_ANSWER))

    cfg = AgentConfig(model="gemini/gemini-4-helium", track=Track.CLOSED)
    rec = asyncio.run(
        ReferenceAgent(cfg, logs_dir=tmp_path / "bugc_ok", completion_fn=recover_once)
        .run_task(instruction="Answer closed-book", output_path=tmp_path / "bugc_ok.json", task_id="syn-bugc-1")
    )
    assert calls == 2
    assert all("tool" not in roles for roles in seen_roles)
    assert seen_roles[1][-1] == "user"
    assert rec.answer is not None and rec.answer.legislative_status == "amended"

    # When model keeps emitting phantom tool calls, stop after 1 recovery retry (2 calls total)
    bad_calls = 0

    async def always_phantom(**kwargs: Any) -> dict[str, Any]:
        nonlocal bad_calls
        bad_calls += 1
        return _litellm_resp(
            content="",
            tool_calls=[{"id": f"ph_{bad_calls}", "type": "function", "function": {"name": "default_shell", "arguments": "{}"}}],
            finish_reason="tool_calls",
        )

    rec_cap = asyncio.run(
        ReferenceAgent(cfg, logs_dir=tmp_path / "bugc_cap", completion_fn=always_phantom)
        .run_task(instruction="Answer closed-book", output_path=tmp_path / "bugc_cap.json", task_id="syn-bugc-2")
    )
    assert bad_calls == 2 and rec_cap.answer is None


# ---------------------------------------------------------------------------
# 3. Tier 0 Bug A (Gemini grounding) & Bug B (OpenAI include, Anthropic ID)
# ---------------------------------------------------------------------------
def test_tier0_bug_a_gemini_grounding_unreported_and_full_metadata(tmp_path: Path) -> None:
    omitted = {
        "response_id": "gem_omit",
        "model_version": "gemini-4-helium",
        "candidates": [
            {
                "finish_reason": "STOP",
                "content": {"parts": [{"thought": False, "text": json.dumps(SAMPLE_VALID_ANSWER)}]},
                "grounding_metadata": None,
            }
        ],
        "usage_metadata": {"prompt_token_count": 2000, "candidates_token_count": 400},
    }
    parsed_omit = parse_google_genai_payload(omitted)
    assert parsed_omit.grounding_metadata_reported is False
    assert parsed_omit.grounding_unreported_warning is True

    async def omit_sdk(instruction: str, cfg: NativeSearchConfig) -> dict[str, Any]:
        return omitted

    rec_omit = asyncio.run(
        NativeSearchAgent(NativeSearchConfig(provider="google", model="gemini-4-helium"), logs_dir=tmp_path / "gem_omit", sdk_call_fn=omit_sdk)
        .run_task(instruction="Check law", output_path=tmp_path / "gem_omit.json", task_id="syn-bug-a1")
    )
    assert rec_omit.grounding_metadata_reported is False
    assert rec_omit.grounding_unreported_warning is True

    full = {
        "response_id": "gem_full",
        "model_version": "gemini-4-helium",
        "candidates": [
            {
                "finish_reason": "STOP",
                "content": {
                    "parts": [
                        {"thought": True, "text": "Checking"},
                        {"tool_call": {"tool_type": "google_search", "args": {"query": "UU 1 2023 Pasal 79"}}},
                        {"tool_response": {"results": [{"url": "https://peraturan.bpk.go.id/Details/234935"}]}},
                        {"thought": False, "text": json.dumps(SAMPLE_VALID_ANSWER)},
                    ]
                },
                "grounding_metadata": {
                    "web_search_queries": ["Putusan MK 168 PUU XXI 2023"],
                    "retrieval_queries": ["KUHP 2023 denda"],
                    "grounding_chunks": [
                        {"web": {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZ1", "title": "pasal.id"}},
                        {"web": {"uri": "https://www.mkri.id/putusan/168", "title": "MKRI"}},
                    ],
                },
            }
        ],
        "usage_metadata": {
            "prompt_token_count": 1500,
            "cached_content_token_count": 300,
            "candidates_token_count": 400,
            "thoughts_token_count": 180,
        },
    }

    async def full_sdk(instruction: str, cfg: NativeSearchConfig) -> dict[str, Any]:
        return full

    rec_full = asyncio.run(
        NativeSearchAgent(NativeSearchConfig(provider="google", model="gemini-4-helium"), logs_dir=tmp_path / "gem_full", sdk_call_fn=full_sdk)
        .run_task(instruction="Check law", output_path=tmp_path / "gem_full.json", task_id="syn-bug-a2")
    )
    assert rec_full.grounding_metadata_reported is True
    assert rec_full.grounding_unreported_warning is False
    assert rec_full.cost.search_calls >= 2
    assert rec_full.cost.reasoning_tokens == 180
    assert rec_full.cost.cached_input_tokens == 300
    assert rec_full.pasal_id_hits >= 1


def test_tier0_bug_b_openai_include_sources_and_anthropic_id_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    openai_kwargs: dict[str, Any] = {}

    class FakeResponses:
        async def create(self, **kwargs: Any) -> dict[str, Any]:
            openai_kwargs.update(kwargs)
            return {
                "id": "resp_oai",
                "model": "gpt-6-luna",
                "status": "completed",
                "output": [
                    {
                        "type": "web_search_call",
                        "action": {
                            "query": "UU 27 2022 pasal 67",
                            "sources": [
                                {"url": "https://pasal.id/uu-27-2022", "title": "UU 27/2022"},
                                {"url": "https://github.com/Aturio/indo-legalbench", "title": "Repo"},
                            ],
                        },
                    },
                    {"type": "message", "content": [{"type": "output_text", "text": json.dumps(SAMPLE_VALID_ANSWER)}]},
                ],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.responses = FakeResponses()

    fake_oai = types.ModuleType("openai")
    fake_oai.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "openai", fake_oai)

    rec_oai = asyncio.run(
        NativeSearchAgent(NativeSearchConfig(provider="openai", model="gpt-6-luna", api_key="test-key", search_cost_per_call_usd=0.01), logs_dir=tmp_path / "oai")
        .run_task(instruction="Check Pasal 67", output_path=tmp_path / "oai.json", task_id="syn-bug-b1")
    )
    assert openai_kwargs.get("include") == ["web_search_call.action.sources"]
    assert rec_oai.pasal_id_hits == 1
    assert rec_oai.contaminated_hits == ["https://github.com/Aturio/indo-legalbench"]

    anth_kwargs: dict[str, Any] = {}

    class FakeMessages:
        async def create(self, **kwargs: Any) -> dict[str, Any]:
            anth_kwargs.update(kwargs)
            return {
                "id": "msg_anth",
                "model": "claude-sonnet-4-6",
                "stop_reason": "end_turn",
                "content": [
                    {"type": "server_tool_use", "name": "web_search", "input": {"query": "UU PDP"}},
                    {"type": "web_search_tool_result", "content": [{"url": "https://jdih.setneg.go.id/uu-27-2022", "title": "JDIH"}]},
                    {"type": "text", "text": json.dumps(SAMPLE_VALID_ANSWER)},
                ],
                "usage": {"input_tokens": 200, "cache_read_input_tokens": 50, "output_tokens": 80, "server_tool_use": {"web_search_requests": 2}},
            }

    class FakeAsyncAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.messages = FakeMessages()

    fake_anth = types.ModuleType("anthropic")
    fake_anth.AsyncAnthropic = FakeAsyncAnthropic  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "anthropic", fake_anth)

    rec_anth = asyncio.run(
        NativeSearchAgent(NativeSearchConfig(provider="anthropic", model="claude-sonnet-4-6", api_key="test-key", user_location_country="ID"), logs_dir=tmp_path / "anth")
        .run_task(instruction="Check UU PDP", output_path=tmp_path / "anth.json", task_id="syn-bug-b2")
    )
    tools = anth_kwargs.get("tools") or []
    assert len(tools) == 1
    assert tools[0]["type"] == "web_search_20250305"
    assert tools[0]["user_location"] == {"type": "approximate", "country": "ID"}
    assert rec_anth.cost.search_calls == 2
    assert rec_anth.cost.cached_input_tokens == 50


def test_parse_answer_json_contamination_and_trial_record_spine() -> None:
    a1 = parse_answer_json(json.dumps(SAMPLE_VALID_ANSWER))
    a2 = parse_answer_json(f"Result:\n```json\n{json.dumps(SAMPLE_VALID_ANSWER)}\n```")
    a3 = parse_answer_json(f"Intro {json.dumps(SAMPLE_VALID_ANSWER)} outro.")
    assert isinstance(a1, Answer) and a1 == a2 == a3
    with pytest.raises(ValueError):
        parse_answer_json("no json payload here")

    flagged = detect_contamination_urls([
        "https://pasal.id/uu-11-2008",
        "https://peraturan.bpk.go.id/Details/37589",
        "https://pasal.id/benchmark/leaderboard",
        "https://github.com/Aturio/indo-legalbench",
        "https://www.kaggle.com/datasets/aturio/indo-legalbench",
    ])
    assert len(flagged) == 3

    tr = TrialRecord(task_id="syn-t1", family="uu:2022:27", track=Track.MCP, model="gpt-6-luna", search_provider="tavily", trial_index=2)
    assert tr.checkpoint_key == "gpt-6-luna|mcp|tavily|syn-t1|2"
