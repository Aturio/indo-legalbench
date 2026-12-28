"""ATIF v2.0 JSONL trajectory writer for IndoLegalBench.

Writes both standard (`agent/trajectory.atif.jsonl`) and extended
(`agent/trajectory.atif-e.jsonl`) trajectory streams conforming to ATIF v2.0
(`schema_version: "2.0"`), capturing step-by-step messages, tool calls/results,
token breakdowns, search call counts, wall-clock latency, model snapshot ID,
pricing snapshot reference, finish reason, contamination flags, and SHA-256
artifact hashes.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

from pydantic import BaseModel, Field

ATIF_SCHEMA_VERSION: Literal["2.0"] = "2.0"
COMPACT_TOOL_RESULT_MAX_CHARS = 32_768


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


def compute_sha256(source: Path | str | bytes) -> str:
    """Compute hex SHA-256 digest of bytes or a file on disk."""
    hasher = hashlib.sha256()
    if isinstance(source, bytes):
        hasher.update(source)
        return hasher.hexdigest()

    path = Path(source)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class ATIFTokenBreakdown(BaseModel):
    """Granular token usage breakdown per step or full trajectory."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: ATIFTokenBreakdown) -> ATIFTokenBreakdown:
        return ATIFTokenBreakdown(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

    def __add__(self, other: ATIFTokenBreakdown) -> ATIFTokenBreakdown:
        return self.add(other)


class ATIFToolCall(BaseModel):
    """A single tool invocation issued by an agent."""

    tool_call_id: str
    name: str
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class ATIFToolResult(BaseModel):
    """Result returned by a tool call."""

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False
    latency_ms: float | None = None
    byte_size: int | None = None


class ATIFArtifact(BaseModel):
    """Hashed output artifact emitted during a trial."""

    path: str
    sha256: str
    size_bytes: int
    media_type: str | None = None


class ATIFHeader(BaseModel):
    """Session header line written at the start of an ATIF v2.0 JSONL stream."""

    schema_version: Literal["2.0"] = ATIF_SCHEMA_VERSION
    record_type: Literal["header"] = "header"
    trajectory_id: str
    task_id: str
    track: str
    agent_name: str
    agent_version: str
    model_snapshot_id: str
    reasoning_effort: str | None = None
    pricing_snapshot_ref: str | None = None
    started_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ATIFStep(BaseModel):
    """Step-level event line in an ATIF v2.0 JSONL stream."""

    schema_version: Literal["2.0"] = ATIF_SCHEMA_VERSION
    record_type: Literal["step"] = "step"
    step_index: int
    timestamp: str
    source: Literal["system", "user", "agent", "tool"]
    message: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ATIFToolCall] = Field(default_factory=list)
    tool_results: list[ATIFToolResult] = Field(default_factory=list)
    token_breakdown: ATIFTokenBreakdown = Field(default_factory=ATIFTokenBreakdown)
    search_calls: int = 0
    latency_ms: float = 0.0
    finish_reason: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ATIFSummary(BaseModel):
    """Terminal summary record written when a trajectory finishes."""

    schema_version: Literal["2.0"] = ATIF_SCHEMA_VERSION
    record_type: Literal["summary"] = "summary"
    trajectory_id: str
    task_id: str
    track: str
    model_snapshot_id: str
    pricing_snapshot_ref: str | None = None
    finish_reason: str | None = None
    total_steps: int
    total_tool_calls: int
    search_call_count: int
    wall_clock_latency_sec: float
    token_breakdown: ATIFTokenBreakdown
    artifacts: list[ATIFArtifact] = Field(default_factory=list)
    contamination_flags: list[str] = Field(default_factory=list)
    infra_error: bool = False
    length_truncated: bool = False
    timed_out: bool = False
    json_parse_error: bool = False
    vendor_billing: dict[str, Any] | None = None
    completed_at: str


class ATIFv2Writer:
    """Writes synchronized ATIF v2.0 compact and extended JSONL trajectories.

    Files created under ``<logs_dir>/agent/``:
      - ``trajectory.atif.jsonl`` (standard compact ATIF v2.0)
      - ``trajectory.atif-e.jsonl`` (extended ATIF v2.0 with full raw extras)
    """

    def __init__(
        self,
        logs_dir: Path | str,
        *,
        task_id: str,
        model_snapshot_id: str,
        agent_name: str,
        agent_version: str = "1.0.0",
        track: str = "closed",
        pricing_snapshot_ref: str | None = None,
        reasoning_effort: str | None = None,
        trajectory_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.logs_dir = Path(logs_dir)
        self.agent_dir = self.logs_dir / "agent"
        self.atif_path = self.agent_dir / "trajectory.atif.jsonl"
        self.atif_extended_path = self.agent_dir / "trajectory.atif-e.jsonl"

        self.trajectory_id = trajectory_id or str(uuid.uuid4())
        self.task_id = task_id
        self.track = track
        self.agent_name = agent_name
        self.agent_version = agent_version
        self.model_snapshot_id = model_snapshot_id
        self.pricing_snapshot_ref = pricing_snapshot_ref
        self.reasoning_effort = reasoning_effort
        self.metadata = dict(metadata or {})

        self._started_mono: float = time.monotonic()
        self._started_at: str = utc_now_iso()
        self._step_index: int = 0
        self._total_tool_calls: int = 0
        self._search_call_count: int = 0
        self._token_totals = ATIFTokenBreakdown()
        self._artifacts: list[ATIFArtifact] = []
        self._contamination_flags: list[str] = []

        self._atif_fh: TextIO | None = None
        self._extended_fh: TextIO | None = None
        self._header_written: bool = False
        self._finalized: bool = False

    def open(self) -> ATIFv2Writer:
        """Create output directories, open both JSONL files, and write the header."""
        if self._atif_fh is not None:
            return self
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self._atif_fh = self.atif_path.open("w", encoding="utf-8")
        self._extended_fh = self.atif_extended_path.open("w", encoding="utf-8")
        self._write_header()
        return self

    def __enter__(self) -> ATIFv2Writer:
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._finalized:
            self.finalize(
                finish_reason="error" if exc_type is not None else "completed",
                infra_error=exc_type is not None,
            )
        self.close()

    def close(self) -> None:
        """Flush and close both JSONL file handles."""
        for fh in (self._atif_fh, self._extended_fh):
            if fh is not None and not fh.closed:
                fh.flush()
                os.fsync(fh.fileno())
                fh.close()
        self._atif_fh = None
        self._extended_fh = None

    def _ensure_open(self) -> None:
        if self._atif_fh is None or self._extended_fh is None:
            self.open()

    def _emit_line(self, compact_obj: dict[str, Any], extended_obj: dict[str, Any]) -> None:
        self._ensure_open()
        assert self._atif_fh is not None and self._extended_fh is not None
        self._atif_fh.write(json.dumps(compact_obj, ensure_ascii=False) + "\n")
        self._atif_fh.flush()
        self._extended_fh.write(json.dumps(extended_obj, ensure_ascii=False) + "\n")
        self._extended_fh.flush()

    def _write_header(self) -> None:
        if self._header_written:
            return
        header = ATIFHeader(
            trajectory_id=self.trajectory_id,
            task_id=self.task_id,
            track=self.track,
            agent_name=self.agent_name,
            agent_version=self.agent_version,
            model_snapshot_id=self.model_snapshot_id,
            reasoning_effort=self.reasoning_effort,
            pricing_snapshot_ref=self.pricing_snapshot_ref,
            started_at=self._started_at,
            metadata=self.metadata,
        )
        payload = header.model_dump(mode="json")
        self._emit_line(payload, payload)
        self._header_written = True

    def write_step(
        self,
        *,
        source: Literal["system", "user", "agent", "tool"],
        message: str | None = None,
        reasoning_content: str | None = None,
        tool_calls: list[ATIFToolCall] | None = None,
        tool_results: list[ATIFToolResult] | None = None,
        token_breakdown: ATIFTokenBreakdown | None = None,
        search_calls: int = 0,
        latency_ms: float = 0.0,
        finish_reason: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> ATIFStep:
        """Record a single trajectory step into both compact and extended JSONL streams."""
        calls = list(tool_calls or [])
        results = list(tool_results or [])
        tokens = token_breakdown or ATIFTokenBreakdown()

        for res in results:
            if res.byte_size is None:
                res.byte_size = len(res.content.encode("utf-8"))

        step = ATIFStep(
            step_index=self._step_index,
            timestamp=utc_now_iso(),
            source=source,
            message=message,
            reasoning_content=reasoning_content,
            tool_calls=calls,
            tool_results=results,
            token_breakdown=tokens,
            search_calls=search_calls,
            latency_ms=round(latency_ms, 3),
            finish_reason=finish_reason,
            extra=dict(extra or {}),
        )
        self._step_index += 1
        self._total_tool_calls += len(calls)
        self._search_call_count += search_calls
        self._token_totals = self._token_totals + tokens

        extended_payload = step.model_dump(mode="json")
        compact_payload = dict(extended_payload)
        compact_payload.pop("extra", None)
        if compact_payload.get("tool_results"):
            compact_results = []
            for item in compact_payload["tool_results"]:
                item_copy = dict(item)
                content = item_copy.get("content")
                if isinstance(content, str) and len(content) > COMPACT_TOOL_RESULT_MAX_CHARS:
                    item_copy["content"] = (
                        content[:COMPACT_TOOL_RESULT_MAX_CHARS]
                        + f"\n...[truncated {len(content) - COMPACT_TOOL_RESULT_MAX_CHARS} chars; full payload in trajectory.atif-e.jsonl]"
                    )
                compact_results.append(item_copy)
            compact_payload["tool_results"] = compact_results

        self._emit_line(compact_payload, extended_payload)
        return step

    def record_artifact(
        self,
        path: Path | str,
        *,
        alias_path: str | None = None,
        media_type: str | None = None,
    ) -> ATIFArtifact:
        """Hash an emitted file with SHA-256 and register it for the ATIF summary."""
        file_path = Path(path)
        digest = compute_sha256(file_path)
        size_bytes = file_path.stat().st_size
        inferred_type = media_type or mimetypes.guess_type(str(file_path))[0]
        artifact = ATIFArtifact(
            path=alias_path or str(file_path),
            sha256=digest,
            size_bytes=size_bytes,
            media_type=inferred_type,
        )
        self._artifacts.append(artifact)
        return artifact

    def record_artifact_bytes(
        self,
        path: str,
        content: bytes,
        *,
        media_type: str | None = "application/json",
    ) -> ATIFArtifact:
        """Hash in-memory artifact bytes (e.g., when written into a container)."""
        artifact = ATIFArtifact(
            path=path,
            sha256=compute_sha256(content),
            size_bytes=len(content),
            media_type=media_type,
        )
        self._artifacts.append(artifact)
        return artifact

    def add_contamination_flags(self, flags: Iterable[str]) -> None:
        """Attach deduplicated contamination flag strings to the trajectory summary."""
        for flag in flags:
            if flag not in self._contamination_flags:
                self._contamination_flags.append(flag)

    def finalize(
        self,
        *,
        finish_reason: str | None = "stop",
        wall_clock_latency_sec: float | None = None,
        infra_error: bool = False,
        length_truncated: bool = False,
        timed_out: bool = False,
        json_parse_error: bool = False,
        vendor_billing: dict[str, Any] | None = None,
    ) -> ATIFSummary:
        """Emit the terminal summary record and close the streams."""
        elapsed = (
            wall_clock_latency_sec
            if wall_clock_latency_sec is not None
            else max(0.0, time.monotonic() - self._started_mono)
        )
        summary = ATIFSummary(
            trajectory_id=self.trajectory_id,
            task_id=self.task_id,
            track=self.track,
            model_snapshot_id=self.model_snapshot_id,
            pricing_snapshot_ref=self.pricing_snapshot_ref,
            finish_reason=finish_reason,
            total_steps=self._step_index,
            total_tool_calls=self._total_tool_calls,
            search_call_count=self._search_call_count,
            wall_clock_latency_sec=round(elapsed, 4),
            token_breakdown=self._token_totals,
            artifacts=list(self._artifacts),
            contamination_flags=list(self._contamination_flags),
            infra_error=infra_error,
            length_truncated=length_truncated,
            timed_out=timed_out,
            json_parse_error=json_parse_error,
            vendor_billing=vendor_billing,
            completed_at=utc_now_iso(),
        )
        extended_payload = summary.model_dump(mode="json")
        compact_payload = dict(extended_payload)
        self._emit_line(compact_payload, extended_payload)
        self._finalized = True
        self.close()
        return summary


def read_atif_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load all JSONL records from an ATIF v2.0 trajectory file."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records
