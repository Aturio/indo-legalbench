"""Vanilla BM25 same-corpus FastMCP server for IndoLegalBench Track 3-BM25 ablation.

Strips 100% of Pasal.id's structured intelligence (no work_relationships, no
derived_status, no court_decision_meta / court_decision_affected_pasal, no
consolidation_versions, no work_aliases, no citation parser, no synonym
expansion, no authority/status ranking, no structured read_law selectors).

Exposes ONLY 2 raw-text tools over the frozen ``retrieval_snapshot.sqlite``:
  1. ``bm25_search(query: str, top_k: int = 5)``
  2. ``get_chunk(node_id: int)``
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from pydantic import Field

MAX_JSON_BYTES: int = 26 * 1024
SNIPPET_MAX_CHARS: int = 450
MAX_TOP_K: int = 20

SERVER_INSTRUCTIONS = (
    "Plain BM25 keyword search over raw Indonesian statutory and court-decision "
    "text chunks. Tools: bm25_search(query, top_k=5) to find matching text "
    "chunks and get_chunk(node_id) to read a chunk and its immediate neighbors."
)

_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")


def _serialize_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _json_byte_len(payload: dict[str, Any]) -> int:
    return len(_serialize_json(payload).encode("utf-8"))


def _format_chunk_text(
    node_type: str | None,
    number: str | None,
    heading: str | None,
    content_text: str | None,
) -> str:
    parts: list[str] = []
    h = (heading or "").strip()
    n = (number or "").strip()
    nt = (node_type or "").strip()
    if h:
        parts.append(h)
    elif n and nt and nt.lower() not in ("content", "preamble", "text"):
        parts.append(f"{nt.capitalize()} {n}")
    elif n:
        parts.append(n)
    body = (content_text or "").strip()
    if body:
        parts.append(body)
    return "\n".join(parts)


def _make_snippet(text: str, tokens: list[str], max_chars: int = SNIPPET_MAX_CHARS) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean
    low = clean.casefold()
    pos = -1
    for tok in tokens:
        if len(tok) < 2:
            continue
        idx = low.find(tok.casefold())
        if idx != -1 and (pos == -1 or idx < pos):
            pos = idx
    if pos <= 40:
        return clean[: max_chars - 3].rstrip() + "..."
    window = max_chars - 6
    start = max(0, pos - window // 3)
    end = start + window
    if end >= len(clean):
        return "..." + clean[max(0, len(clean) - (max_chars - 3)) :].lstrip()
    return f"...{clean[start:end].rstrip()}..."[:max_chars]


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "...[truncated]"
    budget = max(0, max_bytes - len(suffix))
    trimmed = raw[:budget].decode("utf-8", errors="ignore").rstrip()
    return trimmed + suffix


class VanillaBM25Mirror:
    """Thread-safe, immutable RO SQLite FTS5 BM25 search over raw chunks + titles."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"Retrieval snapshot not found: {self.db_path}")
        self._uri = f"file:{quote(str(self.db_path))}?mode=ro&immutable=1"
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []

        conn = self._get_conn()
        tables = {
            str(r["name"])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        work_cols = self._cols(conn, "works")
        node_cols = self._cols(conn, "document_nodes")

        self._work_pk = "work_id" if "work_id" in work_cols else "id"
        self._work_title_col = "title_id" if "title_id" in work_cols else "title"
        self._node_num_col = "number" if "number" in node_cols else "node_number"
        self._node_head_col = "heading" if "heading" in node_cols else "label"
        self._node_order_col = "sort_order" if "sort_order" in node_cols else "order_index"
        self._has_is_deleted = "is_deleted" in node_cols

        self._nodes_fts = (
            "nodes_fts"
            if "nodes_fts" in tables
            else ("document_nodes_fts" if "document_nodes_fts" in tables else None)
        )
        nodes_fts_cols = self._cols(conn, self._nodes_fts) if self._nodes_fts else set()
        self._nodes_fts_join = "node_id" if "node_id" in nodes_fts_cols else "rowid"

        self._works_fts = "works_fts" if "works_fts" in tables else None
        works_fts_cols = self._cols(conn, self._works_fts) if self._works_fts else set()
        self._works_fts_title_col = (
            "title_id"
            if "title_id" in works_fts_cols
            else ("title" if "title" in works_fts_cols else None)
        )

    @staticmethod
    def _cols(conn: sqlite3.Connection, table: str) -> set[str]:
        return {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}

    def _get_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            with self._conn_lock:
                self._conns.append(conn)
        return conn

    def close(self) -> None:
        with self._conn_lock:
            conns = list(self._conns)
            self._conns.clear()
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        if hasattr(self._local, "conn"):
            self._local.conn = None

    def health_info(self) -> dict[str, Any]:
        count = int(self._get_conn().execute("SELECT COUNT(*) FROM document_nodes").fetchone()[0])
        return {
            "status": "ok",
            "mode": "vanilla_bm25_ro_immutable",
            "nodes_count": count,
            "snapshot": self.db_path.name,
        }

    def _query_nodes_fts(self, match_expr: str, limit: int) -> list[tuple[float, dict[str, Any]]]:
        if not self._nodes_fts:
            return []
        del_clause = "AND COALESCE(dn.is_deleted, 0) = 0" if self._has_is_deleted else ""
        sql = f"""
            SELECT dn.id AS node_id, dn.work_id, w.{self._work_title_col} AS work_title,
                   dn.node_type, dn.{self._node_num_col} AS node_number,
                   dn.{self._node_head_col} AS node_heading, dn.content_text,
                   bm25({self._nodes_fts}) AS rank
            FROM {self._nodes_fts}
            JOIN document_nodes dn ON dn.id = {self._nodes_fts}.{self._nodes_fts_join}
            JOIN works w ON w.{self._work_pk} = dn.work_id
            WHERE {self._nodes_fts} MATCH ? {del_clause}
            ORDER BY rank ASC
            LIMIT ?
        """
        rows = self._get_conn().execute(sql, (match_expr, limit)).fetchall()
        return [(float(r["rank"]), dict(r)) for r in rows]

    def _query_title_fts(self, match_expr: str, limit: int) -> list[tuple[float, dict[str, Any]]]:
        if not self._works_fts or not self._works_fts_title_col:
            return []
        col_expr = f"{self._works_fts_title_col} : ({match_expr})"
        sql = f"""
            SELECT w.{self._work_pk} AS work_id, w.{self._work_title_col} AS work_title,
                   bm25({self._works_fts}) AS rank
            FROM {self._works_fts}
            JOIN works w ON w.{self._work_pk} = {self._works_fts}.work_id
            WHERE {self._works_fts} MATCH ?
            ORDER BY rank ASC
            LIMIT ?
        """
        work_rows = self._get_conn().execute(sql, (col_expr, limit)).fetchall()
        del_clause = "AND COALESCE(is_deleted, 0) = 0" if self._has_is_deleted else ""
        out: list[tuple[float, dict[str, Any]]] = []
        for wr in work_rows:
            node = self._get_conn().execute(
                f"""
                SELECT id AS node_id, work_id, node_type, {self._node_num_col} AS node_number,
                       {self._node_head_col} AS node_heading, content_text
                FROM document_nodes
                WHERE work_id = ? {del_clause}
                  AND COALESCE(TRIM(content_text), '') != ''
                ORDER BY {self._node_order_col} ASC, id ASC
                LIMIT 1
                """,
                (int(wr["work_id"]),),
            ).fetchone()
            if node is None:
                continue
            item = dict(node)
            item["work_title"] = wr["work_title"]
            out.append((float(wr["rank"]), item))
        return out

    def bm25_search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Plain SQLite FTS5 BM25 search over document_nodes raw text + work title."""
        k = max(1, min(MAX_TOP_K, int(top_k)))
        tokens = _TOKEN_RE.findall(str(query or ""))
        if not tokens:
            return {"query": str(query or ""), "results": []}

        and_expr = " ".join(f'"{t}"' for t in tokens[:16])
        or_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
        fetch_n = max(k * 2, 10)

        and_nodes: list[tuple[float, dict[str, Any]]] = []
        and_titles: list[tuple[float, dict[str, Any]]] = []
        or_nodes: list[tuple[float, dict[str, Any]]] = []
        or_titles: list[tuple[float, dict[str, Any]]] = []
        try:
            and_nodes = self._query_nodes_fts(and_expr, fetch_n)
            and_titles = self._query_title_fts(and_expr, fetch_n)
            and_unique = {h[1]["node_id"] for h in and_nodes} | {h[1]["node_id"] for h in and_titles}
            if len(and_unique) < k and len(tokens) > 1:
                or_nodes = self._query_nodes_fts(or_expr, fetch_n)
                or_titles = self._query_title_fts(or_expr, fetch_n)
        except sqlite3.OperationalError:
            return {"query": str(query or ""), "results": []}

        # Pure rank fusion (RRF) across node-text BM25 and work-title BM25 so
        # differing FTS5 table sizes (924k nodes vs 15k works) do not skew IDF scales.
        # Full-query AND matches outrank partial OR fallbacks.
        rrf_scores: dict[int, float] = {}
        rows_by_node: dict[int, dict[str, Any]] = {}
        for weight, ranked_list in (
            (1.0, and_nodes),
            (0.85, and_titles),
            (0.45, or_nodes),
            (0.35, or_titles),
        ):
            for rank_idx, (_bm25, row) in enumerate(ranked_list, start=1):
                nid = int(row["node_id"])
                rrf_scores[nid] = rrf_scores.get(nid, 0.0) + weight / (60.0 + rank_idx)
                rows_by_node.setdefault(nid, row)

        ranked_node_ids = sorted(rrf_scores, key=lambda nid: rrf_scores[nid], reverse=True)
        results: list[dict[str, Any]] = []
        for nid in ranked_node_ids[:k]:
            row = rows_by_node[nid]
            full_text = _format_chunk_text(
                row.get("node_type"),
                row.get("node_number"),
                row.get("node_heading"),
                row.get("content_text"),
            )
            results.append(
                {
                    "node_id": nid,
                    "work_id": int(row["work_id"]),
                    "work_title": str(row.get("work_title") or ""),
                    "snippet": _make_snippet(full_text, tokens),
                }
            )

        payload: dict[str, Any] = {"query": str(query or ""), "results": results}
        while len(payload["results"]) > 1 and _json_byte_len(payload) > MAX_JSON_BYTES:
            payload["results"].pop()
        if _json_byte_len(payload) > MAX_JSON_BYTES and payload["results"]:
            payload["results"][0]["snippet"] = _truncate_utf8(
                payload["results"][0]["snippet"], MAX_JSON_BYTES // 2
            )
        return payload

    def get_chunk(self, node_id: int) -> dict[str, Any]:
        """Fetch raw text for one node plus up to 2 immediate neighbor chunks."""
        if isinstance(node_id, bool) or int(node_id) <= 0:
            return {"error": "invalid_node_id", "node_id": node_id}
        nid = int(node_id)
        del_clause = "AND COALESCE(dn.is_deleted, 0) = 0" if self._has_is_deleted else ""
        conn = self._get_conn()
        row = conn.execute(
            f"""
            SELECT dn.id AS node_id, dn.work_id, w.{self._work_title_col} AS work_title,
                   dn.node_type, dn.{self._node_num_col} AS node_number,
                   dn.{self._node_head_col} AS node_heading, dn.content_text,
                   dn.{self._node_order_col} AS sort_order
            FROM document_nodes dn
            JOIN works w ON w.{self._work_pk} = dn.work_id
            WHERE dn.id = ? {del_clause}
            LIMIT 1
            """,
            (nid,),
        ).fetchone()
        if row is None:
            return {"error": "chunk_not_found", "node_id": nid}

        text = _format_chunk_text(
            row["node_type"], row["node_number"], row["node_heading"], row["content_text"]
        )
        work_id = int(row["work_id"])
        order_val = int(row["sort_order"] or 0)
        plain_del = "AND COALESCE(is_deleted, 0) = 0" if self._has_is_deleted else ""

        neighbors: list[dict[str, Any]] = []
        for pos, cmp_op, order_dir in (
            ("prev", "<", "DESC"),
            ("next", ">", "ASC"),
        ):
            nb = conn.execute(
                f"""
                SELECT id AS node_id, node_type, {self._node_num_col} AS node_number,
                       {self._node_head_col} AS node_heading, content_text
                FROM document_nodes
                WHERE work_id = ? {plain_del}
                  AND ({self._node_order_col} {cmp_op} ? OR ({self._node_order_col} = ? AND id {cmp_op} ?))
                ORDER BY {self._node_order_col} {order_dir}, id {order_dir}
                LIMIT 1
                """,
                (work_id, order_val, order_val, nid),
            ).fetchone()
            if nb is not None:
                nb_text = _format_chunk_text(
                    nb["node_type"], nb["node_number"], nb["node_heading"], nb["content_text"]
                )
                if nb_text:
                    if len(nb_text) > 4000:
                        nb_text = nb_text[:3986].rstrip() + "...[truncated]"
                    neighbors.append(
                        {"node_id": int(nb["node_id"]), "position": pos, "text": nb_text}
                    )

        payload: dict[str, Any] = {
            "node_id": nid,
            "work_id": work_id,
            "work_title": str(row["work_title"] or ""),
            "text": text,
        }
        if neighbors:
            payload["neighbors"] = neighbors

        if _json_byte_len(payload) > MAX_JSON_BYTES:
            if "neighbors" in payload:
                while payload["neighbors"] and _json_byte_len(payload) > MAX_JSON_BYTES:
                    payload["neighbors"].pop()
                if not payload["neighbors"]:
                    payload.pop("neighbors", None)
            if _json_byte_len(payload) > MAX_JSON_BYTES:
                overhead = _json_byte_len({**payload, "text": ""})
                payload["text"] = _truncate_utf8(
                    payload["text"], max(512, MAX_JSON_BYTES - overhead - 64)
                )
                while _json_byte_len(payload) > MAX_JSON_BYTES:
                    payload["text"] = payload["text"][:-256]
        return payload


def create_vanilla_bm25_server(
    db_path: str | Path | None = None,
    *,
    mirror: VanillaBM25Mirror | None = None,
) -> Any:
    """Create a FastMCP server exposing ONLY bm25_search and get_chunk."""
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError

    try:
        from fastmcp.tools import ToolResult
    except ImportError:
        from fastmcp.tools.tool import ToolResult
    from mcp.types import TextContent
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    if mirror is None:
        default_db = Path(__file__).resolve().parents[1] / "data" / "retrieval_snapshot.sqlite"
        resolved = db_path or os.environ.get("PASAL_SNAPSHOT_PATH", str(default_db))
        mirror = VanillaBM25Mirror(resolved)

    mcp = FastMCP(name="vanilla-bm25-mcp", instructions=SERVER_INSTRUCTIONS)

    def _wire_result(payload: dict[str, Any]) -> ToolResult:
        serialized = _serialize_json(payload)
        if "error" in payload:
            raise ToolError(serialized)
        return ToolResult(
            content=[TextContent(type="text", text=serialized)],
            structured_content=None,
        )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(mirror.health_info())

    ro_annotations = {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }

    @mcp.tool(output_schema=None, annotations=ro_annotations)
    def bm25_search(
        query: Annotated[str, Field(description="Keyword query to search raw legal text chunks.")],
        top_k: Annotated[int, Field(description="Maximum chunks to return (1-20, default 5).")] = 5,
    ) -> Any:
        """Plain BM25 keyword search over raw document chunks and titles."""
        return _wire_result(mirror.bm25_search(query=query, top_k=top_k))

    @mcp.tool(output_schema=None, annotations=ro_annotations)
    def get_chunk(
        node_id: Annotated[int, Field(description="Chunk node_id returned by bm25_search.")],
    ) -> Any:
        """Fetch raw text of a single chunk (and up to 2 adjacent neighbor chunks)."""
        return _wire_result(mirror.get_chunk(node_id=node_id))

    return mcp


def main() -> None:
    host = os.environ.get("MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("MCP_PORT", "8791"))
    mcp = create_vanilla_bm25_server()
    mcp.run(transport="streamable-http", host=host, port=port, path="/mcp")


if __name__ == "__main__":
    main()
