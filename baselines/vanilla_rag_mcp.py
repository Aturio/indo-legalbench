"""Vanilla Corpus RAG FastMCP server over a physically stripped SQLite DB.

Strips all Pasal.id graph, status, consolidation, alias, and court-effect tables/columns via
``build_stripped_rag_db()``, leaving ONLY ``rag_works``, ``rag_nodes``, ``rag_works_fts``,
and ``rag_nodes_fts`` (plus SQLite's internal FTS5 shadow tables).

Exposes 3 read-only RAG tools + ``GET /health``:
  1. ``search_documents(query, top_k=10)``
  2. ``search_in_document(work_id, query, top_k=10)``
  3. ``read_document_chunk(work_id, offset_chars=0, max_chars=20000)``
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Self
from urllib.parse import quote

from pydantic import Field

from ilb.citations import (
    CitationNormalizationError,
    extract_composite_token,
    format_citation,
    int_to_roman,
    is_valid_roman,
    normalize_citation,
    normalize_perkara_number,
    strip_leading_zeros_number,
)

MAX_JSON_BYTES = 26 * 1024
SEARCH_IN_DOC_MAX_JSON_BYTES = 24 * 1024
WINDOW_DEFAULT_MAX_CHARS = WINDOW_HARD_MAX_CHARS = 20_000
SNIPPET_MAX_CHARS, MAX_TOP_K, BULK_BATCH_SIZE = 450, 30, 50_000
NODE_ASSEMBLE_MAX_CHARS, NODE_ASSEMBLE_MAX_CHILDREN = 6_000, 60

REQUIRED_TABLES = frozenset({"rag_works", "rag_nodes", "rag_works_fts", "rag_nodes_fts"})
ALLOWED_WORK_COLS = frozenset(
    {"work_id", "regulation_type_code", "number", "year", "title_id", "tentang", "total_chars"}
)
ALLOWED_NODE_COLS = frozenset(
    {"id", "work_id", "node_type", "number", "heading", "sort_order", "content_text"}
)
FORBIDDEN_TABLES = frozenset(
    {
        "work_relationships", "consolidation_versions", "court_decision_meta",
        "court_decision_affected_pasal", "court_decision_citations", "work_status_reviews",
        "work_aliases", "works", "document_nodes", "document_appendices", "work_source_documents",
    }
)
FORBIDDEN_RAG_WORK_COLS = frozenset(
    {"derived_status", "raw_status", "status", "status_certain", "status_note", "status_reason", "frbr_uri"}
)
_FTS_SHADOW_SUFFIXES = ("_data", "_idx", "_content", "_docsize", "_config")
_WORK_COLS_SQL = "work_id, regulation_type_code, number, year, title_id, tentang, total_chars"
_NODE_COLS_SQL = "id, work_id, node_type, number, heading, sort_order, content_text"

SERVER_INSTRUCTIONS = (
    "Vanilla same-corpus RAG search over a physically stripped SQLite index of Indonesian "
    "legislation and court decisions (no citation graph, status annotations, or court-metadata "
    "tables). Tools: search_documents(query, top_k=10), search_in_document(work_id, query, "
    "top_k=10), and read_document_chunk(work_id, offset_chars=0, max_chars=20000)."
)

REG_TYPE_ALIASES: dict[str, str] = {
    "UU": "UU Undang-Undang", "PP": "PP Peraturan Pemerintah",
    "PERPRES": "PERPRES Peraturan Presiden",
    "PERPPU": "PERPPU Peraturan Pemerintah Pengganti Undang-Undang",
    "PUTUSAN_MK": "PUTUSAN_MK Putusan MK Mahkamah Konstitusi",
    "PMK": "PMK Peraturan Menteri Keuangan", "POJK": "POJK Peraturan Otoritas Jasa Keuangan",
    "PBI": "PBI Peraturan Bank Indonesia", "PERMA": "PERMA Peraturan Mahkamah Agung",
    "PERATURAN_MK": "PERATURAN_MK Peraturan MK Peraturan Mahkamah Konstitusi",
    "SE": "SE Surat Edaran", "UUDRT": "UUDRT UU Darurat Undang-Undang Darurat",
    "PENPRES": "PENPRES Penetapan Presiden", "TAP_MPR": "TAP_MPR TAP MPR Ketetapan MPR",
    "UUD": "UUD Undang-Undang Dasar UUD 1945", "PUTUSAN_MA": "PUTUSAN_MA Putusan MA Mahkamah Agung",
}
_STOPWORDS = frozenset(
    {
        "yang", "dan", "atau", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan", "oleh",
        "tentang", "nomor", "no", "tahun", "thn", "atas", "terhadap", "sebagai", "ini", "itu",
        "adalah", "akan", "dapat", "tidak",
    }
)
_STRUCTURAL_BOUNDARIES = frozenset(
    {"pasal", "bab", "bagian", "paragraf", "buku", "penjelasan", "penjelasan_pasal", "penjelasan_umum", "penutup", "lampiran"}
)
_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")
_AGENCY_CODES: tuple[str, ...] = ("PMK", "POJK", "PBI", "PERMA", "SE")
_SE_MID_RE = re.compile(r"\bSE\b|SE(?:OJK|MA|BI|MK)", re.I)
_DOCKET_SPAN_RE = re.compile(r"\b\d+(?:\s*[-/]\s*[0-9A-Za-z.]+)+\s*[-/]\s*\d{4}\b")
_CITE_ANCHOR_RE = re.compile(
    r"(?:(?:nomor|no\.?)\s*)?(?:\d+[A-Za-z]?|[IVXLCDM]{1,7})\s*(?:tahun|thn\.?|/)\s*\d{4}\b",
    re.I,
)
_PASAL_RE = re.compile(r"\bpasal\s+0*(\d+[A-Za-z]{0,2}|[IVXLCDM]+)(?:\s+ayat\s*\(?\s*0*(\d+[A-Za-z]{0,2})\s*\)?)?\b", re.I)
_AYAT_RE = re.compile(r"\bayat\s*\(?\s*0*(\d+[A-Za-z]{0,2})\s*\)?\b", re.I)
_BAB_RE = re.compile(r"\bbab\s+([0-9]+|[IVXLCDM]+)\b", re.I)
_PENJ_PASAL_RE = re.compile(r"\bpenjelasan\s+pasal\s+0*(\d+[A-Za-z]{0,2}|[IVXLCDM]+)\b", re.I)
_PENJ_RE = re.compile(r"\bpenjelasan\b", re.I)


class RagDbState(StrEnum):
    """Explicit lifecycle state for the stripped read-only RAG SQLite handle."""

    CLOSED = "closed"
    OPEN_VERIFIED = "open_verified"


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = "...[truncated]"
    budget = max(0, max_bytes - len(suffix))
    if budget == 0:
        return raw[:max_bytes].decode("utf-8", errors="ignore")
    return raw[:budget].decode("utf-8", errors="ignore").rstrip() + suffix


def _make_snippet(text: str, tokens: Sequence[str], max_chars: int = SNIPPET_MAX_CHARS) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean
    low = clean.casefold()
    pos = min((i for t in tokens if len(t) >= 2 and (i := low.find(t.casefold())) != -1), default=-1)
    if pos <= 40:
        return clean[: max(0, max_chars - 3)].rstrip() + "..."
    window = max(0, max_chars - 6)
    start = max(0, pos - window // 3)
    if start + window >= len(clean):
        return "..." + clean[max(0, len(clean) - max(0, max_chars - 3)) :].lstrip()
    return f"...{clean[start : start + window].rstrip()}..."[:max_chars]


@dataclass(frozen=True)
class BoundedPayload:
    """Single JSON byte-budget trimmer for tool responses."""

    max_bytes: int = MAX_JSON_BYTES

    @staticmethod
    def serialize(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def byte_len(cls, payload: dict[str, Any]) -> int:
        return len(cls.serialize(payload).encode("utf-8"))

    def trim(
        self, payload: dict[str, Any], *, text_field: str = "snippet", snippet_tokens: Sequence[str] = ()
    ) -> dict[str, Any]:
        results = payload.get("results")
        if not isinstance(results, list) or not results:
            return payload
        out = {**payload, "results": list(results)}
        while len(out["results"]) > 1 and self.byte_len(out) > self.max_bytes:
            out["results"].pop()
        if self.byte_len(out) <= self.max_bytes:
            return out
        first = dict(out["results"][0])
        out["results"] = [first]
        if text_field in first:
            original = str(first[text_field])
            empty = {**first, text_field: ""}
            has_paired_snippet = text_field == "text" and "snippet" in empty
            if has_paired_snippet:
                empty["snippet"] = ""
            reserve = (SNIPPET_MAX_CHARS + 64) if has_paired_snippet else 64
            budget = max(0, self.max_bytes - self.byte_len({**out, "results": [empty]}) - reserve)
            while True:
                trimmed = _truncate_utf8(original, budget)
                first[text_field] = trimmed
                if has_paired_snippet:
                    first["snippet"] = _make_snippet(trimmed, snippet_tokens, min(SNIPPET_MAX_CHARS, max(0, budget // 2)))
                if self.byte_len(out) <= self.max_bytes or budget == 0:
                    break
                budget = max(0, budget - max(32, budget // 4))
        if self.byte_len(out) > self.max_bytes and "snippet" in first:
            first["snippet"] = _truncate_utf8(str(first["snippet"]), max(0, self.max_bytes // 4))
        return out


# ---------------------------------------------------------------------------
# Thin citation/docket adapters delegating normalization to ilb.citations
# ---------------------------------------------------------------------------


def _normalize_mk_number(number: str | None) -> str | None:
    if not number:
        return None
    raw = str(number).strip()
    if not raw:
        return None
    try:
        return normalize_perkara_number(raw)[0]
    except CitationNormalizationError:
        pass
    formatted = format_citation("PUTUSAN_MK", raw, None)
    if not formatted.startswith("Putusan MK "):
        return None
    try:
        return normalize_perkara_number(formatted)[0]
    except CitationNormalizationError:
        return None


def _parse_mk_docket(raw: str) -> tuple[str, str, str, int] | None:
    canon = _normalize_mk_number(raw)
    if not canon:
        return None
    num, lane, yr_s = canon.split("/")
    if "-" not in lane:
        return None
    kind, roman = lane.rsplit("-", 1)
    return (num, kind, roman, int(yr_s))


def _extract_agency_match(number: str | None, reg_code: str | None = None) -> tuple[str, str] | None:
    if not number:
        return None
    raw = str(number).strip()
    if not raw:
        return None
    codes = (reg_code.upper(),) if reg_code and reg_code.upper() in _AGENCY_CODES else _AGENCY_CODES
    for rc in codes:
        prefix = f"{format_citation(rc, None, None)} "
        formatted = format_citation(rc, raw, None)
        if not formatted.startswith(prefix):
            continue
        ag = formatted[len(prefix) :]
        parts = ag.split("/")
        if len(parts) < 3 or not parts[0][:1].isdigit() or not (len(parts[-1]) == 4 and parts[-1].isdigit()):
            continue
        if rc == "PERMA":
            if parts[-2].upper() == "PERMA":
                return (rc, ag)
            continue
        if extract_composite_token(rc, ag) is None:
            continue
        if rc == "SE" and not _SE_MID_RE.search(parts[-2]):
            continue
        if rc == "PBI":
            try:
                cit = normalize_citation(ag)
                if cit.instrument_type == "PBI":
                    return (rc, f"{cit.number}/PBI/{cit.year}")
            except CitationNormalizationError:
                continue
        return (rc, ag)
    return None


def _normalize_agency_number(number: str | None, reg_code: str | None = None) -> str | None:
    match = _extract_agency_match(number, reg_code)
    return match[1] if match else None


def _find_statute_spans(raw: str) -> list[tuple[int, int, tuple[str, str, int]]]:
    spans: list[tuple[int, int, tuple[str, str, int]]] = []
    prev_end = 0
    for m in _CITE_ANCHOR_RE.finditer(raw):
        if m.start() < prev_end:
            continue
        word_starts = [wm.start() for wm in _TOKEN_RE.finditer(raw, prev_end, m.start())][-10:]
        for ws in word_starts:
            tok = _TOKEN_RE.match(raw, ws)
            if tok and tok.group(0).casefold() in _STOPWORDS:
                continue
            cand = re.sub(r"\bthn\.?\s*(?=\d)", "tahun ", raw[ws : m.end()], flags=re.I)
            try:
                cit = normalize_citation(cand)
            except CitationNormalizationError:
                continue
            if cit.section_scope == "body" and cit.provision_path is None:
                spans.append((ws, m.end(), (cit.instrument_type, cit.number.lower(), cit.year)))
                prev_end = m.end()
                break
    return spans


def _format_node_text(nt: str | None, num: str | None, head: str | None, body: str | None) -> str:
    h, n, t, b = (head or "").strip(), (num or "").strip(), (nt or "").strip(), (body or "").strip()
    label = h or (f"({n})" if n and t.lower() == "ayat" else (f"{t.replace('_', ' ').capitalize()} {n}" if n and t and t.lower() not in ("content", "preamble", "text") else n))
    return "\n".join(p for p in (label, b) if p)


def _norm_num(val: str | None) -> str:
    return strip_leading_zeros_number(val or "").lower()


def _norm_bab(val: str | None) -> str:
    s = str(val or "").strip().upper()
    if s.isdigit():
        return strip_leading_zeros_number(s)
    if not is_valid_roman(s):
        return s
    return next((str(n) for n in range(1, 4000) if int_to_roman(n) == s), s)


def _fts_quote(tokens: Sequence[str]) -> list[str]:
    return [f'"{t}"' for t in tokens if t]


def _table_cols(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}


@dataclass(frozen=True)
class ParsedQuery:
    raw: str
    tokens: list[str]
    content_tokens: list[str]
    mk_docket: tuple[str, str, str, int] | None = None
    agency_docket: tuple[str, str, str, int] | None = None
    statute_cite: tuple[str, str, int] | None = None
    pasal: str | None = None
    ayat: str | None = None
    bab: str | None = None
    penjelasan_pasal: str | None = None
    wants_penjelasan: bool = False


def _parse_query(raw_query: str) -> ParsedQuery:
    raw = str(raw_query or "").strip()
    tokens = _TOKEN_RE.findall(raw)
    content = [t for t in tokens if t.casefold() not in _STOPWORDS and len(t) >= 2] or list(tokens)
    mk_docket = agency_docket = statute_cite = None
    if mk := _parse_mk_docket(raw):
        mk_docket = mk
    else:
        for dm in _DOCKET_SPAN_RE.finditer(raw):
            if ag := _extract_agency_match(dm.group(0)):
                rc, target = ag
                agency_docket = (rc, target, target.split("/")[0], int(target.rsplit("/", 1)[1]))
                break
    if mk_docket is None and agency_docket is None and (spans := _find_statute_spans(raw)):
        statute_cite = spans[0][2]
    penj_p = _norm_num(m.group(1)) if (m := _PENJ_PASAL_RE.search(raw)) else None
    pasal = ayat = None
    if m := _PASAL_RE.search(raw):
        pasal, ayat = _norm_num(m.group(1)), _norm_num(m.group(2)) if m.group(2) else None
    elif m := _AYAT_RE.search(raw):
        ayat = _norm_num(m.group(1))
    bab = _norm_bab(m.group(1)) if (m := _BAB_RE.search(raw)) else None
    return ParsedQuery(raw, tokens, content, mk_docket, agency_docket, statute_cite, pasal, ayat, bab, penj_p, bool(penj_p or _PENJ_RE.search(raw)))


def _strip_doc_cite(raw_query: str) -> str:
    cleaned = _DOCKET_SPAN_RE.sub(
        lambda m: " " if (_normalize_mk_number(m.group(0)) or _extract_agency_match(m.group(0))) else m.group(0),
        raw_query,
    )
    for start, end, _cite in reversed(_find_statute_spans(cleaned)):
        cleaned = f"{cleaned[:start]} {cleaned[end:]}"
    return re.sub(r"\s+", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# Physically Stripped SQLite Builder
# ---------------------------------------------------------------------------


def build_stripped_rag_db(
    src_snapshot_path: str | Path,
    dst_path: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build a physically stripped SQLite RAG DB from ``retrieval_snapshot.sqlite``."""
    src_path, out_path = Path(src_snapshot_path).resolve(), Path(dst_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Retrieval DB not found: {src_path}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output RAG DB already exists: {out_path} (pass overwrite=True)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    tmp_path.unlink(missing_ok=True)

    t0 = time.perf_counter()
    src_conn = sqlite3.connect(f"file:{quote(str(src_path))}?mode=ro&immutable=1", uri=True)
    dst_conn = sqlite3.connect(str(tmp_path))
    try:
        wc, nc = _table_cols(src_conn, "works"), _table_cols(src_conn, "document_nodes")
        w_pk = "work_id" if "work_id" in wc else "id"
        w_title = "title_id" if "title_id" in wc else "title"
        w_tentang = "tentang" if "tentang" in wc else ("about" if "about" in wc else "''")
        n_num = "number" if "number" in nc else "node_number"
        n_head = "heading" if "heading" in nc else "label"
        n_order = "sort_order" if "sort_order" in nc else "order_index"
        del_where = "WHERE COALESCE(is_deleted, 0) = 0" if "is_deleted" in nc else ""

        dst_conn.executescript(
            """
            PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA locking_mode = EXCLUSIVE;
            PRAGMA temp_store = MEMORY; PRAGMA cache_size = -131072;
            CREATE TABLE rag_works (
                work_id INTEGER PRIMARY KEY, regulation_type_code TEXT, number TEXT,
                year INTEGER, title_id TEXT, tentang TEXT, total_chars INTEGER
            );
            CREATE TABLE rag_nodes (
                id INTEGER PRIMARY KEY, work_id INTEGER, node_type TEXT,
                number TEXT, heading TEXT, sort_order INTEGER, content_text TEXT
            );
            CREATE VIRTUAL TABLE rag_works_fts USING fts5(
                work_id UNINDEXED, reg_type_aliases, number, year, citation, title_id, tentang,
                tokenize='unicode61 remove_diacritics 2'
            );
            CREATE VIRTUAL TABLE rag_nodes_fts USING fts5(
                work_id UNINDEXED, doc_meta, node_header, content_text,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )

        work_meta: dict[int, str] = {}
        works_raw, works_fts = [], []
        for r in src_conn.execute(f"SELECT {w_pk}, regulation_type_code, number, year, {w_title}, {w_tentang} FROM works ORDER BY {w_pk} ASC"):
            wid, reg_code, num = int(r[0]), (str(r[1]).strip() if r[1] is not None else ""), (str(r[2]).strip() if r[2] is not None else "")
            try:
                yr = int(r[3]) if r[3] is not None else None
            except (TypeError, ValueError):
                yr = None
            title_id, tentang = (str(r[4]) if r[4] is not None else ""), (str(r[5]) if r[5] is not None else "")
            aliases = REG_TYPE_ALIASES.get(reg_code.upper(), reg_code.upper()) if reg_code else ""
            citation = format_citation(reg_code, num, yr)
            yr_s = str(yr) if yr is not None else ""
            work_meta[wid] = " ".join(p for p in (aliases, num, yr_s, citation) if p)
            works_raw.append((wid, reg_code, num, yr, title_id, tentang))
            works_fts.append((wid, aliases, num, yr_s, citation, title_id, tentang))

        dst_conn.execute("BEGIN")
        totals: dict[int, int] = {}
        nodes_b, fts_b, nodes_count = [], [], 0

        def _flush() -> None:
            if not nodes_b:
                return
            dst_conn.executemany("INSERT INTO rag_nodes (id, work_id, node_type, number, heading, sort_order, content_text) VALUES (?,?,?,?,?,?,?)", nodes_b)
            dst_conn.executemany("INSERT INTO rag_nodes_fts (rowid, work_id, doc_meta, node_header, content_text) VALUES (?,?,?,?,?)", fts_b)
            nodes_b.clear()
            fts_b.clear()

        for r in src_conn.execute(f"SELECT id, work_id, node_type, {n_num}, {n_head}, {n_order}, content_text FROM document_nodes {del_where} ORDER BY work_id ASC, {n_order} ASC, id ASC"):
            nid, wid = int(r[0]), int(r[1])
            nt, num, head = (str(x) if x is not None else "" for x in (r[2], r[3], r[4]))
            sord, body = (int(r[5]) if r[5] is not None else 0), (str(r[6]) if r[6] is not None else "")
            nodes_b.append((nid, wid, nt, num, head, sord, body))
            fts_b.append((nid, wid, work_meta.get(wid, ""), " ".join(p for p in (nt.strip(), num.strip(), head.strip()) if p), body))
            if formatted := _format_node_text(nt, num, head, body):
                totals[wid] = (totals[wid] + 2 + len(formatted)) if wid in totals else len(formatted)
            nodes_count += 1
            if len(nodes_b) >= BULK_BATCH_SIZE:
                _flush()
        _flush()

        dst_conn.executemany("INSERT INTO rag_works (work_id, regulation_type_code, number, year, title_id, tentang, total_chars) VALUES (?,?,?,?,?,?,?)", [(w, rc, n, y, t, a, totals.get(w, 0)) for w, rc, n, y, t, a in works_raw])
        dst_conn.executemany("INSERT INTO rag_works_fts (work_id, reg_type_aliases, number, year, citation, title_id, tentang) VALUES (?,?,?,?,?,?,?)", works_fts)
        dst_conn.execute("CREATE INDEX idx_rag_nodes_work_order ON rag_nodes(work_id, sort_order, id)")
        dst_conn.commit()
        dst_conn.execute("PRAGMA locking_mode = NORMAL")
        dst_conn.execute("PRAGMA journal_mode = DELETE")
        dst_conn.close()
        src_conn.close()
        os.replace(tmp_path, out_path)
    except Exception:
        with contextlib.suppress(Exception):
            dst_conn.close()
        with contextlib.suppress(Exception):
            src_conn.close()
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return {"out_rag_db_path": str(out_path), "works_count": len(works_raw), "nodes_count": nodes_count, "elapsed_seconds": round(time.perf_counter() - t0, 3)}


# ---------------------------------------------------------------------------
# Vanilla Corpus RAG Mirror
# ---------------------------------------------------------------------------


class VanillaRagMirror:
    """Thread-safe, immutable read-only Vanilla Corpus RAG over a stripped SQLite DB."""

    def __init__(self, snapshot_path: str | Path) -> None:
        self.db_path = Path(snapshot_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"Stripped RAG DB not found: {self.db_path}")
        self._uri = f"file:{quote(str(self.db_path))}?mode=ro&immutable=1"
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._doc_trimmer = BoundedPayload(MAX_JSON_BYTES)
        self._in_doc_trimmer = BoundedPayload(SEARCH_IN_DOC_MAX_JSON_BYTES)
        self.state = RagDbState.CLOSED
        try:
            self.verify_isolation(self._open_conn())
            self.state = RagDbState.OPEN_VERIFIED
        except Exception:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _open_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            with self._conn_lock:
                self._conns.append(conn)
        return conn

    def _get_conn(self) -> sqlite3.Connection:
        if self.state is not RagDbState.OPEN_VERIFIED:
            raise RuntimeError(f"VanillaRagMirror is not open (state={self.state.value})")
        return self._open_conn()

    def verify_isolation(self, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        """Verify required tables exist and zero forbidden tables or columns are present."""
        c = conn or self._get_conn()
        all_tables = {str(r[0]) for r in c.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view')").fetchall()}
        if overlap := FORBIDDEN_TABLES & all_tables:
            raise ValueError(f"Forbidden tables found in stripped RAG DB: {sorted(overlap)}")
        if missing := REQUIRED_TABLES - all_tables:
            raise ValueError(f"Stripped RAG DB missing required tables: {sorted(missing)}")
        allowed_shadow = {f"{t}{sfx}" for t in ("rag_works_fts", "rag_nodes_fts") for sfx in _FTS_SHADOW_SUFFIXES}
        if extras := all_tables - REQUIRED_TABLES - allowed_shadow:
            raise ValueError(f"Unexpected tables in stripped RAG DB: {sorted(extras)}")
        work_cols, node_cols = _table_cols(c, "rag_works"), _table_cols(c, "rag_nodes")
        if bad_cols := FORBIDDEN_RAG_WORK_COLS & work_cols:
            raise ValueError(f"Forbidden rag_works columns present: {sorted(bad_cols)}")
        if work_cols != ALLOWED_WORK_COLS:
            raise ValueError(f"Unexpected rag_works schema: {sorted(work_cols)}")
        if node_cols != ALLOWED_NODE_COLS:
            raise ValueError(f"Unexpected rag_nodes schema: {sorted(node_cols)}")
        return {"ok": True, "tables": sorted(REQUIRED_TABLES), "work_columns": sorted(work_cols), "node_columns": sorted(node_cols)}

    def close(self) -> None:
        with self._conn_lock:
            conns, self._conns = list(self._conns), []
        for c in conns:
            with contextlib.suppress(sqlite3.Error):
                c.close()
        if hasattr(self._local, "conn"):
            self._local.conn = None
        self.state = RagDbState.CLOSED

    def health_info(self) -> dict[str, Any]:
        c = self._get_conn()
        return {
            "status": "ok", "state": self.state.value, "mode": "vanilla_rag_ro_immutable",
            "works_count": int(c.execute("SELECT COUNT(*) FROM rag_works").fetchone()[0]),
            "nodes_count": int(c.execute("SELECT COUNT(*) FROM rag_nodes").fetchone()[0]),
            "snapshot": self.db_path.name,
        }

    def _works_fts_rows(self, conn: sqlite3.Connection, match_expr: str, limit: int) -> list[sqlite3.Row]:
        with contextlib.suppress(sqlite3.OperationalError):
            return conn.execute(
                "SELECT w.work_id, w.regulation_type_code, w.number, w.year, w.title_id, w.tentang, w.total_chars, "
                "bm25(rag_works_fts, 0.0, 1.5, 4.0, 3.0, 6.0, 2.5, 2.0) AS rank "
                "FROM rag_works_fts JOIN rag_works w ON w.work_id = rag_works_fts.work_id "
                "WHERE rag_works_fts MATCH ? ORDER BY rank ASC LIMIT ?",
                (match_expr, limit),
            ).fetchall()
        return []

    def _nodes_fts_rows(self, conn: sqlite3.Connection, match_expr: str, limit: int, work_id: int | None = None) -> list[sqlite3.Row]:
        where_wid = " AND rag_nodes_fts.work_id = ?" if work_id is not None else ""
        params: tuple[Any, ...] = (match_expr, work_id, limit) if work_id is not None else (match_expr, limit)
        with contextlib.suppress(sqlite3.OperationalError):
            return conn.execute(
                "SELECT rn.id, rn.work_id, rn.node_type, rn.number, rn.heading, rn.sort_order, rn.content_text, "
                "bm25(rag_nodes_fts, 0.0, 1.5, 2.0, 1.0) AS rank "
                f"FROM rag_nodes_fts JOIN rag_nodes rn ON rn.id = rag_nodes_fts.rowid WHERE rag_nodes_fts MATCH ?{where_wid} "
                "ORDER BY rank ASC LIMIT ?",
                params,
            ).fetchall()
        return []

    def _match_exact_citations(self, conn: sqlite3.Connection, pq: ParsedQuery) -> list[tuple[float, dict[str, Any]]]:
        scored: list[tuple[float, dict[str, Any]]] = []
        def _score_mk(rows: Sequence[sqlite3.Row]) -> None:
            for r in rows:
                title = str(r["title_id"] or "")
                sc = (
                    1000.0 if _normalize_mk_number(r["number"]) == target
                    else (950.0 if own_re.search(title)
                          else (550.0 if str(r["regulation_type_code"] or "").upper() == "PUTUSAN_MK" and any_re.search(title) else 0.0))
                )
                if sc:
                    scored.append((sc, dict(r)))

        if pq.mk_docket is not None:
            num, kind, roman, yr = pq.mk_docket
            target = f"{num}/{kind}-{roman}/{yr}"
            own_re = re.compile(rf"^\s*putusan(?:\s+sela)?(?:\s+mk|\s+mahkamah\s+konstitusi)?\s+(?:nomor|no\.?)\s*0*{re.escape(num)}\s*[/-]\s*{re.escape(kind)}\s*[-/]\s*{re.escape(roman)}\s*[/-]\s*{yr}\b", re.I)
            any_re = re.compile(rf"\b0*{re.escape(num)}\s*[/-]\s*{re.escape(kind)}\s*[-/]\s*{re.escape(roman)}\s*[/-]\s*{yr}\b", re.I)
            _score_mk(conn.execute(f"SELECT {_WORK_COLS_SQL} FROM rag_works WHERE regulation_type_code = 'PUTUSAN_MK' AND year = ?", (yr,)).fetchall())
            if not scored:
                _score_mk(self._works_fts_rows(conn, " ".join(_fts_quote(_TOKEN_RE.findall(target)[:8])), 30))
        elif pq.agency_docket is not None:
            rc, target, lead, yr = pq.agency_docket
            pat = re.escape(target).replace(r"/", r"\s*[/\-]\s*")
            doc_re, own_re = re.compile(rf"\b0*{pat}\b", re.I), re.compile(rf"(?:nomor|no\.?)\s*0*{pat}\b", re.I)
            for r in conn.execute(f"SELECT {_WORK_COLS_SQL} FROM rag_works WHERE regulation_type_code = ? AND year = ?", (rc, yr)):
                raw_n, title = str(r["number"] or "").strip(), str(r["title_id"] or "")
                sc = 1000.0 if _normalize_agency_number(raw_n, rc) == target else (900.0 if own_re.search(title) else (800.0 if _norm_num(raw_n) == _norm_num(lead) and not re.search(r"[a-z]", raw_n, re.I) else (450.0 if doc_re.search(title) else 0.0)))
                if sc:
                    scored.append((sc, dict(r)))
            if not scored:
                for r in self._works_fts_rows(conn, " ".join(_fts_quote(_TOKEN_RE.findall(target)[:8])), 30):
                    title = str(r["title_id"] or "")
                    sc = 1000.0 if _normalize_agency_number(r["number"], rc) == target else (880.0 if own_re.search(title) else (400.0 if doc_re.search(title) else 0.0))
                    if sc:
                        scored.append((sc, dict(r)))
        elif pq.statute_cite is not None:
            rc, num_k, yr = pq.statute_cite
            for r in conn.execute(f"SELECT {_WORK_COLS_SQL} FROM rag_works WHERE regulation_type_code = ? AND year = ?", (rc, yr)):
                if _norm_num(r["number"]) == num_k:
                    scored.append((1000.0, dict(r)))
        best: dict[int, tuple[float, dict[str, Any]]] = {}
        for sc, row in scored:
            wid = int(row["work_id"])
            if wid not in best or sc > best[wid][0]:
                best[wid] = (sc, row)
        return sorted(best.values(), key=lambda p: (-p[0], int(p[1]["work_id"])))

    def _group_node_hits(self, rows: Sequence[sqlite3.Row]) -> list[tuple[float, int, str]]:
        best_rk, counts, previews = {}, {}, {}
        for r in rows:
            wid, rk = int(r["work_id"]), float(r["rank"])
            counts[wid] = counts.get(wid, 0) + 1
            if wid not in best_rk or rk < best_rk[wid]:
                best_rk[wid], previews[wid] = rk, _format_node_text(r["node_type"], r["number"], r["heading"], r["content_text"])
        return sorted(((rk - 0.15 * math.log1p(counts[w] - 1), w, previews[w]) for w, rk in best_rk.items()), key=lambda x: x[0])

    def _assemble_node(self, conn: sqlite3.Connection, row: sqlite3.Row | dict[str, Any], *, max_chars: int = NODE_ASSEMBLE_MAX_CHARS) -> str:
        base = _format_node_text(row["node_type"], row["number"], row["heading"], row["content_text"])
        nt_low = str(row["node_type"] or "").strip().lower()
        if nt_low not in ("pasal", "bab", "bagian", "paragraf"):
            return base[:max_chars]
        stops = _STRUCTURAL_BOUNDARIES if nt_low == "pasal" else {"bab", "buku", "penjelasan", "penjelasan_umum", "penutup", "lampiran"}
        after = conn.execute("SELECT id, node_type, number, heading, sort_order, content_text FROM rag_nodes WHERE work_id = ? AND (sort_order > ? OR (sort_order = ? AND id > ?)) ORDER BY sort_order ASC, id ASC LIMIT ?", (int(row["work_id"]), int(row["sort_order"] or 0), int(row["sort_order"] or 0), int(row["id"]), NODE_ASSEMBLE_MAX_CHILDREN)).fetchall()
        parts, total = ([base] if base else []), len(base)
        for ch in after:
            cnt = str(ch["node_type"] or "").strip().lower()
            if cnt in stops or (nt_low == "bagian" and cnt == "bagian") or (nt_low == "paragraf" and cnt in ("paragraf", "bagian")):
                break
            if not (ct := _format_node_text(ch["node_type"], ch["number"], ch["heading"], ch["content_text"])):
                continue
            if total + 1 + len(ct) > max_chars:
                if (rem := max_chars - total - 1) > 40:
                    parts.append(ct[:rem].rstrip() + "...")
                break
            parts.append(ct)
            total += 1 + len(ct)
        return "\n".join(parts)

    def _find_ayat(self, conn: sqlite3.Connection, pasal: sqlite3.Row | dict[str, Any], ayat_k: str) -> sqlite3.Row | None:
        for ch in conn.execute("SELECT id, work_id, node_type, number, heading, sort_order, content_text FROM rag_nodes WHERE work_id = ? AND (sort_order > ? OR (sort_order = ? AND id > ?)) ORDER BY sort_order ASC, id ASC LIMIT 40", (int(pasal["work_id"]), int(pasal["sort_order"] or 0), int(pasal["sort_order"] or 0), int(pasal["id"]))):
            cnt = str(ch["node_type"] or "").strip().lower()
            if cnt in _STRUCTURAL_BOUNDARIES:
                break
            if cnt == "ayat" and _norm_num(ch["number"]) == ayat_k:
                return ch
        return None

    def _provision_snippet(self, conn: sqlite3.Connection, work_id: int, pq: ParsedQuery) -> str | None:
        if not pq.pasal:
            return None
        target = next((r for r in conn.execute("SELECT id, work_id, node_type, number, heading, sort_order, content_text FROM rag_nodes WHERE work_id = ? AND LOWER(node_type) = 'pasal' ORDER BY sort_order ASC, id ASC", (work_id,)) if _norm_num(r["number"]) == pq.pasal), None)
        if target is None:
            return None
        if pq.ayat and (ar := self._find_ayat(conn, target, pq.ayat)) is not None:
            return f"Pasal {target['number']} ayat ({ar['number']}): " + _make_snippet(_format_node_text(ar["node_type"], ar["number"], ar["heading"], ar["content_text"]), pq.tokens, SNIPPET_MAX_CHARS - 30)
        return _make_snippet(self._assemble_node(conn, target, max_chars=1200), pq.tokens)

    def search_documents(self, query: str, top_k: int = 10) -> dict[str, Any]:
        """Search documents combining exact rag_works citation matching and FTS5 BM25."""
        k, pq, conn = max(1, min(MAX_TOP_K, int(top_k))), _parse_query(query), self._get_conn()
        if not pq.tokens:
            return {"query": pq.raw, "results": []}
        exact = self._match_exact_citations(conn, pq)
        exact_ids = {int(r["work_id"]) for _s, r in exact}
        and_e, cand_e, or_e = " ".join(_fts_quote(pq.tokens[:16])), " ".join(_fts_quote(pq.content_tokens[:12])), " OR ".join(_fts_quote(pq.content_tokens[:10]))
        fw, fc = max(k * 3, 25), max(k * 8, 60)
        w_and = [dict(r) for r in self._works_fts_rows(conn, and_e, fw)]
        n_and = self._group_node_hits(self._nodes_fts_rows(conn, and_e, fc))
        w_rel: list[dict[str, Any]] = []
        n_rel: list[tuple[float, int, str]] = []
        found = exact_ids | {int(r["work_id"]) for r in w_and} | {w for _r, w, _p in n_and}
        for expr in (cand_e if cand_e != and_e else "", or_e if len(pq.content_tokens) > 1 else ""):
            if len(found) >= k or not expr:
                continue
            wr = [dict(r) for r in self._works_fts_rows(conn, expr, fw)]
            nr = self._group_node_hits(self._nodes_fts_rows(conn, expr, fc))
            w_rel.extend(wr)
            n_rel.extend(nr)
            found |= {int(r["work_id"]) for r in wr} | {w for _r, w, _p in nr}

        rrf: dict[int, float] = {}
        rows_by_wid: dict[int, dict[str, Any]] = {}
        previews: dict[int, str] = {}
        for wt, lst in ((1.0, w_and), (0.65, w_rel)):
            for i, row in enumerate(lst, 1):
                w = int(row["work_id"])
                rrf[w] = rrf.get(w, 0.0) + wt / (60.0 + i)
                rows_by_wid.setdefault(w, row)
        for wt, lst in ((1.0, n_and), (0.6, n_rel)):
            for i, (_bm, w, prev) in enumerate(lst, 1):
                rrf[w] = rrf.get(w, 0.0) + wt / (60.0 + i)
                if prev and w not in previews:
                    previews[w] = prev
        ordered: list[int] = []
        for _s, row in exact:
            w = int(row["work_id"])
            rows_by_wid[w] = row
            if w not in ordered:
                ordered.append(w)
        ordered.extend(w for w in sorted(rrf, key=rrf.__getitem__, reverse=True) if w not in ordered)
        selected = ordered[:k]
        if missing := [w for w in selected if w not in rows_by_wid]:
            q_marks = ",".join("?" for _ in missing)
            for mr in conn.execute(f"SELECT {_WORK_COLS_SQL} FROM rag_works WHERE work_id IN ({q_marks})", missing):
                rows_by_wid[int(mr["work_id"])] = dict(mr)
        results = []
        for w in selected:
            if (row := rows_by_wid.get(w)) is None:
                continue
            snip = self._provision_snippet(conn, w, pq) if (w in exact_ids and pq.pasal) else None
            snip = snip or _make_snippet(previews.get(w) or str(row.get("tentang") or row.get("title_id") or ""), pq.content_tokens)
            results.append({"work_id": w, "regulation_type_code": str(row.get("regulation_type_code") or ""), "number": str(row.get("number") or ""), "year": row.get("year"), "title_id": str(row.get("title_id") or ""), "snippet": snip, "total_chars": int(row.get("total_chars") or 0)})
        return self._doc_trimmer.trim({"query": pq.raw, "results": results}, text_field="snippet", snippet_tokens=pq.content_tokens)

    def search_in_document(self, work_id: int, query: str, top_k: int = 10) -> dict[str, Any]:
        """Exact Pasal/ayat/BAB/Penjelasan lookup + FTS5 BM25 strictly filtered to work_id."""
        if isinstance(work_id, bool) or int(work_id) <= 0:
            return {"error": "invalid_work_id", "work_id": work_id}
        wid, k, conn = int(work_id), max(1, min(MAX_TOP_K, int(top_k))), self._get_conn()
        if conn.execute("SELECT 1 FROM rag_works WHERE work_id = ? LIMIT 1", (wid,)).fetchone() is None:
            return {"error": "document_not_found", "work_id": wid}
        pq = _parse_query(_strip_doc_cite(str(query or "")) or str(query or ""))
        if not pq.tokens:
            return {"work_id": wid, "results": []}
        boosted: list[tuple[float, dict[str, Any], str | None]] = []
        if pq.penjelasan_pasal:
            boosted.extend((1100.0, dict(r), None) for r in conn.execute(f"SELECT {_NODE_COLS_SQL} FROM rag_nodes WHERE work_id = ? AND LOWER(node_type) LIKE 'penjelasan%' ORDER BY sort_order ASC, id ASC", (wid,)) if _norm_num(r["number"]) == pq.penjelasan_pasal)
        if pq.pasal:
            for r in conn.execute(f"SELECT {_NODE_COLS_SQL} FROM rag_nodes WHERE work_id = ? AND LOWER(node_type) IN ('pasal', 'penjelasan_pasal') ORDER BY sort_order ASC, id ASC", (wid,)):
                if _norm_num(r["number"]) != pq.pasal:
                    continue
                if str(r["node_type"] or "").lower() == "pasal":
                    if pq.ayat and (ar := self._find_ayat(conn, r, pq.ayat)) is not None:
                        lbl, ab = f"Pasal {r['number']} ayat ({ar['number']})", str(ar["content_text"] or "").strip()
                        boosted.append((1050.0, dict(ar), f"{lbl}\n{ab}" if ab else lbl))
                    boosted.append((850.0 if pq.penjelasan_pasal else (950.0 if pq.ayat else 1000.0), dict(r), None))
                else:
                    boosted.append((800.0 if pq.wants_penjelasan else 700.0, dict(r), None))
        if pq.bab:
            boosted.extend((900.0, dict(r), None) for r in conn.execute(f"SELECT {_NODE_COLS_SQL} FROM rag_nodes WHERE work_id = ? AND LOWER(node_type) = 'bab' ORDER BY sort_order ASC, id ASC", (wid,)) if _norm_bab(r["number"]) == pq.bab)
        if pq.wants_penjelasan and not pq.penjelasan_pasal and not pq.pasal:
            boosted.extend((600.0 - i * 0.1, dict(r), None) for i, r in enumerate(conn.execute(f"SELECT {_NODE_COLS_SQL} FROM rag_nodes WHERE work_id = ? AND LOWER(node_type) LIKE 'penjelasan%' ORDER BY sort_order ASC, id ASC LIMIT ?", (wid, k))))

        fts_toks = [t for t in pq.content_tokens if t.casefold() not in {"pasal", "ayat", pq.pasal.casefold(), (pq.ayat or "").casefold()}] if pq.pasal else pq.content_tokens
        fts_hits: list[dict[str, Any]] = []
        exprs = (" ".join(_fts_quote(fts_toks[:12])), " OR ".join(_fts_quote(fts_toks[:8]))) if fts_toks else (() if boosted else (" ".join(_fts_quote(pq.tokens[:12])),))
        for expr in exprs:
            if expr and (rows := self._nodes_fts_rows(conn, expr, max(k * 2, 15), work_id=wid)):
                fts_hits = [dict(r) for r in rows]
                break

        seen: set[int] = set()
        ordered: list[tuple[dict[str, Any], str | None]] = []
        for _s, row, ov in sorted(boosted, key=lambda x: (-x[0], int(x[1]["sort_order"] or 0), int(x[1]["id"]))):
            if (nid := int(row["id"])) not in seen:
                seen.add(nid)
                ordered.append((row, ov))
        for row in fts_hits:
            if (nid := int(row["id"])) not in seen:
                seen.add(nid)
                ordered.append((row, None))
        per_cap = max(1_200, min(NODE_ASSEMBLE_MAX_CHARS, 14_000 // max(1, min(len(ordered), k, 4))))
        results = []
        for row, ov in ordered[:k]:
            text = ov[:per_cap] if ov is not None else self._assemble_node(conn, row, max_chars=per_cap)
            results.append({"node_id": int(row["id"]), "node_type": str(row["node_type"] or ""), "number": str(row["number"] or ""), "heading": str(row["heading"] or ""), "sort_order": int(row["sort_order"] or 0), "snippet": _make_snippet(text, pq.tokens), "text": text})
        return self._in_doc_trimmer.trim({"work_id": wid, "results": results}, text_field="text", snippet_tokens=pq.tokens)

    def read_document_chunk(self, work_id: int, offset_chars: int = 0, max_chars: int = WINDOW_DEFAULT_MAX_CHARS) -> dict[str, Any]:
        """Read an ordered character chunk of one document (matching window contract)."""
        if isinstance(work_id, bool) or int(work_id) <= 0:
            return {"error": "invalid_work_id", "work_id": work_id}
        wid, offset, eff_max = int(work_id), max(0, int(offset_chars)), max(1, min(int(max_chars), WINDOW_HARD_MAX_CHARS))
        conn = self._get_conn()
        if (w_row := conn.execute("SELECT title_id FROM rag_works WHERE work_id = ? LIMIT 1", (wid,)).fetchone()) is None:
            return {"error": "document_not_found", "work_id": wid}
        parts = [txt for r in conn.execute("SELECT node_type, number, heading, content_text FROM rag_nodes WHERE work_id = ? ORDER BY sort_order ASC, id ASC", (wid,)) if (txt := _format_node_text(r["node_type"], r["number"], r["heading"], r["content_text"]))]
        full_text = "\n\n".join(parts)
        total, end = len(full_text), min(len(full_text), offset + eff_max)
        return {"work_id": wid, "title_id": str(w_row["title_id"] or ""), "offset_chars": offset, "max_chars": eff_max, "total_chars": total, "next_offset_chars": end if end < total else None, "text": full_text[offset:end] if offset < total else ""}


def create_mcp_server(snapshot_path: str | Path | None = None, *, mirror: VanillaRagMirror | None = None) -> Any:
    """Create a FastMCP streamable-http server exposing ONLY the 3 RAG tools + GET /health."""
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
        default_db = Path(__file__).resolve().parents[1] / "data" / "vanilla_rag_snapshot.sqlite"
        resolved = Path(snapshot_path or os.environ.get("VANILLA_RAG_DB_PATH") or os.environ.get("STRONG_RAG_DB_PATH") or os.environ.get("RAG_DB_PATH") or default_db)
        _verify_expected_sha256(resolved, os.environ.get("EXPECTED_VANILLA_RAG_SHA256"))
        mirror = VanillaRagMirror(resolved)
    mcp = FastMCP(name="vanilla-rag-mcp", instructions=SERVER_INSTRUCTIONS)
    ro = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

    def _wire(payload: dict[str, Any]) -> ToolResult:
        s = BoundedPayload.serialize(payload)
        if "error" in payload:
            raise ToolError(s)
        return ToolResult(content=[TextContent(type="text", text=s)], structured_content=None)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(mirror.health_info())

    @mcp.tool(output_schema=None, annotations=ro)
    def search_documents(
        query: Annotated[str, Field(description="Citation (e.g. 'UU No. 11 Tahun 2008') or topic query.")],
        top_k: Annotated[int, Field(description="Maximum documents to return (1-30, default 10).")] = 10,
    ) -> Any:
        """Search documents combining exact metadata citation matching and FTS5 BM25."""
        return _wire(mirror.search_documents(query=query, top_k=top_k))

    @mcp.tool(output_schema=None, annotations=ro)
    def search_in_document(
        work_id: Annotated[int, Field(description="Document work_id returned by search_documents.")],
        query: Annotated[str, Field(description="Provision (e.g. 'Pasal 27', 'BAB VII', 'Penjelasan') or keyword query.")],
        top_k: Annotated[int, Field(description="Maximum passages to return (1-30, default 10).")] = 10,
    ) -> Any:
        """Search inside a single document with exact Pasal/ayat/BAB/Penjelasan boost and FTS5 BM25."""
        return _wire(mirror.search_in_document(work_id=work_id, query=query, top_k=top_k))

    @mcp.tool(output_schema=None, annotations=ro)
    def read_document_chunk(
        work_id: Annotated[int, Field(description="Document work_id returned by search_documents.")],
        offset_chars: Annotated[int, Field(description="Starting character offset (default 0).")] = 0,
        max_chars: Annotated[int, Field(description="Maximum characters to return (capped at 20000).")] = WINDOW_DEFAULT_MAX_CHARS,
    ) -> Any:
        """Read a sequential character chunk of a document's ordered text."""
        return _wire(mirror.read_document_chunk(work_id=work_id, offset_chars=offset_chars, max_chars=max_chars))

    return mcp


def _verify_expected_sha256(path: Path, expected_sha256: str | None) -> None:
    expected = (expected_sha256 or "").strip().lower()
    require_flag = os.environ.get("REQUIRE_VANILLA_RAG_SHA256", "").strip().lower() in ("1", "true", "yes")
    if not expected:
        if require_flag or "EXPECTED_VANILLA_RAG_SHA256" in os.environ:
            raise RuntimeError(
                "EXPECTED_VANILLA_RAG_SHA256 is required (empty/missing) while REQUIRE_VANILLA_RAG_SHA256 or EXPECTED_VANILLA_RAG_SHA256 env is set."
            )
        return
    import hashlib

    if not path.is_file():
        raise FileNotFoundError(f"Expected RAG snapshot not found: {path}")
    with path.open("rb") as fh:
        actual = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if actual != expected:
        raise RuntimeError(
            f"Vanilla RAG snapshot SHA-256 mismatch for {path}: "
            f"expected {expected}, got {actual}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Vanilla Corpus RAG MCP server")
    parser.add_argument("--build-stripped-db", dest="build_from", help="Source retrieval_snapshot.sqlite path")
    parser.add_argument("--out", dest="out", help="Output stripped RAG SQLite path (with --build-stripped-db)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output DB when building")
    parser.add_argument("--db", dest="db", help="Stripped RAG SQLite path to serve")
    parser.add_argument("--expected-sha256", dest="expected_sha256", default=os.environ.get("EXPECTED_VANILLA_RAG_SHA256"))
    parser.add_argument("--host", default=os.environ.get("MCP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", "8000")))
    args = parser.parse_args()
    if args.build_from:
        if not args.out:
            parser.error("--out is required when using --build-stripped-db")
        print(json.dumps(build_stripped_rag_db(args.build_from, args.out, overwrite=args.overwrite), ensure_ascii=False))
        return
    default_db = Path(__file__).resolve().parents[1] / "data" / "vanilla_rag_snapshot.sqlite"
    resolved_db = Path(args.db or os.environ.get("VANILLA_RAG_DB_PATH") or os.environ.get("STRONG_RAG_DB_PATH") or os.environ.get("RAG_DB_PATH") or default_db)
    _verify_expected_sha256(resolved_db, args.expected_sha256)
    create_mcp_server(snapshot_path=resolved_db).run(transport="streamable-http", host=args.host, port=args.port, path="/mcp")


if __name__ == "__main__":
    main()
