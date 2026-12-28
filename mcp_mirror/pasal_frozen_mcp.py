"""Standalone frozen Pasal.id v2 FastMCP mirror for IndoLegalBench Track 3.

Implements the exact #915 v2 read-only wire contract:
- Hard UTF-8 JSON cap: ``V2_MAX_JSON_BYTES = 26 * 1024``
- Stateless pagination cursors <= 24 chars
- Single-serialized JSON responses (``structuredContent=None``)
- ``isError=True`` on typed error envelopes (via FastMCP ``ToolError``)
- Zero ``source.archive`` or storage URL leaks
- Exact 5 read-only tools:
  1. ``resolve_law``
  2. ``search_legal``
  3. ``get_law_context``
  4. ``read_law``
  5. ``search_court_decisions``

The pure-Python ``PasalFrozenMirror`` class can be imported and invoked
directly in unit tests, the Parity Suite, and the Retrievability Gate without
starting an HTTP server.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from .search_backend import (
    ParsedCitationQuery,
    SearchBackend,
    SqliteFts5SearchBackend,
    detect_perkara_number,
    format_work_citation,
    is_exact_subject_match,
    joined_docket_component_keys,
    make_bounded_snippet,
    normalize_indonesian_query,
    normalize_perkara_number,
    parse_citation_query,
)

# ---------------------------------------------------------------------------
# Wire-contract constants (#915 v2)
# ---------------------------------------------------------------------------

V2_MAX_JSON_BYTES: int = 26 * 1024
MAX_CURSOR_LEN: int = 24
READ_DEFAULT_MAX_CHARS: int = 30_000
READ_MIN_MAX_CHARS: int = 1_000
READ_HARD_MAX_CHARS: int = 100_000
MAX_COMPOSITE_SELECTOR_PARTS: int = 6

VALID_MK_LANES: frozenset[str] = frozenset({"puu", "skln", "phpu", "phpkada"})
VALID_STATUSES: frozenset[str] = frozenset({"berlaku", "diubah", "dicabut", "tidak_berlaku"})
VALID_DETAILS: frozenset[str] = frozenset({"summary", "outline", "relationships"})
VALID_VERSI: frozenset[str] = frozenset({"asli", "terkini"})
VALID_AMARS: frozenset[str] = frozenset({
    "dikabulkan_seluruh",
    "dikabulkan_sebagian",
    "ditolak",
    "tidak_diterima",
    "konstitusional_bersyarat",
    "inkonstitusional_bersyarat",
    "__ketetapan__",
})
DISMISSED_AMARS: frozenset[str] = frozenset({"ditolak", "tidak_diterima", "gugur", "ditarik_kembali"})
VALID_JENIS_PENGUJIAN: frozenset[str] = frozenset({"materiil", "formil"})

SERVER_INSTRUCTIONS = (
    "Frozen read-only mirror of Indonesian national legislation and Constitutional Court "
    "(Mahkamah Konstitusi) decisions. Workflow: resolve_law -> get_law_context -> read_law; "
    "use search_legal for topic discovery and search_court_decisions for MK rulings. "
    "Archived source PDFs ('source ...' selectors) are unavailable in this offline snapshot."
)

# ---------------------------------------------------------------------------
# Roman numeral & selector parsing helpers
# ---------------------------------------------------------------------------

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_ROMAN_NUMERALS = (
    (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
    (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
    (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
)

_SOURCE_SELECTOR_RE = re.compile(r"^\s*(?:source|pdf|sumber)\b", re.IGNORECASE)
_PASAL_SINGLE_RE = re.compile(
    r"^pasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)(?:\s+ayat\s*\(?(\d+)\)?)?$",
    re.IGNORECASE,
)
_PASAL_RANGE_RE = re.compile(
    r"^pasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)\s*[-–]\s*(?:pasal\s+)?(\d+[A-Za-z]{0,2}|[IVXLCDM]+)$",
    re.IGNORECASE,
)
_BAB_SINGLE_RE = re.compile(r"^bab\s+([0-9IVXLCDM]+)$", re.IGNORECASE)
_BAB_RANGE_RE = re.compile(
    r"^bab\s+([0-9IVXLCDM]+)\s*[-–]\s*(?:bab\s+)?([0-9IVXLCDM]+)$", re.IGNORECASE
)
_SCOPED_OMNIBUS_RE = re.compile(
    r"^(pasal|bab)\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)\s*>\s*pasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)"
    r"(?:\s+ayat\s*\(?(\d+)\)?)?$",
    re.IGNORECASE,
)
_PENJELASAN_PASAL_RE = re.compile(
    r"^penjelasan\s+pasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)$", re.IGNORECASE
)
_LAMPIRAN_RE = re.compile(r"^lampiran(?:\s+([0-9]+|[IVXLCDM]+))?$", re.IGNORECASE)
_FIND_RE = re.compile(r"^(?:find|cari)\s+(.+)$", re.IGNORECASE)
_CROSS_REF_RE = re.compile(
    r"\bPasal\s+(\d+[A-Za-z]{0,2})(?:\s+ayat\s*\((\d+)\))?"
    r"(?:\s+(?:Undang-Undang|UU|Peraturan\s+Pemerintah|PP|Perpres)\s+(?:Nomor|No\.?)\s*(\d+)\s+Tahun\s+(\d{4}))?",
    re.IGNORECASE,
)

# R3/CITE parity with apps/mcp-server/server.py — identifies the law an amendment title
# actually amends (searches for "nomor <n> tahun <yyyy>" AFTER "perubahan").
_AMENDMENT_CITE_RE = re.compile(
    r"perubahan.*?nomor\s+0*(\d+)\s+tahun\s+(\d{4})",
    re.IGNORECASE,
)

_NON_SUBORDINATE_REG_TYPES: frozenset[str] = frozenset({
    "UUD",
    "TAP_MPR",
    "UU",
    "PERPPU",
    "PUTUSAN_MK",
    "PUTUSAN_MA",
})
_UPSTREAM_PARENT_WARNINGS_MAX = 3

_PARTIAL_REPEAL_NOTE_RE = re.compile(
    r"partial[_\s]?repeal|sebagian\s+dicabut|dicabut\s+sebagian|pencabutan\s+sebagian",
    re.IGNORECASE,
)

_MK_QUERY_STOPWORDS: frozenset[str] = frozenset({
    "yang", "dan", "atau", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan",
    "oleh", "tentang", "nomor", "no", "tahun", "thn", "undang", "peraturan",
    "pemerintah", "presiden", "republik", "indonesia", "putusan", "mahkamah",
    "konstitusi", "mk", "atas", "pasal", "ayat", "huruf", "angka", "terhadap",
})

_SECTION_PASAL_EXTRACT_RE = re.compile(
    r"\bPasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)\b",
    re.IGNORECASE,
)

_CROSS_REF_PREFIX_RE = re.compile(
    r"(?:sebagaimana\s+dimaksud\s+(?:dalam|pada)|dimaksud\s+(?:dalam|pada)|"
    r"berdasarkan|sesuai\s+dengan(?:\s+ketentuan)?|ketentuan\s+dalam)\s*$",
    re.IGNORECASE,
)


def _cite_amended_law(title: str | None) -> tuple[str, int] | None:
    """Extract (number, year) that an amendment title claims to amend, or None."""
    if not title:
        return None
    match = _AMENDMENT_CITE_RE.search(str(title))
    if not match:
        return None
    number = match.group(1).lstrip("0") or "0"
    return number, int(match.group(2))


def _normalize_subject_number(number: Any) -> str | None:
    """Normalize a subject work's number for R3 amender identity comparison."""
    if number is None:
        return None
    text = str(number).strip()
    if not text:
        return None
    return text.lstrip("0") or "0"


def _normalize_subject_year(year: Any) -> int | None:
    """Coerce a subject work's year to int for R3 amender identity comparison."""
    if year is None or isinstance(year, bool):
        return None
    try:
        return int(year)
    except (TypeError, ValueError):
        return None


def _is_genuine_amender(
    amender_title: str | None,
    subject_number: Any,
    subject_year: Any,
) -> bool:
    """R3 parity with apps/mcp-server/server.py: does this edge actually amend THIS work?

    Fail-safe (returns True) whenever identity cannot be established (unparseable
    amender title, missing subject number, or missing/uncoercible subject year).
    Drops the edge only when the amender title cites a DIFFERENT (number, year).
    """
    cited = _cite_amended_law(amender_title)
    if cited is None:
        return True
    subj_number = _normalize_subject_number(subject_number)
    if subj_number is None:
        return True
    subj_year = _normalize_subject_year(subject_year)
    if subj_year is None:
        return True
    cited_number, cited_year = cited
    return cited_number == subj_number and cited_year == subj_year


def _is_implementing_regulation_type(reg_type: str | None) -> bool:
    """Return True for subordinate regulation types (mirrors server.py exclusion list)."""
    rt = str(reg_type or "").strip().upper()
    if not rt:
        return False
    return rt not in _NON_SUBORDINATE_REG_TYPES


def _coerce_optional_positive_int(
    value: int | str | None,
    *,
    field_name: str,
    error_code: str,
    suggestion: str,
) -> tuple[int | None, dict[str, Any] | None]:
    """Coerce an optional int | str numeric ID parameter (0 / '' -> None)."""
    if value is None:
        return None, None
    if isinstance(value, bool):
        return None, _make_error(
            error_code=error_code,
            message=f"{field_name} must be a positive integer (got {value!r}).",
            suggestion=suggestion,
        )
    if isinstance(value, int):
        if value == 0:
            return None, None
        if value < 0:
            return None, _make_error(
                error_code=error_code,
                message=f"{field_name} must be a positive integer (got {value}).",
                suggestion=suggestion,
            )
        return value, None
    text = str(value).strip()
    if not text or text == "0":
        return None, None
    if re.fullmatch(r"-?\d+", text):
        parsed = int(text)
        if parsed <= 0:
            return None, _make_error(
                error_code=error_code,
                message=f"{field_name} must be a positive integer (got {value!r}).",
                suggestion=suggestion,
            )
        return parsed, None
    return None, _make_error(
        error_code=error_code,
        message=f"{field_name} must be a positive integer (got {value!r}).",
        suggestion=suggestion,
    )

_PART_ALIASES: dict[str, str] = {
    "menimbang": "menimbang",
    "mengingat": "mengingat",
    "penutup": "penutup",
    "penjelasan": "penjelasan",
    "penjelasan umum": "penjelasan_umum",
    "lampiran": "lampiran",
    "amar": "amar",
    "amar putusan": "amar",
    "mengadili": "amar",
    "pertimbangan": "pertimbangan",
    "pertimbangan hukum": "pertimbangan",
    "duduk perkara": "duduk_perkara",
    "dissent": "dissent",
    "pendapat berbeda": "dissent",
    "alasan berbeda": "dissent",
    "all": "all",
    "semua": "all",
}


def _int_to_roman(value: int) -> str:
    if value <= 0:
        return ""
    out: list[str] = []
    for amount, sym in _ROMAN_NUMERALS:
        while value >= amount:
            out.append(sym)
            value -= amount
    return "".join(out)


def _roman_to_int(token: str) -> int | None:
    t = token.strip().upper()
    if not t or any(ch not in _ROMAN_VALUES for ch in t):
        return None
    total = 0
    for idx, ch in enumerate(t):
        v = _ROMAN_VALUES[ch]
        if idx + 1 < len(t) and v < _ROMAN_VALUES[t[idx + 1]]:
            total -= v
        else:
            total += v
    return total if _int_to_roman(total) == t else None


def _num_sort_key(tok: str) -> tuple[int, int, str]:
    t = tok.strip().upper()
    m = re.match(r"^(\d+)([A-Z]*)$", t)
    if m:
        return (0, int(m.group(1)), m.group(2))
    rv = _roman_to_int(t)
    if rv is not None:
        return (1, rv, "")
    return (2, 0, t)


def _pasal_in_range(candidate: str, start: str, end: str) -> bool:
    c_key = _num_sort_key(candidate)
    s_key = _num_sort_key(start)
    e_key = _num_sort_key(end)
    if c_key[0] != s_key[0] or s_key[0] != e_key[0]:
        return False
    return s_key[1] <= c_key[1] <= e_key[1]


def _serialize_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _json_byte_len(payload: dict[str, Any]) -> int:
    return len(_serialize_json(payload).encode("utf-8"))


def is_error_envelope(payload: dict[str, Any]) -> bool:
    """Return True iff ``payload`` is a #915 v2 typed error envelope."""
    return isinstance(payload, dict) and "error_code" in payload and "recovery" in payload


def _make_error(
    *,
    error_code: str,
    message: str,
    suggestion: str,
    example_call: str | None = None,
    valid_values: list[str] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    recovery: dict[str, Any] = {"suggestion": suggestion}
    if example_call:
        recovery["example_call"] = example_call
    payload: dict[str, Any] = {
        "error_code": error_code,
        "message": message,
        "recovery": recovery,
    }
    if valid_values is not None:
        payload["valid_values"] = valid_values
    if candidates is not None:
        payload["candidates"] = candidates[:5]
    if extra:
        payload.update(extra)
    return payload


def _parse_json_field(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(str(raw))
    except (TypeError, ValueError):
        return default


def _encode_cursor(offset: int) -> str:
    token = f"o:{max(0, int(offset))}"
    return token[:MAX_CURSOR_LEN]


def _decode_cursor(cursor: str | None) -> int | None:
    if not cursor:
        return 0
    s = str(cursor).strip()
    if len(s) > MAX_CURSOR_LEN:
        return None
    m = re.fullmatch(r"o:(\d+)", s)
    if not m:
        return None
    return int(m.group(1))


def _sanitize_url(url: str | None) -> str | None:
    """Strip any storage/supabase URLs (zero source.archive / storage leaks)."""
    if not url:
        return None
    u = str(url).strip()
    low = u.lower()
    if "supabase.co" in low or "/storage/v1/object/" in low:
        return None
    return u


# ---------------------------------------------------------------------------
# Pure-Python PasalFrozenMirror
# ---------------------------------------------------------------------------

class PasalFrozenMirror:
    """Pure-Python implementation of the 5 frozen Pasal.id v2 read-only tools."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        search_backend: SearchBackend | None = None,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        if search_backend is not None:
            self._backend: SearchBackend = search_backend
            self._owns_backend = False
            if isinstance(search_backend, SqliteFts5SearchBackend):
                self._sqlite_backend = search_backend
            else:
                self._sqlite_backend = SqliteFts5SearchBackend(self.db_path)
                self._owns_sqlite = True
        else:
            self._sqlite_backend = SqliteFts5SearchBackend(self.db_path)
            self._backend = self._sqlite_backend
            self._owns_backend = True
            self._owns_sqlite = False

        self._lock = threading.RLock()
        self._tables: set[str] = self._sqlite_backend.tables
        self._work_cols = self._discover_columns("works")
        self._node_cols = self._discover_columns("document_nodes")
        self._cv_cols = self._discover_columns("consolidation_versions")
        self._rel_cols = self._discover_columns("work_relationships")
        self._cdm_cols = self._discover_columns("court_decision_meta")
        self._cdap_cols = self._discover_columns("court_decision_affected_pasal")
        self._app_cols = self._discover_columns("document_appendices")
        self._work_pk = "work_id" if "work_id" in self._work_cols else "id"
        self._node_num_col = "node_number" if "node_number" in self._node_cols else "number"
        self._node_label_col = "label" if "label" in self._node_cols else "heading"
        self._node_order_col = "order_index" if "order_index" in self._node_cols else "sort_order"

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._sqlite_backend.connection

    def _discover_columns(self, table: str) -> set[str]:
        if table not in self._tables:
            return set()
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}

    def close(self) -> None:
        with self._lock:
            if self._owns_backend:
                self._backend.close()
            elif getattr(self, "_owns_sqlite", False):
                self._sqlite_backend.close()

    def health_info(self) -> dict[str, Any]:
        with self._lock:
            count = int(self._conn.execute("SELECT COUNT(*) FROM works").fetchone()[0])
            return {
                "status": "ok",
                "works_count": count,
                "snapshot": self.db_path.name,
                "mode": "frozen_ro_immutable",
            }

    # --- Internal DB helpers ------------------------------------------------

    def _row_dict(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        if "id" not in d and "work_id" in d:
            d["id"] = d["work_id"]
        if "title" not in d and "title_id" in d:
            d["title"] = d["title_id"]
        if "about" not in d and "tentang" in d:
            d["about"] = d["tentang"]
        if "status_note" not in d and "status_reason" in d:
            d["status_note"] = d["status_reason"]
        if "enacted_at" not in d and "date_enacted" in d:
            d["enacted_at"] = d["date_enacted"]
        if "promulgated_at" not in d and "tanggal_pengundangan" in d:
            d["promulgated_at"] = d["tanggal_pengundangan"]
        if "label" not in d and "heading" in d:
            d["label"] = d["heading"]
        if "node_number" not in d and "number" in d:
            d["node_number"] = d["number"]
        if "order_index" not in d and "sort_order" in d:
            d["order_index"] = d["sort_order"]
        if "relationship_type" not in d and "relationship_code" in d:
            d["relationship_type"] = d["relationship_code"]
        if "affected_pasal" not in d and "affected_pasal_json" in d:
            d["affected_pasal"] = d["affected_pasal_json"]
        if "joined_dockets" not in d and "joined_keys_json" in d:
            d["joined_dockets"] = d["joined_keys_json"]
        if "summary" not in d and "klasifikasi" in d:
            d["summary"] = d["klasifikasi"]
        return d

    def _work_reg_type(self, w: dict[str, Any]) -> str:
        return str(w.get("regulation_type_code") or w.get("regulation_type") or "").strip().upper()

    def _work_status(self, w: dict[str, Any]) -> str:
        return str(w.get("derived_status") or w.get("status") or "berlaku").strip().lower()

    def _work_status_certain(self, w: dict[str, Any]) -> bool:
        val = w.get("status_certain")
        return True if val is None else bool(val)

    def _fetch_work_by_id(self, work_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            f"SELECT * FROM works WHERE {self._work_pk} = ?", (int(work_id),)
        ).fetchone()
        w = self._row_dict(row)
        if w is None:
            return None
        if self._work_reg_type(w) == "PUTUSAN_MK" and "court_decision_meta" in self._tables:
            cdm = self._conn.execute(
                "SELECT * FROM court_decision_meta WHERE work_id = ?", (int(work_id),)
            ).fetchone()
            if cdm:
                cd = self._row_dict(cdm) or {}
                for k, v in cd.items():
                    if k != "work_id" and k not in w:
                        w[k] = v
                w["perkara_number"] = cd.get("perkara_number")
                w["perkara_key"] = cd.get("perkara_key")
        return w

    def _consolidation_summary(self, work_id: int) -> dict[str, Any]:
        if "consolidation_versions" not in self._tables:
            return {"available": False}
        status_clause = "AND status = 'published'" if "status" in self._cv_cols else ""
        row = self._conn.execute(
            f"""
            SELECT * FROM consolidation_versions
            WHERE work_id = ? {status_clause}
            ORDER BY version_no DESC, id DESC
            LIMIT 1
            """,
            (int(work_id),),
        ).fetchone()
        if not row:
            return {"available": False}
        cv = self._row_dict(row) or {}
        completeness = _parse_json_field(
            cv.get("completeness_json") if "completeness_json" in cv else cv.get("completeness"),
            {},
        )
        if not isinstance(completeness, dict):
            completeness = {}
        applied_ids = _parse_json_field(
            cv.get("applied_amendment_work_ids_json")
            if "applied_amendment_work_ids_json" in cv
            else cv.get("applied_amender_ids"),
            [],
        )
        if not isinstance(applied_ids, list):
            applied_ids = []
        partial = bool(cv.get("is_partial")) if "is_partial" in cv else bool(completeness.get("partial", False))
        pending_count = int(
            cv.get("pending_total")
            if cv.get("pending_total") is not None
            else (completeness.get("pending_amenders_count") or completeness.get("unmodeled_amenders_count") or 0)
        )
        if pending_count > 0:
            partial = True
        block: dict[str, Any] = {
            "available": True,
            "partial": partial,
            "version_no": int(cv.get("version_no") or 1),
            "version_id": int(cv["id"]),
            "applied_amenders_count": len(applied_ids),
        }
        if pending_count > 0:
            block["pending_amenders_count"] = pending_count
        eff_date = cv.get("effective_date") or cv.get("as_of_date")
        if eff_date:
            block["effective_date"] = str(eff_date)
        return block

    def _law_ref_block(
        self,
        work: dict[str, Any],
        *,
        concise: bool = True,
        include_consolidation: bool = True,
    ) -> dict[str, Any]:
        wid = int(work["id"])
        reg_type = self._work_reg_type(work)
        status = "putusan_mk" if reg_type == "PUTUSAN_MK" else self._work_status(work)
        status_certain = self._work_status_certain(work)
        ref: dict[str, Any] = {
            "law_id": wid,
            "citation": format_work_citation(work),
            "title": str(work.get("title") or ""),
            "regulation_type": reg_type,
            "year": int(work["year"]) if work.get("year") is not None else None,
            "number": str(work["number"]) if work.get("number") is not None else None,
            "status": status,
            "status_certain": status_certain,
        }
        if work.get("frbr_uri"):
            ref["frbr_uri"] = str(work["frbr_uri"])
        if not status_certain or work.get("status_note"):
            ref["status_note"] = str(
                work.get("status_note")
                or "Status keberlakuan belum diverifikasi penuh; periksa detail='relationships'."
            )
        if not concise:
            if work.get("about"):
                ref["about"] = str(work["about"])
            if work.get("enacted_at"):
                ref["enacted_at"] = str(work["enacted_at"])
            if work.get("promulgated_at"):
                ref["promulgated_at"] = str(work["promulgated_at"])
            if work.get("commencement_date"):
                ref["commencement_date"] = str(work["commencement_date"])
            if work.get("nomor_pengundangan"):
                ref["nomor_pengundangan"] = str(work["nomor_pengundangan"])
            official_url = _sanitize_url(work.get("source_url"))
            pdf_url = _sanitize_url(work.get("source_pdf_url"))
            if official_url or pdf_url:
                src: dict[str, Any] = {}
                if official_url:
                    src["official_url"] = official_url
                if pdf_url:
                    src["pdf_url"] = pdf_url
                ref["source"] = src
        if include_consolidation and reg_type != "PUTUSAN_MK":
            ref["consolidation"] = self._consolidation_summary(wid)
        return ref

    def _uud_amendments_block(self) -> list[dict[str, Any]]:
        reg_col = "regulation_type_code" if "regulation_type_code" in self._work_cols else "regulation_type"
        rows = self._conn.execute(
            f"SELECT * FROM works WHERE UPPER({reg_col}) = 'UUD' ORDER BY {self._work_pk} ASC"
        ).fetchall()
        works = [self._row_dict(r) for r in rows]
        works = [w for w in works if w is not None]
        works.sort(key=lambda w: (w.get("uud_amendment_order") or 0, int(w.get("year") or 0), int(w["id"])))
        out: list[dict[str, Any]] = []
        for idx, w in enumerate(works):
            out.append({
                "law_id": int(w["id"]),
                "citation": format_work_citation(w),
                "title": str(w.get("title") or ""),
                "year": int(w["year"]) if w.get("year") is not None else None,
                "amendment_order": int(w["uud_amendment_order"]) if w.get("uud_amendment_order") is not None else idx,
            })
        return out

    def _resolve_single_reference(
        self, raw_ref: int | str
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
        """Resolve a single law_id/citation/alias/perkara/URL -> (work, candidates, method)."""
        if isinstance(raw_ref, bool):
            return (None, [], "invalid_law_id")
        if isinstance(raw_ref, int):
            if raw_ref <= 0:
                return (None, [], "invalid_law_id")
            w = self._fetch_work_by_id(raw_ref)
            return (w, [], "law_id") if w else (None, [], "law_id")

        ref_str = str(raw_ref or "").strip()
        if not ref_str:
            return (None, [], "empty")

        # Pure integer string (including MK numeric work_id strings like "656760")
        if ref_str.isdigit():
            wid = int(ref_str)
            if wid <= 0:
                return (None, [], "invalid_law_id")
            w = self._fetch_work_by_id(wid)
            return (w, [], "law_id") if w else (None, [], "law_id")

        # FRBR URI
        if ref_str.startswith("/akn/"):
            row = self._conn.execute(
                "SELECT * FROM works WHERE LOWER(frbr_uri) = LOWER(?) LIMIT 1", (ref_str,)
            ).fetchone()
            w = self._row_dict(row)
            if w:
                return (self._fetch_work_by_id(int(w["id"])), [], "frbr_uri")

        # pasal.id URL slug extraction
        url_m = re.search(r"pasal\.id/(?:peraturan|putusan)/([^/?#]+)", ref_str, re.IGNORECASE)
        if url_m and "slug" in self._work_cols:
            slug = url_m.group(1).strip().lower()
            row = self._conn.execute(
                "SELECT * FROM works WHERE LOWER(slug) = ? LIMIT 1", (slug,)
            ).fetchone()
            w = self._row_dict(row)
            if w:
                return (self._fetch_work_by_id(int(w["id"])), [], "url_slug")

        # Structured citation / UUD / MK perkara fast-path
        parsed = parse_citation_query(ref_str)
        if parsed is not None:
            works = self._sqlite_backend._resolve_citation_works(parsed)
            if len(works) == 1:
                return (self._fetch_work_by_id(int(works[0]["id"])), [], f"citation_{parsed.kind}")
            if len(works) > 1:
                if parsed.kind == "uud":
                    return (self._fetch_work_by_id(int(works[0]["id"])), works, "citation_uud")
                return (None, works[:5], "ambiguous_citation")
            # Cross-instrument UU -> PERPPU low-confidence hint (never silently auto-resolve)
            if (
                parsed.kind == "statute"
                and parsed.regulation_type == "UU"
                and parsed.number
                and parsed.year
            ):
                perppu_parsed = ParsedCitationQuery(
                    kind="statute",
                    regulation_type="PERPPU",
                    number=parsed.number,
                    year=parsed.year,
                )
                perppu_works = self._sqlite_backend._resolve_citation_works(perppu_parsed)
                if perppu_works:
                    return (None, perppu_works[:3], "citation_statute_miss_perppu_hint")
            return (None, [], f"citation_{parsed.kind}_miss")

        # Approved work_aliases
        alias_works = self._sqlite_backend._resolve_alias_works(ref_str)
        if len(alias_works) == 1:
            return (self._fetch_work_by_id(int(alias_works[0]["id"])), [], "approved_alias")
        if len(alias_works) > 1:
            return (None, alias_works[:5], "ambiguous_alias")

        # Title / FTS fallback (only resolve uniquely if high-confidence single match)
        bundle = self._backend.search(ref_str, limit=5)
        if len(bundle.hits) == 1:
            w = self._fetch_work_by_id(bundle.hits[0].law_id)
            return (w, [], "title_fts")
        if len(bundle.hits) > 1:
            top = bundle.hits[0]
            second = bundle.hits[1]
            cand_works = [
                w
                for h in bundle.hits[:5]
                if (w := self._fetch_work_by_id(h.law_id)) is not None
            ]
            top_work = cand_works[0] if cand_works else None
            exact_matches = [w for w in cand_works if is_exact_subject_match(w, ref_str)]
            active_exact = [
                w
                for w in exact_matches
                if self._work_status(w) not in ("dicabut", "tidak_berlaku")
            ]
            top_is_exact = top_work is not None and is_exact_subject_match(top_work, ref_str)
            # Never auto-select a non-title-matching omnibus law over an exact title-subject match
            if exact_matches and not top_is_exact:
                if len(active_exact) == 1:
                    return (active_exact[0], [], "title_exact_subject")
                ordered = exact_matches + [w for w in cand_works if w not in exact_matches]
                return (None, ordered[:5], "ambiguous_title")
            # Auto-select if clear exact-title / dominant score winner
            if top_work is not None and top.score >= second.score * 1.65:
                return (top_work, [], "title_fts_dominant")
            return (None, cand_works[:5], "ambiguous_title")

        return (None, [], "not_found")

    def _resolve_law_arg(
        self, law: int | str
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Resolve ``law`` param or return a typed v2 error envelope."""
        if isinstance(law, bool) or (isinstance(law, int) and law <= 0):
            return (
                None,
                _make_error(
                    error_code="invalid_law_id",
                    message=f"law_id must be a positive integer (got {law!r}).",
                    suggestion="Pass a positive law_id from resolve_law or a formal citation like 'UU 27/2022'.",
                ),
            )
        if isinstance(law, str):
            stripped = law.strip()
            if re.fullmatch(r"-?\d+", stripped) and int(stripped) <= 0:
                return (
                    None,
                    _make_error(
                        error_code="invalid_law_id",
                        message=f"law_id must be a positive integer (got {law!r}).",
                        suggestion="Pass a positive law_id from resolve_law or a formal citation like 'UU 27/2022'.",
                    ),
                )
        work, cands, method = self._resolve_single_reference(law)
        if work is not None:
            return (work, None)
        if cands and method != "citation_statute_miss_perppu_hint":
            cand_refs = [
                {
                    "law_id": int(c["id"]),
                    "citation": format_work_citation(c),
                    "title": str(c.get("title") or ""),
                    "status": self._work_status(c),
                }
                for c in cands[:5]
            ]
            return (
                None,
                _make_error(
                    error_code="ambiguous_law",
                    message=f"Multiple laws matched {law!r}; specify an exact law_id or full citation.",
                    suggestion="Call resolve_law or pass one of the candidate law_id values.",
                    candidates=cand_refs,
                ),
            )
        perppu_cands = (
            [
                {
                    "law_id": int(c["id"]),
                    "citation": format_work_citation(c),
                    "title": str(c.get("title") or ""),
                    "status": self._work_status(c),
                    "confidence": "low",
                    "match_hint": "cross_instrument_perppu",
                }
                for c in cands[:3]
            ]
            if cands and method == "citation_statute_miss_perppu_hint"
            else None
        )
        return (
            None,
            _make_error(
                error_code="law_not_found",
                message=f"Could not find law matching {law!r} in the frozen national snapshot.",
                suggestion="Check the number/year or use search_legal to find the governing national statute.",
                example_call=f"search_legal(query={json.dumps(str(law))})",
                candidates=perppu_cands,
                extra={"diagnostics": {"method": method}},
            ),
        )

    # =======================================================================
    # Tool 1: resolve_law
    # =======================================================================

    def resolve_law(
        self,
        reference: int | str | None = None,
        references: list[int | str] | None = None,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        """Resolve one or more citations, titles, aliases, or MK perkara numbers."""
        with self._lock:
            return self._resolve_law_impl(
                reference=reference,
                references=references,
                response_format=response_format,
            )

    def _resolve_law_impl(
        self,
        reference: int | str | None = None,
        references: list[int | str] | None = None,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        concise = (response_format or "concise").strip().lower() != "detailed"

        if references is not None:
            cleaned = [str(r).strip() for r in references if r is not None and str(r).strip()]
            if reference is not None and str(reference).strip() and str(reference).strip() not in cleaned:
                cleaned.insert(0, str(reference).strip())
            if not cleaned:
                return _make_error(
                    error_code="missing_reference",
                    message="reference or references is required.",
                    suggestion="Pass reference='UU 27/2022' or references=['UU 27/2022', 'PP 35/2021'].",
                    example_call='resolve_law(references=["UU 27/2022", "PP 35/2021"])',
                )
            if len(cleaned) > 10:
                return _make_error(
                    error_code="too_many_references",
                    message=f"Batch resolve_law accepts at most 10 references (got {len(cleaned)}).",
                    suggestion="Split references into batches of at most 10.",
                )
            results: list[dict[str, Any]] = []
            resolved_count = 0
            for item in cleaned:
                single = self._resolve_one_payload(item, concise=concise)
                if single.get("resolved"):
                    resolved_count += 1
                results.append({"reference": item, **single})
            payload: dict[str, Any] = {
                "batch": True,
                "total": len(results),
                "resolved_count": resolved_count,
                "results": results,
            }
            return self._enforce_budget(payload, trim_key="results")

        ref_text = "" if reference is None else str(reference).strip()
        if not ref_text:
            return _make_error(
                error_code="missing_reference",
                message="reference or references is required.",
                suggestion="Pass reference='UU 27/2022' or references=['UU 27/2022'].",
                example_call='resolve_law(reference="UU 27/2022")',
            )
        single = self._resolve_one_payload(ref_text, concise=concise)
        if not single.get("resolved"):
            return _make_error(
                error_code=str(single.get("error_code") or "law_not_found"),
                message=str(single.get("message") or f"Could not resolve {ref_text!r}."),
                suggestion="Verify citation spelling or use search_legal.",
                candidates=single.get("candidates"),
                extra={"resolved": False, "reference": ref_text},
            )
        return self._enforce_budget(single)

    def _resolve_one_payload(self, ref_text: str, *, concise: bool) -> dict[str, Any]:
        work, cands, method = self._resolve_single_reference(ref_text)
        if work is None:
            is_perppu_hint = method == "citation_statute_miss_perppu_hint"
            out: dict[str, Any] = {
                "resolved": False,
                "error_code": "law_not_found" if (is_perppu_hint or not cands) else "ambiguous_law",
                "message": (
                    f"No UU matched {ref_text!r}; a matching PERPPU exists in the catalog (low-confidence candidate hint)."
                    if is_perppu_hint
                    else (
                        f"Ambiguous reference {ref_text!r}."
                        if cands
                        else f"No national law or MK decision matched {ref_text!r}."
                    )
                ),
                "diagnostics": {"method": method},
            }
            if cands:
                out["candidates"] = [
                    {
                        "law_id": int(c["id"]),
                        "citation": format_work_citation(c),
                        "title": str(c.get("title") or ""),
                        "status": self._work_status(c),
                        **(
                            {"confidence": "low", "match_hint": "cross_instrument_perppu"}
                            if is_perppu_hint
                            else {}
                        ),
                    }
                    for c in cands[:5]
                ]
            return out

        law_block = self._law_ref_block(work, concise=concise, include_consolidation=True)
        payload: dict[str, Any] = {
            "resolved": True,
            "law": law_block,
            "diagnostics": {"method": method},
        }
        if self._work_reg_type(work) == "UUD":
            amendments = self._uud_amendments_block()
            if amendments:
                payload["amendments"] = amendments
        if self._work_reg_type(work) == "PUTUSAN_MK" and work.get("perkara_number"):
            payload["perkara_number"] = work["perkara_number"]
            payload["perkara_key"] = work.get("perkara_key")
            payload["lane"] = work.get("lane")
            payload["amar"] = work.get("amar")
        return payload

    # =======================================================================
    # Tool 2: search_legal
    # =======================================================================

    def search_legal(
        self,
        query: str,
        law: int | str | None = None,
        law_id: int | str | None = None,
        regulation_types: list[str] | None = None,
        year: int | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        status: list[str] | None = None,
        limit: int = 10,
        offset: int = 0,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        """Search Indonesian national laws with filters, synonym expansion, pagination, and auto-scoping."""
        with self._lock:
            return self._search_legal_impl(
                query=query,
                law=law,
                law_id=law_id,
                regulation_types=regulation_types,
                year=year,
                year_from=year_from,
                year_to=year_to,
                status=status,
                limit=limit,
                offset=offset,
                response_format=response_format,
            )

    def _search_legal_impl(
        self,
        query: str,
        law: int | str | None = None,
        law_id: int | str | None = None,
        regulation_types: list[str] | None = None,
        year: int | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        status: list[str] | None = None,
        limit: int = 10,
        offset: int = 0,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        concise = (response_format or "concise").strip().lower() != "detailed"

        # Validate integer params (0 coerced to None per production ChatGPT sentinel; accepts int | str)
        coerced_law_id, lid_err = _coerce_optional_positive_int(
            law_id,
            field_name="law_id",
            error_code="invalid_law_id",
            suggestion="Omit law_id or pass a positive integer returned by resolve_law.",
        )
        if lid_err is not None:
            return lid_err
        law_id = coerced_law_id

        for pname, pval in (("year", year), ("year_from", year_from), ("year_to", year_to)):
            if pval is not None and pval < 0:
                return _make_error(
                    error_code="invalid_year",
                    message=f"{pname} must be a positive 4-digit year (got {pval}).",
                    suggestion=f"Omit {pname} or pass a valid year like 2023.",
                )
        year = None if year == 0 else year
        year_from = None if year_from == 0 else year_from
        year_to = None if year_to == 0 else year_to

        if year is None and year_from is not None and year_to is not None and year_from > year_to:
            return _make_error(
                error_code="invalid_year_range",
                message=f"year_from ({year_from}) cannot be greater than year_to ({year_to}).",
                suggestion="Swap year_from and year_to so year_from <= year_to.",
            )

        norm_status: list[str] | None = None
        if status is not None:
            norm_status = []
            for s in status:
                sv = str(s or "").strip().lower()
                if not sv:
                    continue
                if sv not in VALID_STATUSES:
                    return _make_error(
                        error_code="invalid_status",
                        message=f"Invalid status filter: {s!r}.",
                        suggestion="Use one or more of valid_values.",
                        valid_values=sorted(VALID_STATUSES),
                    )
                norm_status.append(sv)
            if not norm_status:
                norm_status = None

        safe_limit = max(1, min(int(limit or 10), 20))
        safe_offset = 0 if isinstance(offset, bool) else max(0, min(int(offset or 0), 200))

        # Resolve optional `law` scope
        scoped_work: dict[str, Any] | None = None
        effective_law_id = law_id
        if law is not None:
            resolved_w, err = self._resolve_law_arg(law)
            if err is not None:
                return err
            assert resolved_w is not None
            scoped_work = resolved_w
            if effective_law_id is not None and int(effective_law_id) != int(resolved_w["id"]):
                return _make_error(
                    error_code="conflicting_law_scope",
                    message=f"law ({resolved_w['id']}) conflicts with law_id ({effective_law_id}).",
                    suggestion="Pass either law or law_id, not two different values.",
                )
            effective_law_id = int(resolved_w["id"])
        elif effective_law_id is not None:
            scoped_work = self._fetch_work_by_id(effective_law_id)
            if scoped_work is None:
                return _make_error(
                    error_code="law_not_found",
                    message=f"No law found for law_id={effective_law_id}.",
                    suggestion="Use resolve_law to verify the law_id.",
                )

        q_raw = str(query or "").strip()
        q_clean = normalize_indonesian_query(q_raw)
        if not q_clean:
            return _make_error(
                error_code="empty_query",
                message="query must not be empty.",
                suggestion="Pass 2-8 Indonesian legal keywords or a statute citation.",
            )

        # Preserve quotes & explicit OR when calling search backend
        try:
            bundle = self._backend.search(
                q_raw,
                law_id=effective_law_id,
                regulation_types=regulation_types,
                year=year,
                year_from=None if year is not None else year_from,
                year_to=None if year is not None else year_to,
                status=norm_status,
                limit=safe_limit,
                offset=safe_offset,
            )
        except TypeError:
            bundle = self._backend.search(
                q_raw,
                law_id=effective_law_id,
                regulation_types=regulation_types,
                year=year,
                year_from=None if year is not None else year_from,
                year_to=None if year is not None else year_to,
                status=norm_status,
                limit=safe_limit,
            )

        # If a custom backend returned no hits for a law-scoped search, fall back to
        # direct within-law node search (supports alphanumeric article tokens like 60B).
        if (
            effective_law_id is not None
            and not bundle.hits
            and bundle.total == 0
            and self._backend is not self._sqlite_backend
        ):
            bundle = self._sqlite_backend.search(
                q_raw,
                law_id=effective_law_id,
                limit=safe_limit,
                offset=safe_offset,
            )

        results: list[dict[str, Any]] = []
        any_consolidated = False
        for hit in bundle.hits:
            if hit.has_consolidation:
                any_consolidated = True
            item: dict[str, Any] = {
                "law_id": hit.law_id,
                "citation": hit.citation,
                "title": hit.title,
                "regulation_type": hit.regulation_type,
                "year": hit.year,
                "status": hit.status,
                "snippet": hit.snippet[:300],
            }
            if hit.pasal:
                item["pasal"] = hit.pasal
            if (
                scoped_work is None
                and len(getattr(hit, "matching_pasals", None) or []) >= 2
                and not getattr(hit, "body_suppressed", False)
            ):
                item["matching_pasals"] = list(hit.matching_pasals[:3])
            if scoped_work is not None and hit.node_type:
                item["node_type"] = hit.node_type
            if not hit.status_certain:
                item["status_certain"] = False
            if hit.has_consolidation:
                item["consolidation_available"] = True
            if hit.regulation_type != "PUTUSAN_MK" and hit.status in ("dicabut", "tidak_berlaku", "diubah"):
                changer = self._search_hit_status_changer(hit.law_id, hit.status)
                if changer is not None:
                    ckey, cval = changer
                    item[ckey] = cval
            if not concise:
                item["frbr_uri"] = hit.frbr_uri
                item["score"] = hit.score
                item["match_source"] = hit.match_source
                if hit.node_id is not None:
                    item["node_id"] = hit.node_id
            results.append(item)

        payload: dict[str, Any] = {
            "query": q_clean,
            "results": results,
            "total": bundle.total,
        }
        if scoped_work is not None:
            payload["law"] = self._law_ref_block(scoped_work, concise=concise)
        elif bundle.auto_scoped_law is not None:
            payload["auto_scoped_law"] = bundle.auto_scoped_law
        if any_consolidated:
            payload["edition_note"] = (
                "One or more matched laws have a published consolidated text; "
                "pass versi='terkini' to read_law to read consolidated articles."
            )

        low_conf = bool(getattr(bundle, "low_confidence", False))
        weak_cands = list(getattr(bundle, "weak_candidates", None) or [])
        if low_conf:
            payload["low_confidence"] = True
            if weak_cands:
                payload["weak_candidates"] = [
                    {
                        "law_id": wc.law_id,
                        "citation": wc.citation,
                        "title": wc.title,
                        "regulation_type": wc.regulation_type,
                        "year": wc.year,
                        "status": wc.status,
                        "relevance_score": round(min(1.0, float(getattr(wc, "coverage", 0.0))), 2),
                        "match_quality": {
                            "coverage": round(float(getattr(wc, "coverage", 0.0)), 2),
                            "tokens_matched": int(getattr(wc, "tokens_matched", 0)),
                            "tokens_total": int(getattr(wc, "tokens_total", 0)),
                        },
                        **({"pasal": wc.pasal} if wc.pasal else {}),
                        "snippet": wc.snippet[:200],
                    }
                    for wc in weak_cands[:3]
                ]
            payload["guidance"] = (
                "No result cleared the relevance floor — weak_candidates lists "
                "the closest sub-threshold matches with ABSOLUTE (coverage-based) "
                "scores; verify before citing, or refine the query."
            )

        if not results and bundle.zero_result_reason:
            payload["zero_result_reason"] = bundle.zero_result_reason
        phrase_matched = getattr(bundle, "phrase_matched", None)
        if phrase_matched is not None:
            payload["phrase_matched"] = phrase_matched
        if not concise:
            payload["diagnostics"] = {
                "match_mode": bundle.match_mode,
                "expanded_synonyms": bundle.expanded_synonyms,
            }

        # Honest post-budget pagination parity (anti-skip invariant: trim to 26 KiB FIRST)
        def _populate_pagination() -> None:
            shown = len(payload["results"])
            more_available = bundle.total > (safe_offset + shown)
            has_more = bool(more_available and (safe_offset + shown < 200) and shown > 0)
            payload["has_more"] = has_more
            if safe_offset > 0:
                payload["offset"] = safe_offset
            else:
                payload.pop("offset", None)
            if has_more:
                payload["next_offset"] = safe_offset + shown
            else:
                payload.pop("next_offset", None)

        self._enforce_budget(payload, trim_key="results")
        _populate_pagination()
        if _json_byte_len(payload) > V2_MAX_JSON_BYTES:
            self._enforce_budget(payload, trim_key="results")
            _populate_pagination()
        return payload

    # =======================================================================
    # Tool 3: get_law_context
    # =======================================================================

    def get_law_context(
        self,
        law: int | str,
        detail: str = "summary",
        include_dismissed: bool = False,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        """Return compact summary, outline, or relationship/MK context for a law."""
        with self._lock:
            return self._get_law_context_impl(
                law=law,
                detail=detail,
                include_dismissed=include_dismissed,
                response_format=response_format,
            )

    def _get_law_context_impl(
        self,
        law: int | str,
        detail: str = "summary",
        include_dismissed: bool = False,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        detail_val = (detail or "summary").strip().lower()
        if detail_val not in VALID_DETAILS:
            return _make_error(
                error_code="invalid_detail",
                message=f"Invalid detail: {detail!r}.",
                suggestion="Use one of valid_values.",
                valid_values=sorted(VALID_DETAILS),
            )
        concise = (response_format or "concise").strip().lower() != "detailed"
        work, err = self._resolve_law_arg(law)
        if err is not None:
            return err
        assert work is not None

        wid = int(work["id"])
        reg_type = self._work_reg_type(work)
        is_mk = reg_type == "PUTUSAN_MK"
        law_ref = self._law_ref_block(work, concise=concise, include_consolidation=True)

        structure, outline_lines = self._build_outline(wid, is_mk=is_mk)
        rel_groups, latest_amendment, integrity_withheld = self._build_relationships(
            wid, subject_work=work
        )
        rulings_active, rulings_all, dismissed_count = self._fetch_mk_rulings_for_law(
            wid, subject_work=work
        )
        served_rulings = rulings_all if include_dismissed else rulings_active
        upstream_warnings = self._build_upstream_parent_warnings(work, rel_groups)

        if detail_val == "outline":
            payload: dict[str, Any] = {
                "detail": "outline",
                "law": law_ref,
                "structure": structure,
                "outline": outline_lines,
            }
            return self._enforce_budget(payload, trim_key="outline")

        if detail_val == "relationships":
            trimmed_rels = {k: list(v) for k, v in rel_groups.items()}
            payload = {
                "detail": "relationships",
                "law": law_ref,
                "relationships": trimmed_rels,
                "latest_amendment": latest_amendment,
                "constitutional_court_rulings": list(served_rulings),
                "dismissed_count": dismissed_count,
                "include_dismissed": bool(include_dismissed),
            }
            if upstream_warnings:
                payload["upstream_parent_warnings"] = upstream_warnings
            if integrity_withheld > 0:
                payload["integrity_withheld_total"] = integrity_withheld
            # Keep total payload strictly within MCP response budget even for laws
            # with hundreds of implementing/related regulations (e.g. UU BUMN).
            trim_order = [
                "implemented_by",
                "related",
                "reviewed_by",
                "reviews",
                "implements",
                "ratifies",
                "ratified_by",
                "revokes",
                "amends",
                "revoked_by",
                "amended_by",
            ]
            for min_keep in (5, 3, 1):
                while len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > 24_000:
                    trimmed_any = False
                    for rkey in trim_order:
                        rlist = trimmed_rels.get(rkey)
                        if isinstance(rlist, list) and len(rlist) > min_keep:
                            trimmed_rels[rkey] = rlist[: max(min_keep, len(rlist) // 2)]
                            payload["relationships_truncated"] = True
                            trimmed_any = True
                            break
                    if not trimmed_any:
                        break
            return self._enforce_budget(payload, trim_key="constitutional_court_rulings")

        # detail == "summary"
        bab_lines = [line for line in outline_lines if line.startswith("BAB ")][:25]
        if is_mk and not bab_lines:
            bab_lines = outline_lines[:25]

        status_val = law_ref["status"]
        status_certain = law_ref["status_certain"]
        status_explanation = self._status_explanation(status_val, certain=status_certain, is_mk=is_mk)
        served_summary_rulings = served_rulings[:10]

        payload = {
            "detail": "summary",
            "law": law_ref,
            "status": status_val,
            "status_certain": status_certain,
            "status_explanation": status_explanation,
            "consolidation": law_ref.get("consolidation", {"available": False}),
            "structure": structure,
            "outline_top": bab_lines,
            "amendments_total": len(rel_groups.get("amended_by", [])),
            "court_reviews_total": len(rulings_all),
            "latest_amendment": latest_amendment,
            "constitutional_court_rulings": served_summary_rulings,
            "dismissed_count": dismissed_count,
        }
        if not is_mk:
            covered_perkaras = {
                str(r.get("perkara_number") or "").strip().casefold()
                for r in served_summary_rulings
                if r.get("perkara_number")
            }
            upheld_reviews = [
                rv
                for rv in rulings_all
                if str(rv.get("amar") or "").strip().lower() == "ditolak"
                and str(rv.get("decision_kind") or "putusan").strip().lower() == "putusan"
                and not (
                    str(rv.get("perkara_number") or "").strip()
                    and str(rv.get("perkara_number") or "").strip().casefold() in covered_perkaras
                )
            ]
            if upheld_reviews:
                upheld_reviews.sort(
                    key=lambda rv: (
                        str(rv.get("decided_at") or ""),
                        str(rv.get("perkara_number") or ""),
                    ),
                    reverse=True,
                )
                payload["constitutional_court_upheld_count"] = len(upheld_reviews)
                upheld_perkara_sample = list(
                    dict.fromkeys(
                        str(rv["perkara_number"]).strip()
                        for rv in upheld_reviews
                        if str(rv.get("perkara_number") or "").strip()
                    )
                )[:3]
                if upheld_perkara_sample:
                    payload["constitutional_court_upheld_perkara"] = upheld_perkara_sample
        if upstream_warnings:
            payload["upstream_parent_warnings"] = upstream_warnings
        if "status_note" in law_ref:
            payload["status_note"] = law_ref["status_note"]
        if is_mk:
            payload["decision_meta"] = self._mk_decision_meta_block(wid)
        if integrity_withheld > 0:
            payload["integrity_withheld_total"] = integrity_withheld
        return self._enforce_budget(payload, trim_key="constitutional_court_rulings")

    def _status_explanation(self, status: str, *, certain: bool, is_mk: bool) -> str:
        if is_mk:
            return (
                "Putusan Mahkamah Konstitusi. Gunakan read_law dengan selector "
                "'amar', 'pertimbangan', 'duduk perkara', 'dissent', atau 'all'."
            )
        base = {
            "berlaku": "Peraturan masih berlaku.",
            "diubah": "Peraturan berlaku dengan perubahan dari peraturan pengubah.",
            "dicabut": "Peraturan telah dicabut dan tidak berlaku lagi.",
            "tidak_berlaku": "Peraturan tidak berlaku lagi.",
        }.get(status, f"Status peraturan: {status}.")
        if not certain:
            base += " Catatan: status keberlakuan belum terverifikasi penuh; periksa relationships."
        return base

    def _build_outline(self, work_id: int, *, is_mk: bool) -> tuple[dict[str, Any], list[str]]:
        num_col = self._node_num_col
        lbl_col = self._node_label_col
        ord_col = self._node_order_col
        del_clause = "AND COALESCE(is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        rows = self._conn.execute(
            f"""
            SELECT id, parent_id, node_type, {num_col} AS node_number, {lbl_col} AS label, {ord_col} AS order_index
            FROM document_nodes
            WHERE work_id = ? {del_clause}
            ORDER BY {ord_col} ASC, id ASC
            """,
            (work_id,),
        ).fetchall()

        n_bab = 0
        n_pasal = 0
        has_penjelasan = False
        has_lampiran = False
        outline: list[str] = []
        pasal_nums: list[str] = []

        for r in rows:
            nt = str(r["node_type"] or "").lower()
            nn = str(r["node_number"] or "").strip()
            lbl = str(r["label"] or "").strip()
            if nt == "bab":
                n_bab += 1
                outline.append(f"BAB {nn}: {lbl}" if lbl else f"BAB {nn}")
            elif nt == "bagian":
                outline.append(f"  Bagian {nn}: {lbl}" if lbl else f"  Bagian {nn}")
            elif nt == "pasal":
                n_pasal += 1
                if nn:
                    pasal_nums.append(nn)
            elif "penjelasan" in nt:
                has_penjelasan = True
            elif nt == "lampiran":
                has_lampiran = True
            elif is_mk and nt in ("amar", "pertimbangan", "duduk_perkara", "dissent", "penutup"):
                outline.append(lbl or nt.replace("_", " ").title())

        if "document_appendices" in self._tables and not has_lampiran:
            app_cnt = self._conn.execute(
                "SELECT COUNT(*) FROM document_appendices WHERE work_id = ?", (work_id,)
            ).fetchone()[0]
            if int(app_cnt) > 0:
                has_lampiran = True

        if pasal_nums and not outline and not is_mk:
            outline.append(f"Pasal {pasal_nums[0]}-{pasal_nums[-1]} ({len(pasal_nums)} pasal)")
        if has_penjelasan:
            outline.append("Penjelasan")
        if has_lampiran:
            outline.append("Lampiran")

        if is_mk and n_pasal == 0:
            structure: dict[str, Any] = {
                "document_kind": "court_decision",
                "available_selectors": [
                    "amar", "pertimbangan", "duduk perkara", "dissent", "penutup", "find <term>", "all"
                ],
            }
        else:
            structure = {
                "n_bab": n_bab,
                "n_pasal": n_pasal,
                "has_penjelasan": has_penjelasan,
                "has_lampiran": has_lampiran,
            }
            if pasal_nums:
                structure["pasal_range"] = f"{pasal_nums[0]}-{pasal_nums[-1]}"
        return structure, outline

    def _build_relationships(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any] | None, int]:
        groups: dict[str, list[dict[str, Any]]] = {
            "amended_by": [],
            "amends": [],
            "revoked_by": [],
            "revokes": [],
            "implemented_by": [],
            "implements": [],
            "reviewed_by": [],
            "reviews": [],
            "ratifies": [],
            "ratified_by": [],
        }
        if "work_relationships" not in self._tables:
            return groups, None, 0

        subj = subject_work if subject_work is not None else (self._fetch_work_by_id(work_id) or {})
        subj_number = subj.get("number")
        subj_year = subj.get("year")

        rel_map_out = {
            "diubah_oleh": "amended_by",
            "mengubah": "amends",
            "dicabut_oleh": "revoked_by",
            "mencabut": "revokes",
            "dilaksanakan_oleh": "implemented_by",
            "melaksanakan": "implements",
            "diuji_oleh": "reviewed_by",
            "menguji": "reviews",
            "menetapkan": "ratifies",
            "ditetapkan_menjadi_uu": "ratified_by",
        }
        rel_map_in = {
            "mengubah": "amended_by",
            "diubah_oleh": "amends",
            "mencabut": "revoked_by",
            "dicabut_oleh": "revokes",
            "melaksanakan": "implemented_by",
            "dilaksanakan_oleh": "implements",
            "menguji": "reviewed_by",
            "diuji_oleh": "reviews",
            "ditetapkan_menjadi_uu": "ratifies",
            "menetapkan": "ratified_by",
        }

        rows = self._conn.execute(
            """
            SELECT * FROM work_relationships
            WHERE source_work_id = ? OR target_work_id = ?
            ORDER BY id ASC
            """,
            (work_id, work_id),
        ).fetchall()

        seen: set[tuple[str, int]] = set()
        withheld = 0
        for r in rows:
            d = self._row_dict(r) or {}
            src = int(d["source_work_id"])
            tgt = int(d["target_work_id"])
            rtype = str(d.get("relationship_type") or "").strip().lower()
            if src == work_id:
                bucket = rel_map_out.get(rtype)
                other_id = tgt
            else:
                bucket = rel_map_in.get(rtype)
                other_id = src
            if not bucket or (bucket, other_id) in seen:
                continue
            other = self._fetch_work_by_id(other_id)
            if other is None:
                continue
            # Never expose body-suppressed non-court edges
            if other.get("content_integrity") == "body_mismatch" and bucket not in ("reviewed_by", "reviews"):
                withheld += 1
                continue
            # R3 parity: filter out spurious/mislinked incoming amendment edges so
            # get_law_context(detail='relationships') never contradicts law.status.
            if bucket == "amended_by" and not _is_genuine_amender(
                other.get("title") or other.get("title_id"),
                subj_number,
                subj_year,
            ):
                continue
            seen.add((bucket, other_id))
            entry: dict[str, Any] = {
                "law_id": other_id,
                "citation": format_work_citation(other),
                "title": str(other.get("title") or ""),
                "year": int(other["year"]) if other.get("year") is not None else None,
                "status": self._work_status(other),
            }
            if d.get("scope") and d["scope"] != "unknown":
                entry["scope"] = str(d["scope"])
            aff = _parse_json_field(d.get("affected_pasal"), d.get("affected_pasal"))
            if aff:
                entry["affected_pasal"] = aff
            groups[bucket].append(entry)

        # Sort amended_by / revoked_by by year descending so latest amendment is first
        for key in ("amended_by", "revoked_by", "implemented_by", "reviewed_by", "ratified_by"):
            groups[key].sort(key=lambda e: (-(e.get("year") or 0), -int(e["law_id"])))
        latest_amendment = groups["amended_by"][0] if groups["amended_by"] else None
        return groups, latest_amendment, withheld

    def _genuine_amending_works(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return genuine amending laws ``[{"id": int, "citation": str, "year": int | None}]``."""
        if "work_relationships" not in self._tables:
            return []
        rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
        rows = self._conn.execute(
            f"""
            SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype
            FROM work_relationships
            WHERE (source_work_id = ? AND LOWER({rel_type_col}) = 'diubah_oleh')
               OR (target_work_id = ? AND LOWER({rel_type_col}) = 'mengubah')
            ORDER BY id ASC
            """,
            (work_id, work_id),
        ).fetchall()
        if not rows:
            return []

        subj = subject_work if subject_work is not None else (self._fetch_work_by_id(work_id) or {})
        subj_number = subj.get("number")
        subj_year = subj.get("year")

        seen_ids: set[int] = set()
        items: list[dict[str, Any]] = []
        for r in rows:
            src = int(r["source_work_id"])
            tgt = int(r["target_work_id"])
            rtype = str(r["rtype"] or "").strip().lower()
            cid = tgt if (rtype == "diubah_oleh" and src == work_id) else src
            if cid == work_id or cid in seen_ids:
                continue
            other = self._fetch_work_by_id(cid)
            if other is None:
                continue
            if other.get("content_integrity") == "body_mismatch":
                continue
            if not _is_genuine_amender(
                other.get("title") or other.get("title_id"),
                subj_number,
                subj_year,
            ):
                continue
            seen_ids.add(cid)
            items.append({
                "id": cid,
                "citation": format_work_citation(other),
                "year": int(other["year"]) if other.get("year") is not None else None,
            })
        items.sort(key=lambda item: (-(item.get("year") or 0), -int(item["id"])))
        return items

    def _latest_amendments_for_fallback(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Compact list of up to ``limit`` genuine amending instruments (citations + titles)."""
        amenders = self._genuine_amending_works(work_id, subject_work=subject_work)
        out: list[dict[str, Any]] = []
        for am in amenders[:limit]:
            aid = int(am["id"])
            aw = self._fetch_work_by_id(aid)
            entry: dict[str, Any] = {
                "law_id": aid,
                "citation": str(am.get("citation") or ""),
                "title": str((aw or {}).get("title") or ""),
            }
            if am.get("year") is not None:
                entry["year"] = int(am["year"])
            out.append(entry)
        return out

    def _search_hit_status_changer(
        self, work_id: int, status: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Return compact inline ``revoked_by`` or ``latest_amender`` for a search_legal row."""
        if "work_relationships" not in self._tables:
            return None
        if status == "diubah":
            amenders = self._genuine_amending_works(work_id)
            if not amenders:
                return None
            top = amenders[0]
            return ("latest_amender", {"law_id": int(top["id"]), "citation": str(top["citation"])})
        if status in ("dicabut", "tidak_berlaku"):
            rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
            rows = self._conn.execute(
                f"""
                SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype
                FROM work_relationships
                WHERE (source_work_id = ? AND LOWER({rel_type_col}) = 'dicabut_oleh')
                   OR (target_work_id = ? AND LOWER({rel_type_col}) = 'mencabut')
                ORDER BY id ASC
                """,
                (work_id, work_id),
            ).fetchall()
            repealers: list[tuple[int, int, str]] = []
            seen_ids: set[int] = set()
            for r in rows:
                src = int(r["source_work_id"])
                tgt = int(r["target_work_id"])
                rtype = str(r["rtype"] or "").strip().lower()
                rid = tgt if (rtype == "dicabut_oleh" and src == work_id) else src
                if rid == work_id or rid in seen_ids:
                    continue
                other = self._fetch_work_by_id(rid)
                if other is None or other.get("content_integrity") == "body_mismatch":
                    continue
                seen_ids.add(rid)
                yr = int(other["year"]) if other.get("year") is not None else 0
                repealers.append((yr, rid, format_work_citation(other)))
            if not repealers:
                return None
            repealers.sort(key=lambda item: (-item[0], -item[1]))
            _, top_id, top_cit = repealers[0]
            return ("revoked_by", {"law_id": top_id, "citation": top_cit})
        return None

    def _build_upstream_parent_warnings(
        self,
        work: dict[str, Any],
        rel_groups: dict[str, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        """Warn when an implementing regulation's parent (melaksanakan) is revoked or partially repealed."""
        if not _is_implementing_regulation_type(self._work_reg_type(work)):
            return []
        parent_entries = rel_groups.get("implements") or []
        if not parent_entries:
            return []

        rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
        warnings: list[dict[str, Any]] = []
        seen_parents: set[int] = set()
        for p_entry in parent_entries:
            pid = int(p_entry["law_id"])
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            parent = self._fetch_work_by_id(pid)
            if parent is None:
                continue
            parent_status = self._work_status(parent)
            parent_cit = format_work_citation(parent)
            status_note = str(parent.get("status_note") or parent.get("status_reason") or "")

            repealed_by: list[dict[str, Any]] = []
            seen_repealer_ids: set[int] = set()
            has_partial_repeal_edge = False
            has_any_repeal_edge = False
            if "work_relationships" in self._tables:
                scope_sel = "scope" if "scope" in self._rel_cols else "NULL AS scope"
                rev_rows = self._conn.execute(
                    f"""
                    SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype, {scope_sel}
                    FROM work_relationships
                    WHERE (source_work_id = ? AND LOWER({rel_type_col}) = 'dicabut_oleh')
                       OR (target_work_id = ? AND LOWER({rel_type_col}) = 'mencabut')
                    ORDER BY id ASC
                    """,
                    (pid, pid),
                ).fetchall()
                for rr in rev_rows:
                    has_any_repeal_edge = True
                    scope_val = str(rr["scope"] or "").strip().lower()
                    if scope_val == "partial":
                        has_partial_repeal_edge = True
                    repealer_id = (
                        int(rr["target_work_id"])
                        if str(rr["rtype"]) == "dicabut_oleh" and int(rr["source_work_id"]) == pid
                        else int(rr["source_work_id"])
                    )
                    if repealer_id in seen_repealer_ids:
                        continue
                    repealer = self._fetch_work_by_id(repealer_id)
                    if repealer is not None:
                        seen_repealer_ids.add(repealer_id)
                        repealed_by.append({
                            "law_id": repealer_id,
                            "citation": format_work_citation(repealer),
                        })

            is_repealed = parent_status in ("dicabut", "tidak_berlaku")
            is_partial_repeal = (
                parent_status == "sebagian_dicabut"
                or bool(_PARTIAL_REPEAL_NOTE_RE.search(status_note))
                or has_partial_repeal_edge
                or (has_any_repeal_edge and parent_status in ("berlaku", "diubah"))
            )
            if not (is_repealed or is_partial_repeal):
                continue

            repealed_by_top = repealed_by[:3]
            rep_str = ", ".join(r["citation"] for r in repealed_by_top)
            if is_repealed:
                rep_clause = f" (dicabut oleh {rep_str})" if rep_str else ""
                note = (
                    f"Peraturan induk {parent_cit} berstatus {parent_status}{rep_clause}. "
                    "Peraturan pelaksana tetap berlaku sepanjang tidak bertentangan dengan "
                    "peraturan penggantinya dan belum dicabut/diganti "
                    "(implementing regulations remain valid only insofar as they do not conflict "
                    "with the superseding statute)."
                )
            else:
                rep_clause = f" oleh {rep_str}" if rep_str else ""
                note = (
                    f"Peraturan induk {parent_cit} mengalami pencabutan sebagian{rep_clause} "
                    f"(status: {parent_status or 'berlaku'}). "
                    "Ketentuan peraturan pelaksana terkait bagian yang dicabut tetap berlaku "
                    "hanya sepanjang tidak bertentangan dengan peraturan penggantinya "
                    "(remains valid only insofar as it does not conflict with the superseding statute)."
                )

            warn_entry: dict[str, Any] = {
                "parent_law_id": pid,
                "parent_law": parent_cit,
                "parent_status": parent_status or "dicabut",
                "note": note,
            }
            if is_partial_repeal and not is_repealed:
                warn_entry["parent_status_reason"] = "partial_repeal"
            if repealed_by_top:
                warn_entry["repealed_by"] = repealed_by_top
            warnings.append(warn_entry)
            if len(warnings) >= _UPSTREAM_PARENT_WARNINGS_MAX:
                break
        return warnings

    def _collect_mk_decision_ids_for_work(self, work_id: int) -> set[int]:
        decision_ids: set[int] = set()
        rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
        if "work_relationships" in self._tables:
            r1 = self._conn.execute(
                f"""
                SELECT source_work_id AS did FROM work_relationships
                WHERE target_work_id = ? AND LOWER({rel_type_col}) = 'menguji'
                UNION
                SELECT target_work_id AS did FROM work_relationships
                WHERE source_work_id = ? AND LOWER({rel_type_col}) = 'diuji_oleh'
                """,
                (work_id, work_id),
            ).fetchall()
            decision_ids.update(int(r["did"]) for r in r1)

        cdap_law_col = "law_work_id" if "law_work_id" in self._cdap_cols else "target_work_id"
        if "court_decision_affected_pasal" in self._tables:
            if "base_law_work_id" in self._cdap_cols:
                r2 = self._conn.execute(
                    f"SELECT DISTINCT decision_work_id AS did FROM court_decision_affected_pasal WHERE {cdap_law_col} = ? OR base_law_work_id = ?",
                    (work_id, work_id),
                ).fetchall()
            else:
                r2 = self._conn.execute(
                    f"SELECT DISTINCT decision_work_id AS did FROM court_decision_affected_pasal WHERE {cdap_law_col} = ?",
                    (work_id,),
                ).fetchall()
            decision_ids.update(int(r["did"]) for r in r2)
        return decision_ids

    def _collect_mk_decision_ids_with_amenders(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
    ) -> tuple[set[int], dict[int, tuple[int, str]]]:
        """Collect direct MK decision IDs plus indirect ones linked to genuine amending laws."""
        direct_ids = self._collect_mk_decision_ids_for_work(work_id)
        via_amending: dict[int, tuple[int, str]] = {}
        amenders = self._genuine_amending_works(work_id, subject_work=subject_work)
        for amender in amenders:
            aid = int(amender["id"])
            acit = str(amender.get("citation") or "")
            for did in self._collect_mk_decision_ids_for_work(aid):
                if did in direct_ids or did in via_amending:
                    continue
                via_amending[did] = (aid, acit)
        return direct_ids, via_amending

    def _fetch_mk_rulings_for_law(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        if "court_decision_meta" not in self._tables:
            return [], [], 0

        direct_ids, via_amending = self._collect_mk_decision_ids_with_amenders(
            work_id, subject_work=subject_work
        )
        decision_ids = direct_ids | set(via_amending.keys())
        if not decision_ids:
            return [], [], 0

        placeholders = ",".join("?" for _ in decision_ids)
        rows = self._conn.execute(
            f"""
            SELECT * FROM court_decision_meta
            WHERE work_id IN ({placeholders})
              AND LOWER(lane) IN ('puu', 'skln', 'phpu', 'phpkada')
            ORDER BY COALESCE(decided_at, '') DESC, year DESC, work_id DESC
            """,
            sorted(decision_ids),
        ).fetchall()

        active: list[dict[str, Any]] = []
        all_rulings: list[dict[str, Any]] = []
        dismissed_count = 0

        for r in rows:
            cd = self._row_dict(r) or {}
            did = int(cd["work_id"])
            amar = str(cd.get("amar") or "").strip().lower() or None
            dec_kind = str(cd.get("decision_kind") or "putusan").strip().lower()
            is_dismissed = (amar in DISMISSED_AMARS) or (dec_kind != "putusan")
            via_info = via_amending.get(did)
            target_wid = via_info[0] if via_info is not None else work_id
            affected = self._affected_pasals_for_decision(did, target_work_id=target_wid)
            item: dict[str, Any] = {
                "law_id": did,
                "perkara_number": str(cd.get("perkara_number") or ""),
                "lane": str(cd.get("lane") or "").lower(),
                "decision_kind": dec_kind,
                "amar": amar,
                "decided_at": str(cd["decided_at"]) if cd.get("decided_at") else None,
                "year": int(cd["year"]) if cd.get("year") is not None else None,
                "affected_pasals": affected,
                "read_hint": f"read_law(law={did}, selector='amar')",
            }
            if via_info is not None:
                item["via_amending_law_id"] = via_info[0]
                if via_info[1]:
                    item["via_amending_law"] = via_info[1]
            if cd.get("amar_text"):
                item["verdict_text"] = make_bounded_snippet(str(cd["amar_text"]), max_len=240)
            all_rulings.append(item)
            if is_dismissed:
                dismissed_count += 1
            else:
                active.append(item)

        return active, all_rulings, dismissed_count

    def _affected_pasals_for_decision(
        self, decision_work_id: int, *, target_work_id: int | None = None
    ) -> list[dict[str, Any]]:
        if "court_decision_affected_pasal" not in self._tables:
            return []
        law_col = "law_work_id" if "law_work_id" in self._cdap_cols else "target_work_id"
        pasal_col = "pasal_number" if "pasal_number" in self._cdap_cols else "pasal"
        note_col = (
            "conditional_meaning"
            if "conditional_meaning" in self._cdap_cols
            else ("verdict_note" if "verdict_note" in self._cdap_cols else "NULL")
        )
        sub_scopes_expr = (
            "sub_scopes_json" if "sub_scopes_json" in self._cdap_cols else "NULL AS sub_scopes_json"
        )
        if target_work_id is not None:
            if "base_law_work_id" in self._cdap_cols:
                rows = self._conn.execute(
                    f"""
                    SELECT {pasal_col} AS pasal, effect_type, {note_col} AS verdict_note,
                           {sub_scopes_expr}, {law_col} AS target_work_id
                    FROM court_decision_affected_pasal
                    WHERE decision_work_id = ? AND ({law_col} = ? OR base_law_work_id = ?)
                    ORDER BY id ASC
                    """,
                    (decision_work_id, target_work_id, target_work_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"""
                    SELECT {pasal_col} AS pasal, effect_type, {note_col} AS verdict_note,
                           {sub_scopes_expr}, {law_col} AS target_work_id
                    FROM court_decision_affected_pasal
                    WHERE decision_work_id = ? AND {law_col} = ?
                    ORDER BY id ASC
                    """,
                    (decision_work_id, target_work_id),
                ).fetchall()
        else:
            rows = self._conn.execute(
                f"""
                SELECT {pasal_col} AS pasal, effect_type, {note_col} AS verdict_note,
                       {sub_scopes_expr}, {law_col} AS target_work_id
                FROM court_decision_affected_pasal
                WHERE decision_work_id = ?
                ORDER BY id ASC
                """,
                (decision_work_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            eff_type = str(r["effect_type"] or "")
            entry: dict[str, Any] = {
                "pasal": str(r["pasal"]),
                "effect_type": eff_type,
            }
            raw_sub = _parse_json_field(r["sub_scopes_json"], None)
            if isinstance(raw_sub, list) and raw_sub:
                entry["sub_scopes"] = [str(x) for x in raw_sub if x is not None]
            if eff_type.strip().lower() == "partially_struck":
                entry["effect_note"] = (
                    "Sebagian kata/frasa dihapus atau diubah oleh MK; ketentuan ini tetap berlaku "
                    "sebagaimana diubah (partial word/phrase excision — provision remains active as "
                    "rewritten, not full-article invalidation)."
                )
            if r["verdict_note"]:
                entry["note"] = str(r["verdict_note"])
            out.append(entry)
        return out

    def _mk_warnings_for_work(
        self, work_id: int
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        """Load compact active MK warnings indexed by Pasal for inline ``read_law`` attachment."""
        if (
            "court_decision_affected_pasal" not in self._tables
            or "court_decision_meta" not in self._tables
        ):
            return {}, {}, []
        law_col = "law_work_id" if "law_work_id" in self._cdap_cols else "target_work_id"
        pasal_col = "pasal_number" if "pasal_number" in self._cdap_cols else "pasal"
        note_col = (
            "cdap.conditional_meaning"
            if "conditional_meaning" in self._cdap_cols
            else ("cdap.verdict_note" if "verdict_note" in self._cdap_cols else "NULL")
        )
        sub_scopes_expr = (
            "cdap.sub_scopes_json" if "sub_scopes_json" in self._cdap_cols else "NULL AS sub_scopes_json"
        )
        kind_expr = "cdap.kind" if "kind" in self._cdap_cols else "'pasal' AS kind"
        cdap_amar_expr = "cdap.amar AS ap_amar" if "amar" in self._cdap_cols else "NULL AS ap_amar"

        if "base_law_work_id" in self._cdap_cols:
            where_law = f"(cdap.{law_col} = ? OR cdap.base_law_work_id = ?)"
            params: tuple[Any, ...] = (work_id, work_id)
        else:
            where_law = f"cdap.{law_col} = ?"
            params = (work_id,)

        rows = self._conn.execute(
            f"""
            SELECT cdap.{pasal_col} AS pasal,
                   cdap.effect_type AS effect_type,
                   {note_col} AS conditional_meaning,
                   {sub_scopes_expr},
                   {kind_expr},
                   {cdap_amar_expr},
                   cdm.perkara_number AS perkara_number,
                   cdm.amar AS cdm_amar,
                   cdm.decision_kind AS decision_kind,
                   cdm.decided_at AS decided_at,
                   cdm.work_id AS decision_work_id
            FROM court_decision_affected_pasal cdap
            JOIN court_decision_meta cdm ON cdm.work_id = cdap.decision_work_id
            WHERE {where_law}
              AND LOWER(cdm.lane) IN ('puu', 'skln', 'phpu', 'phpkada')
            ORDER BY COALESCE(cdm.decided_at, '') DESC, cdm.work_id DESC, cdap.id ASC
            """,
            params,
        ).fetchall()

        body_by_pasal: dict[str, list[dict[str, Any]]] = {}
        penj_by_pasal: dict[str, list[dict[str, Any]]] = {}
        whole_law: list[dict[str, Any]] = []

        for r in rows:
            dec_kind = str(r["decision_kind"] or "putusan").strip().lower()
            amar = str(r["ap_amar"] or r["cdm_amar"] or "").strip().lower()
            eff = str(r["effect_type"] or "").strip().lower()
            if dec_kind != "putusan" or amar in DISMISSED_AMARS or not eff:
                continue
            warning: dict[str, Any] = {
                "perkara_number": str(r["perkara_number"] or ""),
                "amar": amar or None,
                "effect_type": eff,
            }
            raw_sub = _parse_json_field(r["sub_scopes_json"], None)
            if isinstance(raw_sub, list) and raw_sub:
                warning["sub_scopes"] = [str(x) for x in raw_sub if x is not None]
            cond = str(r["conditional_meaning"] or "").strip()
            if cond:
                warning["conditional_meaning"] = make_bounded_snippet(cond, max_len=280)

            pasal_tok = str(r["pasal"] or "").strip().upper()
            pasal_tok = re.sub(r"^PASAL\s+", "", pasal_tok).strip()
            kind_val = str(r["kind"] or "pasal").strip().lower()
            if eff in ("whole_law_struck", "whole_law_conditional") or pasal_tok in ("", "*"):
                whole_law.append(warning)
            elif "penjelasan" in kind_val:
                penj_by_pasal.setdefault(pasal_tok, []).append(warning)
            else:
                body_by_pasal.setdefault(pasal_tok, []).append(warning)

        return body_by_pasal, penj_by_pasal, whole_law

    def _attach_mk_warnings_to_sections(
        self, work_id: int, sections: list[dict[str, Any]]
    ) -> None:
        """Attach compact ``mk_warnings`` onto matching Pasal/Penjelasan Pasal sections."""
        if not sections:
            return
        body_by_pasal, penj_by_pasal, whole_law = self._mk_warnings_for_work(work_id)
        if not body_by_pasal and not penj_by_pasal and not whole_law:
            return
        for sec in sections:
            st = str(sec.get("type") or "").strip().lower()
            is_penj = st in ("penjelasan_pasal", "penjelasan_ayat")
            is_body_prov = st in ("pasal", "ayat", "angka", "huruf", "butir")
            if not (is_penj or is_body_prov):
                continue

            pasal_keys: list[str] = []
            num_raw = str(sec.get("number") or "").strip().upper()
            if st in ("pasal", "penjelasan_pasal") and num_raw:
                pasal_keys.append(num_raw)
            lbl = str(sec.get("label") or "")
            for m in _SECTION_PASAL_EXTRACT_RE.finditer(lbl):
                pk = m.group(1).strip().upper()
                if pk not in pasal_keys:
                    pasal_keys.append(pk)

            bucket = penj_by_pasal if is_penj else body_by_pasal
            matched: list[dict[str, Any]] = []
            seen_sig: set[tuple[str, str, str]] = set()
            for pk in pasal_keys:
                for w in bucket.get(pk, ()):
                    sig = (
                        str(w.get("perkara_number") or ""),
                        str(w.get("effect_type") or ""),
                        str(w.get("sub_scopes") or ""),
                    )
                    if sig not in seen_sig:
                        seen_sig.add(sig)
                        matched.append(dict(w))
            if is_body_prov:
                for w in whole_law:
                    sig = (
                        str(w.get("perkara_number") or ""),
                        str(w.get("effect_type") or ""),
                        "",
                    )
                    if sig not in seen_sig:
                        seen_sig.add(sig)
                        matched.append(dict(w))
            if matched:
                sec["mk_warnings"] = matched[:5]

    def _mk_read_decision_meta(
        self, work_id: int, nodes: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Compact ``decision_meta`` fast-read header for ``read_law(PUTUSAN_MK)``."""
        if "court_decision_meta" not in self._tables:
            return None
        row = self._conn.execute(
            "SELECT * FROM court_decision_meta WHERE work_id = ?", (work_id,)
        ).fetchone()
        if not row:
            return None
        cd = self._row_dict(row) or {}
        amar_raw = str(cd.get("amar_text") or "").strip()
        if not amar_raw:
            for n in nodes:
                if str(n.get("node_type") or "").strip().lower() == "amar":
                    amar_raw = self._render_node_subtree_text(nodes, n)
                    if amar_raw:
                        break
        if not amar_raw:
            amar_raw = str(cd.get("summary") or "").strip()
        return {
            "perkara_number": cd.get("perkara_number"),
            "amar": cd.get("amar"),
            "decided_at": str(cd["decided_at"]) if cd.get("decided_at") else None,
            "amar_summary": make_bounded_snippet(amar_raw, max_len=600) if amar_raw else None,
            "affected_pasals": self._affected_pasals_for_decision(work_id)[:20],
        }

    def _mk_decision_meta_block(self, work_id: int) -> dict[str, Any] | None:
        if "court_decision_meta" not in self._tables:
            return None
        row = self._conn.execute(
            "SELECT * FROM court_decision_meta WHERE work_id = ?", (work_id,)
        ).fetchone()
        if not row:
            return None
        cd = self._row_dict(row) or {}
        return {
            "perkara_number": cd.get("perkara_number"),
            "lane": cd.get("lane"),
            "decision_kind": cd.get("decision_kind"),
            "amar": cd.get("amar"),
            "jenis_pengujian": cd.get("jenis_pengujian"),
            "has_dissent": bool(cd.get("has_dissent")),
            "decided_at": cd.get("decided_at"),
            "year": cd.get("year"),
            "affected_pasals": self._affected_pasals_for_decision(work_id),
        }

    # =======================================================================
    # Tool 4: read_law
    # =======================================================================

    def read_law(
        self,
        law: int | str,
        selector: str,
        versi: str = "asli",
        include_penjelasan: bool = False,
        include_cross_refs: bool = False,
        include_law_metadata: bool = True,
        max_chars: int = READ_DEFAULT_MAX_CHARS,
        cursor: str | None = None,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        """Read structural units from a statute or MK decision (asli or terkini)."""
        with self._lock:
            return self._read_law_impl(
                law=law,
                selector=selector,
                versi=versi,
                include_penjelasan=include_penjelasan,
                include_cross_refs=include_cross_refs,
                include_law_metadata=include_law_metadata,
                max_chars=max_chars,
                cursor=cursor,
                response_format=response_format,
            )

    def _read_law_impl(
        self,
        law: int | str,
        selector: str,
        versi: str = "asli",
        include_penjelasan: bool = False,
        include_cross_refs: bool = False,
        include_law_metadata: bool = True,
        max_chars: int = READ_DEFAULT_MAX_CHARS,
        cursor: str | None = None,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        versi_val = (versi or "asli").strip().lower()
        if versi_val not in VALID_VERSI:
            return _make_error(
                error_code="invalid_versi",
                message=f"Invalid versi: {versi!r}.",
                suggestion="Use 'asli' or 'terkini'.",
                valid_values=sorted(VALID_VERSI),
            )

        fmt = (response_format or "concise").strip().lower()
        markdown_mode = fmt == "markdown"
        concise = True if markdown_mode else (fmt != "detailed")

        raw_sel = (selector or "").strip()
        if not raw_sel:
            return _make_error(
                error_code="invalid_selector",
                message="selector is required.",
                suggestion="Use e.g. 'pasal 27', 'pasal 27-30', 'bab III', 'penjelasan', 'lampiran', or 'amar'.",
            )

        # Reject source/pdf/sumber selectors cleanly (no archived PDFs in offline mirror)
        raw_parts = [p.strip() for p in raw_sel.split(",") if p.strip()]
        if any(_SOURCE_SELECTOR_RE.match(p) for p in raw_parts):
            return _make_error(
                error_code="source_archive_unavailable",
                message="Archived source PDF selectors ('source ...') are unavailable in the offline frozen mirror.",
                suggestion="Read parsed structural units instead (e.g. 'pasal N', 'bab III', 'lampiran', 'penjelasan', or 'amar').",
                example_call=f"read_law(law={json.dumps(law)}, selector='pasal 1-5')",
            )

        if len(raw_parts) > MAX_COMPOSITE_SELECTOR_PARTS:
            return _make_error(
                error_code="invalid_selector",
                message=f"Composite comma selector allows at most {MAX_COMPOSITE_SELECTOR_PARTS} items (got {len(raw_parts)}).",
                suggestion="Split into multiple read_law calls or use a range like 'pasal 1-5'.",
            )

        offset = _decode_cursor(cursor)
        if offset is None:
            return _make_error(
                error_code="invalid_cursor",
                message=f"Invalid cursor: {cursor!r}.",
                suggestion="Pass the exact next_cursor returned by a prior truncated read_law response.",
            )

        try:
            req_chars = int(max_chars or READ_DEFAULT_MAX_CHARS)
        except (TypeError, ValueError):
            req_chars = READ_DEFAULT_MAX_CHARS
        safe_max_chars = max(READ_MIN_MAX_CHARS, min(READ_HARD_MAX_CHARS, req_chars))

        work, err = self._resolve_law_arg(law)
        if err is not None:
            return err
        assert work is not None
        wid = int(work["id"])

        # Parse all comma-separated selector specs first
        parsed_specs: list[dict[str, Any]] = []
        for part in raw_parts:
            spec = self._parse_single_selector(part)
            if spec is None:
                return _make_error(
                    error_code="invalid_selector",
                    message=f"Unsupported selector syntax: {part!r}.",
                    suggestion=(
                        "Use 'pasal N', 'pasal A-B', 'pasal N ayat (M)', 'bab III', 'bab V-VII', "
                        "'pasal 2 > pasal 8', 'menimbang', 'penutup', 'penjelasan', 'lampiran', "
                        "'amar', 'pertimbangan', or 'all'."
                    ),
                    example_call=f"get_law_context(law={wid}, detail='outline')",
                )
            parsed_specs.append(spec)

        # Load nodes from either consolidated tree (versi='terkini') or document_nodes (versi='asli').
        # Graceful versi='terkini' fallback: when no published consolidation exists yet, serve
        # versi='asli' with explicit fallback metadata + latest amending citations rather than an error.
        consolidation_meta: dict[str, Any] = {}
        terkini_fallback = False
        fallback_amendments: list[dict[str, Any]] = []
        effective_versi = versi_val
        if versi_val == "terkini":
            nodes, consolidation_meta, cv_err = self._load_consolidated_nodes(wid)
            if cv_err is not None:
                terkini_fallback = True
                effective_versi = "asli"
                nodes = self._load_asli_nodes(wid)
                fallback_amendments = self._latest_amendments_for_fallback(
                    wid, subject_work=work, limit=5
                )
        else:
            nodes = self._load_asli_nodes(wid)

        sections: list[dict[str, Any]] = []
        missing: list[str] = []
        narrower_selectors: list[str] = []
        requested_pasal_nums: list[str] = []
        seen_section_ids: set[str] = set()

        for spec in parsed_specs:
            matched, narrow, req_pasals = self._select_sections(wid, nodes, spec)
            requested_pasal_nums.extend(req_pasals)
            for ns in narrow:
                if ns not in narrower_selectors:
                    narrower_selectors.append(ns)
            if not matched:
                missing.append(spec["raw"])
            for sec in matched:
                sec_key = str(sec.get("_uid") or f"{sec.get('type')}:{sec.get('label')}")
                if sec_key not in seen_section_ids:
                    seen_section_ids.add(sec_key)
                    sections.append(sec)

        # Optional penjelasan_pasal attachment
        if include_penjelasan and requested_pasal_nums:
            for pnum in dict.fromkeys(requested_pasal_nums):
                penj_secs = self._find_penjelasan_pasal(nodes, pnum)
                for ps in penj_secs:
                    sec_key = str(ps.get("_uid") or f"penj:{pnum}")
                    if sec_key not in seen_section_ids:
                        seen_section_ids.add(sec_key)
                        sections.append(ps)

        # Optional cross-reference extraction
        cross_refs: list[dict[str, Any]] = []
        if include_cross_refs:
            seen_xr: set[str] = set()
            for sec in sections:
                for m in _CROSS_REF_RE.finditer(str(sec.get("text") or "")):
                    p_tok = m.group(1)
                    ay_tok = m.group(2)
                    ext_num = m.group(3)
                    ext_yr = m.group(4)
                    ref_label = f"Pasal {p_tok}" + (f" ayat ({ay_tok})" if ay_tok else "")
                    if ext_num and ext_yr:
                        ref_label += f" ({ext_num}/{ext_yr})"
                    if ref_label not in seen_xr:
                        seen_xr.add(ref_label)
                        cross_refs.append({
                            "reference": ref_label,
                            "pasal": p_tok,
                            "ayat": ay_tok,
                            "external": bool(ext_num),
                        })

        # Strip internal keys & prepare law metadata block
        clean_sections = [
            {k: v for k, v in s.items() if not k.startswith("_")}
            for s in sections
        ]
        is_mk_work = self._work_reg_type(work) == "PUTUSAN_MK"
        if not is_mk_work:
            self._attach_mk_warnings_to_sections(wid, clean_sections)
        if include_law_metadata:
            law_block = self._law_ref_block(work, concise=concise, include_consolidation=True)
        else:
            law_block = {"law_id": wid, "citation": format_work_citation(work)}

        base_payload: dict[str, Any] = {
            "law": law_block,
            "selector": raw_sel,
            "versi": effective_versi,
        }
        if versi_val == "terkini":
            if terkini_fallback:
                base_payload["requested_versi"] = "terkini"
                base_payload["served_versi"] = "asli"
                base_payload["consolidation_available"] = False
                base_payload["latest_amendments"] = fallback_amendments
                if fallback_amendments:
                    am_cits = ", ".join(a["citation"] for a in fallback_amendments if a.get("citation"))
                    base_payload["note"] = (
                        "No published consolidated text (versi='terkini') exists yet for this law; "
                        f"serving original text (versi='asli') together with latest_amendments ({am_cits}). "
                        "Inspect those amending instruments for subsequent modifications."
                    )
                else:
                    base_payload["note"] = (
                        "No published consolidated text (versi='terkini') exists yet for this law; "
                        "serving original text (versi='asli')."
                    )
            else:
                base_payload.update(consolidation_meta)
        if is_mk_work:
            dec_meta = self._mk_read_decision_meta(wid, nodes)
            if dec_meta is not None:
                base_payload["decision_meta"] = dec_meta
        matched_vias = [
            str(s["matched_via"]) for s in clean_sections if s.get("matched_via")
        ]
        if matched_vias:
            base_payload["matched_via"] = matched_vias[0]
        if narrower_selectors:
            base_payload["narrower_selectors"] = narrower_selectors[:12]
        if include_cross_refs:
            base_payload["cross_refs"] = cross_refs[:30]
        if missing:
            base_payload["missing"] = missing

        # Paginate & strictly enforce both safe_max_chars AND V2_MAX_JSON_BYTES (26 KiB)!
        return self._paginate_read_payload(
            base_payload=base_payload,
            sections=clean_sections,
            offset=offset,
            max_chars=safe_max_chars,
            markdown_mode=markdown_mode,
        )

    def _parse_single_selector(self, part: str) -> dict[str, Any] | None:
        raw = part.strip()
        low = re.sub(r"\s+", " ", raw.lower())
        if not low:
            return None

        # Named parts & MK selectors
        if low in _PART_ALIASES:
            return {"kind": "part", "part": _PART_ALIASES[low], "raw": raw}

        # find <term>
        fm = _FIND_RE.match(raw)
        if fm:
            return {"kind": "find", "term": fm.group(1).strip(), "raw": raw}

        # Scoped omnibus: "pasal 2 > pasal 8" or "bab IV > pasal 81"
        om = _SCOPED_OMNIBUS_RE.match(low)
        if om:
            return {
                "kind": "scoped_omnibus",
                "outer_type": om.group(1).lower(),
                "outer_num": om.group(2).upper(),
                "inner_pasal": om.group(3).upper(),
                "ayat": om.group(4),
                "raw": raw,
            }

        # penjelasan pasal N
        ppm = _PENJELASAN_PASAL_RE.match(low)
        if ppm:
            return {"kind": "penjelasan_pasal", "pasal": ppm.group(1).upper(), "raw": raw}

        # lampiran / lampiran I
        lm = _LAMPIRAN_RE.match(low)
        if lm:
            idx = lm.group(1).upper() if lm.group(1) else None
            return {"kind": "lampiran", "index": idx, "raw": raw}

        # bab V-VII
        brm = _BAB_RANGE_RE.match(low)
        if brm:
            return {
                "kind": "bab_range",
                "start": brm.group(1).upper(),
                "end": brm.group(2).upper(),
                "raw": raw,
            }

        # bab III
        bm = _BAB_SINGLE_RE.match(low)
        if bm:
            return {"kind": "bab", "bab": bm.group(1).upper(), "raw": raw}

        # pasal A-B
        prm = _PASAL_RANGE_RE.match(low)
        if prm:
            return {
                "kind": "pasal_range",
                "start": prm.group(1).upper(),
                "end": prm.group(2).upper(),
                "raw": raw,
            }

        # pasal N [ayat (M)]
        pm = _PASAL_SINGLE_RE.match(low)
        if pm:
            return {
                "kind": "pasal",
                "pasal": pm.group(1).upper(),
                "ayat": pm.group(2),
                "raw": raw,
            }

        return None

    def _load_asli_nodes(self, work_id: int) -> list[dict[str, Any]]:
        num_col = self._node_num_col
        lbl_col = self._node_label_col
        ord_col = self._node_order_col
        del_clause = "AND COALESCE(is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        rows = self._conn.execute(
            f"""
            SELECT id, parent_id, node_type, {num_col} AS node_number, {lbl_col} AS label, content_text, {ord_col} AS order_index
            FROM document_nodes
            WHERE work_id = ? {del_clause}
            ORDER BY {ord_col} ASC, id ASC
            """,
            (work_id,),
        ).fetchall()
        return [self._row_dict(r) or {} for r in rows]

    def _load_consolidated_nodes(
        self, work_id: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
        if "consolidation_versions" not in self._tables:
            return [], {}, _make_error(
                error_code="consolidation_unavailable",
                message=f"No published consolidated version exists for law_id={work_id}.",
                suggestion="Call read_law with versi='asli' and inspect amending laws via get_law_context(detail='relationships').",
            )
        status_clause = "AND status = 'published'" if "status" in self._cv_cols else ""
        row = self._conn.execute(
            f"""
            SELECT * FROM consolidation_versions
            WHERE work_id = ? {status_clause}
            ORDER BY version_no DESC, id DESC
            LIMIT 1
            """,
            (work_id,),
        ).fetchone()
        if not row:
            return [], {}, _make_error(
                error_code="consolidation_unavailable",
                message=f"No published consolidated version exists for law_id={work_id}.",
                suggestion="Call read_law with versi='asli' and inspect amending laws via get_law_context(detail='relationships').",
            )
        cv = self._row_dict(row) or {}
        tree = _parse_json_field(cv.get("tree_json") if "tree_json" in cv else cv.get("tree"), {})
        provenance = _parse_json_field(
            cv.get("provenance") if "provenance" in cv else cv.get("amender_refs_json"), {}
        )

        raw_nodes: list[dict[str, Any]] = []
        changed_parts: list[str] = []
        deleted_same_number: list[str] = []
        article_amendments: dict[str, Any] = {}

        if isinstance(tree, list):
            raw_nodes = [n for n in tree if isinstance(n, dict)]
        elif isinstance(tree, dict):
            raw_nodes = [n for n in (tree.get("nodes") or []) if isinstance(n, dict)]
            changed_parts = list(tree.get("changed_parts") or [])
            deleted_same_number = list(tree.get("deleted_same_number") or [])
            article_amendments = dict(tree.get("article_amendments") or {})

        # Normalize node dict keys so selector logic works identically on asli and terkini
        normalized: list[dict[str, Any]] = []
        for idx, n in enumerate(raw_nodes):
            normalized.append({
                "id": n.get("id", idx + 1),
                "parent_id": n.get("parent_id"),
                "node_type": n.get("node_type") or n.get("type") or "pasal",
                "node_number": n.get("node_number") or n.get("number") or "",
                "label": n.get("label") or n.get("heading") or "",
                "content_text": n.get("content_text") or n.get("text") or "",
                "order_index": n.get("order_index", idx),
                "amended_by": n.get("amended_by"),
                "change_kind": n.get("change_kind"),
            })
            if n.get("change_kind") and not changed_parts:
                p_lbl = f"Pasal {n.get('node_number')}" if n.get("node_number") else str(n.get("label") or "")
                if p_lbl:
                    changed_parts.append(p_lbl)

        meta: dict[str, Any] = {
            "served_version_no": int(cv.get("version_no") or 1),
            "served_version_id": int(cv["id"]),
            "provenance": provenance if isinstance(provenance, dict) else {},
            "changed_parts": changed_parts,
            "deleted_same_number": deleted_same_number,
            "article_amendments": article_amendments,
        }
        return normalized, meta, None

    def _children_of(self, nodes: list[dict[str, Any]], parent_id: Any) -> list[dict[str, Any]]:
        return [n for n in nodes if n.get("parent_id") == parent_id]

    def _render_node_subtree_text(
        self, nodes: list[dict[str, Any]], root: dict[str, Any]
    ) -> str:
        parts: list[str] = []
        own_text = str(root.get("content_text") or "").strip()
        if own_text:
            parts.append(own_text)
        for child in self._children_of(nodes, root.get("id")):
            ct = str(child.get("node_type") or "").lower()
            cn = str(child.get("node_number") or "").strip()
            c_body = self._render_node_subtree_text(nodes, child)
            if not c_body:
                continue
            if ct == "ayat" and cn and not c_body.startswith(f"({cn})"):
                parts.append(f"({cn}) {c_body}")
            elif ct in ("huruf", "angka") and cn and not c_body.startswith(f"{cn}."):
                parts.append(f"{cn}. {c_body}")
            elif ct == "pasal" and cn:
                parts.append(f"Pasal {cn}\n{c_body}")
            else:
                parts.append(c_body)
        return "\n".join(parts).strip()

    def _node_to_section(
        self, nodes: list[dict[str, Any]], node: dict[str, Any], *, override_text: str | None = None
    ) -> dict[str, Any]:
        nt = str(node.get("node_type") or "").lower()
        nn = str(node.get("node_number") or "").strip()
        lbl = str(node.get("label") or "").strip()
        if not lbl:
            if nt == "pasal" and nn:
                lbl = f"Pasal {nn}"
            elif nt == "bab" and nn:
                lbl = f"BAB {nn}"
            else:
                lbl = nt.replace("_", " ").title()
        text = override_text if override_text is not None else self._render_node_subtree_text(nodes, node)
        sec: dict[str, Any] = {
            "_uid": f"node:{node.get('id')}",
            "type": nt,
            "label": lbl,
            "text": text,
        }
        if nn:
            sec["number"] = nn
        if node.get("amended_by"):
            sec["amended_by"] = node["amended_by"]
        return sec

    def _find_penjelasan_pasal(
        self, nodes: list[dict[str, Any]], pasal_num: str
    ) -> list[dict[str, Any]]:
        target = pasal_num.upper()
        out: list[dict[str, Any]] = []
        for n in nodes:
            nt = str(n.get("node_type") or "").lower()
            nn = str(n.get("node_number") or "").strip().upper()
            if nt == "penjelasan_pasal" and nn == target:
                out.append(self._node_to_section(nodes, n))
        return out

    def _find_embedded_amending_clause_sections(
        self,
        nodes: list[dict[str, Any]],
        target_pasal: str,
        *,
        ayat: str | None = None,
        scope_nodes: list[dict[str, Any]] | None = None,
        outer_prefix: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fallback for inserted/amended articles defined inside amending clauses (angka/pasal).

        Matches enclosing amending-clause nodes whose own ``content_text`` defines
        ``Pasal <target_pasal>`` (avoiding mere cross-references like
        ``sebagaimana dimaksud dalam Pasal 60B``). Prefers the tightest descendant
        node (e.g. ``angka 13`` under ``Pasal I``) over its outer parent container.
        """
        t = target_pasal.strip().upper()
        if not t:
            return []
        m_alnum = re.fullmatch(r"(\d+)([A-Z]+)", t)
        tok_pat = (
            rf"{re.escape(m_alnum.group(1))}\s*{re.escape(m_alnum.group(2))}"
            if m_alnum
            else re.escape(t)
        )
        heading_re = re.compile(
            rf"(?:^|\n)\s*[\"'“”‘’]?\s*Pasal\s+{tok_pat}(?![A-Za-z0-9])(?:\s*$|\s*\n|\s*\(1\)|\s+[A-Z])",
            re.IGNORECASE,
        )
        amending_re = re.compile(
            rf"(?:disisipkan|ditambahkan|diubah|dihapus)[^\n]{{0,160}}\bPasal\s+{tok_pat}(?![A-Za-z0-9])"
            rf"|\bPasal\s+{tok_pat}(?![A-Za-z0-9])\s+(?:diubah|dihapus|disisipkan|ditambahkan|sehingga\s+berbunyi|berbunyi\s+sebagai\s+berikut)",
            re.IGNORECASE,
        )
        bare_pasal_re = re.compile(rf"\bPasal\s+{tok_pat}(?![A-Za-z0-9])", re.IGNORECASE)

        pool = scope_nodes if scope_nodes is not None else nodes
        nodes_by_id = {n.get("id"): n for n in nodes if n.get("id") is not None}

        # Collect (priority, node) where lower priority = stronger definition signal
        # Priority 0: standalone heading "\nPasal 60B"
        # Priority 1: amending verb intro ("disisipkan ... Pasal 60B" / "Pasal 60B diubah ...")
        # Priority 2: non-cross-ref "Pasal 60B" inside an angka / Roman-Pasal amending clause
        scored_matches: list[tuple[int, dict[str, Any]]] = []
        for n in pool:
            nt = str(n.get("node_type") or "").strip().lower()
            if nt not in ("angka", "pasal", "huruf", "ayat", "butir"):
                continue
            own_text = str(n.get("content_text") or "")
            if not own_text:
                continue
            if heading_re.search(own_text):
                scored_matches.append((0, n))
            elif amending_re.search(own_text):
                scored_matches.append((1, n))
            elif nt == "angka" or (nt == "pasal" and _roman_to_int(str(n.get("node_number") or "")) is not None):
                for bm in bare_pasal_re.finditer(own_text):
                    prefix = own_text[max(0, bm.start() - 60) : bm.start()]
                    if not _CROSS_REF_PREFIX_RE.search(prefix):
                        scored_matches.append((2, n))
                        break

        if not scored_matches:
            return []

        best_prio = min(p for p, _ in scored_matches)
        # Keep strong definition matches (prio 0 and 1 together, or prio 2 only if nothing stronger)
        max_allowed_prio = 1 if best_prio <= 1 else 2
        matched_nodes = [n for p, n in scored_matches if p <= max_allowed_prio]

        # Drop any ancestor node when one of its descendants already matched so we
        # return the tightest enclosing amending clause (e.g. angka 13 instead of all Pasal I).
        matched_ids = {n.get("id") for n in matched_nodes if n.get("id") is not None}
        tightest_nodes: list[dict[str, Any]] = []
        for n in matched_nodes:
            nid = n.get("id")
            desc_ids = {d.get("id") for d in self._descendants(nodes, nid)} if nid is not None else set()
            if desc_ids & matched_ids:
                continue
            tightest_nodes.append(n)

        out: list[dict[str, Any]] = []
        for n in tightest_nodes:
            nt = str(n.get("node_type") or "").strip().lower()
            nn = str(n.get("node_number") or "").strip()
            sec = self._node_to_section(nodes, n)

            # Build an informative label showing enclosing amending clause + target Pasal
            parent = nodes_by_id.get(n.get("parent_id"))
            parent_nt = str(parent.get("node_type") or "").strip().lower() if parent else ""
            parent_nn = str(parent.get("node_number") or "").strip() if parent else ""
            if outer_prefix:
                if nt == "angka" and nn:
                    lbl = f"{outer_prefix} angka {nn} > Pasal {t}"
                else:
                    lbl = f"{outer_prefix} > Pasal {t}"
            elif nt == "angka" and nn and parent_nt == "pasal" and parent_nn:
                lbl = f"Pasal {parent_nn} angka {nn} (Pasal {t})"
            elif nt == "angka" and nn:
                lbl = f"Angka {nn} (Pasal {t})"
            elif nt == "pasal" and nn:
                lbl = f"Pasal {nn} (Pasal {t})"
            else:
                lbl = f"{sec['label']} (Pasal {t})"
            if ayat:
                lbl = f"{lbl} ayat ({ayat})"

            sec["label"] = lbl
            sec["matched_via"] = "embedded_amending_clause"
            out.append(sec)
        return out

    def _select_sections(
        self, work_id: int, nodes: list[dict[str, Any]], spec: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        kind = spec["kind"]
        sections: list[dict[str, Any]] = []
        narrower: list[str] = []
        req_pasals: list[str] = []

        if kind == "pasal":
            target = spec["pasal"]
            ayat = spec.get("ayat")
            req_pasals.append(target)
            for n in nodes:
                if str(n.get("node_type") or "").lower() == "pasal" and str(n.get("node_number") or "").strip().upper() == target:
                    # Check if omnibus parent with nested Pasal children
                    nested_pasals = [
                        c for c in self._children_of(nodes, n.get("id"))
                        if str(c.get("node_type") or "").lower() == "pasal"
                    ]
                    if nested_pasals:
                        for np in nested_pasals[:12]:
                            npn = str(np.get("node_number") or "").strip()
                            if npn:
                                narrower.append(f"pasal {target} > pasal {npn}")
                    if ayat:
                        ayat_node = next(
                            (
                                c for c in self._children_of(nodes, n.get("id"))
                                if str(c.get("node_type") or "").lower() == "ayat"
                                and str(c.get("node_number") or "").strip() == str(ayat)
                            ),
                            None,
                        )
                        if ayat_node:
                            sec = self._node_to_section(nodes, ayat_node)
                            sec["label"] = f"Pasal {target} ayat ({ayat})"
                            sections.append(sec)
                        else:
                            # Check inline "(M)" in pasal text
                            full = self._render_node_subtree_text(nodes, n)
                            m = re.search(rf"\({re.escape(str(ayat))}\)\s*[^\n]+", full)
                            if m:
                                sec = self._node_to_section(nodes, n, override_text=m.group(0).strip())
                                sec["label"] = f"Pasal {target} ayat ({ayat})"
                                sections.append(sec)
                    else:
                        sections.append(self._node_to_section(nodes, n))
            if not sections:
                sections.extend(
                    self._find_embedded_amending_clause_sections(nodes, target, ayat=ayat)
                )
            return sections, narrower, req_pasals

        if kind == "pasal_range":
            start, end = spec["start"], spec["end"]
            for n in nodes:
                if str(n.get("node_type") or "").lower() == "pasal":
                    nn = str(n.get("node_number") or "").strip().upper()
                    if nn and _pasal_in_range(nn, start, end):
                        req_pasals.append(nn)
                        sections.append(self._node_to_section(nodes, n))
            return sections, narrower, req_pasals

        if kind == "scoped_omnibus":
            outer_type = spec["outer_type"]
            outer_num = spec["outer_num"]
            inner_pasal = spec["inner_pasal"]
            ayat = spec.get("ayat")
            req_pasals.append(inner_pasal)
            for n in nodes:
                if str(n.get("node_type") or "").lower() == outer_type and str(n.get("node_number") or "").strip().upper() == outer_num:
                    # Collect all descendants of outer node
                    desc = self._descendants(nodes, n.get("id"))
                    for d in desc:
                        if str(d.get("node_type") or "").lower() == "pasal" and str(d.get("node_number") or "").strip().upper() == inner_pasal:
                            if ayat:
                                a_node = next(
                                    (
                                        c for c in self._children_of(nodes, d.get("id"))
                                        if str(c.get("node_type") or "").lower() == "ayat"
                                        and str(c.get("node_number") or "").strip() == str(ayat)
                                    ),
                                    None,
                                )
                                if a_node:
                                    sec = self._node_to_section(nodes, a_node)
                                    sec["label"] = f"{outer_type.title()} {outer_num} > Pasal {inner_pasal} ayat ({ayat})"
                                    sections.append(sec)
                                    continue
                            sec = self._node_to_section(nodes, d)
                            sec["label"] = f"{outer_type.title()} {outer_num} > Pasal {inner_pasal}"
                            sections.append(sec)
                    # Fallback 1: enclosing amending-clause nodes (angka/pasal) defining inner_pasal
                    if not sections:
                        embedded = self._find_embedded_amending_clause_sections(
                            nodes,
                            inner_pasal,
                            ayat=ayat,
                            scope_nodes=[*desc, n],
                            outer_prefix=f"{outer_type.title()} {outer_num}",
                        )
                        sections.extend(embedded)
                    # Fallback 2: regex extract nested "Pasal N" inside omnibus content_text
                    if not sections:
                        outer_text = self._render_node_subtree_text(nodes, n)
                        pat = re.compile(
                            rf"(?:^|\n)\s*Pasal\s+{re.escape(inner_pasal)}(?![A-Za-z0-9]).*?(?=(?:\n\s*Pasal\s+\d|\Z))",
                            re.IGNORECASE | re.DOTALL,
                        )
                        m = pat.search(outer_text)
                        if m:
                            sections.append({
                                "_uid": f"omni:{outer_num}:{inner_pasal}",
                                "type": "pasal",
                                "number": inner_pasal,
                                "label": f"{outer_type.title()} {outer_num} > Pasal {inner_pasal}",
                                "text": m.group(0).strip(),
                                "matched_via": "embedded_amending_clause",
                            })
            return sections, narrower, req_pasals

        if kind in ("bab", "bab_range"):
            for n in nodes:
                if str(n.get("node_type") or "").lower() == "bab":
                    bn = str(n.get("node_number") or "").strip().upper()
                    match = (bn == spec["bab"]) if kind == "bab" else _pasal_in_range(bn, spec["start"], spec["end"])
                    if match:
                        sections.append(self._node_to_section(nodes, n))
            return sections, narrower, req_pasals

        if kind == "penjelasan_pasal":
            return self._find_penjelasan_pasal(nodes, spec["pasal"]), narrower, req_pasals

        if kind == "lampiran":
            idx_want = spec.get("index")
            # 1. document_nodes lampiran
            for n in nodes:
                if str(n.get("node_type") or "").lower() == "lampiran":
                    nn = str(n.get("node_number") or "").strip().upper()
                    if idx_want is None or nn == idx_want:
                        sections.append(self._node_to_section(nodes, n))
            # 2. document_appendices table
            if "document_appendices" in self._tables:
                rows = self._conn.execute(
                    "SELECT * FROM document_appendices WHERE work_id = ? ORDER BY id ASC",
                    (work_id,),
                ).fetchall()
                for r in rows:
                    d = self._row_dict(r) or {}
                    a_idx = str(d.get("appendix_index") or d.get("appendix_key") or d.get("segment_index") or "").strip().upper()
                    if idx_want is not None and a_idx != idx_want and not a_idx.endswith(idx_want):
                        continue
                    text = str(d.get("content_text") or d.get("note") or "").strip()
                    if not text and d.get("lampiran_work_id"):
                        lw_nodes = self._load_asli_nodes(int(d["lampiran_work_id"]))
                        text = "\n\n".join(
                            self._render_node_subtree_text(lw_nodes, ln)
                            for ln in lw_nodes
                            if ln.get("parent_id") is None
                        ).strip()
                    sections.append({
                        "_uid": f"appendix:{d['id']}",
                        "type": "lampiran",
                        "label": str(d.get("title") or d.get("label") or (f"Lampiran {a_idx}" if a_idx else "Lampiran")),
                        "text": text,
                    })
            return sections, narrower, req_pasals

        if kind == "find":
            term = spec["term"].casefold()
            for n in nodes:
                body = str(n.get("content_text") or "")
                if term in body.casefold() or term in str(n.get("label") or "").casefold():
                    sections.append(self._node_to_section(nodes, n))
            return sections, narrower, req_pasals

        if kind == "part":
            part_name = spec["part"]
            if part_name == "all":
                top_nodes = [n for n in nodes if n.get("parent_id") is None] or nodes
                for n in top_nodes:
                    sections.append(self._node_to_section(nodes, n))
                return sections, narrower, req_pasals

            if part_name == "penjelasan":
                for n in nodes:
                    nt = str(n.get("node_type") or "").lower()
                    if "penjelasan" in nt:
                        sections.append(self._node_to_section(nodes, n))
                return sections, narrower, req_pasals

            # Specific structural/MK part (menimbang, mengingat, penutup, amar, pertimbangan, duduk_perkara, dissent, penjelasan_umum)
            for n in nodes:
                nt = str(n.get("node_type") or "").lower()
                if nt == part_name:
                    sections.append(self._node_to_section(nodes, n))
            # For MK `amar`, fallback to court_decision_meta.amar_text if no explicit amar node exists
            if (
                not sections
                and part_name == "amar"
                and "court_decision_meta" in self._tables
                and "amar_text" in self._cdm_cols
            ):
                cdm = self._conn.execute(
                    "SELECT amar, amar_text FROM court_decision_meta WHERE work_id = ?", (work_id,)
                ).fetchone()
                if cdm and cdm["amar_text"]:
                    sections.append({
                        "_uid": f"cdm_amar:{work_id}",
                        "type": "amar",
                        "label": "Amar Putusan",
                        "text": str(cdm["amar_text"]),
                    })
            return sections, narrower, req_pasals

        return sections, narrower, req_pasals

    def _descendants(self, nodes: list[dict[str, Any]], root_id: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        queue = [root_id]
        visited = {root_id}
        while queue:
            cur = queue.pop(0)
            for n in nodes:
                if n.get("parent_id") == cur and n.get("id") not in visited:
                    visited.add(n.get("id"))
                    out.append(n)
                    queue.append(n.get("id"))
        return out

    def _paginate_read_payload(
        self,
        *,
        base_payload: dict[str, Any],
        sections: list[dict[str, Any]],
        offset: int,
        max_chars: int,
        markdown_mode: bool,
    ) -> dict[str, Any]:
        # Build flat character stream across sections for clean stateless pagination
        full_blocks: list[tuple[dict[str, Any], str]] = []
        for s in sections:
            full_blocks.append((s, str(s.get("text") or "")))
        total_available_chars = sum(len(t) for _, t in full_blocks)

        # Compute safe char budget strictly under V2_MAX_JSON_BYTES
        overhead_bytes = _json_byte_len({
            **base_payload,
            "sections": [],
            "total_chars": total_available_chars,
            "truncated": True,
            "next_cursor": "o:99999999",
        })
        # Reserve headroom for JSON escaping & section metadata
        byte_budget = max(512, V2_MAX_JSON_BYTES - overhead_bytes - 512)
        char_budget = min(max_chars, byte_budget)

        # Slice sections starting at character `offset`
        served_sections: list[dict[str, Any]] = []
        consumed_global = 0
        served_chars = 0
        truncated = False
        next_offset = offset

        for sec, text in full_blocks:
            sec_len = len(text)
            if consumed_global + sec_len <= offset:
                consumed_global += sec_len
                continue
            local_start = max(0, offset - consumed_global)
            remaining_sec = text[local_start:]
            room = char_budget - served_chars
            if room <= 0:
                truncated = True
                break
            if len(remaining_sec) <= room:
                entry = {**sec, "text": remaining_sec}
                served_sections.append(entry)
                served_chars += len(remaining_sec)
                consumed_global += sec_len
                next_offset = consumed_global
            else:
                slice_text = remaining_sec[:room]
                entry = {**sec, "text": slice_text}
                served_sections.append(entry)
                served_chars += len(slice_text)
                next_offset = consumed_global + local_start + len(slice_text)
                truncated = True
                break

        if next_offset < total_available_chars:
            truncated = True

        if markdown_mode:
            md_parts = [f"### {s.get('label', 'Section')}\n{s.get('text', '')}" for s in served_sections]
            payload: dict[str, Any] = {
                **base_payload,
                "markdown": "\n\n".join(md_parts),
                "total_chars": served_chars,
                "truncated": truncated,
                "next_cursor": _encode_cursor(next_offset) if truncated else None,
            }
            # Final UTF-8 wire-cap guarantee
            while _json_byte_len(payload) > V2_MAX_JSON_BYTES and len(payload["markdown"]) > 200:
                trim_by = max(256, (_json_byte_len(payload) - V2_MAX_JSON_BYTES) + 128)
                payload["markdown"] = payload["markdown"][:-trim_by]
                payload["total_chars"] = len(payload["markdown"])
                payload["truncated"] = True
                payload["next_cursor"] = _encode_cursor(offset + len(payload["markdown"]))
            return payload

        payload = {
            **base_payload,
            "sections": served_sections,
            "total_chars": served_chars,
            "truncated": truncated,
            "next_cursor": _encode_cursor(next_offset) if truncated else None,
        }

        # Final strict UTF-8 wire-cap guard (accounts for multi-byte chars & JSON overhead)
        while _json_byte_len(payload) > V2_MAX_JSON_BYTES and payload["sections"]:
            last = payload["sections"][-1]
            last_text = str(last.get("text") or "")
            excess = _json_byte_len(payload) - V2_MAX_JSON_BYTES
            if len(last_text) > excess + 256:
                cut = max(128, excess + 128)
                last["text"] = last_text[:-cut]
                next_offset = max(offset + 1, next_offset - cut)
            elif len(payload["sections"]) > 1:
                removed_len = len(last_text)
                payload["sections"].pop()
                next_offset = max(offset + 1, next_offset - removed_len)
            else:
                last["text"] = last_text[: max(64, len(last_text) // 2)]
                next_offset = offset + len(last["text"])
            payload["total_chars"] = sum(len(str(s.get("text") or "")) for s in payload["sections"])
            payload["truncated"] = True
            payload["next_cursor"] = _encode_cursor(next_offset)

        return payload

    # =======================================================================
    # Tool 5: search_court_decisions
    # =======================================================================

    def search_court_decisions(
        self,
        query: str | None = None,
        reviewed_law: int | str | None = None,
        lane: str | None = None,
        amar: str | None = None,
        jenis_pengujian: str | None = None,
        has_dissent: bool | None = None,
        year: int | None = None,
        limit: int = 20,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        """Search Indonesian Constitutional Court (MK) decisions."""
        with self._lock:
            return self._search_court_decisions_impl(
                query=query,
                reviewed_law=reviewed_law,
                lane=lane,
                amar=amar,
                jenis_pengujian=jenis_pengujian,
                has_dissent=has_dissent,
                year=year,
                limit=limit,
                response_format=response_format,
            )

    def _search_court_decisions_impl(
        self,
        query: str | None = None,
        reviewed_law: int | str | None = None,
        lane: str | None = None,
        amar: str | None = None,
        jenis_pengujian: str | None = None,
        has_dissent: bool | None = None,
        year: int | None = None,
        limit: int = 20,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        concise = (response_format or "concise").strip().lower() != "detailed"

        if year is not None and year < 0:
            return _make_error(
                error_code="invalid_year",
                message=f"year must be a positive 4-digit year (got {year}).",
                suggestion="Omit year or pass a 4-digit year like 2023.",
            )
        year = None if year == 0 else year

        lane_val: str | None = None
        if lane is not None and str(lane).strip():
            lane_val = str(lane).strip().lower()
            if lane_val not in VALID_MK_LANES:
                return _make_error(
                    error_code="invalid_lane",
                    message=(
                        f"Invalid lane: {lane!r}. "
                        + ("Omit lane or use 'puu'/'skln'/'phpu'/'phpkada' — 'mk' is not a valid lane."
                           if lane_val == "mk" else "")
                    ).strip(),
                    suggestion="Use one of valid_values or omit lane to search all MK lanes.",
                    valid_values=sorted(VALID_MK_LANES),
                )

        amar_val: str | None = None
        if amar is not None and str(amar).strip():
            amar_val = str(amar).strip().lower()
            if amar_val not in VALID_AMARS:
                return _make_error(
                    error_code="invalid_amar",
                    message=f"Invalid amar filter: {amar!r}.",
                    suggestion="Use one of valid_values.",
                    valid_values=sorted(VALID_AMARS),
                )

        jp_val: str | None = None
        if jenis_pengujian is not None and str(jenis_pengujian).strip():
            jp_val = str(jenis_pengujian).strip().lower()
            if jp_val not in VALID_JENIS_PENGUJIAN:
                return _make_error(
                    error_code="invalid_jenis_pengujian",
                    message=f"Invalid jenis_pengujian: {jenis_pengujian!r}.",
                    suggestion="Use 'materiil' or 'formil'.",
                    valid_values=sorted(VALID_JENIS_PENGUJIAN),
                )

        safe_limit = max(1, min(int(limit or 20), 50))

        # Resolve reviewed_law header & reviewing decision IDs (including genuine amending laws)
        reviewed_header: dict[str, Any] | None = None
        reviewing_ids: set[int] | None = None
        via_amending_by_decision: dict[int, tuple[int, str]] = {}
        reviewed_work_id: int | None = None
        if reviewed_law is not None and str(reviewed_law).strip() not in ("", "0"):
            rw, err = self._resolve_law_arg(reviewed_law)
            if err is not None:
                return err
            assert rw is not None
            reviewed_work_id = int(rw["id"])
            reviewed_header = {
                "law_id": reviewed_work_id,
                "citation": format_work_citation(rw),
                "title": str(rw.get("title") or ""),
            }
            direct_ids, via_amending_by_decision = self._collect_mk_decision_ids_with_amenders(
                reviewed_work_id, subject_work=rw
            )
            reviewing_ids = direct_ids | set(via_amending_by_decision.keys())

        if "court_decision_meta" not in self._tables:
            payload: dict[str, Any] = {"results": [], "total": 0}
            if reviewed_header:
                payload["reviewed_law"] = reviewed_header
            return payload

        notices: list[dict[str, Any]] = []
        q_str = (query or "").strip()

        # 1. Exact perkara number & joined-docket fast-path
        perkara_hit = detect_perkara_number(q_str) if q_str else None
        if perkara_hit is not None:
            raw_case, case_year = perkara_hit
            norm_key = normalize_perkara_number(raw_case)
            comp_keys = joined_docket_component_keys(raw_case)
            lookup_keys = [k for k in [norm_key, *comp_keys] if k]

            matched_rows = self._lookup_mk_by_perkara_keys(lookup_keys, case_year=case_year)
            if not matched_rows:
                dym = self._mk_did_you_mean(norm_key or "", case_year)
                out: dict[str, Any] = {
                    "results": [],
                    "total": 0,
                    "zero_result_reason": "case_number_not_found",
                    "message": f"No MK decision found for perkara number {raw_case!r}.",
                }
                if reviewed_header:
                    out["reviewed_law"] = reviewed_header
                if dym:
                    out["did_you_mean"] = dym
                return out

            # Keep identity matches and record any caller filter conflicts as notices
            formatted: list[dict[str, Any]] = []
            for cd in matched_rows[:safe_limit]:
                conflicts = self._check_perkara_filter_conflicts(
                    cd,
                    lane=lane_val,
                    amar=amar_val,
                    year=year,
                    jenis_pengujian=jp_val,
                    has_dissent=has_dissent,
                    reviewing_ids=reviewing_ids,
                )
                if conflicts:
                    notices.append({
                        "notice": "filter_conflict_on_exact_case",
                        "perkara_number": cd.get("perkara_number"),
                        "conflicts": conflicts,
                    })
                did = int(cd["work_id"])
                via_info = via_amending_by_decision.get(did)
                target_wid = via_info[0] if via_info is not None else reviewed_work_id
                item = self._format_mk_result(cd, target_work_id=target_wid, concise=concise)
                if via_info is not None:
                    item["via_amending_law_id"] = via_info[0]
                    if via_info[1]:
                        item["via_amending_law"] = via_info[1]
                formatted.append(item)

            payload = {"results": formatted, "total": len(formatted)}
            if reviewed_header:
                payload["reviewed_law"] = reviewed_header
            if notices:
                payload["notices"] = notices
            return self._enforce_budget(payload, trim_key="results")

        # 1b. Statute-citation auto-scoping when query contains a clean statute citation
        #     (e.g. 'PP 49 Tahun 1990', 'UU 13/2003') and reviewed_law is unset — prevents
        #     OR-matching 'tahun'/'1990' across thousands of unrelated MK rulings!
        pasal_priority: str | None = None
        if q_str and reviewed_work_id is None:
            parsed_cit = parse_citation_query(q_str)
            if parsed_cit is not None and parsed_cit.kind in ("statute", "uud"):
                cit_works = self._sqlite_backend._resolve_citation_works(parsed_cit)
                topic_rem = (parsed_cit.topic_remainder or "").strip()
                if cit_works:
                    rw = self._fetch_work_by_id(int(cit_works[0]["id"])) or cit_works[0]
                    reviewed_work_id = int(rw["id"])
                    reviewed_header = {
                        "law_id": reviewed_work_id,
                        "citation": format_work_citation(rw),
                        "title": str(rw.get("title") or ""),
                    }
                    direct_ids, via_amending_by_decision = self._collect_mk_decision_ids_with_amenders(
                        reviewed_work_id, subject_work=rw
                    )
                    reviewing_ids = direct_ids | set(via_amending_by_decision.keys())
                    pasal_priority = parsed_cit.pasal
                    q_str = topic_rem
                elif not topic_rem:
                    return {
                        "results": [],
                        "total": 0,
                        "zero_result_reason": "statute_not_found",
                        "message": (
                            f"No national statute matched {parsed_cit.raw_match!r} "
                            "to look up reviewing MK decisions."
                        ),
                    }
                else:
                    q_str = topic_rem

        # 2. Structured filter + optional topic query across MK decisions
        sql = "SELECT * FROM court_decision_meta WHERE LOWER(lane) IN ('puu', 'skln', 'phpu', 'phpkada')"
        params: list[Any] = []
        if lane_val:
            sql += " AND LOWER(lane) = ?"
            params.append(lane_val)
        if amar_val:
            if amar_val == "__ketetapan__":
                sql += " AND (amar IS NULL OR LOWER(decision_kind) != 'putusan')"
            else:
                sql += " AND LOWER(amar) = ?"
                params.append(amar_val)
        if jp_val:
            allowed_jp = [jp_val, "formil_dan_materiil"]
            sql += " AND LOWER(jenis_pengujian) IN (?, ?)"
            params.extend(allowed_jp)
        if has_dissent is not None:
            sql += " AND COALESCE(has_dissent, 0) = ?"
            params.append(1 if has_dissent else 0)
        if year is not None:
            sql += " AND (year = ? OR SUBSTR(COALESCE(decided_at, ''), 1, 4) = ?)"
            params.extend([year, str(year)])
        if reviewing_ids is not None:
            if not reviewing_ids:
                payload = {"results": [], "total": 0}
                if reviewed_header:
                    payload["reviewed_law"] = reviewed_header
                return payload
            ph = ",".join("?" for _ in reviewing_ids)
            sql += f" AND work_id IN ({ph})"
            params.extend(sorted(reviewing_ids))

        sql += " ORDER BY COALESCE(decided_at, '') DESC, year DESC, work_id DESC"
        rows = [self._row_dict(r) or {} for r in self._conn.execute(sql, params).fetchall()]

        if q_str:
            raw_toks = [t for t in re.findall(r"[a-z0-9]{2,}", q_str.casefold())]
            filtered_toks = [t for t in raw_toks if t not in _MK_QUERY_STOPWORDS]
            q_toks = list(dict.fromkeys(filtered_toks or raw_toks))
            # Score against court_decision_meta fields + FTS hits on PUTUSAN_MK works
            fts_scores: dict[int, float] = {}
            fts_bundle = self._backend.search(q_str, regulation_types=["PUTUSAN_MK"], limit=20)
            for h in fts_bundle.hits:
                fts_scores[h.law_id] = h.score

            scored_rows: list[tuple[float, dict[str, Any]]] = []
            for cd in rows:
                wid = int(cd["work_id"])
                w = self._fetch_work_by_id(wid) or {}
                hay = " ".join([
                    str(cd.get("perkara_number") or ""),
                    str(cd.get("amar_text") or ""),
                    str(cd.get("summary") or ""),
                    str(w.get("title") or ""),
                    str(w.get("about") or ""),
                ]).casefold()
                tok_hits = sum(1 for t in q_toks if t in hay)
                score = float(fts_scores.get(wid, 0.0)) + tok_hits * 5.0
                if score > 0:
                    scored_rows.append((score, cd))
            scored_rows.sort(key=lambda pair: (-pair[0], -(pair[1].get("year") or 0)))
            rows = [cd for _, cd in scored_rows]

        if pasal_priority and rows:
            p_want = pasal_priority.strip().upper()
            def _pasal_match_priority(cd: dict[str, Any]) -> int:
                did = int(cd["work_id"])
                via_info = via_amending_by_decision.get(did)
                t_wid = via_info[0] if via_info is not None else reviewed_work_id
                affs = self._affected_pasals_for_decision(did, target_work_id=t_wid)
                for ap in affs:
                    ap_num = re.sub(r"^PASAL\s+", "", str(ap.get("pasal") or "").strip().upper()).strip()
                    if ap_num == p_want:
                        return 0
                return 1
            rows.sort(key=_pasal_match_priority)

        formatted = []
        for cd in rows[:safe_limit]:
            did = int(cd["work_id"])
            via_info = via_amending_by_decision.get(did)
            target_wid = via_info[0] if via_info is not None else reviewed_work_id
            item = self._format_mk_result(cd, target_work_id=target_wid, concise=concise)
            if via_info is not None:
                item["via_amending_law_id"] = via_info[0]
                if via_info[1]:
                    item["via_amending_law"] = via_info[1]
            formatted.append(item)
        payload = {"results": formatted, "total": len(rows)}
        if reviewed_header:
            payload["reviewed_law"] = reviewed_header
        if notices:
            payload["notices"] = notices
        return self._enforce_budget(payload, trim_key="results")

    def _lookup_mk_by_perkara_keys(
        self, lookup_keys: list[str], *, case_year: int | None = None
    ) -> list[dict[str, Any]]:
        if not lookup_keys:
            return []
        ph = ",".join("?" for _ in lookup_keys)
        rows = self._conn.execute(
            f"""
            SELECT * FROM court_decision_meta
            WHERE LOWER(lane) IN ('puu', 'skln', 'phpu', 'phpkada')
              AND perkara_key IN ({ph})
            ORDER BY work_id ASC
            """,
            lookup_keys,
        ).fetchall()
        matched = [self._row_dict(r) or {} for r in rows]
        seen_ids = {int(m["work_id"]) for m in matched}

        # Joined-docket reverse lookup (e.g. searching "21/PUU-I/2003" hits "001-021-022/PUU-I/2003")
        year_clause = "AND year = ?" if case_year else ""
        y_params = [case_year] if case_year else []
        candidates = self._conn.execute(
            f"""
            SELECT * FROM court_decision_meta
            WHERE LOWER(lane) IN ('puu', 'skln', 'phpu', 'phpkada') {year_clause}
            """,
            y_params,
        ).fetchall()
        lookup_set = set(lookup_keys)
        for r in candidates:
            cd = self._row_dict(r) or {}
            wid = int(cd["work_id"])
            if wid in seen_ids:
                continue
            comps = set(joined_docket_component_keys(str(cd.get("perkara_number") or "")))
            raw_joined = _parse_json_field(cd.get("joined_dockets"), [])
            if isinstance(raw_joined, list):
                for j in raw_joined:
                    nk = normalize_perkara_number(str(j))
                    if nk:
                        comps.add(nk)
            if lookup_set & comps:
                matched.append(cd)
                seen_ids.add(wid)
        return matched

    def _mk_did_you_mean(self, norm_key: str, case_year: int) -> list[dict[str, Any]]:
        m = re.match(r"^(\d+)-", norm_key)
        if not m:
            return []
        seq = m.group(1)
        rows = self._conn.execute(
            """
            SELECT work_id, perkara_number, perkara_key, lane, amar, decided_at
            FROM court_decision_meta
            WHERE year = ? AND perkara_key LIKE ?
              AND LOWER(lane) IN ('puu', 'skln', 'phpu', 'phpkada')
            LIMIT 5
            """,
            (case_year, f"{seq}-%"),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            if str(r["perkara_key"]) != norm_key:
                out.append({
                    "law_id": int(r["work_id"]),
                    "perkara_number": str(r["perkara_number"]),
                    "lane": str(r["lane"]),
                    "amar": r["amar"],
                    "decided_at": r["decided_at"],
                })
        return out

    def _check_perkara_filter_conflicts(
        self,
        cd: dict[str, Any],
        *,
        lane: str | None,
        amar: str | None,
        year: int | None,
        jenis_pengujian: str | None,
        has_dissent: bool | None,
        reviewing_ids: set[int] | None,
    ) -> list[dict[str, Any]]:
        conflicts: list[dict[str, Any]] = []
        if lane and str(cd.get("lane") or "").lower() != lane:
            conflicts.append({"filter": "lane", "requested": lane, "actual": cd.get("lane")})
        if amar:
            actual_amar = str(cd.get("amar") or "").lower()
            if amar == "__ketetapan__":
                if str(cd.get("decision_kind") or "putusan").lower() == "putusan" and actual_amar:
                    conflicts.append({"filter": "amar", "requested": amar, "actual": actual_amar})
            elif actual_amar != amar:
                conflicts.append({"filter": "amar", "requested": amar, "actual": actual_amar or None})
        if year is not None:
            dec_yr = str(cd.get("decided_at") or "")[:4]
            if cd.get("year") != year and dec_yr != str(year):
                conflicts.append({"filter": "year", "requested": year, "actual": cd.get("year")})
        if jenis_pengujian:
            actual_jp = str(cd.get("jenis_pengujian") or "").lower()
            if actual_jp not in (jenis_pengujian, "formil_dan_materiil"):
                conflicts.append({"filter": "jenis_pengujian", "requested": jenis_pengujian, "actual": actual_jp or None})
        if has_dissent is not None and bool(cd.get("has_dissent")) != has_dissent:
            conflicts.append({"filter": "has_dissent", "requested": has_dissent, "actual": bool(cd.get("has_dissent"))})
        if reviewing_ids is not None and int(cd["work_id"]) not in reviewing_ids:
            conflicts.append({"filter": "reviewed_law", "requested": "matches", "actual": "does_not_review"})
        return conflicts

    def _format_mk_result(
        self,
        cd: dict[str, Any],
        *,
        target_work_id: int | None,
        concise: bool,
    ) -> dict[str, Any]:
        wid = int(cd["work_id"])
        affected = self._affected_pasals_for_decision(wid, target_work_id=target_work_id)
        item: dict[str, Any] = {
            "law_id": wid,
            "perkara_number": str(cd.get("perkara_number") or ""),
            "lane": str(cd.get("lane") or "").lower(),
            "decision_kind": str(cd.get("decision_kind") or "putusan").lower(),
            "amar": cd.get("amar"),
            "verdict_text": make_bounded_snippet(
                str(cd.get("amar_text") or cd.get("summary") or ""), max_len=280
            ),
            "decided_at": str(cd["decided_at"]) if cd.get("decided_at") else None,
            "year": int(cd["year"]) if cd.get("year") is not None else None,
            "affected_pasals": affected,
            "read_hint": f"read_law(law={wid}, selector='amar')",
        }
        if cd.get("jenis_pengujian"):
            item["jenis_pengujian"] = str(cd["jenis_pengujian"])
        if cd.get("has_dissent") is not None:
            item["has_dissent"] = bool(cd["has_dissent"])
        if not concise:
            joined = _parse_json_field(cd.get("joined_dockets"), [])
            if joined:
                item["joined_dockets"] = joined
            if cd.get("summary"):
                item["summary"] = make_bounded_snippet(str(cd["summary"]), max_len=300)
        return item

    # --- Wire-budget trimmer ------------------------------------------------

    def _enforce_budget(
        self, payload: dict[str, Any], *, trim_key: str | None = None
    ) -> dict[str, Any]:
        if _json_byte_len(payload) <= V2_MAX_JSON_BYTES:
            return payload
        if trim_key and isinstance(payload.get(trim_key), list):
            items: list[Any] = payload[trim_key]
            while len(items) > 1 and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                items.pop()
                payload["truncated"] = True
        return payload


# ---------------------------------------------------------------------------
# FastMCP Server Wiring (streamable-http on :8000 + GET /health)
# ---------------------------------------------------------------------------

def create_mcp_server(
    db_path: str | Path | None = None,
    *,
    mirror: PasalFrozenMirror | None = None,
) -> Any:
    """Create the FastMCP server exposing the exact 5 read-only v2 tools."""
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
        resolved_path = db_path or os.environ.get(
            "PASAL_SNAPSHOT_PATH", "/data/retrieval_snapshot.sqlite"
        )
        mirror = PasalFrozenMirror(resolved_path)

    mcp = FastMCP(name="pasal-mcp-frozen", instructions=SERVER_INSTRUCTIONS)

    def _wire_result(payload: dict[str, Any]) -> ToolResult:
        serialized = _serialize_json(payload)
        if is_error_envelope(payload):
            raise ToolError(serialized)
        return ToolResult(
            content=[TextContent(type="text", text=serialized)],
            structured_content=None,
        )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(mirror.health_info())

    read_only_annotations = {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
    }

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def resolve_law(
        reference: Annotated[
            int | str | None,
            Field(description="Single citation, title, alias, law_id, or MK perkara, e.g. 'UU 27/2022'."),
        ] = None,
        references: Annotated[
            list[int | str] | None,
            Field(description="Batch references to resolve in one call (max 10)."),
        ] = None,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' (default) or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Resolve one or more Indonesian law or MK decision references to law_ids."""
        return _wire_result(
            mirror.resolve_law(
                reference=reference,
                references=references,
                response_format=response_format,
            )
        )

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def search_legal(
        query: Annotated[
            str,
            Field(description="Indonesian legal keywords or citation (e.g. 'pesangon pekerja kontrak')."),
        ],
        law: Annotated[
            int | str | None,
            Field(description="Optional law_id or citation for within-law search."),
        ] = None,
        law_id: Annotated[
            int | str | None,
            Field(description="Optional numeric law_id for within-law search."),
        ] = None,
        regulation_types: Annotated[
            list[str] | None,
            Field(description="Filter by national types, e.g. ['UU', 'PP']."),
        ] = None,
        year: Annotated[
            int | None,
            Field(description="Exact enactment year."),
        ] = None,
        year_from: Annotated[
            int | None,
            Field(description="Inclusive start year."),
        ] = None,
        year_to: Annotated[
            int | None,
            Field(description="Inclusive end year."),
        ] = None,
        status: Annotated[
            list[Literal["berlaku", "diubah", "dicabut", "tidak_berlaku"]] | None,
            Field(description="Force-status filter list."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max results (1-20)."),
        ] = 10,
        offset: Annotated[
            int,
            Field(description="Result offset (0-200)."),
        ] = 0,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' (default) or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Search Indonesian national laws and MK decisions."""
        return _wire_result(
            mirror.search_legal(
                query=query,
                law=law,
                law_id=law_id,
                regulation_types=regulation_types,
                year=year,
                year_from=year_from,
                year_to=year_to,
                status=status,
                limit=limit,
                offset=offset,
                response_format=response_format,
            )
        )

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def get_law_context(
        law: Annotated[
            int | str,
            Field(description="law_id or citation, e.g. 16 or 'UU 27/2022'."),
        ],
        detail: Annotated[
            Literal["summary", "outline", "relationships"],
            Field(description="'summary', 'outline', or 'relationships'."),
        ] = "summary",
        include_dismissed: Annotated[
            bool,
            Field(description="Include dismissed/rejected MK rulings (default false)."),
        ] = False,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' (default) or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Return status, consolidation, outline, amendments, and MK rulings for a law."""
        return _wire_result(
            mirror.get_law_context(
                law=law,
                detail=detail,
                include_dismissed=include_dismissed,
                response_format=response_format,
            )
        )

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def read_law(
        law: Annotated[
            int | str,
            Field(description="law_id, citation, or MK perkara number."),
        ],
        selector: Annotated[
            str,
            Field(
                description=(
                    "Unit selector: 'pasal 27', 'pasal 27-30', 'pasal 27 ayat (1)', "
                    "'bab III', 'pasal 2 > pasal 8', 'menimbang', 'penutup', "
                    "'penjelasan', 'lampiran', 'amar', 'pertimbangan', 'all', or comma list (<=6)."
                )
            ),
        ],
        versi: Annotated[
            Literal["asli", "terkini"],
            Field(description="'asli' (default) or 'terkini' (when consolidated)."),
        ] = "asli",
        include_penjelasan: Annotated[
            bool,
            Field(description="Append matching penjelasan_pasal sections."),
        ] = False,
        include_cross_refs: Annotated[
            bool,
            Field(description="Extract referenced Pasals from returned text."),
        ] = False,
        include_law_metadata: Annotated[
            bool,
            Field(description="Include full law header block (default true)."),
        ] = True,
        max_chars: Annotated[
            int,
            Field(description="Max characters (1000-100000; wire capped at 26 KB)."),
        ] = READ_DEFAULT_MAX_CHARS,
        cursor: Annotated[
            str | None,
            Field(description="Short cursor from a prior truncated response."),
        ] = None,
        response_format: Annotated[
            Literal["concise", "detailed", "markdown"],
            Field(description="'concise' (default), 'detailed', or 'markdown'."),
        ] = "concise",
    ) -> Any:
        """Read statutory provisions or MK decision sections with pagination."""
        return _wire_result(
            mirror.read_law(
                law=law,
                selector=selector,
                versi=versi,
                include_penjelasan=include_penjelasan,
                include_cross_refs=include_cross_refs,
                include_law_metadata=include_law_metadata,
                max_chars=max_chars,
                cursor=cursor,
                response_format=response_format,
            )
        )

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def search_court_decisions(
        query: Annotated[
            str | None,
            Field(description="Topic keyword or MK perkara number, e.g. '168/PUU-XXI/2023'."),
        ] = None,
        reviewed_law: Annotated[
            int | str | None,
            Field(description="Reviewed law_id or citation, e.g. 'UU 13/2003'."),
        ] = None,
        lane: Annotated[
            str | None,
            Field(description="MK lane: 'puu', 'skln', 'phpu', or 'phpkada' (never 'mk')."),
        ] = None,
        amar: Annotated[
            str | None,
            Field(description="Verdict filter (e.g. 'dikabulkan_sebagian', 'ditolak')."),
        ] = None,
        jenis_pengujian: Annotated[
            str | None,
            Field(description="Judicial review kind: 'materiil' or 'formil'."),
        ] = None,
        has_dissent: Annotated[
            bool | None,
            Field(description="Filter by dissenting opinion presence."),
        ] = None,
        year: Annotated[
            int | None,
            Field(description="Registration or decision year."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max results (1-50, default 20)."),
        ] = 20,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' (default) or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Search Indonesian Constitutional Court (Mahkamah Konstitusi) decisions."""
        return _wire_result(
            mirror.search_court_decisions(
                query=query,
                reviewed_law=reviewed_law,
                lane=lane,
                amar=amar,
                jenis_pengujian=jenis_pengujian,
                has_dissent=has_dissent,
                year=year,
                limit=limit,
                response_format=response_format,
            )
        )

    return mcp


def main() -> None:
    host = os.environ.get("MCP_HOST", "0.0.0.0")
    port = int(os.environ.get("MCP_PORT", "8000"))
    mcp = create_mcp_server()
    mcp.run(transport="streamable-http", host=host, port=port, path="/mcp")


if __name__ == "__main__":
    main()
