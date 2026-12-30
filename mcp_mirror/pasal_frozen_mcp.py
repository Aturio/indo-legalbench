"""Standalone frozen Pasal.id v4.0 FastMCP mirror for IndoLegalBench Track 3.

Implements the #915 / v4.0 read-only wire contract:
- Hard UTF-8 JSON cap: ``V2_MAX_JSON_BYTES = 26 * 1024``
- Stateless pagination cursors <= 24 chars
- Single-serialized JSON responses (``structuredContent=None``)
- ``isError=True`` on typed error envelopes (via FastMCP ``ToolError``)
- Zero ``source.archive`` or storage URL leaks
- Exact 6 read-only tools:
  1. ``resolve_law``
  2. ``search_legal``
  3. ``get_law_context``
  4. ``read_law``
  5. ``search_court_decisions``
  6. ``verify_legal_citations``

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
    effective_regulation_type,
    format_canonical_work_citation,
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
    "(MK) decisions. Workflow: resolve_law/search_legal -> get_law_context -> read_law -> "
    "verify_legal_citations before finalizing. Archived source PDFs are unavailable offline."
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
_SOURCE_SEARCH_SELECTOR_RE = re.compile(
    r"^\s*(?:source|pdf|sumber)\s+(?:search|cari)\s+(.+?)"
    r"(?:\s+(?:pages?|halaman)\s+(\d{1,4})(?:\s*[-–]\s*(\d{1,4}))?)?\s*$",
    re.IGNORECASE,
)
_SOURCE_FIND_SELECTOR_RE = re.compile(
    r"^\s*(?:source|pdf|sumber)\s+(?:find|cari)\s+(.+)$",
    re.IGNORECASE,
)
_SOURCE_COLON_RE = re.compile(
    r"^\s*(?:source|pdf|sumber)"
    r"(?:"
    r"\s*:\s*(?P<act1>search|cari|find|pages?|halaman)(?:\s*:\s*|\s+|$)(?P<arg1>.*)"
    r"|"
    r"\s+(?P<act2>search|cari|find|pages?|halaman)\s*:\s*(?P<arg2>.*)"
    r")\s*$",
    re.IGNORECASE,
)
_OUTLINE_REDIRECT_NAMES: frozenset[str] = frozenset({
    "outline",
    "struktur",
    "toc",
    "table of contents",
})
_SOURCE_MAX_PDF_PAGES: int = 2000
_JO_SPLIT_RE = re.compile(r"\b(?:jo\.|jo\b|juncto\b)", re.IGNORECASE)
_MA_DOCKET_CITATION_RE = re.compile(
    r"\b\d+\s+(?:K|PK)/(?:Pdt|Pid|TUN|Ag|Mil)[^/\s]*/\d{4}\b",
    re.IGNORECASE,
)
_MK_DOCKET_CITATION_RE = re.compile(
    r"\b\d+/[A-Z]+-[IVX]+/\d{4}\b",
    re.IGNORECASE,
)
_PASAL_SINGLE_RE = re.compile(
    r"^pasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)(?:\s+ayat\s*\(?(\d+[A-Za-z]{0,2})\)?)?$",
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
    r"(?:\s+ayat\s*\(?(\d+[A-Za-z]{0,2})\)?)?$",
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

_EXT_STATUTE_TYPE_PAT = (
    r"Peraturan\s+Pemerintah\s+Pengganti\s+Undang-Undang|Perppu|Perpu|"
    r"Undang-Undang(?!\s+Dasar)|UU(?!\s+Dasar)|"
    r"Peraturan\s+Pemerintah|PP|"
    r"Peraturan\s+Presiden|Perpres|"
    r"Peraturan\s+Menteri\s+Keuangan|PMK|"
    r"Peraturan\s+Otoritas\s+Jasa\s+Keuangan|POJK|"
    r"Peraturan\s+Bank\s+Indonesia|PBI"
)
_EXTERNAL_REF_RE = re.compile(
    rf"(?<![A-Za-z0-9])"
    rf"(?:Pasal\s+(?P<pasal>\d+[A-Za-z]{{0,2}})"
    rf"(?:\s+ayat\s*\((?P<ayat>\d+[A-Za-z]?)\))?\s+)?"
    rf"(?P<type>{_EXT_STATUTE_TYPE_PAT})\s+"
    rf"(?:"
    rf"(?:(?:Nomor|No\.?)\s*)?(?P<num_th>\d{{1,4}}[A-Za-z]?(?:/\d{{1,3}})?)\s+Tahun\s+(?P<year_th>(?:19|20)\d{{2}})"
    rf"|"
    rf"(?:(?:Nomor|No\.?)\s*)?(?P<num_sl>\d{{1,4}}(?:[A-Za-z]|/\d{{1,3}})?)/(?:(?P<mid_sl>(?:PMK|POJK|PBI)(?:\.\d{{1,3}})?)/)?(?P<year_sl>(?:19|20)\d{{2}})"
    rf")"
    rf"(?![0-9A-Za-z])",
    re.IGNORECASE,
)

_JUDICIALLY_MODIFIED_EFFECT_TYPES: frozenset[str] = frozenset({
    "conditionally_unconstitutional",
    "conditionally_constitutional",
    "partially_struck",
    "interpreted",
    "reinterpreted",
    "whole_law_conditional",
})
_JUDICIALLY_INVALIDATED_EFFECT_TYPES: frozenset[str] = frozenset({
    "struck",
    "whole_law_struck",
    "invalidated",
})
_JUDICIALLY_MODIFIED_NOTE = (
    "Inkonstitusional bersyarat / diubah sebagian — norma tetap berlaku sebagaimana "
    "dimaknai/diubah oleh MK (modifying, bukan pembatalan penuh)."
)
_EFFECT_SUMMARY_MODIFIED = (
    "Provision REMAINS IN FORCE with conditional interpretation "
    "(judicially_modified — NOT struck down/invalidated)."
)
_EFFECT_SUMMARY_INVALIDATED = (
    "Provision STRUCK DOWN (judicially_invalidated — no binding legal force)."
)
_EFFECT_SUMMARY_UPHELD = (
    "Challenge REJECTED ON MERITS (ditolak) — provision upheld (upheld_on_merits)."
)
_EFFECT_SUMMARY_DISMISSED = (
    "Dismissed on procedural grounds (no merits ruling on constitutionality)."
)
_CITATION_NOTE_PASAL_ONLY = (
    "Sub-units are inline prose only; cite at Pasal level (use canonical_citation)."
)
_PROVISION_NOT_FOUND_WARNING = (
    "PROVISION NOT FOUND: requested Pasal/sub-unit does not exist in this statute's "
    "indexed catalog; do NOT cite this provision path (check provision_check.nearest_pasals "
    "/ available_ayats / suggested_citation)."
)
_INLINE_PROSE_SUBUNIT_NOTE = (
    "Requested sub-unit (angka/huruf) is inline prose only (not separately indexed); "
    "cite provision_check.suggested_citation."
)
_COVERAGE_WARNING_TRAP = (
    "LOW CONFIDENCE / NO DIRECT MATCH: Top results do not jointly match the core "
    "queried concepts or citation. Do NOT extrapolate that the queried statute, "
    "provision, or MK override exists — verify with resolve_law or "
    "verify_legal_citations, and abstain if absent."
)
_CONCEPT_TRAP_STOPWORDS: frozenset[str] = frozenset({
    "undang", "peraturan", "pemerintah", "presiden", "menteri", "pasal", "ayat",
    "huruf", "angka", "tentang", "nomor", "tahun", "ketentuan", "hukum", "republik",
    "indonesia", "negara", "mengenai", "atas", "dari", "dalam", "dan", "yang",
    "atau", "dengan", "untuk", "oleh", "pada", "sebagai", "putusan", "mahkamah",
    "konstitusi", "uji", "materiil", "pengujian", "berlaku", "status", "perubahan",
    "pencabutan", "pelaksana", "terkait", "secara", "tidak", "adalah", "dapat",
    "wajib", "harus",
})
_MAX_VERIFY_CITATIONS: int = 25
_MAX_VERIFY_TEXT_CHARS: int = 10_000
_MAX_VERIFY_MK_EFFECTS: int = 10
_VERIFY_STATUSES: tuple[str, ...] = (
    "verified",
    "modified_by_mk",
    "amended",
    "revoked",
    "suppressed",
    "ambiguous",
    "not_found",
)
_VERIFY_PASAL_PUBLIC_URL = "https://pasal.id"
_VERIFY_NOT_FOUND_NOTE = (
    "Statute or decision not found in Indonesian national corpus; verify spelling "
    "or abstain if non-existent."
)
_VERIFY_TYPE_ALIAS_MAP: dict[str, str] = {
    "uu": "UU",
    "undang-undang": "UU",
    "uud": "UUD",
    "undang-undang dasar": "UUD",
    "perppu": "PERPPU",
    "perpu": "PERPPU",
    "peraturan pemerintah pengganti undang-undang": "PERPPU",
    "uudrt": "UUDRT",
    "uu darurat": "UUDRT",
    "penpres": "PENPRES",
    "pnps": "PENPRES",
    "penetapan presiden": "PENPRES",
    "tap mpr": "TAP_MPR",
    "tap mprs": "TAP_MPR",
    "ketetapan mpr": "TAP_MPR",
    "pp": "PP",
    "peraturan pemerintah": "PP",
    "perpres": "PERPRES",
    "peraturan presiden": "PERPRES",
    "keppres": "KEPPRES",
    "inpres": "INPRES",
    "pmk": "PMK",
    "permenkeu": "PMK",
    "peraturan menteri keuangan": "PMK",
    "pojk": "POJK",
    "peraturan otoritas jasa keuangan": "POJK",
    "pbi": "PBI",
    "peraturan bank indonesia": "PBI",
    "perma": "PERMA",
    "peraturan mahkamah agung": "PERMA",
    "peraturan mk": "PERATURAN_MK",
    "peraturan mahkamah konstitusi": "PERATURAN_MK",
    "permk": "PERATURAN_MK",
    "kuhp": "KUHP",
}
_VERIFY_PERKARA_CORE = (
    r"\d{1,4}(?:[.\-]\d{1,3}){0,3}"
    r"\s*/\s*(?:PUU|SKLN|PHPU|PHP)[A-Z.\-]*"
    r"\s*/\s*(?:[IVXLC]{1,7}\s*/\s*)?"
    r"\d{4}"
)
_VERIFY_MK_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"(?:(?:Putusan\s+)?(?:Mahkamah\s+Konstitusi|MK)\s+(?:(?:Nomor|No\.?)\s+)?)?"
    r"(?:(?:Nomor|No\.?)\s+)?"
    r"(?P<perkara>" + _VERIFY_PERKARA_CORE + r")"
    r"(?![0-9A-Za-z])",
    re.IGNORECASE,
)
_VERIFY_STATUTE_BODY = (
    r"(?:Peraturan\s+Mahkamah\s+Konstitusi|Peraturan\s+MK|PerMK)\s+"
    r"(?:(?:Nomor|No\.?)\s+)?\d{1,4}[A-Za-z]?\s*(?:Tahun\s+\d{4}|/\s*\d{4})"
    r"|(?:Peraturan\s+Mahkamah\s+Agung|Perma)\s+"
    r"(?:(?:Nomor|No\.?)\s+)?\d{1,4}[A-Za-z]?\s*(?:Tahun\s+\d{4}|/\s*\d{4})"
    r"|(?:PMK|Peraturan\s+Menteri\s+Keuangan)\s+"
    r"(?:(?:Nomor|No\.?)\s+)?\d{1,4}\s*/\s*PMK\.\d+\s*/\s*\d{4}"
    r"|(?:POJK|Peraturan\s+Otoritas\s+Jasa\s+Keuangan)\s+"
    r"(?:(?:Nomor|No\.?)\s+)?\d{1,4}\s*/\s*POJK\.\d+\s*/\s*\d{4}"
    r"|(?:PBI|Peraturan\s+Bank\s+Indonesia)\s+"
    r"(?:(?:Nomor|No\.?)\s+)?\d{1,4}\s*/\s*\d{1,4}\s*/\s*PBI\s*/\s*\d{4}"
    r"|(?:Peraturan\s+Pemerintah\s+Pengganti\s+Undang[- ]Undang|"
    r"Ketetapan\s+MPRS?|TAP\.?\s+MPRS?|UU\s+Darurat|Penetapan\s+Presiden|"
    r"Peraturan\s+Pemerintah|Peraturan\s+Presiden|Keputusan\s+Presiden|"
    r"Instruksi\s+Presiden|Peraturan\s+Otoritas\s+Jasa\s+Keuangan|"
    r"Peraturan\s+Bank\s+Indonesia|Peraturan\s+Menteri\s+Keuangan|"
    r"Undang[- ]Undang|Perppu|Perpu|UUDRT|Penpres|PNPS|Perpres|Keppres|"
    r"Inpres|Permen[A-Za-z]{2,15}|POJK|PBI|PMK|UU|PP)"
    r"\s+(?:(?:Nomor|No\.?)\s+)?\d{1,4}[A-Za-z]?\s*(?:Tahun\s+\d{4}|/\s*\d{4})"
    r"|(?:UUD|Undang[- ]Undang\s+Dasar)(?:\s+(?:NRI|Negara\s+Republik\s+Indonesia))?(?:\s+Tahun)?\s+1945"
    r"|KUHP"
)
_VERIFY_STATUTE_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"(?:(?P<wrapper_kind>Frasa|Kata)\s+[\"'“”‘’][^\"'“”‘’]{1,120}[\"'“”‘’]\s+(?:dalam|pada)\s+)?"
    r"(?P<penjelasan>Penjelasan\s+)?"
    r"(?:BAB\s+(?P<bab>[0-9IVXLCDM]+)\s+)?"
    r"(?:Pasal\s+(?P<outer_pasal>\d{1,4}[A-Za-z]?|[IVXLCDM]+)"
    r"(?:\s+angka\s+(?P<outer_angka>\d+[A-Za-z]?))?"
    r"(?:\s+huruf\s+(?P<outer_huruf>[a-z]{1,2}))?"
    r"\s+(?=Pasal\s+))?"
    r"(?:Pasal\s+(?P<pasal>\d{1,4}[A-Za-z]?|[IVXLCDM]+)"
    r"(?:\s+ayat\s*\(\s*(?P<ayat>\d+[A-Za-z]?)\s*\))?"
    r"(?:\s+huruf\s+(?P<huruf>[a-z]{1,2}))?"
    r"(?:\s+angka\s+(?P<angka>\d+[A-Za-z]?))?"
    r"(?:\s+(?:huruf\s+(?P<huruf2>[a-z]{1,2})|angka\s+(?P<angka2>\d+[A-Za-z]?)|ayat\s*\(\s*(?P<ayat2>\d+[A-Za-z]?)\s*\)))?"
    r"\s+)?"
    r"(?P<law_ref>" + _VERIFY_STATUTE_BODY + r")"
    r"(?![0-9A-Za-z])",
    re.IGNORECASE,
)
_ROMAN_BODY_NODE_TYPES: frozenset[str] = frozenset({
    "content", "diktum", "pembukaan", "preamble", "penutup", "body", "aturan",
})
_AMENDING_VERB_RE = re.compile(
    r"\b(?:diubah|disisipkan|ditambahkan|dihapus|sehingga\s+berbunyi|berbunyi\s+sebagai\s+berikut)\b",
    re.IGNORECASE,
)
_OPERATIVE_UNIT_TOKENS: frozenset[str] = frozenset({
    "hari", "bulan", "tahun", "persen", "rupiah",
})
_DELETED_CHANGE_KINDS: frozenset[str] = frozenset({
    "deleted", "repealed", "hapus", "dihapus", "delete", "remove", "removed",
})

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


def _normalize_pasal_token(raw: Any) -> str:
    """Normalize a Pasal identifier (strip leading 'Pasal ', uppercase alphanumeric)."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"^PASAL\s+", "", s, flags=re.IGNORECASE).strip()
    m = re.match(r"^(\d+[A-Za-z]{0,2}|[IVXLCDM]+)\b", s, re.IGNORECASE)
    if m:
        tok = m.group(1).upper()
        if re.fullmatch(r"\d+[A-Z]*", tok):
            num_m = re.match(r"^0*(\d+)([A-Z]*)$", tok)
            if num_m:
                return f"{num_m.group(1)}{num_m.group(2)}"
        return tok
    return s.upper()


def _extract_affected_pasal_set(raw: Any) -> set[str]:
    """Extract normalized Pasal tokens from relationship/metadata affected_pasal payloads."""
    out: set[str] = set()
    if raw is None:
        return out
    parsed = _parse_json_field(raw, raw)
    items: list[Any]
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, str):
        items = [p.strip() for p in re.split(r"[,;]+", parsed) if p.strip()]
    elif isinstance(parsed, dict):
        items = list(parsed.keys())
    else:
        return out
    for it in items:
        val = it.get("pasal") or it.get("pasal_number") if isinstance(it, dict) else it
        norm = _normalize_pasal_token(val)
        if norm:
            out.add(norm)
    return out


def _judicial_effect_semantics(judicial_effect: str | None) -> tuple[bool | None, str | None]:
    """Return ``(still_in_force, effect_summary)`` for a classified MK judicial effect."""
    if judicial_effect == "judicially_modified":
        return (True, _EFFECT_SUMMARY_MODIFIED)
    if judicial_effect == "judicially_invalidated":
        return (False, _EFFECT_SUMMARY_INVALIDATED)
    if judicial_effect == "upheld_on_merits":
        return (True, _EFFECT_SUMMARY_UPHELD)
    if judicial_effect == "dismissed_procedural":
        return (None, _EFFECT_SUMMARY_DISMISSED)
    return (None, None)


def _classify_judicial_effect(
    amar: str | None,
    decision_kind: str | None,
    affected_pasals: list[dict[str, Any]] | None,
) -> tuple[str | None, str | None]:
    """Classify MK judicial review effect -> (judicial_effect, judicial_effect_note)."""
    amar_low = str(amar or "").strip().lower()
    dk_low = str(decision_kind or "putusan").strip().lower()
    eff_types = {
        str(ap.get("effect_type") or "").strip().lower()
        for ap in (affected_pasals or [])
        if isinstance(ap, dict) and ap.get("effect_type")
    }
    if amar_low in ("inkonstitusional_bersyarat", "konstitusional_bersyarat") or (
        eff_types & _JUDICIALLY_MODIFIED_EFFECT_TYPES
    ):
        return ("judicially_modified", _JUDICIALLY_MODIFIED_NOTE)
    if eff_types & _JUDICIALLY_INVALIDATED_EFFECT_TYPES:
        return ("judicially_invalidated", None)
    if amar_low in ("dikabulkan_seluruh", "dikabulkan_sebagian") and dk_low == "putusan" and not eff_types:
        return ("judicially_invalidated", None)
    if amar_low == "ditolak" and dk_low == "putusan":
        return ("upheld_on_merits", None)
    if amar_low in ("tidak_diterima", "gugur", "ditarik_kembali") or dk_low != "putusan":
        return ("dismissed_procedural", None)
    return (None, None)


def _verify_canon_type(raw_type: str) -> str:
    collapsed = re.sub(r"\s+", " ", str(raw_type or "").strip()).lower()
    if collapsed in _VERIFY_TYPE_ALIAS_MAP:
        return _VERIFY_TYPE_ALIAS_MAP[collapsed]
    return re.sub(r"\s+", "_", collapsed).upper()


def _verify_norm_statute_key(raw_ref: str | None) -> str | None:
    if not raw_ref:
        return None
    s = re.sub(r"\s+", " ", str(raw_ref).strip())
    if not s:
        return None
    if re.fullmatch(r"KUHP", s, re.IGNORECASE):
        return "KUHP"
    if re.fullmatch(
        r"(?:UUD|Undang[- ]Undang\s+Dasar)(?:\s+(?:NRI|Negara\s+Republik\s+Indonesia))?(?:\s+Tahun)?\s+1945",
        s,
        re.IGNORECASE,
    ):
        return "UUD:1945"
    for pat, label in (
        (r"(?:PMK|Peraturan\s+Menteri\s+Keuangan)\s+(?:(?:Nomor|No\.?)\s+)?0*(\d+)\s*/\s*(PMK\.\d+)\s*/\s*(\d{4})", "PMK"),
        (r"(?:POJK|Peraturan\s+Otoritas\s+Jasa\s+Keuangan)\s+(?:(?:Nomor|No\.?)\s+)?0*(\d+)\s*/\s*(POJK\.\d+)\s*/\s*(\d{4})", "POJK"),
    ):
        m = re.fullmatch(pat, s, re.IGNORECASE)
        if m:
            return f"{label}:{int(m.group(1))}/{m.group(2).upper()}/{m.group(3)}"
    m_pbi = re.fullmatch(
        r"(?:PBI|Peraturan\s+Bank\s+Indonesia)\s+(?:(?:Nomor|No\.?)\s+)?0*(\d+)\s*/\s*0*(\d+)\s*/\s*PBI\s*/\s*(\d{4})",
        s,
        re.IGNORECASE,
    )
    if m_pbi:
        return f"PBI:{int(m_pbi.group(1))}/{int(m_pbi.group(2))}/PBI/{m_pbi.group(3)}"
    m_th = re.fullmatch(
        r"(.+?)\s+(?:(?:Nomor|No\.?)\s+)?0*(\d+[A-Za-z]?)\s+Tahun\s+(\d{4})",
        s,
        re.IGNORECASE,
    )
    if m_th:
        return f"{_verify_canon_type(m_th.group(1))}:{m_th.group(2).upper()}:{m_th.group(3)}"
    m_sl = re.fullmatch(
        r"(.+?)\s+(?:(?:Nomor|No\.?)\s+)?0*(\d+[A-Za-z]?)\s*/\s*(\d{4})",
        s,
        re.IGNORECASE,
    )
    if m_sl:
        return f"{_verify_canon_type(m_sl.group(1))}:{m_sl.group(2).upper()}:{m_sl.group(3)}"
    return re.sub(r"[^A-Z0-9]+", "-", s.upper()).strip("-") or None


def _extract_verify_citations(text: str, *, limit: int) -> list[dict[str, Any]]:
    cap = max(0, min(int(limit), _MAX_VERIFY_CITATIONS))
    if cap == 0 or not text:
        return []
    bounded = str(text)[:_MAX_VERIFY_TEXT_CHARS]
    found: list[tuple[int, int, dict[str, Any]]] = []
    occupied: list[tuple[int, int]] = []

    for m in _VERIFY_MK_RE.finditer(bounded):
        s, e = m.start(), m.end()
        occupied.append((s, e))
        found.append((
            s,
            e,
            {
                "raw": re.sub(r"\s+", " ", m.group(0)).strip(),
                "kind": "mk_decision",
                "law_ref": re.sub(r"\s+", " ", m.group("perkara")).strip(),
                "pasal": None,
                "ayat": None,
                "angka": None,
                "huruf": None,
                "section_scope": "body",
                "outer_pasal": None,
                "outer_angka": None,
                "bab": None,
                "wrapper_kind": None,
            },
        ))

    def _overlaps(s: int, e: int) -> bool:
        return any(s < oe and e > os_ for os_, oe in occupied)

    for m in _VERIFY_STATUTE_RE.finditer(bounded):
        s, e = m.start(), m.end()
        if _overlaps(s, e):
            continue
        occupied.append((s, e))
        raw = re.sub(r"\s+", " ", m.group(0)).strip()
        law_ref = re.sub(r"\s+", " ", m.group("law_ref")).strip()
        pasal_raw = m.group("pasal")
        pasal = _normalize_pasal_token(pasal_raw) if pasal_raw else None
        ayat = (m.group("ayat") or m.group("ayat2") or None)
        angka = (m.group("angka") or m.group("angka2") or None)
        huruf = (m.group("huruf") or m.group("huruf2") or None)
        outer_pasal_raw = m.group("outer_pasal")
        outer_pasal = _normalize_pasal_token(outer_pasal_raw) if outer_pasal_raw else None
        outer_angka = m.group("outer_angka") or None
        bab = m.group("bab").upper() if m.group("bab") else None
        wrapper_kind = m.group("wrapper_kind").title() if m.group("wrapper_kind") else None
        scope = "penjelasan" if m.group("penjelasan") else "body"
        if ayat:
            ayat = ayat.strip().lower()
        if angka:
            angka = angka.strip().lower()
        if huruf:
            huruf = huruf.strip().lower()
        found.append((
            s,
            e,
            {
                "raw": raw,
                "kind": "statute",
                "law_ref": law_ref,
                "pasal": pasal or None,
                "ayat": ayat,
                "angka": angka,
                "huruf": huruf,
                "section_scope": scope,
                "outer_pasal": outer_pasal or None,
                "outer_angka": outer_angka,
                "bab": bab,
                "wrapper_kind": wrapper_kind,
            },
        ))

    found.sort(key=lambda it: (it[0], it[1]))
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for _, _, entry in found:
        if entry["kind"] == "mk_decision":
            key: tuple[Any, ...] = ("mk_decision", normalize_perkara_number(entry["law_ref"]) or entry["law_ref"].upper())
        else:
            key = (
                "statute",
                _verify_norm_statute_key(entry["law_ref"]) or entry["law_ref"].upper(),
                entry["pasal"],
                entry["ayat"],
                entry["angka"],
                entry["huruf"],
                entry["section_scope"],
                entry["bab"],
            )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(entry)
        if len(deduped) >= cap:
            break
    return deduped


def _parse_explicit_verify_citation(raw_item: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"\s+", " ", str(raw_item or "")).strip()
    if not cleaned:
        return None
    extracted = _extract_verify_citations(cleaned, limit=1)
    if extracted:
        item = dict(extracted[0])
        item["raw"] = cleaned
        return item
    return {
        "raw": cleaned,
        "kind": "statute",
        "law_ref": cleaned,
        "pasal": None,
        "ayat": None,
        "angka": None,
        "huruf": None,
        "section_scope": "body",
        "outer_pasal": None,
        "outer_angka": None,
        "bab": None,
        "wrapper_kind": None,
    }


def _compute_effective_legislative_status(
    status: str,
    *,
    status_certain: bool,
    revoked_by: list[dict[str, Any]],
    ratified_by: list[dict[str, Any]],
    amendments_total: int,
) -> str:
    """Compute effective legislative status respecting the status_certain hedge invariant."""
    if not status_certain:
        return "uncertain"
    if ratified_by:
        return "ratified_into_uu"
    st = str(status or "").strip().lower()
    strictly_partial_only = bool(revoked_by) and all(
        str(e.get("scope") or "unknown").strip().lower() == "partial" for e in revoked_by
    )
    if st in ("dicabut", "tidak_berlaku") and not strictly_partial_only:
        return "revoked"
    if any(str(e.get("scope") or "unknown").strip().lower() == "partial" for e in revoked_by):
        return "partially_revoked"
    if st == "diubah" or amendments_total > 0:
        return "amended"
    return "in_force"


def _compute_effective_judicial_status(
    rulings: list[dict[str, Any]],
    upheld_count: int = 0,
) -> str:
    """Compute effective judicial status with strict precedence across MK rulings."""
    suspended_types = ("suspended", "suspended_unconstitutional")
    for rv in rulings:
        if not isinstance(rv, dict):
            continue
        top_eff = str(rv.get("effect_type") or "").strip().lower()
        if top_eff in suspended_types:
            return "suspended_unconstitutional"
        for ap in rv.get("affected_pasals") or []:
            if (
                isinstance(ap, dict)
                and str(ap.get("effect_type") or "").strip().lower() in suspended_types
            ):
                return "suspended_unconstitutional"
    if any(
        isinstance(rv, dict) and rv.get("judicial_effect") == "judicially_invalidated"
        for rv in rulings
    ):
        return "judicially_invalidated"
    if any(
        isinstance(rv, dict) and rv.get("judicial_effect") == "judicially_modified"
        for rv in rulings
    ):
        return "judicially_modified"
    if upheld_count > 0 or any(
        isinstance(rv, dict) and rv.get("judicial_effect") == "upheld_on_merits"
        for rv in rulings
    ):
        return "upheld_on_merits"
    return "unaffected"


def _mk_amar_priority(cd: dict[str, Any]) -> int:
    """Substantive-first ranking tier for MK rulings reviewing a statute."""
    amar = str(cd.get("amar") or "").strip().lower()
    kind = str(cd.get("decision_kind") or "putusan").strip().lower()
    if amar == "dikabulkan_seluruh":
        return 0
    if amar in (
        "dikabulkan_sebagian",
        "inkonstitusional_bersyarat",
        "konstitusional_bersyarat",
        "dikabulkan",
    ):
        return 1
    if amar == "ditolak" and kind == "putusan":
        return 2
    return 3


def _ext_type_to_code(raw_type: str) -> str:
    t = re.sub(r"\s+", " ", str(raw_type or "").strip().lower())
    if t in ("undang-undang", "uu"):
        return "UU"
    if t in ("peraturan pemerintah pengganti undang-undang", "perppu", "perpu"):
        return "PERPPU"
    if t in ("peraturan pemerintah", "pp"):
        return "PP"
    if t in ("peraturan presiden", "perpres"):
        return "PERPRES"
    if t in ("peraturan menteri keuangan", "pmk"):
        return "PMK"
    if t in ("peraturan otoritas jasa keuangan", "pojk"):
        return "POJK"
    if t in ("peraturan bank indonesia", "pbi"):
        return "PBI"
    return t.upper()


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
        return effective_regulation_type(w)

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
            "canonical_citation": format_canonical_work_citation(work),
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
            if single.get("diagnostics", {}).get("method") == "jo_split" and single.get("candidates"):
                return self._enforce_budget(single)
            return _make_error(
                error_code=str(single.get("error_code") or "law_not_found"),
                message=str(single.get("message") or f"Could not resolve {ref_text!r}."),
                suggestion="Verify citation spelling or use search_legal.",
                candidates=single.get("candidates"),
                extra={"resolved": False, "reference": ref_text},
            )
        return self._enforce_budget(single)

    def _is_body_suppressed_work(self, work: dict[str, Any] | None) -> bool:
        if not work:
            return False
        return str(work.get("content_integrity") or "").strip().lower() == "body_mismatch"

    def _try_resolve_jo_chain(
        self, ref_text: str, *, concise: bool
    ) -> dict[str, Any] | None:
        """Split a composite 'jo.'/'juncto' citation (max 5 parts) into resolved candidates."""
        if not _JO_SPLIT_RE.search(ref_text):
            return None
        raw_parts = [
            re.sub(r"^[.,;:\s]+|[.,;:\s]+$", "", part)
            for part in _JO_SPLIT_RE.split(ref_text)
        ]
        parts = [part for part in raw_parts if len(part) >= 2][:5]
        if len(parts) < 2:
            return None
        resolved_candidates: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        unresolved_parts: list[str] = []
        for part in parts:
            sub = self._resolve_one_payload(part, concise=concise, _allow_jo_split=False)
            if sub.get("resolved") and isinstance(sub.get("law"), dict):
                law_item = dict(sub["law"])
                lid = law_item.get("law_id")
                if isinstance(lid, int):
                    if lid in seen_ids:
                        continue
                    seen_ids.add(lid)
                    if self._is_body_suppressed_work(self._fetch_work_by_id(lid)):
                        law_item["body_suppressed"] = True
                resolved_candidates.append(law_item)
            elif (
                sub.get("candidates")
                and not sub.get("low_confidence")
                and sub.get("diagnostics", {}).get("method") != "citation_statute_miss_perppu_hint"
            ):
                added = False
                for cand in (sub.get("candidates") or [])[:2]:
                    if not isinstance(cand, dict):
                        continue
                    cand_item = dict(cand)
                    lid = cand_item.get("law_id")
                    if isinstance(lid, int):
                        if lid in seen_ids:
                            continue
                        seen_ids.add(lid)
                        if self._is_body_suppressed_work(self._fetch_work_by_id(lid)):
                            cand_item["body_suppressed"] = True
                    resolved_candidates.append(cand_item)
                    added = True
                if not added:
                    unresolved_parts.append(part)
            else:
                unresolved_parts.append(part)
        if not resolved_candidates:
            return None
        note = (
            "Composite 'jo.'/'juncto' reference split into component citations. "
            f"Resolved {len(resolved_candidates)} candidate law(s)"
            + (
                f"; unresolved part(s): {', '.join(unresolved_parts)}."
                if unresolved_parts
                else "."
            )
            + " Resolve or read each law individually by law_id."
        )
        return {
            "resolved": False,
            "candidates": resolved_candidates[:5],
            "diagnostics": {
                "method": "jo_split",
                "reason": "composite_jo_reference",
                "note": note,
            },
            "next_steps": [
                "Pick each regulation individually by its law_id from candidates.",
                "Call read_law(law=<law_id>, selector=...) for the specific instrument you need.",
            ],
        }

    def _resolve_one_payload(
        self, ref_text: str, *, concise: bool, _allow_jo_split: bool = True
    ) -> dict[str, Any]:
        work, cands, method = self._resolve_single_reference(ref_text)
        if (
            _allow_jo_split
            and _JO_SPLIT_RE.search(ref_text)
            and (
                work is None
                or method not in ("law_id", "frbr_uri", "url_slug", "approved_alias")
            )
        ):
            jo_payload = self._try_resolve_jo_chain(ref_text, concise=concise)
            if jo_payload is not None:
                return jo_payload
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
        if self._work_reg_type(work) != "PUTUSAN_MK" and not self._is_body_suppressed_work(work):
            rel_groups, _latest_am, _withheld = self._build_relationships(
                int(work["id"]), subject_work=work
            )
            law_block["effective_legislative_status"] = _compute_effective_legislative_status(
                law_block["status"],
                status_certain=law_block["status_certain"],
                revoked_by=rel_groups.get("revoked_by") or [],
                ratified_by=rel_groups.get("ratified_by") or [],
                amendments_total=len(rel_groups.get("amended_by") or []),
            )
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
            if not hit.status_certain:
                hit_eff_status = "uncertain"
            elif hit.regulation_type == "PUTUSAN_MK":
                hit_eff_status = "putusan_mk"
            elif hit.status in ("dicabut", "tidak_berlaku"):
                hit_eff_status = "revoked"
            elif hit.status == "diubah":
                hit_eff_status = "amended"
            else:
                hit_eff_status = "in_force"
            item: dict[str, Any] = {
                "law_id": hit.law_id,
                "citation": hit.citation,
                "title": hit.title,
                "regulation_type": hit.regulation_type,
                "year": hit.year,
                "status": hit.status,
                "effective_legislative_status": hit_eff_status,
                "snippet": hit.snippet[:300],
            }
            hit_canon = str(getattr(hit, "canonical_citation", "") or "")
            if hit_canon:
                item["canonical_citation"] = hit_canon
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
        # P1: Surface actionable coverage & corpus zero-hit telemetry even in concise mode.
        unmatched_terms = list(getattr(bundle, "unmatched_terms", None) or [])
        zero_hit_terms = list(getattr(bundle, "corpus_zero_hit_terms", None) or [])
        top_cov = getattr(bundle, "top_match_coverage", None)
        cov_warning = getattr(bundle, "coverage_warning", None)
        if cov_warning or zero_hit_terms:
            diagnostics = payload.setdefault("diagnostics", {})
            if unmatched_terms:
                diagnostics["unmatched_terms"] = unmatched_terms
            if top_cov is not None:
                diagnostics["top_match_coverage"] = round(float(top_cov), 2)
            if zero_hit_terms:
                diagnostics["corpus_zero_hit_terms"] = zero_hit_terms
            if cov_warning:
                diagnostics["coverage_warning"] = str(cov_warning)
        offset_past_end = bool(safe_offset > 0 and bundle.total > 0 and not results)
        # v4.0: Concept-grounded trap confidence on corpus-wide topical searches.
        # Preserves honest-empty citation_not_found / corpus_gap & offset_past_end contracts.
        if (
            effective_law_id is None
            and not offset_past_end
            and results
            and bundle.auto_scoped_law is None
            and bundle.match_mode not in ("citation_fast_path", "hybrid_auto_scoped", "phrase")
        ):
            distinctive_terms = list(
                dict.fromkeys(
                    tok
                    for tok in re.findall(r"[a-z0-9]+", q_clean.casefold())
                    if len(tok) >= 3 and tok not in _CONCEPT_TRAP_STOPWORDS and not tok.isdigit()
                )
            )
            best_single_cov = 1.0
            trap_unmatched: list[str] = []
            if distinctive_terms:
                top3_hits = bundle.hits[:3]
                top3_tok_sets: list[set[str]] = []
                union_toks: set[str] = set()
                for h in top3_hits:
                    hay = f"{h.title or ''} {h.pasal or ''} {h.snippet or ''} {h.citation or ''}"
                    htoks = set(re.findall(r"[a-z0-9]+", hay.casefold()))
                    top3_tok_sets.append(htoks)
                    union_toks.update(htoks)

                def _term_in_tokset(term: str, tset: set[str]) -> bool:
                    return term in tset

                best_single_cov = max(
                    sum(1 for t in distinctive_terms if _term_in_tokset(t, ts)) / len(distinctive_terms)
                    for ts in top3_tok_sets
                )
                trap_unmatched = [t for t in distinctive_terms if not _term_in_tokset(t, union_toks)]

            concept_gap = (
                len(distinctive_terms) >= 3
                and best_single_cov < 0.60
            )
            if concept_gap:
                low_conf = True
                payload["low_confidence"] = True
                diagnostics = payload.setdefault("diagnostics", {})
                if trap_unmatched:
                    diagnostics["unmatched_terms"] = trap_unmatched[:8]
                diagnostics["top_match_coverage"] = round(best_single_cov, 2)
                if not diagnostics.get("coverage_warning"):
                    diagnostics["coverage_warning"] = _COVERAGE_WARNING_TRAP
                else:
                    diagnostics["coverage_warning"] = (
                        f"{_COVERAGE_WARNING_TRAP} {diagnostics['coverage_warning']}"
                    )

        if (not results and not offset_past_end) or low_conf:
            ma_docket_match = _MA_DOCKET_CITATION_RE.search(q_raw)
            mk_docket_match = (
                None if ma_docket_match else _MK_DOCKET_CITATION_RE.search(q_raw)
            )
            docket_step: str | None = None
            if ma_docket_match:
                docket_str = ma_docket_match.group(0)
                docket_step = (
                    f"Query contains a Supreme Court (Putusan MA) docket citation ({docket_str}). "
                    f"Call search_court_decisions(query={json.dumps(docket_str)}, lane='ma') instead."
                )
            elif mk_docket_match:
                docket_str = mk_docket_match.group(0)
                docket_step = (
                    f"Query contains a Constitutional Court (Putusan MK) docket citation ({docket_str}). "
                    f"Call search_court_decisions(query={json.dumps(docket_str)}) instead."
                )
            if docket_step:
                diagnostics = payload.setdefault("diagnostics", {})
                existing_steps = list(diagnostics.get("next_steps") or [])
                if docket_step not in existing_steps:
                    existing_steps.insert(0, docket_step)
                diagnostics["next_steps"] = existing_steps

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
        pasal: str | None = None,
        response_format: str = "concise",
    ) -> dict[str, Any]:
        """Return compact summary, outline, or relationship/MK context for a law."""
        with self._lock:
            return self._get_law_context_impl(
                law=law,
                detail=detail,
                include_dismissed=include_dismissed,
                pasal=pasal,
                response_format=response_format,
            )

    def _get_law_context_impl(
        self,
        law: int | str,
        detail: str = "summary",
        include_dismissed: bool = False,
        pasal: str | None = None,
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
        is_suppressed = self._is_body_suppressed_work(work)
        law_ref = self._law_ref_block(work, concise=concise, include_consolidation=True)

        structure, outline_lines = self._build_outline(wid, is_mk=is_mk)
        rel_groups, latest_amendment, integrity_withheld = self._build_relationships(
            wid, subject_work=work
        )
        rulings_active, rulings_all, dismissed_count = (
            ([], [], 0)
            if is_suppressed
            else self._fetch_mk_rulings_for_law(wid, subject_work=work)
        )
        served_rulings = rulings_all if include_dismissed else rulings_active
        upstream_warnings = (
            [] if is_suppressed else self._build_upstream_parent_warnings(work, rel_groups)
        )

        # P0/v4.0: Unified lifecycle, 2-hop hierarchy, & MK metrics (reused across ALL detail modes)
        status_val = law_ref["status"]
        status_certain = law_ref["status_certain"]
        amendments_total = len(rel_groups.get("amended_by", []))
        revoked_by_summary = [
            {
                "law_id": int(e["law_id"]),
                "citation": str(e["citation"]),
                "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                "year": e.get("year"),
                "scope": str(e.get("scope") or "unknown").strip().lower()
                if str(e.get("scope") or "unknown").strip().lower() in ("total", "partial", "unknown")
                else "unknown",
            }
            for e in (rel_groups.get("revoked_by") or [])[:3]
        ]
        ratified_by_summary = (
            []
            if is_suppressed
            else [
                {
                    "law_id": int(e["law_id"]),
                    "citation": str(e["citation"]),
                    "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                    "year": e.get("year"),
                }
                for e in (rel_groups.get("ratified_by") or [])[:2]
            ]
        )
        effective_status = (
            "putusan_mk"
            if is_mk
            else _compute_effective_legislative_status(
                status_val,
                status_certain=status_certain,
                revoked_by=revoked_by_summary,
                ratified_by=ratified_by_summary,
                amendments_total=amendments_total,
            )
        )
        ratifying_mk_laws = list(
            dict.fromkeys(
                str(rv["reviewed_via_ratifying_law"])
                for rv in rulings_all
                if rv.get("reviewed_via_ratifying_law")
            )
        )
        lifecycle_note = (
            None
            if (is_mk or is_suppressed)
            else self._build_lifecycle_note(
                law_ref=law_ref,
                status_val=status_val,
                effective_status=effective_status,
                revoked_by=revoked_by_summary,
                ratified_by=ratified_by_summary,
                ratifying_mk_laws=ratifying_mk_laws,
            )
        )
        impl_entries = [] if (is_mk or is_suppressed) else (rel_groups.get("implements") or [])
        grandparents = (
            [] if (is_mk or is_suppressed) else self._build_implements_grandparents(wid, impl_entries)
        )
        upheld_count, upheld_rulings = self._build_upheld_on_merits_block(rulings_all)
        effective_judicial_status = (
            "unaffected"
            if (is_mk or is_suppressed)
            else _compute_effective_judicial_status(rulings_all, upheld_count=upheld_count)
        )
        judicial_status_note: str | None = None
        if not is_mk and not is_suppressed and effective_judicial_status == "upheld_on_merits":
            upheld_total_note = max(
                upheld_count,
                sum(
                    1
                    for rv in rulings_all
                    if isinstance(rv, dict) and rv.get("judicial_effect") == "upheld_on_merits"
                ),
                1,
            )
            judicial_status_note = (
                f"Statute was reviewed on the merits by MK ({upheld_total_note} rejected/ditolak "
                "petition(s)) and upheld (effective_judicial_status='upheld_on_merits', "
                "not 'unaffected')."
            )
        pasal_norm = _normalize_pasal_token(pasal) if pasal and str(pasal).strip() else ""
        pasal_ctx: dict[str, Any] | None = None
        if pasal_norm and not is_mk and not is_suppressed:
            asli_nodes = self._load_asli_nodes(wid)
            pasal_ctx = self._build_pasal_context(
                work=work,
                work_id=wid,
                pasal_norm=pasal_norm,
                nodes=asli_nodes,
                rel_groups=rel_groups,
                rulings_all=rulings_all,
                status_certain=status_certain,
                effective_status=effective_status,
                amendments_total=amendments_total,
                upheld_count=upheld_count,
            )
            scope_note = str(pasal_ctx.get("scope_note") or "").strip()
            if scope_note:
                if lifecycle_note:
                    if scope_note not in lifecycle_note:
                        lifecycle_note = f"{lifecycle_note} {scope_note}"
                else:
                    lifecycle_note = scope_note

        if detail_val == "outline":
            payload: dict[str, Any] = {
                "detail": "outline",
                "law": law_ref,
                "structure": structure,
                "outline": outline_lines,
            }
            if not is_mk and not is_suppressed:
                payload["effective_legislative_status"] = effective_status
                if ratified_by_summary:
                    payload["ratified_by"] = ratified_by_summary
            if pasal_ctx is not None:
                payload["pasal_context"] = pasal_ctx
            return self._trim_context_payload(payload, trim_key="outline")

        if detail_val == "relationships":
            trimmed_rels = {k: list(v) for k, v in rel_groups.items()}
            if is_suppressed:
                trimmed_rels["ratified_by"] = []
            payload = {
                "detail": "relationships",
                "law": law_ref,
                "relationships": trimmed_rels,
                "latest_amendment": latest_amendment,
                "constitutional_court_rulings": list(served_rulings),
                "dismissed_count": dismissed_count,
                "include_dismissed": bool(include_dismissed),
            }
            if not is_mk and not is_suppressed:
                payload["effective_legislative_status"] = effective_status
                payload["effective_judicial_status"] = effective_judicial_status
                if judicial_status_note:
                    payload["judicial_status_note"] = judicial_status_note
                if lifecycle_note:
                    payload["lifecycle_note"] = lifecycle_note
                if ratified_by_summary or not concise:
                    payload["ratified_by"] = ratified_by_summary
                if revoked_by_summary or not concise:
                    payload["revoked_by"] = revoked_by_summary
                if grandparents or not concise:
                    payload["implements_grandparent"] = grandparents
                payload["upheld_on_merits_count"] = upheld_count
                if upheld_rulings:
                    payload["upheld_on_merits_rulings"] = upheld_rulings
            if pasal_ctx is not None:
                payload["pasal_context"] = pasal_ctx
            if upstream_warnings:
                payload["upstream_parent_warnings"] = upstream_warnings
            if integrity_withheld > 0:
                payload["integrity_withheld_total"] = integrity_withheld
            # Keep total payload strictly within MCP response budget even for laws
            # with hundreds of implementing/related regulations (e.g. UU BUMN).
            # NEVER trim effective_legislative_status, lifecycle_note, ratified_by,
            # upheld_on_merits_count, or pasal_context; trim outgoing `references`
            # and `related` / `constitutional_court_rulings` tail first.
            trim_order = [
                "references",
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
            for min_keep in (5, 3, 1, 0):
                while len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > 24_000:
                    trimmed_any = False
                    for rkey in trim_order:
                        if min_keep == 0 and rkey not in ("references", "related"):
                            continue
                        rlist = trimmed_rels.get(rkey)
                        if isinstance(rlist, list) and len(rlist) > min_keep:
                            new_len = 0 if (min_keep == 0 and len(rlist) == 1) else max(min_keep, len(rlist) // 2)
                            trimmed_rels[rkey] = rlist[:new_len]
                            payload["relationships_truncated"] = True
                            trimmed_any = True
                            break
                    if not trimmed_any:
                        break
            while (
                isinstance(payload.get("constitutional_court_rulings"), list)
                and len(payload["constitutional_court_rulings"]) > 5
                and len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > 24_000
            ):
                payload["constitutional_court_rulings"].pop()
                payload["rulings_truncated"] = True
            return self._trim_context_payload(payload, trim_key="constitutional_court_rulings")

        # detail == "summary"
        bab_lines = [line for line in outline_lines if line.startswith("BAB ")][:25]
        if is_mk and not bab_lines:
            bab_lines = outline_lines[:25]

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
            "amendments_total": amendments_total,
            "court_reviews_total": len(rulings_all),
            "latest_amendment": latest_amendment,
            "constitutional_court_rulings": served_summary_rulings,
            "dismissed_count": dismissed_count,
        }
        if not is_mk and not is_suppressed:
            payload["effective_legislative_status"] = effective_status
            payload["effective_judicial_status"] = effective_judicial_status
            if judicial_status_note:
                payload["judicial_status_note"] = judicial_status_note
            if revoked_by_summary or not concise:
                payload["revoked_by"] = revoked_by_summary
            if ratified_by_summary or not concise:
                payload["ratified_by"] = ratified_by_summary
            if lifecycle_note:
                payload["lifecycle_note"] = lifecycle_note

            payload["upheld_on_merits_count"] = upheld_count
            if upheld_rulings:
                payload["upheld_on_merits_rulings"] = upheld_rulings

            # P3: 2-hop implementing hierarchy summary (body-suppressed already excluded)
            impl_top = [
                {
                    "law_id": int(e["law_id"]),
                    "citation": str(e["citation"]),
                    "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                    "year": e.get("year"),
                    "status": str(e.get("status") or ""),
                }
                for e in impl_entries[:3]
            ]
            if impl_top or not concise:
                payload["implements"] = impl_top
            if grandparents or not concise:
                payload["implements_grandparent"] = grandparents
            impl_by_entries = rel_groups.get("implemented_by") or []
            impl_by_count = len(impl_by_entries)
            if impl_by_count > 0 or not concise:
                payload["implemented_by_count"] = impl_by_count
                active_impl_by = [
                    {
                        "law_id": int(e["law_id"]),
                        "citation": str(e["citation"]),
                        "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                        "year": e.get("year"),
                        "status": str(e.get("status") or ""),
                    }
                    for e in impl_by_entries
                    if str(e.get("status") or "").strip().lower() not in ("dicabut", "tidak_berlaku")
                ][:3]
                if active_impl_by or not concise:
                    payload["implemented_by_sample"] = active_impl_by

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
        if pasal_ctx is not None:
            payload["pasal_context"] = pasal_ctx
        if upstream_warnings:
            payload["upstream_parent_warnings"] = upstream_warnings
        if "status_note" in law_ref:
            payload["status_note"] = law_ref["status_note"]
        if is_mk:
            payload["decision_meta"] = self._mk_decision_meta_block(wid)
        if integrity_withheld > 0:
            payload["integrity_withheld_total"] = integrity_withheld
        return self._trim_context_payload(payload, trim_key="constitutional_court_rulings")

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
            "references": [],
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
            "merujuk": "references",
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
            if bucket == "references" and len(groups["references"]) >= 10:
                continue
            other = self._fetch_work_by_id(other_id)
            if other is None:
                continue
            # Never expose body-suppressed non-court edges
            if self._is_body_suppressed_work(other) and bucket not in ("reviewed_by", "reviews"):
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
                "canonical_citation": format_canonical_work_citation(other),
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

    def _build_lifecycle_note(
        self,
        *,
        law_ref: dict[str, Any],
        status_val: str,
        effective_status: str,
        revoked_by: list[dict[str, Any]],
        ratified_by: list[dict[str, Any]],
        ratifying_mk_laws: list[str] | None = None,
    ) -> str | None:
        base_note: str | None = None
        if effective_status == "ratified_into_uu" and ratified_by:
            rat_cit = str(ratified_by[0]["canonical_citation"])
            subj_cit = str(law_ref.get("canonical_citation") or law_ref.get("citation") or "PERPPU")
            base_note = (
                f"{subj_cit} (PERPPU) telah ditetapkan menjadi UU oleh {rat_cit}. "
                f"PERPPU ini merupakan subjek yang disahkan, sedangkan {rat_cit} "
                "adalah undang-undang pengesah yang berlaku/mengatur."
            )
        elif effective_status == "revoked":
            if revoked_by:
                rev_cit = str(revoked_by[0]["canonical_citation"])
                base_note = (
                    f"Dicabut penuh (wholly revoked, bukan partially_revoked) oleh {rev_cit}; "
                    "peraturan ini tidak berlaku lagi."
                )
            else:
                base_note = (
                    f"Berstatus {status_val} (wholly revoked, bukan partially_revoked); "
                    "peraturan ini tidak berlaku lagi."
                )
        elif effective_status == "partially_revoked":
            partial_edges = [e for e in revoked_by if e.get("scope") == "partial"]
            rev_cit = str((partial_edges[0] if partial_edges else revoked_by[0])["canonical_citation"])
            base_note = (
                f"Dicabut sebagian (partially_revoked) oleh {rev_cit}; "
                "ketentuan lain yang tidak dicabut tetap berlaku."
            )
        if ratifying_mk_laws:
            rat_list = ", ".join(ratifying_mk_laws[:2])
            mk_prop_note = (
                f"Constitutional Court reviews on the ratifying law ({rat_list}) "
                "also apply to provisions ratified from this Perppu."
            )
            base_note = f"{base_note} {mk_prop_note}" if base_note else mk_prop_note
        return base_note

    def _build_upheld_on_merits_block(
        self, rulings_all: list[dict[str, Any]]
    ) -> tuple[int, list[dict[str, Any]]]:
        """Count ALL ditolak putusan rulings (merits-upheld, distinct from procedural dismissals)."""
        upheld = [
            rv
            for rv in rulings_all
            if str(rv.get("amar") or "").strip().lower() == "ditolak"
            and str(rv.get("decision_kind") or "putusan").strip().lower() == "putusan"
        ]
        if not upheld:
            return 0, []
        upheld.sort(
            key=lambda rv: (
                str(rv.get("decided_at") or ""),
                str(rv.get("perkara_number") or ""),
            ),
            reverse=True,
        )
        top3: list[dict[str, Any]] = []
        for rv in upheld[:3]:
            entry: dict[str, Any] = {
                "law_id": int(rv["law_id"]),
                "perkara_number": str(rv.get("perkara_number") or ""),
                "decided_at": rv.get("decided_at"),
                "amar": "ditolak",
                "judicial_effect": "upheld_on_merits",
            }
            if rv.get("reviewed_via_ratifying_law"):
                entry["reviewed_via_ratifying_law"] = str(rv["reviewed_via_ratifying_law"])
            top3.append(entry)
        return len(upheld), top3

    def _build_implements_grandparents(
        self, work_id: int, parent_entries: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Resolve top-2 2nd-hop parent laws (e.g. PMK -> PP -> UU), skipping body-suppressed works."""
        if not parent_entries or "work_relationships" not in self._tables:
            return []
        rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
        parent_ids = {int(p["law_id"]) for p in parent_entries}
        seen_gp: set[int] = set()
        candidates: list[dict[str, Any]] = []
        for p_entry in parent_entries[:5]:
            pid = int(p_entry["law_id"])
            rows = self._conn.execute(
                f"""
                SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype
                FROM work_relationships
                WHERE (source_work_id = ? AND LOWER({rel_type_col}) = 'melaksanakan')
                   OR (target_work_id = ? AND LOWER({rel_type_col}) = 'dilaksanakan_oleh')
                ORDER BY id ASC
                """,
                (pid, pid),
            ).fetchall()
            for r in rows:
                src = int(r["source_work_id"])
                tgt = int(r["target_work_id"])
                rtype = str(r["rtype"] or "").strip().lower()
                gpid = tgt if (rtype == "melaksanakan" and src == pid) else src
                if gpid == work_id or gpid in parent_ids or gpid in seen_gp:
                    continue
                gw = self._fetch_work_by_id(gpid)
                if gw is None or self._is_body_suppressed_work(gw):
                    continue
                seen_gp.add(gpid)
                candidates.append({
                    "law_id": gpid,
                    "citation": format_work_citation(gw),
                    "canonical_citation": format_canonical_work_citation(gw),
                    "year": int(gw["year"]) if gw.get("year") is not None else None,
                    "status": self._work_status(gw),
                })
        candidates.sort(key=lambda e: (-(e.get("year") or 0), -int(e["law_id"])))
        return candidates[:2]

    def _pasal_range_and_nearest(
        self, nodes: list[dict[str, Any]], target_pasal: str
    ) -> tuple[str | None, list[str]]:
        """Compute valid_pasal_range and up to 4 nearest pasal numbers for a missing pasal."""
        pasals = sorted(
            {
                _normalize_pasal_token(n.get("node_number"))
                for n in nodes
                if str(n.get("node_type") or "").strip().lower() == "pasal"
                and _normalize_pasal_token(n.get("node_number"))
            },
            key=_num_sort_key,
        )
        if not pasals:
            return None, []
        valid_range = f"{pasals[0]}-{pasals[-1]}"
        t_norm = _normalize_pasal_token(target_pasal)
        tm = re.match(r"^(\d+)", t_norm)
        if tm:
            t_int = int(tm.group(1))
            numeric_pairs: list[tuple[int, tuple[int, int, str], str]] = []
            for p in pasals:
                pm = re.match(r"^(\d+)", p)
                if pm:
                    numeric_pairs.append((abs(int(pm.group(1)) - t_int), _num_sort_key(p), p))
            if numeric_pairs:
                numeric_pairs.sort(key=lambda x: (x[0], x[1]))
                return valid_range, [p for _, _, p in numeric_pairs[:4]]
        return valid_range, pasals[:4]

    def _load_consolidation_amendment_metadata(
        self, work_id: int
    ) -> tuple[list[str], list[str], dict[str, Any]]:
        """Read changed_parts / deleted_same_number / article_amendments from latest published CV."""
        if "consolidation_versions" not in self._tables:
            return [], [], {}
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
            return [], [], {}
        cv = self._row_dict(row) or {}
        tree = _parse_json_field(cv.get("tree_json") if "tree_json" in cv else cv.get("tree"), {})
        if isinstance(tree, dict):
            return (
                list(tree.get("changed_parts") or []),
                list(tree.get("deleted_same_number") or []),
                dict(tree.get("article_amendments") or {}),
            )
        if isinstance(tree, list):
            changed: list[str] = []
            for n in tree:
                if isinstance(n, dict) and n.get("change_kind"):
                    nn = str(n.get("node_number") or n.get("number") or "").strip()
                    if nn:
                        changed.append(f"Pasal {nn}")
            return changed, [], {}
        return [], [], {}

    def _build_pasal_context(
        self,
        *,
        work: dict[str, Any],
        work_id: int,
        pasal_norm: str,
        nodes: list[dict[str, Any]],
        rel_groups: dict[str, list[dict[str, Any]]],
        rulings_all: list[dict[str, Any]],
        status_certain: bool,
        effective_status: str,
        amendments_total: int,
        upheld_count: int,
    ) -> dict[str, Any]:
        """Build P0 pasal_context block for get_law_context(law, pasal=...)."""
        law_canon = format_canonical_work_citation(work)
        pasal_node = next(
            (
                n
                for n in nodes
                if str(n.get("node_type") or "").strip().lower() == "pasal"
                and _normalize_pasal_token(n.get("node_number")) == pasal_norm
            ),
            None,
        )
        pasal_exists = pasal_node is not None
        available_ayats: list[str] = []
        if pasal_node is not None:
            available_ayats = sorted(
                {
                    str(c.get("node_number") or "").strip()
                    for c in self._children_of(nodes, pasal_node.get("id"))
                    if str(c.get("node_type") or "").strip().lower() == "ayat"
                    and str(c.get("node_number") or "").strip()
                },
                key=_num_sort_key,
            )

        # Determine pasal_legislative_status & changed_by
        revoked_by_edges = rel_groups.get("revoked_by") or []
        amended_by_edges = rel_groups.get("amended_by") or []
        revoking_this_pasal = [
            str(e.get("canonical_citation") or e["citation"])
            for e in revoked_by_edges
            if pasal_norm in _extract_affected_pasal_set(e.get("affected_pasal"))
        ]
        amending_this_pasal = [
            str(e.get("canonical_citation") or e["citation"])
            for e in amended_by_edges
            if pasal_norm in _extract_affected_pasal_set(e.get("affected_pasal"))
        ]
        any_amender_lacks_pasal = any(
            not _extract_affected_pasal_set(e.get("affected_pasal")) for e in amended_by_edges
        )

        changed_parts, deleted_same_number, article_amendments = (
            self._load_consolidation_amendment_metadata(work_id)
        )
        deleted_by_cv = False
        changed_by_cv = False
        for item in deleted_same_number:
            item_s = str(item or "").strip()
            if re.search(r"\bayat\b", item_s, re.IGNORECASE):
                continue
            if _normalize_pasal_token(item_s) == pasal_norm:
                deleted_by_cv = True
                break
        for k, meta in article_amendments.items():
            if _normalize_pasal_token(k) == pasal_norm:
                ck = (
                    str(meta.get("change_kind") or meta.get("kind") or "").strip().lower()
                    if isinstance(meta, dict)
                    else ""
                )
                if ck in _DELETED_CHANGE_KINDS:
                    deleted_by_cv = True
                else:
                    changed_by_cv = True
                break
        if not changed_by_cv:
            for item in changed_parts:
                if _normalize_pasal_token(item) == pasal_norm:
                    changed_by_cv = True
                    break

        changed_by: list[str] = []
        if not status_certain:
            pasal_status = "uncertain"
        elif effective_status == "revoked" or revoking_this_pasal:
            pasal_status = "revoked"
            changed_by = revoking_this_pasal or [
                str(e.get("canonical_citation") or e["citation"]) for e in revoked_by_edges[:2]
            ]
        elif deleted_by_cv:
            pasal_status = "deleted_by_amendment"
        elif effective_status == "ratified_into_uu":
            pasal_status = "ratified_into_uu"
            changed_by = [
                str(e.get("canonical_citation") or e["citation"])
                for e in (rel_groups.get("ratified_by") or [])[:2]
            ]
        elif amending_this_pasal or changed_by_cv:
            pasal_status = "amended"
            changed_by = amending_this_pasal
        elif amendments_total > 0 and any_amender_lacks_pasal:
            pasal_status = "law_amended_check_amenders"
        else:
            pasal_status = "in_force"

        # MK rulings touching this exact pasal (up to 10)
        pasal_reviews: list[dict[str, Any]] = []
        for rv in rulings_all:
            matching_aff = [
                ap
                for ap in (rv.get("affected_pasals") or [])
                if _normalize_pasal_token(ap.get("pasal")) == pasal_norm
            ]
            if not matching_aff:
                continue
            rev_entry: dict[str, Any] = {
                "law_id": int(rv["law_id"]),
                "perkara_number": str(rv.get("perkara_number") or ""),
                "decision_kind": str(rv.get("decision_kind") or "putusan"),
                "amar": rv.get("amar"),
                "decided_at": rv.get("decided_at"),
                "affected_pasals": matching_aff,
            }
            if rv.get("judicial_effect"):
                rev_entry["judicial_effect"] = rv["judicial_effect"]
                s_force, e_sum = _judicial_effect_semantics(rv["judicial_effect"])
                if s_force is not None or rv["judicial_effect"] == "dismissed_procedural":
                    rev_entry["still_in_force"] = s_force
                if e_sum:
                    rev_entry["effect_summary"] = e_sum
            if rv.get("judicial_effect_note"):
                rev_entry["judicial_effect_note"] = rv["judicial_effect_note"]
            if rv.get("reviewed_via_ratifying_law"):
                rev_entry["reviewed_via_ratifying_law"] = str(rv["reviewed_via_ratifying_law"])
            pasal_reviews.append(rev_entry)
            if len(pasal_reviews) >= 10:
                break

        pasal_jud_inputs: list[dict[str, Any]] = []
        for rv in pasal_reviews:
            m_aff = rv.get("affected_pasals") or []
            m_eff, _ = _classify_judicial_effect(rv.get("amar"), rv.get("decision_kind"), m_aff)
            pasal_jud_inputs.append({
                "effect_type": rv.get("effect_type"),
                "affected_pasals": m_aff,
                "judicial_effect": m_eff,
            })
        for rv in rulings_all:
            if not isinstance(rv, dict):
                continue
            affs = rv.get("affected_pasals") or []
            wl_affs = [
                ap
                for ap in affs
                if isinstance(ap, dict)
                and str(ap.get("effect_type") or "").strip().lower()
                in ("whole_law_struck", "whole_law_conditional")
            ]
            if wl_affs:
                wl_eff, _ = _classify_judicial_effect(
                    rv.get("amar"), rv.get("decision_kind"), wl_affs
                )
                pasal_jud_inputs.append({
                    "effect_type": rv.get("effect_type"),
                    "affected_pasals": wl_affs,
                    "judicial_effect": wl_eff,
                })
            elif not affs:
                top_eff = str(rv.get("effect_type") or "").strip().lower()
                if top_eff in ("suspended", "suspended_unconstitutional"):
                    pasal_jud_inputs.append({
                        "effect_type": top_eff,
                        "affected_pasals": [],
                        "judicial_effect": rv.get("judicial_effect"),
                    })
                elif (
                    str(rv.get("amar") or "").strip().lower() == "ditolak"
                    and str(rv.get("decision_kind") or "putusan").strip().lower() == "putusan"
                ):
                    pasal_jud_inputs.append({
                        "effect_type": rv.get("effect_type"),
                        "affected_pasals": [],
                        "judicial_effect": "upheld_on_merits",
                    })
        pasal_judicial_status = _compute_effective_judicial_status(pasal_jud_inputs, upheld_count=0)

        ctx: dict[str, Any] = {
            "pasal": pasal_norm,
            "pasal_exists": pasal_exists,
            "canonical_citation": f"Pasal {pasal_norm} {law_canon}",
            "pasal_legislative_status": pasal_status,
            "pasal_judicial_status": pasal_judicial_status,
            "pasal_constitutional_reviews": pasal_reviews,
        }
        if effective_status == "partially_revoked" and pasal_status in (
            "revoked",
            "deleted_by_amendment",
            "amended",
            "in_force",
        ):
            _scope_notes = {
                "revoked": (
                    f"Parent law is partially revoked overall, but Pasal {pasal_norm} itself "
                    "was specifically revoked (pasal_legislative_status='revoked')."
                ),
                "deleted_by_amendment": (
                    f"Parent law is partially revoked overall, and Pasal {pasal_norm} was "
                    "deleted by amendment (pasal_legislative_status='deleted_by_amendment')."
                ),
                "amended": (
                    f"Parent law is partially revoked overall, and Pasal {pasal_norm} was "
                    "amended (pasal_legislative_status='amended')."
                ),
                "in_force": (
                    f"Parent law is partially revoked overall, but Pasal {pasal_norm} itself "
                    "remains in force (untouched; pasal_legislative_status='in_force')."
                ),
            }
            ctx["scope_note"] = _scope_notes[pasal_status]
        if pasal_exists:
            ctx["available_ayats"] = available_ayats
        if changed_by:
            ctx["changed_by"] = changed_by[:3]
        if not pasal_exists:
            valid_range, nearest = self._pasal_range_and_nearest(nodes, pasal_norm)
            if valid_range:
                ctx["valid_pasal_range"] = valid_range
            if nearest:
                ctx["nearest_pasals"] = nearest
        if upheld_count > 0:
            ctx["law_upheld_on_merits_count"] = upheld_count
        return ctx

    def _trim_context_payload(
        self, payload: dict[str, Any], *, trim_key: str | None = None
    ) -> dict[str, Any]:
        """Strictly cap get_law_context responses at V2_MAX_JSON_BYTES (26 KiB)."""
        self._enforce_budget(payload, trim_key=trim_key)
        if _json_byte_len(payload) <= V2_MAX_JSON_BYTES:
            return payload
        if isinstance(payload.get("outline_top"), list):
            for cap in (10, 5, 0):
                if _json_byte_len(payload) <= V2_MAX_JSON_BYTES:
                    break
                if len(payload["outline_top"]) > cap:
                    payload["outline_top"] = payload["outline_top"][:cap]
                    payload["truncated"] = True
        pctx = payload.get("pasal_context")
        if isinstance(pctx, dict) and isinstance(pctx.get("pasal_constitutional_reviews"), list):
            while (
                len(pctx["pasal_constitutional_reviews"]) > 1
                and _json_byte_len(payload) > V2_MAX_JSON_BYTES
            ):
                pctx["pasal_constitutional_reviews"].pop()
                payload["truncated"] = True
        for key in (
            "implemented_by_sample",
            "implements_grandparent",
            "upheld_on_merits_rulings",
            "constitutional_court_rulings",
            "upstream_parent_warnings",
        ):
            lst = payload.get(key)
            if isinstance(lst, list):
                while lst and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                    lst.pop()
                    payload["truncated"] = True
        if _json_byte_len(payload) > V2_MAX_JSON_BYTES and isinstance(
            payload.get("constitutional_court_rulings"), list
        ):
            for rv in payload["constitutional_court_rulings"]:
                if isinstance(rv, dict):
                    rv.pop("verdict_text", None)
        return payload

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

    def _ratifying_laws_for_work(self, work_id: int) -> list[dict[str, Any]]:
        """Return non-suppressed ratifying UU(s) linked via ditetapkan_menjadi_uu / menetapkan."""
        if "work_relationships" not in self._tables:
            return []
        rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
        rows = self._conn.execute(
            f"""
            SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype
            FROM work_relationships
            WHERE (source_work_id = ? AND LOWER({rel_type_col}) = 'ditetapkan_menjadi_uu')
               OR (target_work_id = ? AND LOWER({rel_type_col}) = 'menetapkan')
            ORDER BY id ASC
            """,
            (work_id, work_id),
        ).fetchall()
        seen: set[int] = set()
        out: list[dict[str, Any]] = []
        for r in rows:
            src = int(r["source_work_id"])
            tgt = int(r["target_work_id"])
            rtype = str(r["rtype"] or "").strip().lower()
            rid = tgt if (rtype == "ditetapkan_menjadi_uu" and src == work_id) else src
            if rid == work_id or rid in seen:
                continue
            rw = self._fetch_work_by_id(rid)
            if rw is None or self._is_body_suppressed_work(rw):
                continue
            seen.add(rid)
            out.append({
                "id": rid,
                "citation": format_work_citation(rw),
                "canonical_citation": format_canonical_work_citation(rw),
                "year": int(rw["year"]) if rw.get("year") is not None else None,
            })
        out.sort(key=lambda item: (-(item.get("year") or 0), -int(item["id"])))
        return out

    def _amended_laws_for_work(self, work_id: int) -> list[dict[str, Any]]:
        """Return up to 3 non-suppressed ``{law_id, canonical_citation}`` edges amended by this instrument."""
        if "work_relationships" not in self._tables:
            return []
        rel_type_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
        rows = self._conn.execute(
            f"""
            SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype
            FROM work_relationships
            WHERE (source_work_id = ? AND LOWER({rel_type_col}) = 'mengubah')
               OR (target_work_id = ? AND LOWER({rel_type_col}) = 'diubah_oleh')
            ORDER BY id ASC
            """,
            (work_id, work_id),
        ).fetchall()
        seen: set[int] = set()
        out: list[tuple[int, int, str]] = []
        for r in rows:
            src = int(r["source_work_id"])
            tgt = int(r["target_work_id"])
            rtype = str(r["rtype"] or "").strip().lower()
            tid = tgt if (rtype == "mengubah" and src == work_id) else src
            if tid == work_id or tid in seen:
                continue
            tw = self._fetch_work_by_id(tid)
            if tw is None or self._is_body_suppressed_work(tw):
                continue
            seen.add(tid)
            yr = int(tw["year"]) if tw.get("year") is not None else 0
            out.append((yr, tid, format_canonical_work_citation(tw)))
        out.sort(key=lambda item: (-item[0], -item[1]))
        return [{"law_id": tid, "canonical_citation": cit} for _, tid, cit in out[:3]]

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

    def _collect_mk_decision_ids_with_lineage(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
    ) -> tuple[set[int], dict[int, tuple[int, str]], dict[int, tuple[int, str]]]:
        """Collect direct, amending-law, and 1-hop ratifying-UU MK decision IDs."""
        subj = subject_work if subject_work is not None else (self._fetch_work_by_id(work_id) or {})
        if self._is_body_suppressed_work(subj):
            return set(), {}, {}
        direct_ids, via_amending = self._collect_mk_decision_ids_with_amenders(
            work_id, subject_work=subj
        )
        via_ratifying: dict[int, tuple[int, str]] = {}
        if self._work_reg_type(subj) != "PUTUSAN_MK":
            for rat in self._ratifying_laws_for_work(work_id):
                rid = int(rat["id"])
                rcanon = str(rat["canonical_citation"])
                for did in self._collect_mk_decision_ids_for_work(rid):
                    if did in direct_ids or did in via_amending or did in via_ratifying:
                        continue
                    via_ratifying[did] = (rid, rcanon)
        return direct_ids, via_amending, via_ratifying

    def _fetch_mk_rulings_for_law(
        self,
        work_id: int,
        *,
        subject_work: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        if "court_decision_meta" not in self._tables:
            return [], [], 0

        direct_ids, via_amending, via_ratifying = self._collect_mk_decision_ids_with_lineage(
            work_id, subject_work=subject_work
        )
        decision_ids = direct_ids | set(via_amending.keys()) | set(via_ratifying.keys())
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

        # Dedupe by normalized perkara_number, preferring direct > amending > ratifying.
        def _prov_rank(did_val: int) -> int:
            if did_val in direct_ids:
                return 0
            if did_val in via_amending:
                return 1
            return 2

        ordered_rows = sorted(
            (self._row_dict(r) or {} for r in rows),
            key=lambda cd: (
                _prov_rank(int(cd["work_id"])),
                "" if cd.get("decided_at") is None else str(cd.get("decided_at")),
            ),
        )
        best_by_perkara: dict[str, dict[str, Any]] = {}
        for cd in ordered_rows:
            did = int(cd["work_id"])
            dw = self._fetch_work_by_id(did)
            if dw is not None and self._is_body_suppressed_work(dw):
                continue
            pk_norm = normalize_perkara_number(str(cd.get("perkara_number") or "")) or f"id:{did}"
            prev = best_by_perkara.get(pk_norm)
            if prev is None or _prov_rank(did) < _prov_rank(int(prev["work_id"])):
                best_by_perkara[pk_norm] = cd

        deduped_rows = sorted(
            best_by_perkara.values(),
            key=lambda cd: (
                str(cd.get("decided_at") or ""),
                int(cd.get("year") or 0),
                int(cd["work_id"]),
            ),
            reverse=True,
        )

        active: list[dict[str, Any]] = []
        all_rulings: list[dict[str, Any]] = []
        dismissed_count = 0

        for cd in deduped_rows:
            did = int(cd["work_id"])
            amar = str(cd.get("amar") or "").strip().lower() or None
            dec_kind = str(cd.get("decision_kind") or "putusan").strip().lower()
            is_dismissed = (amar in DISMISSED_AMARS) or (dec_kind != "putusan")
            via_info = via_amending.get(did)
            rat_info = via_ratifying.get(did)
            target_wid = (
                via_info[0]
                if via_info is not None
                else (rat_info[0] if rat_info is not None else work_id)
            )
            affected = self._affected_pasals_for_decision(did, target_work_id=target_wid)
            j_eff, j_note = _classify_judicial_effect(amar, dec_kind, affected)
            s_force, e_sum = _judicial_effect_semantics(j_eff)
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
            if j_eff:
                item["judicial_effect"] = j_eff
                item["still_in_force"] = s_force
                if e_sum:
                    item["effect_summary"] = e_sum
            if j_note:
                item["judicial_effect_note"] = j_note
            if via_info is not None:
                item["via_amending_law_id"] = via_info[0]
                if via_info[1]:
                    item["via_amending_law"] = via_info[1]
            if rat_info is not None:
                item["reviewed_via_ratifying_law"] = rat_info[1]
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
            j_eff, j_note = _classify_judicial_effect(amar, dec_kind, [{"effect_type": eff}])
            if j_eff:
                warning["judicial_effect"] = j_eff
                s_force, e_sum = _judicial_effect_semantics(j_eff)
                warning["still_in_force"] = s_force
                if e_sum:
                    warning["effect_summary"] = e_sum
            if j_note:
                warning["judicial_effect_note"] = j_note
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

        # Handle source/pdf/sumber selectors (no archived PDFs in offline mirror):
        # - 'source search <term>' on non-suppressed PUTUSAN_MK auto-routes to parsed 'find <term>'.
        # - 'source find <non-pasal term>' / 'source find (penjelasan )?Pasal N <trailing>'
        #   passes A3 guards and auto-routes to parsed 'find <term>' on non-suppressed PUTUSAN_MK,
        #   or returns a fail-closed source_archive_unavailable with a clean redirect to find/search_legal.
        # - Non-MK source search, body-suppressed MK, source pages, colon typos, URLs, mixed lists,
        #   and bare 'source find Pasal N' remain strictly fail-closed.
        raw_parts = [p.strip() for p in raw_sel.split(",") if p.strip()]
        auto_routed_source_spec: dict[str, Any] | None = None
        auto_routed_source_note: str | None = None
        auto_routed_source_structure_note: str | None = None
        pre_resolved_work: dict[str, Any] | None = None

        if any(_SOURCE_SELECTOR_RE.match(p) for p in raw_parts):
            src_term, src_via = self._extract_routable_source_search_term(raw_sel)
            if src_term is not None:
                pre_resolved_work, src_law_err = self._resolve_law_arg(law)
                if src_law_err is not None:
                    return src_law_err
                assert pre_resolved_work is not None
                is_mk_routable = (
                    self._work_reg_type(pre_resolved_work) == "PUTUSAN_MK"
                    and not self._is_body_suppressed_work(pre_resolved_work)
                )
                if is_mk_routable:
                    auto_routed_source_spec = {
                        "kind": "find",
                        "term": src_term,
                        "raw": raw_sel,
                    }
                    if src_via == "source_find":
                        auto_routed_source_note = (
                            "Putusan MK tidak memiliki arsip PDF di Pasal.id; "
                            f"selector {raw_sel!r} dialihkan melalui 'source search' ke pencarian teks hasil parsing."
                        )
                    else:
                        auto_routed_source_note = (
                            "Putusan MK tidak memiliki arsip PDF di Pasal.id; "
                            "pencarian dijalankan pada teks hasil parsing."
                        )
                    auto_routed_source_structure_note = (
                        "Putusan MK tidak memiliki arsip PDF di Pasal.id; "
                        "hasil berasal dari teks hasil parsing (document_nodes), bukan halaman PDF arsip."
                    )
                elif (
                    src_via == "source_find"
                    and not self._is_body_suppressed_work(pre_resolved_work)
                ):
                    wid_hint = int(pre_resolved_work["id"])
                    return _make_error(
                        error_code="source_archive_unavailable",
                        message=(
                            "Archived source PDF selectors ('source ...') are unavailable in the offline frozen mirror; "
                            f"use parsed text search ('find {src_term}') or search_legal instead."
                        ),
                        suggestion=(
                            f"Call read_law(law={wid_hint}, selector={f'find {src_term}'!r}) "
                            f"or search_legal(query={json.dumps(src_term)}, law={wid_hint})."
                        ),
                        example_call=f"read_law(law={wid_hint}, selector={f'find {src_term}'!r})",
                        extra={
                            "rerouted_from": raw_sel,
                            "suggested_selector": f"find {src_term}",
                        },
                    )
            if auto_routed_source_spec is None:
                return _make_error(
                    error_code="source_archive_unavailable",
                    message="Archived source PDF selectors ('source ...') are unavailable in the offline frozen mirror.",
                    suggestion="Read parsed structural units instead (e.g. 'pasal N', 'bab III', 'lampiran', 'penjelasan', or 'amar').",
                    example_call=f"read_law(law={json.dumps(law)}, selector='pasal 1-5')",
                )

        if len(raw_parts) > MAX_COMPOSITE_SELECTOR_PARTS and auto_routed_source_spec is None:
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

        if pre_resolved_work is not None:
            work = pre_resolved_work
        else:
            work, err = self._resolve_law_arg(law)
            if err is not None:
                return err
            assert work is not None
        wid = int(work["id"])

        # Parse all comma-separated selector specs first (with inherited 'penjelasan pasal' support)
        parsed_specs: list[dict[str, Any]] = []
        if auto_routed_source_spec is not None:
            parsed_specs.append(auto_routed_source_spec)
        else:
            failed_part: str | None = None
            for part in raw_parts:
                spec = self._parse_single_selector(part)
                if spec is None:
                    failed_part = part
                    parsed_specs = []
                    break
                parsed_specs.append(spec)
            if failed_part is not None:
                inherited_specs = self._parse_inherited_penjelasan_composite(raw_parts)
                if inherited_specs is not None:
                    parsed_specs = inherited_specs
                else:
                    part_low = re.sub(r"\s+", " ", failed_part.strip().casefold())
                    if part_low in _OUTLINE_REDIRECT_NAMES:
                        return _make_error(
                            error_code="invalid_selector",
                            message=(
                                f"Unsupported selector syntax: {failed_part!r}. "
                                f"{part_low!r} is not a read_law text selector."
                            ),
                            suggestion=(
                                "To browse the law's structure or table of contents, call "
                                "get_law_context(..., detail='outline') (paginate with cursor='ol:')."
                            ),
                            example_call=f"get_law_context(law={wid}, detail='outline')",
                        )
                    return _make_error(
                        error_code="invalid_selector",
                        message=f"Unsupported selector syntax: {failed_part!r}.",
                        suggestion=(
                            "Use 'pasal N', 'pasal A-B', 'pasal N ayat (M)', 'bab III', 'bab V-VII', "
                            "'pasal 2 > pasal 8', 'menimbang', 'penutup', 'penjelasan', 'lampiran', "
                            "'amar', 'pertimbangan', or 'all'."
                        ),
                        example_call=f"get_law_context(law={wid}, detail='outline')",
                    )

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
            law_canon = format_canonical_work_citation(work)
            for sec in clean_sections:
                st = str(sec.get("type") or "").strip().lower()
                if st in ("pasal", "ayat"):
                    lbl = str(sec.get("label") or "").strip()
                    if lbl and law_canon and not lbl.endswith(law_canon):
                        sec["canonical_citation"] = f"{lbl} {law_canon}"

        # P3: Inline resolved external cross-references on targeted pasal/pasal_ayat/omnibus reads
        # (up to 8 auto) and up to 30 when include_cross_refs=True.
        is_targeted_pasal_read = any(s.get("kind") in ("pasal", "scoped_omnibus") for s in parsed_specs)
        detected_external_refs: list[dict[str, Any]] = []
        if clean_sections and (include_cross_refs or is_targeted_pasal_read):
            detected_external_refs = self._resolve_external_refs(
                wid,
                clean_sections,
                max_refs=30 if include_cross_refs else 8,
            )

        if include_law_metadata:
            law_block = self._law_ref_block(work, concise=concise, include_consolidation=True)
        else:
            law_block = {"law_id": wid, "citation": format_work_citation(work)}
        if not is_mk_work and not self._is_body_suppressed_work(work):
            amends_laws = self._amended_laws_for_work(wid)
            has_roman_pasal = any(
                str(n.get("node_type") or "").strip().lower() == "pasal"
                and _roman_to_int(str(n.get("node_number") or "")) is not None
                for n in nodes
            ) or any(
                str(s.get("matched_via") or "") == "roman_body_fallback" for s in clean_sections
            )
            if amends_laws or has_roman_pasal:
                law_block["is_amending_instrument"] = True
                if amends_laws:
                    law_block["amends_laws"] = amends_laws[:3]
            if raw_sel.strip().lower() != "all":
                rel_groups_read, _latest_am_read, _withheld_read = self._build_relationships(
                    wid, subject_work=work
                )
                work_status_read = self._work_status(work)
                status_certain_read = self._work_status_certain(work)
                revoked_by_read = rel_groups_read.get("revoked_by") or []
                amended_by_read = rel_groups_read.get("amended_by") or []
                ratified_by_read = rel_groups_read.get("ratified_by") or []
                eff_leg_read = _compute_effective_legislative_status(
                    work_status_read,
                    status_certain=status_certain_read,
                    revoked_by=revoked_by_read,
                    ratified_by=ratified_by_read,
                    amendments_total=len(amended_by_read),
                )
                if include_law_metadata:
                    law_block["effective_legislative_status"] = eff_leg_read

                    def _compact_read_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
                        return [
                            {
                                "law_id": int(e["law_id"]),
                                "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                            }
                            for e in edges[:2]
                        ]

                    if eff_leg_read == "ratified_into_uu" and ratified_by_read:
                        law_block["ratified_by"] = _compact_read_edges(ratified_by_read)
                    elif eff_leg_read == "revoked" and revoked_by_read:
                        law_block["revoked_by"] = _compact_read_edges(revoked_by_read)
                    elif eff_leg_read == "partially_revoked":
                        if revoked_by_read:
                            law_block["revoked_by"] = _compact_read_edges(revoked_by_read)
                        if amended_by_read:
                            law_block["amended_by"] = _compact_read_edges(amended_by_read)
                    elif eff_leg_read == "amended" and amended_by_read:
                        law_block["amended_by"] = _compact_read_edges(amended_by_read)

                if eff_leg_read in ("partially_revoked", "amended") and any(
                    str(sec.get("type") or "").strip().lower() == "pasal"
                    for sec in clean_sections
                ):
                    changed_parts_r, deleted_same_r, article_am_r = (
                        self._load_consolidation_amendment_metadata(wid)
                    )
                    deleted_pasals_r: set[str] = set()
                    changed_pasals_r: set[str] = set()
                    for item in deleted_same_r:
                        item_s = str(item or "").strip()
                        if re.search(r"\bayat\b", item_s, re.IGNORECASE):
                            continue
                        p_tok_d = _normalize_pasal_token(item_s)
                        if p_tok_d:
                            deleted_pasals_r.add(p_tok_d)
                    for k, meta in article_am_r.items():
                        p_tok_k = _normalize_pasal_token(k)
                        if not p_tok_k:
                            continue
                        ck = (
                            str(meta.get("change_kind") or meta.get("kind") or "").strip().lower()
                            if isinstance(meta, dict)
                            else ""
                        )
                        if ck in _DELETED_CHANGE_KINDS:
                            deleted_pasals_r.add(p_tok_k)
                        else:
                            changed_pasals_r.add(p_tok_k)
                    for item in changed_parts_r:
                        p_tok_c = _normalize_pasal_token(item)
                        if p_tok_c:
                            changed_pasals_r.add(p_tok_c)
                    all_revokers_scoped = bool(revoked_by_read) and all(
                        bool(_extract_affected_pasal_set(e.get("affected_pasal")))
                        for e in revoked_by_read
                    )
                    any_amender_lacks_pasal_r = any(
                        not _extract_affected_pasal_set(e.get("affected_pasal"))
                        for e in amended_by_read
                    )
                    for sec in clean_sections:
                        if str(sec.get("type") or "").strip().lower() != "pasal":
                            continue
                        p_norm_sec = _normalize_pasal_token(sec.get("label") or sec.get("number"))
                        if not p_norm_sec:
                            continue
                        revoking_sec = [
                            str(e.get("canonical_citation") or e["citation"])
                            for e in revoked_by_read
                            if p_norm_sec in _extract_affected_pasal_set(e.get("affected_pasal"))
                        ]
                        amending_sec = [
                            str(e.get("canonical_citation") or e["citation"])
                            for e in amended_by_read
                            if p_norm_sec in _extract_affected_pasal_set(e.get("affected_pasal"))
                        ]
                        if revoking_sec:
                            sec["pasal_legislative_status"] = "revoked"
                            sec["pasal_changed_by"] = revoking_sec[:2]
                        elif p_norm_sec in deleted_pasals_r:
                            sec["pasal_legislative_status"] = "deleted_by_amendment"
                        elif amending_sec or p_norm_sec in changed_pasals_r:
                            sec["pasal_legislative_status"] = "amended"
                            if amending_sec:
                                sec["pasal_changed_by"] = amending_sec[:2]
                        elif (
                            status_certain_read
                            and eff_leg_read == "partially_revoked"
                            and all_revokers_scoped
                            and not any_amender_lacks_pasal_r
                        ):
                            sec["pasal_legislative_status"] = "in_force"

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
        if detected_external_refs:
            base_payload["detected_external_refs"] = detected_external_refs
        if auto_routed_source_note:
            base_payload["note"] = auto_routed_source_note
        elif any(str(s.get("matched_via") or "") == "roman_body_fallback" for s in clean_sections):
            base_payload["note"] = (
                "Roman Pasal text was served from fallback body/diktum nodes (no dedicated "
                "node_type='pasal' row); verify sub-units directly in the returned text."
            )
        if auto_routed_source_structure_note:
            base_payload["structure_note"] = auto_routed_source_structure_note
        if missing:
            base_payload["missing"] = missing
            missed_pasal_specs = [
                sp
                for sp in parsed_specs
                if sp.get("raw") in missing
                and sp.get("kind") in ("pasal", "pasal_range", "penjelasan_pasal")
            ]
            if missed_pasal_specs:
                first_sp = missed_pasal_specs[0]
                target_tok = str(first_sp.get("pasal") or first_sp.get("start") or "")
                missed_ayat = first_sp.get("ayat") if first_sp.get("kind") == "pasal" else None
                parent_pasal_node = (
                    next(
                        (
                            n
                            for n in nodes
                            if str(n.get("node_type") or "").strip().lower() == "pasal"
                            and _normalize_pasal_token(n.get("node_number")) == _normalize_pasal_token(target_tok)
                        ),
                        None,
                    )
                    if missed_ayat
                    else None
                )
                if parent_pasal_node is not None:
                    base_payload["pasal_exists"] = True
                    parent_ayats = sorted(
                        {
                            str(c.get("node_number") or "").strip()
                            for c in self._children_of(nodes, parent_pasal_node.get("id"))
                            if str(c.get("node_type") or "").strip().lower() == "ayat"
                            and str(c.get("node_number") or "").strip()
                        },
                        key=_num_sort_key,
                    )
                    if parent_ayats:
                        base_payload["available_ayats"] = parent_ayats
                else:
                    valid_range, nearest = self._pasal_range_and_nearest(nodes, target_tok)
                    base_payload["pasal_exists"] = False
                    if valid_range:
                        base_payload["valid_pasal_range"] = valid_range
                    if nearest:
                        base_payload["nearest_pasals"] = nearest

        # Paginate & strictly enforce both safe_max_chars AND V2_MAX_JSON_BYTES (26 KiB)!
        return self._paginate_read_payload(
            base_payload=base_payload,
            sections=clean_sections,
            offset=offset,
            max_chars=safe_max_chars,
            markdown_mode=markdown_mode,
        )

    def _extract_routable_source_search_term(
        self, raw_sel: str
    ) -> tuple[str | None, str | None]:
        """Extract a validated term from 'source search ...' or guarded 'source find ...'.

        Returns ``(term, origin)`` where ``origin`` is ``'source_search'`` or
        ``'source_find'``, or ``(None, None)`` when the selector must stay fail-closed.
        """
        if len(raw_sel) > 160 or _SOURCE_COLON_RE.match(raw_sel):
            return None, None
        m_search = _SOURCE_SEARCH_SELECTOR_RE.fullmatch(raw_sel)
        if m_search:
            term = m_search.group(1).strip().strip("\"'“”")
            if len(term) < 2 or len(term) > 80 or term.startswith(":"):
                return None, None
            if "," in term:
                tail_parts = [p.strip() for p in term.split(",")[1:] if p.strip()]
                if any(
                    _SOURCE_SELECTOR_RE.match(p) or self._parse_single_selector(p) is not None
                    for p in tail_parts
                ):
                    return None, None
            if m_search.group(2):
                p_from = int(m_search.group(2))
                p_to = int(m_search.group(3) or p_from)
                if not (1 <= p_from <= p_to <= _SOURCE_MAX_PDF_PAGES):
                    return None, None
            return term, "source_search"

        m_find = _SOURCE_FIND_SELECTOR_RE.match(raw_sel)
        if m_find:
            phrase = m_find.group(1).strip()
            if not phrase or phrase.startswith(":") or len(phrase) > 80:
                return None, None
            if re.search(r"https?://", phrase, re.IGNORECASE):
                return None, None
            if "," in phrase:
                tail_parts = [p.strip() for p in phrase.split(",")[1:] if p.strip()]
                if any(self._parse_single_selector(p) is not None for p in tail_parts):
                    return None, None
            starts_with_pasal = bool(re.match(r"^(?:penjelasan\s+)?pasal\b", phrase, re.IGNORECASE))
            pasal_with_trailing = bool(
                re.match(r"^(?:penjelasan\s+)?pasal\s+\S+\s+\S+", phrase, re.IGNORECASE)
            )
            if starts_with_pasal and not pasal_with_trailing:
                return None, None
            term = phrase.strip("\"'“”")
            if len(term) < 2:
                return None, None
            return term, "source_find"

        return None, None

    def _parse_inherited_penjelasan_composite(
        self, raw_parts: list[str]
    ) -> list[dict[str, Any]] | None:
        """Parse comma-listed 'penjelasan pasal' selectors with inherited prefix.

        Accepts e.g. 'penjelasan pasal 5, 6' or 'penjelasan pasal 4, 6, 9' (up to
        MAX_COMPOSITE_SELECTOR_PARTS). Only activates when the first item parses as
        'penjelasan_pasal' and every subsequent item resolves to 'penjelasan_pasal'
        (explicit or inherited single token).
        """
        if not (2 <= len(raw_parts) <= MAX_COMPOSITE_SELECTOR_PARTS):
            return None
        first = self._parse_single_selector(raw_parts[0])
        if first is None or first.get("kind") != "penjelasan_pasal":
            return None
        parsed_parts: list[dict[str, Any]] = [first]
        for piece in raw_parts[1:]:
            sub = self._parse_single_selector(piece)
            if sub is None:
                sub = self._parse_single_selector(f"penjelasan pasal {piece}")
            if sub is None or sub.get("kind") != "penjelasan_pasal":
                return None
            parsed_parts.append(sub)
        return parsed_parts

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
        if nt == "pasal":
            ayat_nums = sorted(
                {
                    str(c.get("node_number") or "").strip()
                    for c in self._children_of(nodes, node.get("id"))
                    if str(c.get("node_type") or "").strip().lower() == "ayat"
                    and str(c.get("node_number") or "").strip()
                },
                key=_num_sort_key,
            )
            sec["available_ayats"] = ayat_nums
            if ayat_nums:
                sec["sub_unit_granularity"] = "ayat_indexed"
            else:
                sec["sub_unit_granularity"] = "pasal_only"
                sec["citation_note"] = _CITATION_NOTE_PASAL_ONLY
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

    def _find_roman_pasal_body_fallback(
        self, nodes: list[dict[str, Any]], target_roman: str
    ) -> list[dict[str, Any]]:
        """Fallback for Roman Pasal I/II/VII stored inside body/diktum/content nodes."""
        t = target_roman.strip().upper()
        if not t or _roman_to_int(t) is None:
            return []
        pat = re.compile(rf"^\s*Pasal\s+{re.escape(t)}(?![A-Za-z0-9])", re.IGNORECASE)
        matched_indices: list[int] = []
        for idx, n in enumerate(nodes):
            nt = str(n.get("node_type") or "").strip().lower()
            if nt not in _ROMAN_BODY_NODE_TYPES:
                continue
            lbl = str(n.get("label") or "")
            txt = str(n.get("content_text") or "")
            if pat.match(lbl) or pat.match(txt):
                matched_indices.append(idx)
        if not matched_indices:
            return []
        out: list[dict[str, Any]] = []
        for idx in matched_indices[:3]:
            n = nodes[idx]
            body = self._render_node_subtree_text(nodes, n)
            out.append({
                "_uid": f"roman_fb:{n.get('id', idx)}",
                "type": "pasal",
                "number": t,
                "label": f"Pasal {t}",
                "text": body,
                "available_ayats": [],
                "sub_unit_granularity": "pasal_only",
                "citation_note": _CITATION_NOTE_PASAL_ONLY,
                "matched_via": "roman_body_fallback",
            })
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
                        parent_ayats = sorted(
                            {
                                str(c.get("node_number") or "").strip()
                                for c in self._children_of(nodes, n.get("id"))
                                if str(c.get("node_type") or "").strip().lower() == "ayat"
                                and str(c.get("node_number") or "").strip()
                            },
                            key=_num_sort_key,
                        )
                        ayat_node = next(
                            (
                                c for c in self._children_of(nodes, n.get("id"))
                                if str(c.get("node_type") or "").lower() == "ayat"
                                and str(c.get("node_number") or "").strip().lower() == str(ayat).lower()
                            ),
                            None,
                        )
                        if ayat_node:
                            sec = self._node_to_section(nodes, ayat_node)
                            sec["label"] = f"Pasal {target} ayat ({ayat})"
                            if parent_ayats:
                                sec["available_ayats"] = parent_ayats
                            sections.append(sec)
                        else:
                            # Check inline "(M)" / "(1a)" in pasal text
                            full = self._render_node_subtree_text(nodes, n)
                            m = re.search(rf"\({re.escape(str(ayat))}\)\s*[^\n]+", full, re.IGNORECASE)
                            if m:
                                sec = self._node_to_section(nodes, n, override_text=m.group(0).strip())
                                sec["label"] = f"Pasal {target} ayat ({ayat})"
                                if parent_ayats:
                                    sec["available_ayats"] = parent_ayats
                                sections.append(sec)
                    else:
                        sections.append(self._node_to_section(nodes, n))
            if not sections and _roman_to_int(target) is not None:
                sections.extend(self._find_roman_pasal_body_fallback(nodes, target))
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
            term_cf = spec["term"].casefold()
            q_toks = set(re.findall(r"[a-z0-9]+", term_cf))
            nodes_by_id = {n.get("id"): n for n in nodes if n.get("id") is not None}

            def _is_under_pasal_1(node_obj: dict[str, Any]) -> bool:
                cur: dict[str, Any] | None = node_obj
                depth = 0
                seen_ids: set[Any] = set()
                while cur is not None and depth < 8:
                    cid = cur.get("id")
                    if cid in seen_ids:
                        break
                    seen_ids.add(cid)
                    cnt = str(cur.get("node_type") or "").strip().lower()
                    cnn = _normalize_pasal_token(cur.get("node_number"))
                    if cnt == "pasal" and cnn == "1":
                        return True
                    pid = cur.get("parent_id")
                    cur = nodes_by_id.get(pid) if pid is not None else None
                    depth += 1
                lbl_cf = str(node_obj.get("label") or "").casefold()
                return "ketentuan umum" in lbl_cf

            matched_items: list[tuple[int, dict[str, Any], bool, str, str]] = []
            for idx, n in enumerate(nodes):
                body = str(n.get("content_text") or "")
                lbl = str(n.get("label") or "")
                if term_cf in body.casefold() or term_cf in lbl.casefold():
                    matched_items.append((idx, n, _is_under_pasal_1(n), lbl, body))

            has_non_p1 = any(not is_p1 for _, _, is_p1, _, _ in matched_items)
            scored_finds: list[tuple[float, int, dict[str, Any]]] = []
            for idx, n, is_p1, lbl, body in matched_items:
                nt = str(n.get("node_type") or "").strip().lower()
                score = 1.0
                if nt in ("pasal", "ayat", "huruf", "angka"):
                    score += 0.2
                if is_p1 and has_non_p1:
                    score -= 0.6
                body_toks = set(re.findall(r"[a-z0-9]+", f"{lbl} {body}".casefold()))
                unit_digit_hits = sum(
                    1
                    for t in q_toks
                    if (t in _OPERATIVE_UNIT_TOKENS or any(ch.isdigit() for ch in t))
                    and t in body_toks
                )
                if unit_digit_hits > 0:
                    score += 0.35 * min(unit_digit_hits, 4)
                elif re.search(r"\b\d+\s*(?:hari|bulan|tahun|persen|rupiah)\b|\brp\.?\s*\d", body, re.IGNORECASE):
                    score += 0.15
                scored_finds.append((score, idx, self._node_to_section(nodes, n)))
            scored_finds.sort(key=lambda item: (-item[0], item[1]))
            sections.extend(sec for _, _, sec in scored_finds)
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

    def _resolve_external_refs(
        self,
        work_id: int,
        sections: list[dict[str, Any]],
        *,
        max_refs: int,
    ) -> list[dict[str, Any]]:
        """Parse and resolve Indonesian external statute citations against local SQLite works."""
        if max_refs <= 0:
            return []
        rel_type_col = (
            "relationship_code"
            if "relationship_code" in self._rel_cols
            else "relationship_type"
        )
        scope_sel = "scope" if "scope" in self._rel_cols else "'unknown' AS scope"
        resolve_cache: dict[str, dict[str, Any] | None] = {}
        eff_cache: dict[int, tuple[str, str]] = {}
        seen_sig: set[tuple[int, str | None, str | None]] = set()
        out: list[dict[str, Any]] = []

        def _target_statuses(tw: dict[str, Any]) -> tuple[str, str]:
            tid = int(tw["id"])
            if tid in eff_cache:
                return eff_cache[tid]
            t_status = self._work_status(tw)
            t_certain = self._work_status_certain(tw)
            if not t_certain:
                pair = (t_status, "uncertain")
                eff_cache[tid] = pair
                return pair
            rev_edges: list[dict[str, Any]] = []
            rat_edges: list[dict[str, Any]] = []
            if "work_relationships" in self._tables:
                rrows = self._conn.execute(
                    f"""
                    SELECT source_work_id, target_work_id, LOWER({rel_type_col}) AS rtype, {scope_sel}
                    FROM work_relationships
                    WHERE (source_work_id = ? AND LOWER({rel_type_col}) IN ('dicabut_oleh', 'ditetapkan_menjadi_uu'))
                       OR (target_work_id = ? AND LOWER({rel_type_col}) IN ('mencabut', 'menetapkan'))
                    """,
                    (tid, tid),
                ).fetchall()
                for rr in rrows:
                    src_i = int(rr["source_work_id"])
                    tgt_i = int(rr["target_work_id"])
                    rt_s = str(rr["rtype"] or "").strip().lower()
                    other_i = tgt_i if src_i == tid else src_i
                    ow = self._fetch_work_by_id(other_i)
                    if ow is None or self._is_body_suppressed_work(ow):
                        continue
                    if rt_s in ("ditetapkan_menjadi_uu", "menetapkan"):
                        rat_edges.append({"law_id": other_i})
                    else:
                        sc = str(rr["scope"] or "unknown").strip().lower()
                        rev_edges.append({"law_id": other_i, "scope": sc})
            eff = _compute_effective_legislative_status(
                t_status,
                status_certain=t_certain,
                revoked_by=rev_edges,
                ratified_by=rat_edges,
                amendments_total=1 if t_status == "diubah" else 0,
            )
            eff_cache[tid] = (t_status, eff)
            return eff_cache[tid]

        for sec in sections:
            text = str(sec.get("text") or "")
            if not text:
                continue
            for m in _EXTERNAL_REF_RE.finditer(text):
                p_tok = m.group("pasal")
                ay_tok = m.group("ayat")
                type_code = _ext_type_to_code(m.group("type"))
                num_raw = m.group("num_th") or m.group("num_sl") or ""
                yr_raw = m.group("year_th") or m.group("year_sl") or ""
                mid_sl = m.group("mid_sl")
                if not num_raw or not yr_raw:
                    continue
                if mid_sl:
                    cit_query = f"{type_code} {num_raw}/{mid_sl.upper()}/{yr_raw}"
                elif m.group("num_th"):
                    cit_query = f"{type_code} No. {num_raw} Tahun {yr_raw}"
                else:
                    cit_query = f"{type_code} {num_raw}/{yr_raw}"
                cache_key = cit_query.upper()
                if cache_key not in resolve_cache:
                    parsed = parse_citation_query(cit_query)
                    tw_found: dict[str, Any] | None = None
                    if parsed is not None:
                        cands = self._sqlite_backend._resolve_citation_works(parsed)
                        for cw in cands:
                            full_cw = self._fetch_work_by_id(int(cw["id"])) or cw
                            if int(full_cw["id"]) == work_id:
                                tw_found = None
                                break
                            if self._is_body_suppressed_work(full_cw):
                                continue
                            tw_found = full_cw
                            break
                    resolve_cache[cache_key] = tw_found
                tw = resolve_cache[cache_key]
                if tw is None:
                    continue
                tid = int(tw["id"])
                p_norm = p_tok.upper() if p_tok else None
                sig = (tid, p_norm, ay_tok)
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                t_status, t_eff_status = _target_statuses(tw)
                t_cit = format_work_citation(tw)
                t_canon = format_canonical_work_citation(tw)
                ref_label = (
                    (f"Pasal {p_norm}" + (f" ayat ({ay_tok})" if ay_tok else "") + f" {t_canon}")
                    if p_norm
                    else t_canon
                )
                entry: dict[str, Any] = {
                    "reference": ref_label,
                    "target_law_id": tid,
                    "target_citation": t_cit,
                    "target_canonical_citation": t_canon,
                    "target_pasal": p_norm,
                    "target_status": t_status,
                    "target_effective_status": t_eff_status,
                }
                if ay_tok:
                    entry["target_ayat"] = ay_tok
                out.append(entry)
                if len(out) >= max_refs:
                    return out
        return out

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

        # Compute safe char budget strictly under V2_MAX_JSON_BYTES;
        # trim optional detected_external_refs if they would crowd out section text.
        ext_refs = base_payload.get("detected_external_refs")
        if isinstance(ext_refs, list):
            while ext_refs and _json_byte_len({
                **base_payload,
                "sections": [],
                "total_chars": total_available_chars,
                "truncated": True,
                "next_cursor": "o:99999999",
            }) > V2_MAX_JSON_BYTES - 2048:
                ext_refs.pop()
            if not ext_refs:
                base_payload.pop("detected_external_refs", None)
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
            # Final UTF-8 wire-cap guarantee (drop detected_external_refs before trimming markdown)
            if _json_byte_len(payload) > V2_MAX_JSON_BYTES and isinstance(
                payload.get("detected_external_refs"), list
            ):
                xr_list = payload["detected_external_refs"]
                while xr_list and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                    xr_list.pop()
                if not xr_list:
                    payload.pop("detected_external_refs", None)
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

        # Final strict UTF-8 wire-cap guard: drop detected_external_refs FIRST,
        # then compact relationship edges on law header, then trim section text.
        if _json_byte_len(payload) > V2_MAX_JSON_BYTES and isinstance(payload.get("detected_external_refs"), list):
            xr_list = payload["detected_external_refs"]
            while xr_list and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                xr_list.pop()
            if not xr_list:
                payload.pop("detected_external_refs", None)
        if _json_byte_len(payload) > V2_MAX_JSON_BYTES and isinstance(payload.get("law"), dict):
            for edge_key in ("amended_by", "revoked_by", "ratified_by"):
                if edge_key in payload["law"] and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                    payload["law"].pop(edge_key, None)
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

        # Resolve reviewed_law header & reviewing decision IDs (incl. amenders + 1-hop Perppu->UU)
        reviewed_header: dict[str, Any] | None = None
        reviewing_ids: set[int] | None = None
        via_amending_by_decision: dict[int, tuple[int, str]] = {}
        via_ratifying_by_decision: dict[int, tuple[int, str]] = {}
        reviewed_work_id: int | None = None
        notices: list[dict[str, Any]] = []

        def _collect_for_reviewed(rw_obj: dict[str, Any]) -> tuple[set[int], dict[int, tuple[int, str]], dict[int, tuple[int, str]]]:
            rwid = int(rw_obj["id"])
            if self._is_body_suppressed_work(rw_obj):
                return set(), {}, {}
            d_ids, via_am = self._collect_mk_decision_ids_with_amenders(rwid, subject_work=rw_obj)
            via_rat: dict[int, tuple[int, str]] = {}
            if not d_ids and self._work_reg_type(rw_obj) == "PERPPU":
                rat_laws = self._ratifying_laws_for_work(rwid)
                for rat in rat_laws:
                    rid = int(rat["id"])
                    rcanon = str(rat["canonical_citation"])
                    for did in self._collect_mk_decision_ids_for_work(rid):
                        if did in d_ids or did in via_am or did in via_rat:
                            continue
                        dw = self._fetch_work_by_id(did)
                        if dw is not None and self._is_body_suppressed_work(dw):
                            continue
                        via_rat[did] = (rid, rcanon)
                if via_rat:
                    rat_labels = list(dict.fromkeys(v[1] for v in via_rat.values()))
                    notices.append({
                        "notice": "reviewed_via_ratifying_law",
                        "perppu": format_canonical_work_citation(rw_obj),
                        "ratifying_laws": rat_labels,
                        "message": (
                            f"{format_canonical_work_citation(rw_obj)} has 0 direct MK reviews; "
                            f"showing Constitutional Court reviews on ratifying law(s): {', '.join(rat_labels)}."
                        ),
                    })
            return d_ids, via_am, via_rat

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
            direct_ids, via_amending_by_decision, via_ratifying_by_decision = _collect_for_reviewed(rw)
            reviewing_ids = (
                direct_ids
                | set(via_amending_by_decision.keys())
                | set(via_ratifying_by_decision.keys())
            )

        if "court_decision_meta" not in self._tables:
            payload: dict[str, Any] = {"results": [], "total": 0}
            if reviewed_header:
                payload["reviewed_law"] = reviewed_header
            return payload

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
                rat_info = via_ratifying_by_decision.get(did)
                target_wid = (
                    via_info[0]
                    if via_info is not None
                    else (rat_info[0] if rat_info is not None else reviewed_work_id)
                )
                item = self._format_mk_result(cd, target_work_id=target_wid, concise=concise)
                if via_info is not None:
                    item["via_amending_law_id"] = via_info[0]
                    if via_info[1]:
                        item["via_amending_law"] = via_info[1]
                if rat_info is not None:
                    item["reviewed_via_ratifying_law"] = rat_info[1]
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
                    direct_ids, via_amending_by_decision, via_ratifying_by_decision = _collect_for_reviewed(rw)
                    reviewing_ids = (
                        direct_ids
                        | set(via_amending_by_decision.keys())
                        | set(via_ratifying_by_decision.keys())
                    )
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

        amar_summary: dict[str, int] = {}
        for cd in rows:
            ak = str(cd.get("amar") or "").strip().lower() or "ketetapan"
            amar_summary[ak] = amar_summary.get(ak, 0) + 1

        substantive_sort = reviewed_work_id is not None and not amar_val and not q_str
        if pasal_priority and rows:
            p_want = pasal_priority.strip().upper()
            def _pasal_match_priority(cd: dict[str, Any]) -> tuple[int, int]:
                did = int(cd["work_id"])
                via_info = via_amending_by_decision.get(did)
                rat_info = via_ratifying_by_decision.get(did)
                t_wid = (
                    via_info[0]
                    if via_info is not None
                    else (rat_info[0] if rat_info is not None else reviewed_work_id)
                )
                affs = self._affected_pasals_for_decision(did, target_work_id=t_wid)
                p_rank = 1
                for ap in affs:
                    ap_num = re.sub(r"^PASAL\s+", "", str(ap.get("pasal") or "").strip().upper()).strip()
                    if ap_num == p_want:
                        p_rank = 0
                        break
                return (p_rank, _mk_amar_priority(cd) if substantive_sort else 0)
            rows.sort(key=_pasal_match_priority)
        elif substantive_sort and rows:
            rows.sort(key=_mk_amar_priority)

        formatted = []
        for cd in rows[:safe_limit]:
            did = int(cd["work_id"])
            via_info = via_amending_by_decision.get(did)
            rat_info = via_ratifying_by_decision.get(did)
            target_wid = (
                via_info[0]
                if via_info is not None
                else (rat_info[0] if rat_info is not None else reviewed_work_id)
            )
            item = self._format_mk_result(cd, target_work_id=target_wid, concise=concise)
            if via_info is not None:
                item["via_amending_law_id"] = via_info[0]
                if via_info[1]:
                    item["via_amending_law"] = via_info[1]
            if rat_info is not None:
                item["reviewed_via_ratifying_law"] = rat_info[1]
            formatted.append(item)
        payload = {"results": formatted, "total": len(rows)}
        if rows:
            payload["amar_summary"] = amar_summary
            payload["has_more"] = len(rows) > safe_limit
        if reviewed_header:
            payload["reviewed_law"] = reviewed_header
        if notices:
            payload["notices"] = notices
        payload = self._enforce_budget(payload, trim_key="results")
        if rows and payload.get("truncated"):
            payload["has_more"] = True
        return payload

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
        amar = str(cd.get("amar") or "").strip().lower() or None
        dec_kind = str(cd.get("decision_kind") or "putusan").strip().lower()
        affected = self._affected_pasals_for_decision(wid, target_work_id=target_work_id)
        j_eff, j_note = _classify_judicial_effect(amar, dec_kind, affected)
        s_force, e_sum = _judicial_effect_semantics(j_eff)
        item: dict[str, Any] = {
            "law_id": wid,
            "perkara_number": str(cd.get("perkara_number") or ""),
            "lane": str(cd.get("lane") or "").lower(),
            "decision_kind": dec_kind,
            "amar": amar,
            "verdict_text": make_bounded_snippet(
                str(cd.get("amar_text") or cd.get("summary") or ""), max_len=280
            ),
            "decided_at": str(cd["decided_at"]) if cd.get("decided_at") else None,
            "year": int(cd["year"]) if cd.get("year") is not None else None,
            "affected_pasals": affected,
            "read_hint": f"read_law(law={wid}, selector='amar')",
        }
        if j_eff:
            item["judicial_effect"] = j_eff
            item["still_in_force"] = s_force
            if e_sum:
                item["effect_summary"] = e_sum
        if j_note:
            item["judicial_effect_note"] = j_note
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

    # =======================================================================
    # Tool 6: verify_legal_citations
    # =======================================================================

    def verify_legal_citations(
        self,
        citations: list[str] | None = None,
        text: str | None = None,
        limit: int = _MAX_VERIFY_CITATIONS,
    ) -> dict[str, Any]:
        """Batch-verify statute, Pasal/ayat/angka/huruf, and MK citations."""
        with self._lock:
            return self._verify_legal_citations_impl(
                citations=citations,
                text=text,
                limit=limit,
            )

    def _verify_legal_citations_impl(
        self,
        citations: list[str] | None = None,
        text: str | None = None,
        limit: int = _MAX_VERIFY_CITATIONS,
    ) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= _MAX_VERIFY_CITATIONS):
            return _make_error(
                error_code="invalid_limit",
                message=f"limit must be an integer between 1 and {_MAX_VERIFY_CITATIONS} (got {limit!r}).",
                suggestion=f"Pass an integer limit between 1 and {_MAX_VERIFY_CITATIONS}.",
            )
        if citations is not None and (not isinstance(citations, list) or isinstance(citations, (str, bytes))):
            return _make_error(
                error_code="invalid_citations",
                message="citations must be a list of citation strings.",
                suggestion="Pass citations=['UU 13/2003', 'Pasal 27 ayat (1) UU 11/2008'].",
            )
        if text is not None and not isinstance(text, str):
            return _make_error(
                error_code="invalid_argument",
                message="text must be a string.",
                suggestion="Pass a plain text draft (<= 10,000 chars) or use citations=[...].",
            )
        if text is not None and len(text) > _MAX_VERIFY_TEXT_CHARS:
            return _make_error(
                error_code="invalid_argument",
                message=f"text exceeds maximum length of {_MAX_VERIFY_TEXT_CHARS} chars (got {len(text)}).",
                suggestion="Shorten text to <= 10,000 chars or pass extracted citations=[...].",
            )
        has_cit = bool(citations and any(isinstance(c, str) and c.strip() for c in citations))
        has_txt = bool(text and text.strip())
        if not has_cit and not has_txt:
            return _make_error(
                error_code="missing_input",
                message="Provide non-empty citations list and/or text to verify.",
                suggestion="Pass citations=['UU 27/2022'] or text='Berdasarkan Pasal 27 UU 11/2008...'.",
                example_call='verify_legal_citations(citations=["Pasal 27 UU 11/2008"])',
            )

        parsed_items: list[dict[str, Any]] = []
        seen_keys: set[tuple[Any, ...]] = set()

        def _enqueue(entry: dict[str, Any]) -> None:
            if len(parsed_items) >= limit:
                return
            if entry["kind"] == "mk_decision":
                key: tuple[Any, ...] = (
                    "mk_decision",
                    normalize_perkara_number(entry["law_ref"]) or str(entry["law_ref"]).upper(),
                )
            else:
                key = (
                    "statute",
                    _verify_norm_statute_key(entry["law_ref"]) or str(entry["law_ref"]).upper(),
                    entry.get("pasal"),
                    entry.get("ayat"),
                    entry.get("angka"),
                    entry.get("huruf"),
                    entry.get("section_scope") or "body",
                    entry.get("bab"),
                )
            if key in seen_keys:
                return
            seen_keys.add(key)
            parsed_items.append(entry)

        if citations:
            for raw_item in citations:
                if not isinstance(raw_item, str) or not raw_item.strip():
                    continue
                if _JO_SPLIT_RE.search(raw_item):
                    extracted = _extract_verify_citations(raw_item, limit=limit - len(parsed_items))
                    if extracted:
                        for ex in extracted:
                            _enqueue(ex)
                        continue
                parsed = _parse_explicit_verify_citation(raw_item)
                if parsed is not None:
                    _enqueue(parsed)
                if len(parsed_items) >= limit:
                    break

        if text and len(parsed_items) < limit:
            for ex in _extract_verify_citations(text, limit=limit):
                _enqueue(ex)
                if len(parsed_items) >= limit:
                    break

        summary: dict[str, int] = {st: 0 for st in _VERIFY_STATUSES}
        results: list[dict[str, Any]] = []
        for entry in parsed_items:
            if entry["kind"] == "mk_decision":
                item = self._verify_single_mk_citation(entry)
            else:
                item = self._verify_single_statute_citation(entry)
            vstat = item["verification_status"]
            summary[vstat] = summary.get(vstat, 0) + 1
            results.append(item)

        payload: dict[str, Any] = {
            "checked_count": len(results),
            "summary": summary,
            "results": results,
        }
        return self._trim_verify_payload(payload)

    def _verify_reader_url(self, work: dict[str, Any], *, kind: str, pasal: str | None = None) -> str | None:
        slug = str(work.get("slug") or "").strip()
        if not slug:
            return None
        if kind == "mk_decision":
            return f"{_VERIFY_PASAL_PUBLIC_URL}/putusan/mk/{slug}"
        reg = self._work_reg_type(work).lower().replace("_", "-") or "uu"
        url = f"{_VERIFY_PASAL_PUBLIC_URL}/peraturan/{reg}/{slug}"
        if pasal:
            url = f"{url}#pasal-{pasal}"
        return url

    def _verify_single_mk_citation(self, entry: dict[str, Any]) -> dict[str, Any]:
        raw = str(entry["raw"])
        perkara_ref = str(entry["law_ref"])
        norm_key = normalize_perkara_number(perkara_ref)
        comp_keys = joined_docket_component_keys(perkara_ref)
        lookup_keys = [k for k in [norm_key, *comp_keys] if k]
        matched = (
            self._lookup_mk_by_perkara_keys(lookup_keys)
            if "court_decision_meta" in self._tables
            else []
        )
        if not matched:
            return {
                "raw": raw,
                "kind": "mk_decision",
                "verification_status": "not_found",
                "law_id": None,
                "citation": None,
                "amar": None,
                "judicial_effect": None,
                "still_in_force": None,
                "effect_summary": None,
                "reviewed_laws": [],
                "reader_url": None,
                "source_url": None,
                "notes": [],
                "note": _VERIFY_NOT_FOUND_NOTE,
            }
        if len(matched) > 1:
            return {
                "raw": raw,
                "kind": "mk_decision",
                "verification_status": "ambiguous",
                "law_id": None,
                "citation": None,
                "amar": None,
                "judicial_effect": None,
                "still_in_force": None,
                "effect_summary": None,
                "reviewed_laws": [],
                "reader_url": None,
                "source_url": None,
                "notes": ["Multiple MK decision records matched this perkara reference."],
            }
        cd = matched[0]
        wid = int(cd["work_id"])
        work = self._fetch_work_by_id(wid) or {"id": wid, "regulation_type_code": "PUTUSAN_MK", "perkara_number": cd.get("perkara_number")}
        citation = format_canonical_work_citation(work)
        reader_url = self._verify_reader_url(work, kind="mk_decision")
        if self._is_body_suppressed_work(work):
            return {
                "raw": raw,
                "kind": "mk_decision",
                "verification_status": "suppressed",
                "law_id": wid,
                "citation": citation,
                "amar": None,
                "judicial_effect": None,
                "still_in_force": None,
                "effect_summary": None,
                "reviewed_laws": [],
                "reader_url": reader_url,
                "source_url": None,
                "notes": [
                    "Body suppressed due to content integrity mismatch (body_mismatch); "
                    "source URL and operative ruling metadata withheld."
                ],
            }
        amar = str(cd.get("amar") or "").strip().lower() or None
        dec_kind = str(cd.get("decision_kind") or "putusan").strip().lower()
        affected = self._affected_pasals_for_decision(wid)
        j_eff, j_note = _classify_judicial_effect(amar, dec_kind, affected)
        s_force, e_sum = _judicial_effect_semantics(j_eff)

        # Non-suppressed reviewed laws (top 3 {law_id, canonical_citation} entries)
        reviewed_laws: list[dict[str, Any]] = []
        seen_rl: set[int] = set()
        if "work_relationships" in self._tables:
            rel_col = "relationship_code" if "relationship_code" in self._rel_cols else "relationship_type"
            rel_rows = self._conn.execute(
                f"""
                SELECT source_work_id, target_work_id, LOWER({rel_col}) AS rtype
                FROM work_relationships
                WHERE (source_work_id = ? AND LOWER({rel_col}) = 'menguji')
                   OR (target_work_id = ? AND LOWER({rel_col}) = 'diuji_oleh')
                ORDER BY id ASC
                """,
                (wid, wid),
            ).fetchall()
            for rr in rel_rows:
                other_id = int(rr["target_work_id"]) if int(rr["source_work_id"]) == wid else int(rr["source_work_id"])
                if other_id in seen_rl or other_id == wid:
                    continue
                ow = self._fetch_work_by_id(other_id)
                if ow is None or self._is_body_suppressed_work(ow):
                    continue
                seen_rl.add(other_id)
                reviewed_laws.append({
                    "law_id": other_id,
                    "canonical_citation": format_canonical_work_citation(ow),
                })
                if len(reviewed_laws) >= 3:
                    break
        notes: list[str] = []
        if j_note:
            notes.append(j_note)
        return {
            "raw": raw,
            "kind": "mk_decision",
            "verification_status": "verified",
            "law_id": wid,
            "citation": citation,
            "amar": amar,
            "judicial_effect": j_eff,
            "still_in_force": s_force,
            "effect_summary": e_sum,
            "reviewed_laws": reviewed_laws,
            "reader_url": reader_url,
            "source_url": _sanitize_url(work.get("source_url") or work.get("source_pdf_url")),
            "notes": notes,
        }

    def _build_verify_provision_check(
        self,
        *,
        work_id: int,
        canon_law: str,
        entry: dict[str, Any],
        nodes: list[dict[str, Any]],
        has_outgoing_amends: bool,
        wrapper_normalized: bool,
    ) -> dict[str, Any]:
        pasal_norm = str(entry.get("pasal") or "")
        ayat_req = entry.get("ayat")
        angka_req = entry.get("angka")
        huruf_req = entry.get("huruf")
        scope = str(entry.get("section_scope") or "body")
        outer_pasal = entry.get("outer_pasal")
        outer_angka = entry.get("outer_angka")

        if not nodes:
            return {
                "provision_exists": False,
                "sub_unit_granularity": "no_nodes",
                "available_ayats": [],
                "is_amending_wrapper": bool(outer_pasal or (pasal_norm and _roman_to_int(pasal_norm) is not None)),
                "suggested_citation": None,
            }

        target_node: dict[str, Any] | None = None
        is_roman_fallback = False
        if scope == "penjelasan":
            target_node = next(
                (
                    n
                    for n in nodes
                    if str(n.get("node_type") or "").strip().lower() == "penjelasan_pasal"
                    and _normalize_pasal_token(n.get("node_number")) == pasal_norm
                ),
                None,
            )
        else:
            target_node = next(
                (
                    n
                    for n in nodes
                    if str(n.get("node_type") or "").strip().lower() == "pasal"
                    and _normalize_pasal_token(n.get("node_number")) == pasal_norm
                ),
                None,
            )
            if target_node is None and _roman_to_int(pasal_norm) is not None:
                fb = self._find_roman_pasal_body_fallback(nodes, pasal_norm)
                if fb:
                    is_roman_fallback = True
                    target_node = {
                        "id": None,
                        "node_type": "pasal",
                        "node_number": pasal_norm,
                        "content_text": str(fb[0].get("text") or ""),
                    }

        if target_node is None:
            valid_range, nearest = self._pasal_range_and_nearest(nodes, pasal_norm)
            pchk: dict[str, Any] = {
                "provision_exists": False,
                "sub_unit_granularity": "pasal_only",
                "available_ayats": [],
                "is_amending_wrapper": bool(outer_pasal or (pasal_norm and _roman_to_int(pasal_norm) is not None)),
                "suggested_citation": None,
            }
            if valid_range:
                pchk["valid_pasal_range"] = valid_range
            if nearest:
                pchk["nearest_pasals"] = nearest
            return pchk

        children = [] if is_roman_fallback else self._children_of(nodes, target_node.get("id"))
        descendants = [] if is_roman_fallback else self._descendants(nodes, target_node.get("id"))
        available_ayats = sorted(
            {
                str(c.get("node_number") or "").strip().lower()
                for c in children
                if str(c.get("node_type") or "").strip().lower() == "ayat"
                and str(c.get("node_number") or "").strip()
            },
            key=_num_sort_key,
        )
        granularity = "ayat_indexed" if available_ayats else "pasal_only"
        full_text = (
            str(target_node.get("content_text") or "")
            if is_roman_fallback
            else self._render_node_subtree_text(nodes, target_node)
        )

        # Check requested sub-units accurately against node tree (+ inline fallback for pasal_only / huruf)
        provision_ok = True
        angka_indexed = False
        huruf_indexed = False
        scope_node_id = target_node.get("id")
        scope_text = full_text

        if ayat_req:
            if available_ayats:
                matched_ayat_node = next(
                    (
                        c
                        for c in children
                        if str(c.get("node_type") or "").strip().lower() == "ayat"
                        and str(c.get("node_number") or "").strip().lower() == ayat_req
                    ),
                    None,
                )
                if matched_ayat_node is None:
                    provision_ok = False
                else:
                    scope_node_id = matched_ayat_node.get("id")
                    scope_text = self._render_node_subtree_text(nodes, matched_ayat_node)
            else:
                if not re.search(rf"(?:^|\n)\s*\({re.escape(ayat_req)}\)\s+\S", full_text, re.IGNORECASE):
                    provision_ok = False

        if provision_ok and angka_req:
            pool = (
                []
                if is_roman_fallback
                else (self._descendants(nodes, scope_node_id) if scope_node_id is not None else descendants)
            )
            angka_nodes = [d for d in pool if str(d.get("node_type") or "").strip().lower() == "angka"]
            if angka_nodes:
                matched_angka = next(
                    (d for d in angka_nodes if str(d.get("node_number") or "").strip().lower() == angka_req),
                    None,
                )
                if matched_angka is None:
                    provision_ok = False
                else:
                    angka_indexed = True
                    scope_node_id = matched_angka.get("id")
                    scope_text = self._render_node_subtree_text(nodes, matched_angka)
            elif not re.search(
                rf"(?:^|\n)\s*(?:angka\s+)?{re.escape(angka_req)}[.)\s]\s*\S",
                scope_text,
                re.IGNORECASE,
            ):
                provision_ok = False

        if provision_ok and huruf_req:
            pool = (
                []
                if is_roman_fallback
                else (self._descendants(nodes, scope_node_id) if scope_node_id is not None else descendants)
            )
            huruf_nodes = [d for d in pool if str(d.get("node_type") or "").strip().lower() == "huruf"]
            if huruf_nodes:
                if not any(str(d.get("node_number") or "").strip().lower() == huruf_req for d in huruf_nodes):
                    provision_ok = False
                else:
                    huruf_indexed = True
            elif not re.search(
                rf"(?:(?:^|\n|;)\s*{re.escape(huruf_req)}\.\s+\S|\bhuruf\s+{re.escape(huruf_req)}\b)",
                scope_text,
                re.IGNORECASE,
            ):
                provision_ok = False

        # Amending wrapper detection: explicit outer Pasal, Roman Pasal, or amending angka nodes
        has_amending_angka = any(
            str(d.get("node_type") or "").strip().lower() == "angka"
            and bool(_AMENDING_VERB_RE.search(str(d.get("content_text") or "")))
            and bool(re.search(r"\bPasal\s+\d+", str(d.get("content_text") or ""), re.IGNORECASE))
            for d in descendants
        )
        is_amending_wrapper = bool(
            outer_pasal
            or outer_angka
            or (_roman_to_int(pasal_norm) is not None and (has_outgoing_amends or has_amending_angka or is_roman_fallback))
            or has_amending_angka
        )

        # Suggested ready-to-cite canonical atomic citation (only include indexed sub-units)
        prefix = "Penjelasan " if scope == "penjelasan" else ""
        if wrapper_normalized or provision_ok:
            sub_parts = ""
            if granularity == "ayat_indexed" and ayat_req and provision_ok:
                sub_parts += f" ayat ({ayat_req})"
            if angka_indexed and angka_req and provision_ok:
                sub_parts += f" angka {angka_req}"
            if huruf_indexed and huruf_req and provision_ok:
                sub_parts += f" huruf {huruf_req}"
            suggested = f"{prefix}Pasal {pasal_norm}{sub_parts} {canon_law}"
        else:
            suggested = f"{prefix}Pasal {pasal_norm} {canon_law}"

        return {
            "provision_exists": provision_ok,
            "sub_unit_granularity": granularity,
            "available_ayats": available_ayats,
            "is_amending_wrapper": is_amending_wrapper,
            "suggested_citation": suggested,
        }

    def _verify_single_statute_citation(self, entry: dict[str, Any]) -> dict[str, Any]:
        raw = str(entry["raw"])
        law_ref = str(entry["law_ref"])
        pasal_norm = entry.get("pasal")
        ayat_req = entry.get("ayat")
        angka_req = entry.get("angka")
        huruf_req = entry.get("huruf")
        outer_pasal = entry.get("outer_pasal")
        bab = entry.get("bab")
        wrapper_kind = entry.get("wrapper_kind")
        scope = str(entry.get("section_scope") or "body")

        work, cands, _method = self._resolve_single_reference(law_ref)
        if work is None and cands and _method != "citation_statute_miss_perppu_hint":
            return {
                "raw": raw,
                "kind": "statute",
                "pasal": pasal_norm,
                "verification_status": "ambiguous",
                "law_id": None,
                "citation": None,
                "canonical_citation": None,
                "title": None,
                "force_status": None,
                "effective_legislative_status": None,
                "effective_judicial_status": None,
                "still_in_force": None,
                "is_untouched_active": False,
                "ratified_by": [],
                "amended_by": [],
                "revoked_by": [],
                "upheld_on_merits_count": 0,
                "upheld_on_merits_rulings": [],
                "mk_effects": [],
                "effect_summary": None,
                "reader_url": None,
                "source_url": None,
                "notes": ["Multiple statutes matched this reference; specify number and year."],
            }
        if work is None:
            return {
                "raw": raw,
                "kind": "statute",
                "pasal": pasal_norm,
                "verification_status": "not_found",
                "law_id": None,
                "citation": None,
                "canonical_citation": None,
                "title": None,
                "force_status": None,
                "effective_legislative_status": None,
                "effective_judicial_status": None,
                "still_in_force": None,
                "is_untouched_active": False,
                "ratified_by": [],
                "amended_by": [],
                "revoked_by": [],
                "upheld_on_merits_count": 0,
                "upheld_on_merits_rulings": [],
                "mk_effects": [],
                "effect_summary": None,
                "reader_url": None,
                "source_url": None,
                "notes": [],
                "note": _VERIFY_NOT_FOUND_NOTE,
            }

        wid = int(work["id"])
        short_cit = format_work_citation(work)
        canon_law = format_canonical_work_citation(work)
        title = str(work.get("title") or "")
        force_status = self._work_status(work)
        status_certain = self._work_status_certain(work)
        reader_url = self._verify_reader_url(work, kind="statute", pasal=pasal_norm)

        # Build canonical citation (stripping non-canonical wrappers)
        wrapper_notes: list[str] = []
        wrapper_normalized = False
        if wrapper_kind:
            wrapper_normalized = True
            wrapper_notes.append(
                f"Non-canonical '{wrapper_kind} ... dalam' wrapper stripped; cite canonical form."
            )
        if bab and not pasal_norm:
            wrapper_normalized = True
            wrapper_notes.append(
                f"Chapter-level reference (BAB {bab}) is not a verifiable Pasal provision; "
                "cite the statute canonical_citation or a specific Pasal."
            )
        if outer_pasal:
            wrapper_normalized = True
            wrapper_notes.append(
                f"Amending wrapper (Pasal {outer_pasal}) detected; verify target provision directly."
            )
        prefix = "Penjelasan " if scope == "penjelasan" else ""
        if pasal_norm:
            sub_str = ""
            if ayat_req:
                sub_str += f" ayat ({ayat_req})"
            if angka_req:
                sub_str += f" angka {angka_req}"
            if huruf_req:
                sub_str += f" huruf {huruf_req}"
            canonical_cit = f"{prefix}Pasal {pasal_norm}{sub_str} {canon_law}"
        else:
            canonical_cit = canon_law

        # Fail closed on body_mismatch BEFORE exposing source_url, mk_effects, or relationships
        if self._is_body_suppressed_work(work):
            return {
                "raw": raw,
                "kind": "statute",
                "pasal": pasal_norm,
                "verification_status": "suppressed",
                "law_id": wid,
                "citation": short_cit,
                "canonical_citation": canonical_cit,
                "title": title,
                "force_status": force_status,
                "effective_legislative_status": None,
                "effective_judicial_status": None,
                "still_in_force": None,
                "is_untouched_active": False,
                "ratified_by": [],
                "amended_by": [],
                "revoked_by": [],
                "upheld_on_merits_count": 0,
                "upheld_on_merits_rulings": [],
                "mk_effects": [],
                "effect_summary": None,
                "reader_url": reader_url,
                "source_url": None,
                "notes": [
                    "Body suppressed due to content integrity mismatch (body_mismatch); "
                    "text, MK effects, and source URL withheld."
                ],
            }

        rel_groups, _latest_am, _withheld = self._build_relationships(wid, subject_work=work)
        _rulings_active, rulings_all, _dismissed = self._fetch_mk_rulings_for_law(wid, subject_work=work)

        ratified_by_list = [
            {
                "law_id": int(e["law_id"]),
                "citation": str(e["citation"]),
                "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                "year": e.get("year"),
            }
            for e in (rel_groups.get("ratified_by") or [])[:2]
        ]
        amended_by_list = [
            {
                "law_id": int(e["law_id"]),
                "citation": str(e["citation"]),
                "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                "year": e.get("year"),
            }
            for e in (rel_groups.get("amended_by") or [])[:2]
        ]
        revoked_by_list = [
            {
                "law_id": int(e["law_id"]),
                "citation": str(e["citation"]),
                "canonical_citation": str(e.get("canonical_citation") or e["citation"]),
                "year": e.get("year"),
                "scope": str(e.get("scope") or "unknown").strip().lower(),
            }
            for e in (rel_groups.get("revoked_by") or [])[:2]
        ]
        effective_leg_status = _compute_effective_legislative_status(
            force_status,
            status_certain=status_certain,
            revoked_by=revoked_by_list,
            ratified_by=ratified_by_list,
            amendments_total=len(rel_groups.get("amended_by") or []),
        )
        upheld_count, upheld_top3 = self._build_upheld_on_merits_block(rulings_all)
        upheld_top2 = upheld_top3[:2]

        # Build pasal-level status & provision_check when pasal is cited
        pasal_status: str | None = None
        pasal_changed_by: list[str] = []
        provision_check: dict[str, Any] | None = None
        if pasal_norm:
            asli_nodes = self._load_asli_nodes(wid)
            has_outgoing_amends = bool(self._amended_laws_for_work(wid))
            provision_check = self._build_verify_provision_check(
                work_id=wid,
                canon_law=canon_law,
                entry=entry,
                nodes=asli_nodes,
                has_outgoing_amends=has_outgoing_amends,
                wrapper_normalized=wrapper_normalized,
            )
            pctx = self._build_pasal_context(
                work=work,
                work_id=wid,
                pasal_norm=pasal_norm,
                nodes=asli_nodes,
                rel_groups=rel_groups,
                rulings_all=rulings_all,
                status_certain=status_certain,
                effective_status=effective_leg_status,
                amendments_total=len(rel_groups.get("amended_by") or []),
                upheld_count=upheld_count,
            )
            pasal_status = str(pctx.get("pasal_legislative_status") or "")
            pasal_changed_by = [str(c) for c in (pctx.get("changed_by") or [])[:2] if c]

        # Project MK effects (scoped to pasal when cited, including whole_law & 1-hop Perppu->UU)
        mk_effects: list[dict[str, Any]] = []
        seen_eff: set[tuple[Any, ...]] = set()
        seen_eff_types: set[str] = set()
        suspended_types = ("suspended", "suspended_unconstitutional")
        has_suspended = False
        for rv in rulings_all:
            did = int(rv["law_id"])
            dw = self._fetch_work_by_id(did)
            if dw is not None and self._is_body_suppressed_work(dw):
                continue
            perkara = str(rv.get("perkara_number") or "")
            dec_reader = self._verify_reader_url(dw or {"slug": ""}, kind="mk_decision") if dw else None
            affs = rv.get("affected_pasals") or []
            top_rv_eff = str(rv.get("effect_type") or "").strip().lower()
            if pasal_norm:
                matched_affs = [
                    ap
                    for ap in affs
                    if _normalize_pasal_token(ap.get("pasal")) == pasal_norm
                    or str(ap.get("effect_type") or "").strip().lower() in ("whole_law_struck", "whole_law_conditional", "suspended", "suspended_unconstitutional")
                ]
                if not matched_affs:
                    if not affs and top_rv_eff in suspended_types:
                        has_suspended = True
                    continue
                for ap in matched_affs:
                    ap_eff_type = str(ap.get("effect_type") or "")
                    if ap_eff_type.strip().lower() in suspended_types or top_rv_eff in suspended_types:
                        has_suspended = True
                    j_eff, _ = _classify_judicial_effect(rv.get("amar"), rv.get("decision_kind"), [ap])
                    s_force_eff, e_sum_eff = _judicial_effect_semantics(j_eff)
                    sig = (perkara, ap_eff_type, ap.get("pasal"), rv.get("reviewed_via_ratifying_law"))
                    if sig in seen_eff:
                        continue
                    seen_eff.add(sig)
                    if j_eff:
                        seen_eff_types.add(j_eff)
                    mk_eff_item: dict[str, Any] = {
                        "perkara_number": perkara,
                        "effect_type": ap_eff_type,
                        "judicial_effect": j_eff,
                        "still_in_force": s_force_eff,
                        "effect_summary": e_sum_eff,
                        "conditional_meaning": make_bounded_snippet(str(ap.get("note") or ""), max_len=300) if ap.get("note") else None,
                        "reader_url": dec_reader,
                    }
                    if rv.get("via_amending_law"):
                        mk_eff_item["via_amending_law"] = str(rv["via_amending_law"])
                    if rv.get("reviewed_via_ratifying_law"):
                        mk_eff_item["reviewed_via_ratifying_law"] = str(rv["reviewed_via_ratifying_law"])
                    mk_effects.append(mk_eff_item)
                    if len(mk_effects) >= _MAX_VERIFY_MK_EFFECTS:
                        break
            else:
                j_eff = rv.get("judicial_effect")
                s_force_eff, e_sum_eff = _judicial_effect_semantics(j_eff)
                eff_type_top = (
                    str(affs[0].get("effect_type") or "") if affs else str(rv.get("amar") or "")
                )
                if (
                    top_rv_eff in suspended_types
                    or eff_type_top.strip().lower() in suspended_types
                    or any(
                        isinstance(ap, dict)
                        and str(ap.get("effect_type") or "").strip().lower() in suspended_types
                        for ap in affs
                    )
                ):
                    has_suspended = True
                sig = (perkara, eff_type_top, None, rv.get("reviewed_via_ratifying_law"))
                if sig in seen_eff:
                    continue
                seen_eff.add(sig)
                if j_eff:
                    seen_eff_types.add(j_eff)
                mk_eff_item = {
                    "perkara_number": perkara,
                    "effect_type": eff_type_top,
                    "judicial_effect": j_eff,
                    "still_in_force": s_force_eff,
                    "effect_summary": e_sum_eff,
                    "conditional_meaning": None,
                    "reader_url": dec_reader,
                }
                if rv.get("via_amending_law"):
                    mk_eff_item["via_amending_law"] = str(rv["via_amending_law"])
                if rv.get("reviewed_via_ratifying_law"):
                    mk_eff_item["reviewed_via_ratifying_law"] = str(rv["reviewed_via_ratifying_law"])
                mk_effects.append(mk_eff_item)
            if len(mk_effects) >= _MAX_VERIFY_MK_EFFECTS:
                break

        # Effective judicial status (precedence: suspended > invalidated > modified > upheld > dismissed > unaffected)
        if has_suspended:
            eff_judicial = "suspended_unconstitutional"
        elif "judicially_invalidated" in seen_eff_types:
            eff_judicial = "judicially_invalidated"
        elif "judicially_modified" in seen_eff_types:
            eff_judicial = "judicially_modified"
        elif "upheld_on_merits" in seen_eff_types:
            eff_judicial = "upheld_on_merits"
        elif "dismissed_procedural" in seen_eff_types:
            eff_judicial = "dismissed_procedural"
        else:
            eff_judicial = "unaffected"

        # Force-status hedge invariant: NEVER assert in_force/True when status_certain is False!
        if not status_certain:
            still_in_force: bool | None = None
        elif (
            effective_leg_status in ("revoked", "ratified_into_uu")
            or pasal_status in ("revoked", "deleted_by_amendment")
            or eff_judicial == "judicially_invalidated"
        ):
            still_in_force = False
        else:
            still_in_force = True

        # Verification status precedence: revoked > modified_by_mk > amended > verified
        if effective_leg_status == "revoked" or pasal_status == "revoked":
            verification_status = "revoked"
        elif eff_judicial in ("judicially_modified", "judicially_invalidated"):
            verification_status = "modified_by_mk"
        elif effective_leg_status == "amended" or pasal_status in ("amended", "deleted_by_amendment"):
            verification_status = "amended"
        else:
            verification_status = "verified"

        is_untouched_active = bool(
            status_certain
            and (
                (pasal_norm and pasal_status == "in_force" and provision_check and provision_check["provision_exists"])
                or (not pasal_norm and effective_leg_status == "in_force")
            )
            and eff_judicial in ("unaffected", "upheld_on_merits", "dismissed_procedural")
        )

        # Effect summary (with F2 partially_revoked pasal disambiguation & F4 missing-provision warning)
        provision_missing = provision_check is not None and provision_check.get("provision_exists") is False
        partially_revoked_pasal_override = (
            not provision_missing
            and status_certain
            and effective_leg_status == "partially_revoked"
            and bool(pasal_norm)
            and pasal_status in ("revoked", "deleted_by_amendment", "amended", "in_force")
            and eff_judicial != "judicially_invalidated"
        )
        if provision_missing:
            still_in_force = None
            is_untouched_active = False
            effect_summary = _PROVISION_NOT_FOUND_WARNING
        elif partially_revoked_pasal_override:
            still_in_force = pasal_status not in ("revoked", "deleted_by_amendment")
            by_suffix = f" by {', '.join(pasal_changed_by[:2])}" if pasal_changed_by else ""
            if pasal_status == "revoked":
                effect_summary = (
                    f"Pasal {pasal_norm} was specifically revoked{by_suffix} "
                    "(parent law is partially revoked overall)."
                )
            elif pasal_status == "deleted_by_amendment":
                effect_summary = (
                    f"Pasal {pasal_norm} was deleted by amendment "
                    "(parent law is partially revoked overall)."
                )
            elif pasal_status == "amended":
                effect_summary = (
                    f"Pasal {pasal_norm} was amended{by_suffix} "
                    "(parent law is partially revoked overall)."
                )
            else:
                effect_summary = (
                    f"Pasal {pasal_norm} remains in force (untouched), "
                    "though other provisions of this law were partially revoked."
                )
        elif not status_certain:
            effect_summary = "Force status uncertain — verify latest amendments/repeals before asserting in_force."
        elif verification_status == "revoked":
            effect_summary = "Law or provision revoked — no longer in force."
        elif effective_leg_status == "ratified_into_uu":
            effect_summary = "Perppu ratified into UU — cite the ratifying law as governing statute."
        elif pasal_status == "deleted_by_amendment":
            effect_summary = "Provision deleted by amendment — no longer in force."
        elif eff_judicial == "judicially_modified":
            effect_summary = _EFFECT_SUMMARY_MODIFIED
        elif eff_judicial == "suspended_unconstitutional":
            effect_summary = "Provision conditionally unconstitutional (suspended compliance period; check deadline and ratifying/amending law)."
        elif eff_judicial == "judicially_invalidated":
            effect_summary = _EFFECT_SUMMARY_INVALIDATED
        elif eff_judicial == "upheld_on_merits":
            effect_summary = _EFFECT_SUMMARY_UPHELD
        elif verification_status == "amended":
            effect_summary = "Law or provision amended — consult amending instrument(s) / consolidated text."
        else:
            effect_summary = "Active in force (no recorded revocation, amendment, or invalidating MK ruling)."

        notes: list[str] = list(wrapper_notes)
        if not status_certain:
            notes.append(
                str(work.get("status_note") or "Force status is uncertain due to conflicting or partial amendment/repeal records.")
            )
        if wrapper_normalized and provision_check and provision_check.get("suggested_citation"):
            notes.append(f"Normalized to canonical citation: {provision_check['suggested_citation']}.")
        elif wrapper_normalized:
            notes.append(f"Normalized to canonical citation: {canonical_cit}.")
        if any(e.get("reviewed_via_ratifying_law") for e in mk_effects):
            rat_labels = sorted({e["reviewed_via_ratifying_law"] for e in mk_effects if e.get("reviewed_via_ratifying_law")})
            notes.append(
                f"Includes MK ruling(s) inherited via ratifying law: {', '.join(rat_labels)}."
            )
        if provision_check and provision_check["sub_unit_granularity"] == "pasal_only" and (ayat_req or angka_req or huruf_req):
            notes.append(_CITATION_NOTE_PASAL_ONLY)
        if (
            provision_check is not None
            and provision_check.get("provision_exists") is True
            and (angka_req or huruf_req)
            and provision_check.get("suggested_citation") != canonical_cit
        ):
            notes.append(_INLINE_PROSE_SUBUNIT_NOTE)
        if provision_missing:
            notes.append(_PROVISION_NOT_FOUND_WARNING)

        out: dict[str, Any] = {
            "raw": raw,
            "kind": "statute",
            "pasal": pasal_norm,
            "verification_status": verification_status,
            "law_id": wid,
            "citation": short_cit,
            "canonical_citation": canonical_cit,
            "title": title,
            "force_status": force_status,
            "effective_legislative_status": effective_leg_status,
            "effective_judicial_status": eff_judicial,
            "still_in_force": still_in_force,
            "is_untouched_active": is_untouched_active,
            "ratified_by": ratified_by_list,
            "amended_by": amended_by_list,
            "revoked_by": revoked_by_list,
            "upheld_on_merits_count": upheld_count,
            "upheld_on_merits_rulings": upheld_top2,
            "mk_effects": mk_effects,
            "effect_summary": effect_summary,
            "reader_url": reader_url,
            "source_url": _sanitize_url(work.get("source_url") or work.get("source_pdf_url")),
            "notes": notes,
        }
        if pasal_norm and pasal_status:
            out["pasal_legislative_status"] = pasal_status
        if pasal_norm and pasal_changed_by:
            out["pasal_changed_by"] = pasal_changed_by
        if provision_missing:
            out["provision_warning"] = _PROVISION_NOT_FOUND_WARNING
        if wrapper_normalized:
            out["normalization_note"] = " ".join(wrapper_notes)
        if provision_check is not None:
            out["provision_check"] = provision_check
        return out

    def _trim_verify_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Enforce <= 26 KiB wire cap on verify_legal_citations without dropping core status."""
        if _json_byte_len(payload) <= V2_MAX_JSON_BYTES:
            return payload
        results = payload.get("results")
        if not isinstance(results, list):
            return payload
        for r in results:
            if isinstance(r, dict) and isinstance(r.get("mk_effects"), list):
                while len(r["mk_effects"]) > 2 and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                    r["mk_effects"].pop()
                    payload["truncated"] = True
        for r in results:
            if isinstance(r, dict) and isinstance(r.get("notes"), list):
                while len(r["notes"]) > 1 and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                    r["notes"].pop()
                    payload["truncated"] = True
        for r in results:
            if isinstance(r, dict) and isinstance(r.get("upheld_on_merits_rulings"), list):
                while r["upheld_on_merits_rulings"] and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
                    r["upheld_on_merits_rulings"].pop()
                    payload["truncated"] = True
        for r in results:
            if isinstance(r, dict) and isinstance(r.get("mk_effects"), list):
                for eff in r["mk_effects"]:
                    if isinstance(eff, dict) and eff.get("conditional_meaning"):
                        eff["conditional_meaning"] = make_bounded_snippet(str(eff["conditional_meaning"]), max_len=120)
                if _json_byte_len(payload) <= V2_MAX_JSON_BYTES:
                    break
        while len(results) > 1 and _json_byte_len(payload) > V2_MAX_JSON_BYTES:
            results.pop()
            payload["truncated"] = True
        return payload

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
    """Create the FastMCP server exposing the exact 6 read-only v4.0 tools."""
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
            Field(description="Citation, title, alias, law_id, or MK perkara."),
        ] = None,
        references: Annotated[
            list[int | str] | None,
            Field(description="Batch references (max 10)."),
        ] = None,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Resolve Indonesian citation/title/alias/URL to `law_id`, status & source (batch <=10). Use to verify if a cited law exists."""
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
            Field(description="Keywords or citation (2-8 terms)."),
        ],
        law: Annotated[
            int | str | None,
            Field(description="law_id or citation scope."),
        ] = None,
        law_id: Annotated[
            int | str | None,
            Field(description="Numeric law_id scope."),
        ] = None,
        regulation_types: Annotated[
            list[str] | None,
            Field(description="Type filter, e.g. ['UU','PP']."),
        ] = None,
        year: Annotated[
            int | None,
            Field(description="Exact year."),
        ] = None,
        year_from: Annotated[
            int | None,
            Field(description="Start year."),
        ] = None,
        year_to: Annotated[
            int | None,
            Field(description="End year."),
        ] = None,
        status: Annotated[
            list[Literal["berlaku", "diubah", "dicabut", "tidak_berlaku"]] | None,
            Field(description="Status filter."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max hits (1-20)."),
        ] = 10,
        offset: Annotated[
            int,
            Field(description="Offset (0-200)."),
        ] = 0,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Search Indonesian legislation (2-8 terms, no AND/OR/NOT). If `low_confidence=true` or `coverage_warning` appears, do NOT extrapolate — verify via `resolve_law`/`verify_legal_citations` or abstain."""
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
            Field(description="law_id or citation."),
        ],
        detail: Annotated[
            Literal["summary", "outline", "relationships"],
            Field(description="'summary', 'outline', or 'relationships'."),
        ] = "summary",
        include_dismissed: Annotated[
            bool,
            Field(description="Include dismissed/rejected MK rulings."),
        ] = False,
        pasal: Annotated[
            str | None,
            Field(description="Optional Pasal for status & MK reviews."),
        ] = None,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Unified lifecycle status, amendments, revocations, ratification (`Perppu->UU`), parent/grandparent chain, MK reviews (granted + upheld `ditolak`, incl. ratifying UU), & outline. ALL `detail` modes include status/MK header; always pass `pasal` for article-specific status or MK rulings."""
        return _wire_result(
            mirror.get_law_context(
                law=law,
                detail=detail,
                include_dismissed=include_dismissed,
                pasal=pasal,
                response_format=response_format,
            )
        )

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def read_law(
        law: Annotated[
            int | str,
            Field(description="law_id, citation, or MK perkara."),
        ],
        selector: Annotated[
            str,
            Field(description="Unit: 'pasal 27', 'pasal 27-30', 'pasal 27 ayat (1)', 'bab III', 'pasal 2 > pasal 8', 'penjelasan', 'lampiran', 'amar', 'all', or comma list (<=6)."),
        ],
        versi: Annotated[
            Literal["asli", "terkini"],
            Field(description="'asli' or 'terkini'."),
        ] = "asli",
        include_penjelasan: Annotated[
            bool,
            Field(description="Append penjelasan_pasal."),
        ] = False,
        include_cross_refs: Annotated[
            bool,
            Field(description="Extract referenced Pasals."),
        ] = False,
        include_law_metadata: Annotated[
            bool,
            Field(description="Include law header block."),
        ] = True,
        max_chars: Annotated[
            int,
            Field(description="Max chars (wire <=26 KB)."),
        ] = READ_DEFAULT_MAX_CHARS,
        cursor: Annotated[
            str | None,
            Field(description="Pagination cursor."),
        ] = None,
        response_format: Annotated[
            Literal["concise", "detailed", "markdown"],
            Field(description="'concise', 'detailed', or 'markdown'."),
        ] = "concise",
    ) -> Any:
        """Read verbatim law/MK text (<=26 KB). Copy `canonical_citation` and check `available_ayats`/`sub_unit_granularity` before citing sub-units; never invent unindexed ayats."""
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
            Field(description="Topic or MK perkara number."),
        ] = None,
        reviewed_law: Annotated[
            int | str | None,
            Field(description="Reviewed law_id or citation."),
        ] = None,
        lane: Annotated[
            str | None,
            Field(description="'puu', 'skln', 'phpu', or 'phpkada'."),
        ] = None,
        amar: Annotated[
            str | None,
            Field(description="Verdict filter."),
        ] = None,
        jenis_pengujian: Annotated[
            str | None,
            Field(description="'materiil' or 'formil'."),
        ] = None,
        has_dissent: Annotated[
            bool | None,
            Field(description="Dissent filter."),
        ] = None,
        year: Annotated[
            int | None,
            Field(description="Case/decision year."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max hits (1-50)."),
        ] = 20,
        response_format: Annotated[
            Literal["concise", "detailed"],
            Field(description="'concise' or 'detailed'."),
        ] = "concise",
    ) -> Any:
        """Search MK decisions. Check `judicial_effect` & `still_in_force`: `inkonstitusional_bersyarat` stays IN FORCE (modified, NOT invalidated); `ditolak` = upheld on merits."""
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

    @mcp.tool(output_schema=None, annotations=read_only_annotations)
    def verify_legal_citations(
        citations: Annotated[
            list[str] | None,
            Field(description="Up to 25 statute/Pasal/MK citations."),
        ] = None,
        text: Annotated[
            str | None,
            Field(description="Draft text (<=10,000 chars) to extract & verify."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Max citations (1-25)."),
        ] = _MAX_VERIFY_CITATIONS,
    ) -> Any:
        """Batch-verify up to 25 statute/Pasal/ayat/MK citations before finalizing answers: checks existence, exact `Pasal`/`ayat`/`angka` node validity, `effective_legislative_status`, `effective_judicial_status` (incl. `ditolak` & `Perppu->UU`), `still_in_force`, and `canonical_citation`."""
        return _wire_result(
            mirror.verify_legal_citations(
                citations=citations,
                text=text,
                limit=limit,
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
