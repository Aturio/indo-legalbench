"""SearchBackend protocol and offline SQLite FTS5 implementation for Track 3.

Implements:
- ``SearchBackend`` runtime-checkable protocol.
- ``SqliteFts5SearchBackend`` opening ``retrieval_snapshot.sqlite`` read-only via
  ``file:<path>?mode=ro&immutable=1``.
- Indonesian legal query normalization, citation fast-path (UU/PP/Perpres/Perppu/
  UUDRT/Penpres/TAP MPR/UUD 1945/Putusan MK perkara numbers, including article-
  prefixed forms like ``Pasal 27 UU 11/2008``), hybrid ``<citation> + <topic>``
  auto-scoping, word-boundary Indonesian legal synonym expansion, authority and
  force-status ranking, honest-empty coverage floor, and bounded <= 300-char
  snippets.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote

# ---------------------------------------------------------------------------
# Canonical Retrieval Snapshot Schema (reference DDL for fixtures & builders)
# ---------------------------------------------------------------------------

CREATE_RETRIEVAL_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS works (
    id INTEGER PRIMARY KEY,
    frbr_uri TEXT UNIQUE,
    slug TEXT,
    regulation_type_code TEXT NOT NULL,
    number TEXT,
    year INTEGER,
    title TEXT NOT NULL,
    about TEXT,
    status TEXT DEFAULT 'berlaku',
    derived_status TEXT,
    status_certain INTEGER DEFAULT 1,
    status_note TEXT,
    enacted_at TEXT,
    promulgated_at TEXT,
    commencement_date TEXT,
    nomor_pengundangan TEXT,
    source_url TEXT,
    source_pdf_url TEXT,
    is_bundle_shell INTEGER DEFAULT 0,
    content_integrity TEXT,
    publication_state TEXT DEFAULT 'published',
    uud_amendment_order INTEGER
);

CREATE TABLE IF NOT EXISTS document_nodes (
    id INTEGER PRIMARY KEY,
    work_id INTEGER NOT NULL,
    parent_id INTEGER,
    node_type TEXT NOT NULL,
    node_number TEXT,
    label TEXT,
    content_text TEXT,
    order_index INTEGER DEFAULT 0,
    is_deleted INTEGER DEFAULT 0,
    citation_path TEXT,
    FOREIGN KEY (work_id) REFERENCES works(id)
);

CREATE TABLE IF NOT EXISTS document_appendices (
    id INTEGER PRIMARY KEY,
    work_id INTEGER NOT NULL,
    appendix_index TEXT,
    title TEXT,
    content_text TEXT,
    lampiran_work_id INTEGER,
    FOREIGN KEY (work_id) REFERENCES works(id)
);

CREATE TABLE IF NOT EXISTS consolidation_versions (
    id INTEGER PRIMARY KEY,
    work_id INTEGER NOT NULL,
    version_no INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'published',
    tree TEXT NOT NULL,
    completeness TEXT,
    provenance TEXT,
    applied_amender_ids TEXT,
    effective_date TEXT,
    created_at TEXT,
    FOREIGN KEY (work_id) REFERENCES works(id)
);

CREATE TABLE IF NOT EXISTS work_relationships (
    id INTEGER PRIMARY KEY,
    source_work_id INTEGER NOT NULL,
    target_work_id INTEGER NOT NULL,
    relationship_type TEXT NOT NULL,
    scope TEXT DEFAULT 'unknown',
    affected_pasal TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS work_status_reviews (
    id INTEGER PRIMARY KEY,
    work_id INTEGER NOT NULL,
    status TEXT NOT NULL,
    note TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS work_aliases (
    id INTEGER PRIMARY KEY,
    work_id INTEGER NOT NULL,
    alias TEXT NOT NULL,
    alias_normalized TEXT,
    is_approved INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS court_decision_meta (
    work_id INTEGER PRIMARY KEY,
    perkara_number TEXT NOT NULL,
    perkara_key TEXT NOT NULL,
    lane TEXT NOT NULL,
    decision_kind TEXT DEFAULT 'putusan',
    amar TEXT,
    amar_text TEXT,
    jenis_pengujian TEXT,
    has_dissent INTEGER DEFAULT 0,
    year INTEGER,
    decided_at TEXT,
    summary TEXT,
    joined_dockets TEXT
);

CREATE TABLE IF NOT EXISTS court_decision_affected_pasal (
    id INTEGER PRIMARY KEY,
    decision_work_id INTEGER NOT NULL,
    target_work_id INTEGER,
    pasal TEXT NOT NULL,
    effect_type TEXT NOT NULL,
    verdict_note TEXT
);

CREATE TABLE IF NOT EXISTS court_decision_citations (
    id INTEGER PRIMARY KEY,
    citing_work_id INTEGER NOT NULL,
    cited_work_id INTEGER NOT NULL,
    citation_text TEXT
);

CREATE TABLE IF NOT EXISTS work_source_documents (
    id INTEGER PRIMARY KEY,
    work_id INTEGER NOT NULL,
    sha256 TEXT,
    origin_kind TEXT,
    origin_url TEXT,
    parent_sha256 TEXT,
    source_pages TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS works_fts USING fts5(
    work_id UNINDEXED,
    citation,
    title,
    about,
    aliases,
    tokenize='unicode61 remove_diacritics 1'
);

CREATE VIRTUAL TABLE IF NOT EXISTS document_nodes_fts USING fts5(
    node_id UNINDEXED,
    work_id UNINDEXED,
    node_type UNINDEXED,
    node_number,
    label,
    content_text,
    tokenize='unicode61 remove_diacritics 1'
);

CREATE INDEX IF NOT EXISTS idx_works_type_year_num
    ON works(regulation_type_code, year, number);
CREATE INDEX IF NOT EXISTS idx_nodes_work_order
    ON document_nodes(work_id, order_index);
CREATE INDEX IF NOT EXISTS idx_rel_source ON work_relationships(source_work_id);
CREATE INDEX IF NOT EXISTS idx_rel_target ON work_relationships(target_work_id);
CREATE INDEX IF NOT EXISTS idx_cdm_perkara_key ON court_decision_meta(perkara_key);
CREATE INDEX IF NOT EXISTS idx_cdm_lane_year ON court_decision_meta(lane, year);
CREATE INDEX IF NOT EXISTS idx_cdap_decision ON court_decision_affected_pasal(decision_work_id);
CREATE INDEX IF NOT EXISTS idx_cdap_target ON court_decision_affected_pasal(target_work_id);
CREATE INDEX IF NOT EXISTS idx_aliases_norm ON work_aliases(alias_normalized);
"""

# ---------------------------------------------------------------------------
# Constants, Synonyms, Authority & Status Weights
# ---------------------------------------------------------------------------

SNIPPET_MAX_CHARS = 300

LEGAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    # Employment & severance
    "pesangon": ("uang pesangon", "pemutusan hubungan kerja", "phk"),
    "uang pesangon": ("pesangon", "pemutusan hubungan kerja"),
    "phk": ("pemutusan hubungan kerja", "pesangon"),
    "pemutusan hubungan kerja": ("phk", "pesangon"),
    "pkwt": ("perjanjian kerja waktu tertentu", "pekerja kontrak"),
    "pkwtt": ("perjanjian kerja waktu tidak tertentu", "karyawan tetap"),
    "pekerja kontrak": ("perjanjian kerja waktu tertentu", "pkwt"),
    "karyawan tetap": ("perjanjian kerja waktu tidak tertentu", "pkwtt"),
    "lembur": ("upah kerja lembur", "waktu kerja"),
    "cuti melahirkan": ("istirahat melahirkan", "cuti haid"),
    "jht": ("jaminan hari tua",),
    # Defamation / ITE / Criminal
    "pencemaran nama baik": ("penghinaan", "menyerang kehormatan"),
    "penghinaan": ("pencemaran nama baik", "menyerang kehormatan"),
    "narkoba": ("narkotika",),
    "narkotika": ("narkoba",),
    "miras": ("minuman beralkohol",),
    "kuhp": ("kitab undang-undang hukum pidana",),
    "kuhpidana": ("kitab undang-undang hukum pidana",),
    "kuhap": ("kitab undang-undang hukum acara pidana",),
    "kuhper": ("kitab undang-undang hukum perdata",),
    "kuhperdata": ("kitab undang-undang hukum perdata",),
    # Data protection & spelling variants
    "data pribadi": ("pelindungan data pribadi", "perlindungan data pribadi"),
    "perlindungan": ("pelindungan",),
    "pelindungan": ("perlindungan",),
    # Omnibus & major statutes
    "cipta kerja": ("uu 6/2023", "perppu 2/2022", "uu 11/2020"),
    "p2sk": ("pengembangan dan penguatan sektor keuangan",),
    "bumn": ("badan usaha milik negara",),
    "bumd": ("badan usaha milik daerah",),
    "imb": ("persetujuan bangunan gedung",),
    "izin mendirikan bangunan": ("persetujuan bangunan gedung",),
    "amdal": ("analisis mengenai dampak lingkungan",),
    "ojk": ("otoritas jasa keuangan",),
    "ppat": ("pejabat pembuat akta tanah",),
    "darah tinggi": ("hipertensi",),
    "kencing manis": ("diabetes melitus",),
    "penyakit gula": ("diabetes melitus",),
    "sakit jiwa": ("gangguan jiwa", "kesehatan jiwa"),
    "apar": ("alat pemadam api ringan",),
    "tnkb": ("tanda nomor kendaraan bermotor",),
    "nrkb": ("nomor registrasi kendaraan bermotor",),
}

# Authority weights reflecting Indonesia's hierarchy of norms (UU 12/2011 Pasal 7)
AUTHORITY_WEIGHTS: dict[str, float] = {
    "UUD": 1.32,
    "TAP_MPR": 1.24,
    "UU": 1.22,
    "PERPPU": 1.18,
    "UUDRT": 1.16,
    "PENPRES": 1.14,
    "PP": 1.10,
    "PERPRES": 1.06,
    "PUTUSAN_MK": 1.00,
}

STATUS_WEIGHTS: dict[str, float] = {
    "berlaku": 1.18,
    "diubah": 1.12,
    "sebagian_dicabut": 0.92,
    "tidak_berlaku": 0.72,
    "dicabut": 0.65,
}

NATIONAL_REGULATION_TYPES: frozenset[str] = frozenset({
    "UUD",
    "TAP_MPR",
    "UU",
    "UUDRT",
    "PENPRES",
    "PERPPU",
    "PP",
    "PERPRES",
    "PUTUSAN_MK",
})

_STOPWORDS: frozenset[str] = frozenset({
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "adalah",
    "dalam", "atau", "tidak", "atas", "oleh", "sebagai", "bahwa", "ini", "itu",
    "tentang", "terhadap", "karena", "dapat", "harus", "akan", "telah", "juga",
    "nomor", "no", "tahun", "thn", "rep", "republik", "indonesia",
})

_REG_TYPE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("PERPPU", r"peraturan\s+pemerintah\s+pengganti\s+undang[\-\s]?undang|perppu|perpu"),
    ("UUDRT", r"undang[\-\s]?undang\s+darurat|uu\s+darurat|uu\s+drt\.?|uudrt"),
    ("PENPRES", r"penetapan\s+presiden|penpres|pnps"),
    ("TAP_MPR", r"ketetapan\s+mprs?|tap\s+mprs?|tap_mpr"),
    ("PERPRES", r"peraturan\s+presiden|perpres"),
    ("PP", r"peraturan\s+pemerintah|pp"),
    ("UU", r"undang[\-\s]?undang|uu"),
)

_REG_TYPE_NORMALIZE: dict[str, str] = {
    "uu": "UU",
    "undang-undang": "UU",
    "undang undang": "UU",
    "pp": "PP",
    "peraturan pemerintah": "PP",
    "perpres": "PERPRES",
    "peraturan presiden": "PERPRES",
    "perppu": "PERPPU",
    "perpu": "PERPPU",
    "peraturan pemerintah pengganti undang-undang": "PERPPU",
    "uud": "UUD",
    "uud 1945": "UUD",
    "uudrt": "UUDRT",
    "uu darurat": "UUDRT",
    "uu drt": "UUDRT",
    "penpres": "PENPRES",
    "pnps": "PENPRES",
    "penetapan presiden": "PENPRES",
    "tap_mpr": "TAP_MPR",
    "tap mpr": "TAP_MPR",
    "tap mprs": "TAP_MPR",
    "ketetapan mpr": "TAP_MPR",
    "putusan_mk": "PUTUSAN_MK",
    "putusan mk": "PUTUSAN_MK",
    "mk": "PUTUSAN_MK",
}

_BOOLEAN_NOISE_RE = re.compile(r"(?:(?<=\s)|^)(?:OR|AND|NOT)(?=\s|$)")
_PN_STRIP_PREFIX_RE = re.compile(r"^\s*(?:putusan\s+mk\s+|putusan\s+)?(?:nomor|no\.?)\s*", re.IGNORECASE)
_PN_SEP_RE = re.compile(r"[^A-Z0-9]+")
_PERKARA_CODES = r"PUU|SKLN|PHPU|PHP"
_PERKARA_QUERY_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"(?:(?:putusan\s+(?:mk|mahkamah\s+konstitusi)\s+)?(?:nomor\s+|no\.?\s*)?)?"
    r"(\d{1,4}(?:[.\-]\d{1,3}){0,3}"
    r"\s*/\s*(?:" + _PERKARA_CODES + r")[A-Z.\-]*"
    r"\s*/\s*(?:[IVXLC]{1,7}\s*/\s*)?"
    r"(\d{4}))"
    r"(?![0-9A-Za-z])",
    re.IGNORECASE,
)

_PASAL_PREFIX_RE = re.compile(
    r"\bpasal\s+(\d+[A-Za-z]{0,2}|[IVXLCDM]+)"
    r"(?:\s+ayat\s*\(?(\d+)\)?)?"
    r"(?:\s+huruf\s+([a-z]))?",
    re.IGNORECASE,
)

_ALNUM_ARTICLE_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(?:pasal\s+)?(\d+[a-z]{1,2})(?![a-z0-9])",
    re.IGNORECASE,
)

_WITHIN_LAW_NODE_TYPE_WEIGHTS: dict[str, float] = {
    "pasal": 1.45,
    "ayat": 1.38,
    "angka": 1.32,
    "huruf": 1.28,
    "butir": 1.25,
    "penjelasan_pasal": 1.15,
    "amar": 1.20,
    "pertimbangan": 1.10,
    "dissent": 1.05,
    "lampiran": 1.00,
    "penjelasan_umum": 0.90,
    "penjelasan": 0.90,
    "bab": 0.65,
    "bagian": 0.65,
    "paragraf": 0.65,
    "penutup": 0.50,
    "menimbang": 0.30,
    "mengingat": 0.30,
    "pembukaan": 0.25,
    "konsiderans": 0.25,
    "preamble": 0.25,
    "judul": 0.25,
}

_UUD_QUERY_RE = re.compile(
    r"\b(?:uud(?:\s+nri)?|undang[\-\s]?undang\s+dasar(?:\s+negara\s+republik\s+indonesia)?)"
    r"(?:\s+tahun)?\s*1945"
    r"(?:\s+(?:perubahan|amandemen)\s+(pertama|kedua|ketiga|keempat|iv|iii|ii|i|1|2|3|4))?\b",
    re.IGNORECASE,
)

_UUD_AMEND_MAP: dict[str, int] = {
    "pertama": 1, "i": 1, "1": 1,
    "kedua": 2, "ii": 2, "2": 2,
    "ketiga": 3, "iii": 3, "3": 3,
    "keempat": 4, "iv": 4, "4": 4,
}


# ---------------------------------------------------------------------------
# Perkara normalization & joined-docket expansion (mirrors production server.py)
# ---------------------------------------------------------------------------

def normalize_perkara_number(raw: str | None) -> str | None:
    """Collapse an MK perkara number to its canonical comparison key.

    Strips leading ``Nomor `` / ``No. ``, uppercases, collapses separators to
    ``-``, and strips leading zeros on purely numeric segments while retaining
    Roman periode segments (e.g. ``003/PUU-IV/2006`` -> ``3-PUU-IV-2006``).
    """
    if not raw:
        return None
    cleaned = str(raw).split("\n", 1)[0].strip()
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    s = _PN_STRIP_PREFIX_RE.sub("", cleaned)
    s = _PN_SEP_RE.sub("-", s.upper())
    toks = [t for t in s.split("-") if t]
    if not toks:
        return None
    return "-".join(str(int(t)) if t.isdigit() else t for t in toks)


def detect_perkara_number(query: str | None) -> tuple[str, int] | None:
    """Detect an MK perkara number anywhere in ``query`` -> ``(raw_case, year)``."""
    if not query:
        return None
    m = _PERKARA_QUERY_RE.search(str(query))
    return (m.group(1), int(m.group(2))) if m else None


def joined_docket_component_keys(raw_case: str) -> list[str]:
    """Expand joined MK dockets (``001-021-022/PUU-I/2003``) to component keys."""
    norm = normalize_perkara_number(raw_case)
    if not norm:
        return []
    m = re.fullmatch(r"(\d+(?:-\d+)+)-(PUU|SKLN|PHPU|PHP)(.*)", norm)
    if not m:
        return []
    parts = [p for p in m.group(1).split("-") if p.isdigit()]
    if len(parts) < 2:
        return []
    tail = f"{m.group(2)}{m.group(3)}"
    keys: list[str] = []
    for p in parts:
        k = f"{int(p)}-{tail}"
        if k != norm and k not in keys:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# Query Normalization, Synonym Expansion & Citation Fast-Path Parser
# ---------------------------------------------------------------------------

def normalize_indonesian_query(query: str) -> str:
    """Normalize an Indonesian legal search query for FTS5 and citation parsing."""
    if not query:
        return ""
    cleaned = str(query).replace('"', " ").replace("'", " ")
    cleaned = _BOOLEAN_NOISE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _content_tokens(text: str) -> list[str]:
    raw = _tokenize_words(text)
    filtered = [t for t in raw if len(t) >= 2 and t not in _STOPWORDS]
    return list(dict.fromkeys(filtered or raw))


def expand_legal_synonyms(query: str) -> tuple[str, list[str], dict[str, set[str]]]:
    """Expand Indonesian legal synonyms using strict word-boundary matching.

    Returns:
        ``(expanded_query, added_phrases, token_equivalents)`` where
        ``token_equivalents`` maps each original content token to the set of
        equivalent tokens introduced by its matching synonyms (used for fair
        coverage scoring).
    """
    norm = normalize_indonesian_query(query)
    low = norm.casefold()
    added: list[str] = []
    token_equiv: dict[str, set[str]] = {t: {t} for t in _content_tokens(norm)}

    for term, expansions in LEGAL_SYNONYMS.items():
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", re.IGNORECASE)
        if not pat.search(low):
            continue
        term_toks = _content_tokens(term)
        for formal in expansions:
            if formal.casefold() in low:
                continue
            if formal not in added:
                added.append(formal)
            formal_toks = set(_content_tokens(formal))
            for tt in term_toks:
                token_equiv.setdefault(tt, {tt}).update(formal_toks)

    expanded = f"{norm} {' '.join(added)}".strip() if added else norm
    return expanded, added, token_equiv


@dataclass(frozen=True)
class ParsedCitationQuery:
    """Result of parsing a statutory or MK citation out of a query string."""

    kind: str  # "statute" | "uud" | "perkara"
    regulation_type: str | None = None
    number: str | None = None
    year: int | None = None
    pasal: str | None = None
    ayat: str | None = None
    perkara_raw: str | None = None
    perkara_key: str | None = None
    uud_amendment_order: int | None = None
    topic_remainder: str = ""
    raw_match: str = ""


def _build_statute_regex() -> re.Pattern[str]:
    type_union = "|".join(f"(?P<t_{code}>{pat})" for code, pat in _REG_TYPE_PATTERNS)
    # Supports:
    # - "UU 27/2022", "PP 35/2021", "UU No. 27 Tahun 2022", "PP 52 tahun 1961",
    # - "TAP MPR III/2000", "TAP MPR No. III/MPR/2000", "UU 13 2003"
    return re.compile(
        rf"(?<![a-z0-9])(?:{type_union})"
        r"(?:\s+(?:nomor|no\.?))?\s+"
        r"(?P<num>\d+[A-Za-z]?|[IVXLCDM]+)"
        r"(?:\s*/\s*(?:MPRS?\s*/\s*)?|\s+(?:tahun|thn\.?)\s+|\s+)"
        r"(?P<year>(?:19|20)\d{2})(?![0-9])",
        re.IGNORECASE,
    )


_STATUTE_CITATION_RE = _build_statute_regex()


def parse_citation_query(query: str) -> ParsedCitationQuery | None:
    """Parse an Indonesian statutory citation, UUD 1945 ref, or MK perkara number.

    Also extracts any leading/trailing ``Pasal N [ayat (M)]`` and any remaining
    topical text for hybrid ``<citation> + <topic>`` auto-scoping.
    """
    norm = normalize_indonesian_query(query)
    if not norm:
        return None

    # 1. MK Perkara number (e.g. "168/PUU-XXI/2023", "Putusan MK 168/PUU-XXI/2023")
    pm = _PERKARA_QUERY_RE.search(norm)
    if pm:
        raw_case = pm.group(1)
        case_year = int(pm.group(2))
        remainder = (norm[: pm.start()] + " " + norm[pm.end() :]).strip()
        remainder = re.sub(
            r"\b(?:putusan\s+(?:mk|mahkamah\s+konstitusi)|mk|nomor|no\.?)\b",
            " ",
            remainder,
            flags=re.IGNORECASE,
        )
        remainder = re.sub(r"\s+", " ", remainder).strip(" ,;:-")
        return ParsedCitationQuery(
            kind="perkara",
            regulation_type="PUTUSAN_MK",
            year=case_year,
            perkara_raw=raw_case,
            perkara_key=normalize_perkara_number(raw_case),
            topic_remainder=remainder,
            raw_match=pm.group(0).strip(),
        )

    # Check optional Pasal / ayat prefix or suffix
    pasal_val: str | None = None
    ayat_val: str | None = None
    working = norm
    pasal_m = _PASAL_PREFIX_RE.search(working)
    if pasal_m:
        pasal_val = pasal_m.group(1).upper()
        ayat_val = pasal_m.group(2)

    # 2. UUD 1945
    um = _UUD_QUERY_RE.search(norm)
    if um:
        amend_tok = (um.group(1) or "").strip().lower()
        amend_order = _UUD_AMEND_MAP.get(amend_tok) if amend_tok else None
        remainder = (norm[: um.start()] + " " + norm[um.end() :]).strip()
        if pasal_m:
            remainder = _PASAL_PREFIX_RE.sub(" ", remainder)
        remainder = re.sub(r"\s+", " ", remainder).strip(" ,;:-")
        return ParsedCitationQuery(
            kind="uud",
            regulation_type="UUD",
            year=1945,
            pasal=pasal_val,
            ayat=ayat_val,
            uud_amendment_order=amend_order,
            topic_remainder=remainder,
            raw_match=um.group(0).strip(),
        )

    # 3. Statutory citation (UU/PP/Perpres/Perppu/UUDRT/Penpres/TAP MPR)
    sm = _STATUTE_CITATION_RE.search(norm)
    if sm:
        reg_type: str | None = None
        for code, _ in _REG_TYPE_PATTERNS:
            if sm.group(f"t_{code}"):
                reg_type = code
                break
        num_raw = sm.group("num").strip()
        num_clean = str(int(num_raw)) if num_raw.isdigit() else num_raw.upper()
        year_val = int(sm.group("year"))
        remainder = (norm[: sm.start()] + " " + norm[sm.end() :]).strip()
        if pasal_m:
            remainder = _PASAL_PREFIX_RE.sub(" ", remainder)
        # Drop filler words like "tentang" left behind if nothing substantive remains
        remainder_cleaned = re.sub(
            r"^\s*(?:tentang|jo\.?|juncto|sebagaimana)\b", "", remainder, flags=re.IGNORECASE
        ).strip(" ,;:-")
        remainder_cleaned = re.sub(r"\s+", " ", remainder_cleaned).strip()
        return ParsedCitationQuery(
            kind="statute",
            regulation_type=reg_type,
            number=num_clean,
            year=year_val,
            pasal=pasal_val,
            ayat=ayat_val,
            topic_remainder=remainder_cleaned,
            raw_match=sm.group(0).strip(),
        )

    return None


def _normalize_reg_type_filter(reg_types: list[str] | None) -> set[str] | None:
    if not reg_types:
        return None
    out: set[str] = set()
    for item in reg_types:
        key = str(item or "").strip().lower()
        if not key:
            continue
        out.add(_REG_TYPE_NORMALIZE.get(key, key.upper()))
    return out or None


def make_bounded_snippet(
    text: str | None,
    highlight_terms: list[str] | None = None,
    max_len: int = SNIPPET_MAX_CHARS,
) -> str:
    """Create a clean, whitespace-normalized snippet guaranteed <= ``max_len`` chars."""
    if not text:
        return ""
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if len(clean) <= max_len:
        return clean

    low = clean.casefold()
    pos = -1
    if highlight_terms:
        for term in highlight_terms:
            t = term.strip().casefold()
            if len(t) < 2:
                continue
            idx = low.find(t)
            if idx != -1 and (pos == -1 or idx < pos):
                pos = idx

    if pos <= 40:
        cut = clean[: max_len - 3].rstrip()
        return f"{cut}..."

    window = max_len - 6  # room for leading & trailing "..."
    start = max(0, pos - window // 3)
    # Snap start to word boundary if possible
    if start > 0:
        space = clean.find(" ", start, start + 25)
        if space != -1:
            start = space + 1
    end = start + window
    if end >= len(clean):
        start = max(0, len(clean) - (max_len - 3))
        return f"...{clean[start:].lstrip()}"
    segment = clean[start:end].rstrip()
    return f"...{segment}..."[:max_len]


# ---------------------------------------------------------------------------
# Data Transfer Objects & SearchBackend Protocol
# ---------------------------------------------------------------------------

@dataclass
class SearchHit:
    """A single ranked search hit returned by a ``SearchBackend``."""

    law_id: int
    citation: str
    title: str
    regulation_type: str
    year: int | None
    number: str | None
    status: str
    status_certain: bool
    frbr_uri: str | None = None
    node_id: int | None = None
    node_type: str | None = None
    pasal: str | None = None
    snippet: str = ""
    score: float = 0.0
    match_source: str = "fts"  # "citation" | "alias" | "auto_scoped" | "within_law" | "fts"
    has_consolidation: bool = False


@dataclass
class SearchResultBundle:
    """Full output of a ``SearchBackend.search()`` call."""

    hits: list[SearchHit] = field(default_factory=list)
    total: int = 0
    match_mode: str = "fts"
    auto_scoped_law: dict[str, Any] | None = None
    expanded_synonyms: list[str] = field(default_factory=list)
    zero_result_reason: str | None = None


@runtime_checkable
class SearchBackend(Protocol):
    """Protocol for Track 3 search backends (SQLite FTS5 or future Typesense)."""

    def search(
        self,
        query: str,
        *,
        law_id: int | None = None,
        regulation_types: list[str] | None = None,
        year: int | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        status: list[str] | None = None,
        limit: int = 10,
    ) -> SearchResultBundle:
        """Execute a legal search query and return ranked hits."""
        ...

    def close(self) -> None:
        """Release underlying connections or resources."""
        ...


# ---------------------------------------------------------------------------
# SQLite FTS5 SearchBackend Implementation
# ---------------------------------------------------------------------------

def format_work_citation(row: dict[str, Any]) -> str:
    """Format canonical short Indonesian citation for a work row."""
    reg = str(row.get("regulation_type_code") or row.get("regulation_type") or "").upper()
    num = row.get("number")
    year = row.get("year")
    if reg == "UUD":
        order = row.get("uud_amendment_order")
        if order:
            romans = {1: "I", 2: "II", 3: "III", 4: "IV"}
            return f"UUD 1945 (Perubahan {romans.get(int(order), str(order))})"
        return "UUD 1945"
    if reg == "PUTUSAN_MK":
        pk = row.get("perkara_number") or num
        if pk:
            return f"Putusan MK {pk}"
        return str(row.get("title") or f"Putusan MK {row.get('id')}")
    if reg == "TAP_MPR" and num and year:
        return f"TAP MPR {num}/{year}"
    if reg and num and year:
        return f"{reg} {num}/{year}"
    return str(row.get("title") or f"Work {row.get('id')}")


class SqliteFts5SearchBackend:
    """Offline SQLite FTS5 search backend over immutable ``retrieval_snapshot.sqlite``."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"Retrieval snapshot not found: {self.db_path}")
        self._uri = f"file:{quote(str(self.db_path))}?mode=ro&immutable=1"
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        # Open initial connection on constructing thread to validate snapshot & discover schema
        self._get_conn()
        self._tables = self._discover_tables()
        self._work_cols = self._discover_columns("works")
        self._node_cols = self._discover_columns("document_nodes")
        self._works_fts_cols = self._discover_columns("works_fts")
        self._nodes_fts_table = (
            "nodes_fts"
            if "nodes_fts" in self._tables
            else ("document_nodes_fts" if "document_nodes_fts" in self._tables else None)
        )
        self._nodes_fts_cols = (
            self._discover_columns(self._nodes_fts_table) if self._nodes_fts_table else set()
        )
        self._nodes_fts_join_col = (
            "node_id" if "node_id" in self._nodes_fts_cols else "rowid"
        )
        self._work_pk = "work_id" if "work_id" in self._work_cols else "id"
        self._node_num_col = "node_number" if "node_number" in self._node_cols else "number"
        self._node_label_col = "label" if "label" in self._node_cols else "heading"
        self._node_order_col = "order_index" if "order_index" in self._node_cols else "sort_order"
        self._consolidated_work_ids = self._load_consolidated_work_ids()

    def _get_conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            with self._conn_lock:
                self._conns.append(conn)
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._get_conn()

    def _discover_tables(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
        return {str(r["name"]) for r in rows}

    def _discover_columns(self, table: str) -> set[str]:
        if table not in self._tables:
            return set()
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}

    def _load_consolidated_work_ids(self) -> set[int]:
        if "consolidation_versions" not in self._tables:
            return set()
        cv_cols = self._discover_columns("consolidation_versions")
        where = "WHERE status = 'published'" if "status" in cv_cols else ""
        rows = self._conn.execute(
            f"SELECT DISTINCT work_id FROM consolidation_versions {where}"
        ).fetchall()
        return {int(r["work_id"]) for r in rows}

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

    @property
    def connection(self) -> sqlite3.Connection:
        return self._get_conn()

    @property
    def tables(self) -> set[str]:
        return self._tables

    def _work_status(self, row: dict[str, Any]) -> str:
        raw = row.get("derived_status") or row.get("status") or "berlaku"
        return str(raw).strip().lower()

    def _work_reg_type(self, row: dict[str, Any]) -> str:
        raw = row.get("regulation_type_code") or row.get("regulation_type") or ""
        return str(raw).strip().upper()

    def _work_status_certain(self, row: dict[str, Any]) -> bool:
        val = row.get("status_certain")
        if val is None:
            return True
        return bool(val)

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        if "id" not in d and "work_id" in d:
            d["id"] = d["work_id"]
        if "title" not in d and "title_id" in d:
            d["title"] = d["title_id"]
        if "about" not in d and "tentang" in d:
            d["about"] = d["tentang"]
        if "status_note" not in d and "status_reason" in d:
            d["status_note"] = d["status_reason"]
        if "label" not in d and "heading" in d:
            d["label"] = d["heading"]
        if "node_number" not in d and "number" in d:
            d["node_number"] = d["number"]
        if "order_index" not in d and "sort_order" in d:
            d["order_index"] = d["sort_order"]
        return d

    def _passes_filters(
        self,
        work: dict[str, Any],
        *,
        reg_types: set[str] | None,
        year: int | None,
        year_from: int | None,
        year_to: int | None,
        statuses: set[str] | None,
    ) -> bool:
        if reg_types is not None and self._work_reg_type(work) not in reg_types:
            return False
        w_year = work.get("year")
        if year is not None and (w_year is None or int(w_year) != year):
            return False
        if year_from is not None and (w_year is None or int(w_year) < year_from):
            return False
        if year_to is not None and (w_year is None or int(w_year) > year_to):
            return False
        return not (statuses is not None and self._work_status(work) not in statuses)

    def _fetch_work(self, work_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            f"SELECT * FROM works WHERE {self._work_pk} = ?", (work_id,)
        ).fetchone()
        if not row:
            return None
        d = self._row_to_dict(row)
        if self._work_reg_type(d) == "PUTUSAN_MK" and "court_decision_meta" in self._tables:
            cdm = self._conn.execute(
                "SELECT perkara_number, perkara_key, lane, amar, decided_at FROM court_decision_meta WHERE work_id = ?",
                (work_id,),
            ).fetchone()
            if cdm:
                d["perkara_number"] = cdm["perkara_number"]
                d["perkara_key"] = cdm["perkara_key"]
                d["lane"] = cdm["lane"]
                d["amar"] = cdm["amar"]
                d["decided_at"] = cdm["decided_at"]
        return d

    def _resolve_citation_works(self, parsed: ParsedCitationQuery) -> list[dict[str, Any]]:
        reg_col = "regulation_type_code" if "regulation_type_code" in self._work_cols else "regulation_type"
        if parsed.kind == "perkara" and parsed.perkara_key and "court_decision_meta" in self._tables:
            cdm_cols = self._discover_columns("court_decision_meta")
            joined_col = "joined_keys_json" if "joined_keys_json" in cdm_cols else "joined_dockets"
            keys = [parsed.perkara_key] + joined_docket_component_keys(parsed.perkara_raw or parsed.perkara_key)
            placeholders = ",".join("?" for _ in keys)
            rows = self._conn.execute(
                f"""
                SELECT w.*, c.perkara_number, c.perkara_key, c.lane, c.amar, c.decided_at
                FROM court_decision_meta c
                JOIN works w ON w.{self._work_pk} = c.work_id
                WHERE c.perkara_key IN ({placeholders})
                   OR COALESCE(c.{joined_col}, '') LIKE ?
                """,
                [*keys, f"%{parsed.perkara_key}%"],
            ).fetchall()
            if not rows:
                all_joined = self._conn.execute(
                    f"""
                    SELECT w.*, c.perkara_number, c.perkara_key, c.lane, c.amar, c.decided_at, c.{joined_col} AS joined_raw
                    FROM court_decision_meta c
                    JOIN works w ON w.{self._work_pk} = c.work_id
                    WHERE c.year = ?
                    """,
                    (parsed.year,),
                ).fetchall()
                matched: list[dict[str, Any]] = []
                for r in all_joined:
                    d = self._row_to_dict(r)
                    comps = joined_docket_component_keys(str(d.get("perkara_number") or ""))
                    if parsed.perkara_key in comps:
                        matched.append(d)
                return matched
            return [self._row_to_dict(r) for r in rows]

        if parsed.kind == "uud":
            rows = self._conn.execute(
                f"SELECT * FROM works WHERE UPPER({reg_col}) = 'UUD' ORDER BY {self._work_pk} ASC"
            ).fetchall()
            works = [self._row_to_dict(r) for r in rows]
            if parsed.uud_amendment_order is not None and "uud_amendment_order" in self._work_cols:
                filtered = [w for w in works if w.get("uud_amendment_order") == parsed.uud_amendment_order]
                if filtered:
                    return filtered
            works.sort(key=lambda w: (w.get("uud_amendment_order") or 0, int(w.get("year") or 0), int(w["id"])))
            return works

        if parsed.kind == "statute" and parsed.regulation_type and parsed.number and parsed.year:
            num_upper = parsed.number.upper()
            num_stripped = str(int(num_upper)) if num_upper.isdigit() else num_upper
            rows = self._conn.execute(
                f"""
                SELECT * FROM works
                WHERE UPPER({reg_col}) = ?
                  AND year = ?
                  AND (UPPER(TRIM(number)) = ? OR UPPER(TRIM(number)) = ? OR LTRIM(TRIM(number), '0') = ?)
                ORDER BY {self._work_pk} ASC
                """,
                (parsed.regulation_type, parsed.year, num_upper, num_stripped, num_stripped),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

        return []

    def _resolve_alias_works(self, query: str) -> list[dict[str, Any]]:
        if "work_aliases" not in self._tables:
            return []
        wa_cols = self._discover_columns("work_aliases")
        approved_clause = "COALESCE(a.is_approved, 1) = 1 AND" if "is_approved" in wa_cols else ""
        q_norm = re.sub(r"\s+", " ", query.strip().casefold())
        if not q_norm:
            return []
        rows = self._conn.execute(
            f"""
            SELECT w.*
            FROM work_aliases a
            JOIN works w ON w.{self._work_pk} = a.work_id
            WHERE {approved_clause}
              (LOWER(TRIM(a.alias)) = ? OR LOWER(TRIM(COALESCE(a.alias_normalized, a.alias))) = ?)
            ORDER BY w.year DESC, w.{self._work_pk} ASC
            """,
            (q_norm, q_norm),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _article_token_regex(token: str) -> re.Pattern[str]:
        """Match an article token (e.g. '60B' or '60 B') with strict alphanumeric boundaries."""
        t = token.strip().upper()
        m = re.fullmatch(r"(\d+)([A-Z]+)", t)
        if m:
            return re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(m.group(1))}\s*{re.escape(m.group(2))}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", re.IGNORECASE)

    @classmethod
    def _embedded_pasal_def_score(cls, text: str, token: str) -> float:
        """Score whether ``text`` defines (vs merely mentions) an embedded ``Pasal <token>``."""
        if not text or not token:
            return 0.0
        t = token.strip().upper()
        m = re.fullmatch(r"(\d+)([A-Z]+)", t)
        tok_pat = (
            rf"{re.escape(m.group(1))}\s*{re.escape(m.group(2))}"
            if m
            else re.escape(t)
        )
        # Strongest signal: standalone/line-start "Pasal 60B" heading
        if re.search(
            rf"(?:^|\n)\s*[\"'“”‘’]?\s*Pasal\s+{tok_pat}(?![A-Za-z0-9])(?:\s*$|\s*\n|\s*\(1\)|\s+[A-Z])",
            text,
            re.IGNORECASE,
        ):
            return 80.0
        # Amending-clause intro ("disisipkan ... Pasal 60B" / "Pasal 60B diubah/berbunyi")
        if re.search(
            rf"(?:disisipkan|ditambahkan|diubah|dihapus)[^\n]{{0,160}}\bPasal\s+{tok_pat}(?![A-Za-z0-9])"
            rf"|\bPasal\s+{tok_pat}(?![A-Za-z0-9])\s+(?:diubah|dihapus|disisipkan|ditambahkan|sehingga\s+berbunyi|berbunyi\s+sebagai\s+berikut)",
            text,
            re.IGNORECASE,
        ):
            return 60.0
        # Explicit "Pasal <token>" occurrence
        if re.search(rf"\bPasal\s+{tok_pat}(?![A-Za-z0-9])", text, re.IGNORECASE):
            return 25.0
        # Bare alphanumeric token (e.g. "60B")
        if cls._article_token_regex(t).search(text):
            return 15.0
        return 0.0

    def _find_pasal_node(
        self, work_id: int, pasal: str, ayat: str | None = None
    ) -> dict[str, Any] | None:
        num_col = self._node_num_col
        ord_col = self._node_order_col
        del_clause = "AND COALESCE(is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        row = self._conn.execute(
            f"""
            SELECT * FROM document_nodes
            WHERE work_id = ?
              AND LOWER(node_type) = 'pasal'
              AND UPPER(TRIM({num_col})) = ?
              {del_clause}
            ORDER BY {ord_col} ASC, id ASC
            LIMIT 1
            """,
            (work_id, pasal.upper()),
        ).fetchone()
        if not row:
            # Fallback: embedded inserted/amended article inside an amending clause (e.g. Pasal I angka 13)
            all_rows = self._conn.execute(
                f"""
                SELECT * FROM document_nodes
                WHERE work_id = ? {del_clause}
                ORDER BY {ord_col} ASC, id ASC
                LIMIT 5000
                """,
                (work_id,),
            ).fetchall()
            best_node: dict[str, Any] | None = None
            best_score = 0.0
            for r in all_rows:
                cand = self._row_to_dict(r)
                nt = str(cand.get("node_type") or "").lower()
                if nt not in ("angka", "pasal", "huruf", "ayat", "butir"):
                    continue
                def_score = self._embedded_pasal_def_score(str(cand.get("content_text") or ""), pasal)
                if def_score >= 60.0:
                    # Prefer tighter angka nodes over outer Pasal I containers
                    rank_score = def_score + (10.0 if nt == "angka" else 0.0)
                    if rank_score > best_score:
                        best_score = rank_score
                        best_node = cand
            return best_node
        d = self._row_to_dict(row)
        if ayat:
            child = self._conn.execute(
                f"""
                SELECT * FROM document_nodes
                WHERE work_id = ?
                  AND parent_id = ?
                  AND LOWER(node_type) = 'ayat'
                  AND TRIM({num_col}) = ?
                  {del_clause}
                ORDER BY {ord_col} ASC, id ASC
                LIMIT 1
                """,
                (work_id, d["id"], str(ayat)),
            ).fetchone()
            if child:
                cd = self._row_to_dict(child)
                cd["_parent_pasal"] = pasal.upper()
                return cd
        return d

    def _build_fts_or_query(self, tokens: list[str]) -> str:
        safe = [re.sub(r"[^a-z0-9]", "", t.casefold()) for t in tokens]
        safe = [t for t in safe if len(t) >= 2]
        if not safe:
            return ""
        return " OR ".join(f'"{t}"' for t in dict.fromkeys(safe))

    def _format_within_law_pasal_label(
        self,
        node: dict[str, Any],
        nodes_by_id: dict[int, dict[str, Any]],
        *,
        matched_alnum: str | None = None,
    ) -> str | None:
        nt = str(node.get("node_type") or "").strip().lower()
        node_num = str(node.get("node_number") or node.get("number") or "").strip()
        label = str(node.get("label") or node.get("heading") or "").strip()

        def _ancestor_by_type(target_type: str) -> dict[str, Any] | None:
            cur_pid = node.get("parent_id")
            depth = 0
            while cur_pid is not None and depth < 6:
                parent = nodes_by_id.get(int(cur_pid))
                if parent is None:
                    break
                if str(parent.get("node_type") or "").strip().lower() == target_type:
                    return parent
                cur_pid = parent.get("parent_id")
                depth += 1
            return None

        base: str | None = None
        if nt == "pasal" and node_num:
            base = f"Pasal {node_num}"
        elif nt == "ayat" and node_num:
            parent_p = _ancestor_by_type("pasal")
            if parent_p and parent_p.get("node_number"):
                base = f"Pasal {str(parent_p['node_number']).strip()} ayat ({node_num})"
            else:
                base = label or f"Ayat ({node_num})"
        elif nt == "angka" and node_num:
            parent_p = _ancestor_by_type("pasal")
            if parent_p and parent_p.get("node_number"):
                base = f"Pasal {str(parent_p['node_number']).strip()} angka {node_num}"
            else:
                base = label or f"Angka {node_num}"
        elif nt == "huruf" and node_num:
            parent_p = _ancestor_by_type("pasal")
            parent_a = _ancestor_by_type("ayat")
            if parent_p and parent_p.get("node_number"):
                p_str = f"Pasal {str(parent_p['node_number']).strip()}"
                if parent_a and parent_a.get("node_number"):
                    base = f"{p_str} ayat ({str(parent_a['node_number']).strip()}) huruf {node_num}"
                else:
                    base = f"{p_str} huruf {node_num}"
            else:
                base = label or f"Huruf {node_num}"
        elif nt == "penjelasan_pasal" and node_num:
            base = f"Penjelasan Pasal {node_num}"
        else:
            base = label or node_num or None

        if matched_alnum:
            tag = f"Pasal {matched_alnum}"
            if base and tag.casefold() not in base.casefold():
                return f"{base} ({tag})"
            return base or tag
        return base

    def _hydrate_ancestors(
        self, work_id: int, nodes: list[dict[str, Any]], nodes_by_id: dict[int, dict[str, Any]]
    ) -> None:
        del_clause = "AND COALESCE(is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        for _ in range(4):
            missing_pids = sorted({
                int(n["parent_id"])
                for n in list(nodes_by_id.values()) + nodes
                if n.get("parent_id") is not None and int(n["parent_id"]) not in nodes_by_id
            })
            if not missing_pids:
                break
            ph = ",".join("?" for _ in missing_pids)
            rows = self._conn.execute(
                f"SELECT * FROM document_nodes WHERE work_id = ? AND id IN ({ph}) {del_clause}",
                [work_id, *missing_pids],
            ).fetchall()
            if not rows:
                break
            for r in rows:
                d = self._row_to_dict(r)
                nodes_by_id[int(d["id"])] = d

    def _within_law_search(
        self,
        work: dict[str, Any],
        topic_query: str,
        *,
        limit: int,
        pasal_hint: str | None = None,
        match_source: str = "within_law",
    ) -> list[SearchHit]:
        work_id = int(work["id"])
        expanded_q, _, token_equiv = expand_legal_synonyms(topic_query)
        orig_tokens = _content_tokens(topic_query)
        all_tokens = _content_tokens(expanded_q)
        alnum_tokens = list(
            dict.fromkeys(m.group(1).upper() for m in _ALNUM_ARTICLE_TOKEN_RE.finditer(topic_query))
        )
        if pasal_hint is None and alnum_tokens:
            pasal_hint = alnum_tokens[0]
        if not all_tokens and not pasal_hint and not alnum_tokens:
            return []

        candidates_by_id: dict[int, tuple[float, dict[str, Any], str | None]] = {}
        nodes_by_id: dict[int, dict[str, Any]] = {}
        del_clause = "AND COALESCE(n.is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        ord_col = self._node_order_col

        # 1. Scoped FTS5 search filtered by work_id directly so common terms in large
        #    corpora never get starved out by a global top-K cutoff.
        if self._nodes_fts_table and all_tokens:
            fts_tbl = self._nodes_fts_table
            jcol = self._nodes_fts_join_col
            fts_and_q = " AND ".join(f'"{t}"' for t in orig_tokens[:8] if re.fullmatch(r"[a-z0-9]+", t))
            fts_or_q = self._build_fts_or_query(all_tokens)
            has_fts_wid = "work_id" in self._nodes_fts_cols

            def _run_scoped_fts(match_expr: str, lim: int) -> list[sqlite3.Row]:
                if not match_expr:
                    return []
                if has_fts_wid:
                    return self._conn.execute(
                        f"""
                        SELECT n.*, f.rank AS rank
                        FROM (
                            SELECT {jcol} AS node_id, rank
                            FROM {fts_tbl}
                            WHERE {fts_tbl} MATCH ?
                              AND work_id = ?
                            ORDER BY rank ASC
                            LIMIT ?
                        ) f
                        JOIN document_nodes n ON n.id = f.node_id
                        WHERE n.work_id = ?
                          {del_clause}
                        ORDER BY f.rank ASC
                        LIMIT ?
                        """,
                        (match_expr, work_id, lim, work_id, lim),
                    ).fetchall()
                return self._conn.execute(
                    f"""
                    SELECT n.*, f.rank AS rank
                    FROM {fts_tbl} f
                    JOIN document_nodes n ON n.id = f.{jcol}
                    WHERE {fts_tbl} MATCH ?
                      AND n.work_id = ?
                      {del_clause}
                    ORDER BY f.rank ASC
                    LIMIT ?
                    """,
                    (match_expr, work_id, lim),
                ).fetchall()

            fts_rows = _run_scoped_fts(fts_and_q, max(limit * 4, 40)) if fts_and_q else []
            if len(fts_rows) < max(limit * 2, 20) and fts_or_q and fts_or_q != fts_and_q:
                seen_fts = {int(r["id"]) for r in fts_rows}
                for r in _run_scoped_fts(fts_or_q, max(limit * 5, 60)):
                    if int(r["id"]) not in seen_fts:
                        fts_rows.append(r)
                        seen_fts.add(int(r["id"]))

            for r in fts_rows:
                d = self._row_to_dict(r)
                nid = int(d["id"])
                nodes_by_id[nid] = d
                bm25_score = max(0.05, -float(d.get("rank") or 0.0))
                candidates_by_id[nid] = (bm25_score, d, None)

        # 2. Direct node scan fallback when FTS returned 0 hits OR when querying an
        #    alphanumeric/explicit article token (e.g. "60B" / "Pasal 60B") so inserted
        #    articles embedded inside amending clauses like Pasal I angka 13 are found
        #    reliably on the first call.
        need_direct_scan = (not candidates_by_id) or bool(alnum_tokens) or bool(pasal_hint)
        if need_direct_scan:
            rows = self._conn.execute(
                f"""
                SELECT * FROM document_nodes n
                WHERE n.work_id = ? {del_clause}
                ORDER BY {ord_col} ASC, id ASC
                LIMIT 5000
                """,
                (work_id,),
            ).fetchall()
            article_targets = list(
                dict.fromkeys(([pasal_hint] if pasal_hint else []) + alnum_tokens)
            )
            for r in rows:
                d = self._row_to_dict(r)
                nid = int(d["id"])
                nodes_by_id[nid] = d
                nt = str(d.get("node_type") or "").strip().lower()
                node_num = str(d.get("node_number") or "").strip().upper()
                label_text = str(d.get("label") or "")
                body_text = str(d.get("content_text") or "")
                hay = f"{label_text}\n{body_text}"
                hay_low = hay.casefold()

                direct_score = 0.0
                matched_alnum: str | None = None

                # Exact top-level Pasal node match
                if pasal_hint and nt == "pasal" and node_num == pasal_hint.upper():
                    direct_score = max(direct_score, 120.0)

                # Alphanumeric / explicit article regex & embedded definition match
                for tok in article_targets:
                    def_s = self._embedded_pasal_def_score(hay, tok)
                    if def_s > 0.0:
                        direct_score = max(direct_score, def_s)
                        if tok in alnum_tokens:
                            matched_alnum = tok

                # Keyword substring fallback when FTS returned 0 hits
                if not candidates_by_id and all_tokens:
                    kw_hits = sum(1 for t in all_tokens if t in hay_low)
                    if kw_hits > 0:
                        direct_score = max(direct_score, float(kw_hits) * 2.0)

                if direct_score > 0.0:
                    prev = candidates_by_id.get(nid)
                    if prev is None:
                        candidates_by_id[nid] = (direct_score, d, matched_alnum)
                    else:
                        candidates_by_id[nid] = (
                            prev[0] + direct_score,
                            d,
                            matched_alnum or prev[2],
                        )

        if not candidates_by_id:
            return []

        # Hydrate parent chain so ayat/angka/huruf hits display full Pasal citations
        cand_nodes = [entry[1] for entry in candidates_by_id.values()]
        self._hydrate_ancestors(work_id, cand_nodes, nodes_by_id)

        highlight_terms = (
            [f"Pasal {t}" for t in alnum_tokens]
            + alnum_tokens
            + ([f"Pasal {pasal_hint}"] if pasal_hint else [])
            + all_tokens
        )

        scored: list[SearchHit] = []
        for nid, (base_score, node, matched_alnum) in candidates_by_id.items():
            nt = str(node.get("node_type") or "").strip().lower()
            node_num = str(node.get("node_number") or "").strip() or None
            text = str(node.get("content_text") or "")
            label = str(node.get("label") or "")
            hay_tokens = set(_tokenize_words(f"{label} {text}"))
            cov = self._token_coverage(orig_tokens, token_equiv, hay_tokens)

            exact_article_match = bool(
                matched_alnum
                or (pasal_hint and nt == "pasal" and node_num and node_num.upper() == pasal_hint.upper())
                or (pasal_hint and self._embedded_pasal_def_score(f"{label}\n{text}", pasal_hint) >= 25.0)
            )
            if orig_tokens and cov < 0.34 and not exact_article_match:
                continue

            type_w = _WITHIN_LAW_NODE_TYPE_WEIGHTS.get(nt, 1.0)
            score = base_score * (1.0 + cov) * type_w
            if pasal_hint and nt == "pasal" and node_num and node_num.upper() == pasal_hint.upper():
                score += 60.0
            elif matched_alnum and nt in ("angka", "pasal", "huruf", "ayat"):
                # Prefer specific angka over outer Pasal container when both contain the token
                if nt == "angka":
                    score += 15.0

            pasal_label = self._format_within_law_pasal_label(
                node, nodes_by_id, matched_alnum=matched_alnum
            )
            scored.append(
                SearchHit(
                    law_id=work_id,
                    citation=format_work_citation(work),
                    title=str(work.get("title") or ""),
                    regulation_type=self._work_reg_type(work),
                    year=int(work["year"]) if work.get("year") is not None else None,
                    number=str(work["number"]) if work.get("number") is not None else None,
                    status=self._work_status(work),
                    status_certain=self._work_status_certain(work),
                    frbr_uri=work.get("frbr_uri"),
                    node_id=nid,
                    node_type=nt or None,
                    pasal=pasal_label,
                    snippet=make_bounded_snippet(text or label, highlight_terms, SNIPPET_MAX_CHARS),
                    score=round(score, 4),
                    match_source=match_source,
                    has_consolidation=work_id in self._consolidated_work_ids,
                )
            )

        scored.sort(key=lambda h: (-h.score, h.node_id or 0))
        return scored[:limit]

    @staticmethod
    def _token_coverage(
        orig_tokens: list[str],
        token_equiv: dict[str, set[str]],
        haystack_tokens: set[str],
    ) -> float:
        if not orig_tokens:
            return 1.0
        matched = 0
        for tok in orig_tokens:
            equivs = token_equiv.get(tok, {tok})
            if any(
                (eq in haystack_tokens)
                or any(ht.startswith(eq) and len(eq) >= 4 for ht in haystack_tokens)
                for eq in equivs
            ):
                matched += 1
        return matched / len(orig_tokens)

    def _make_work_hit(
        self,
        work: dict[str, Any],
        *,
        score: float,
        match_source: str,
        node: dict[str, Any] | None = None,
        highlight_terms: list[str] | None = None,
    ) -> SearchHit:
        work_id = int(work["id"])
        num_col = "node_number" if "node_number" in self._node_cols else "number"
        node_id: int | None = None
        node_type: str | None = None
        pasal_str: str | None = None
        raw_snippet_text = str(work.get("about") or work.get("title") or "")
        if node is not None:
            node_id = int(node["id"])
            node_type = str(node.get("node_type") or "")
            node_num = node.get("_parent_pasal") or node.get(num_col)
            if node_type.lower() == "pasal" and node_num:
                pasal_str = f"Pasal {node_num}"
            elif node_type.lower() == "ayat" and node.get("_parent_pasal"):
                pasal_str = f"Pasal {node['_parent_pasal']} ayat ({node.get(num_col)})"
            elif node.get("label"):
                pasal_str = str(node["label"])
            raw_snippet_text = str(node.get("content_text") or node.get("label") or raw_snippet_text)
        return SearchHit(
            law_id=work_id,
            citation=format_work_citation(work),
            title=str(work.get("title") or ""),
            regulation_type=self._work_reg_type(work),
            year=int(work["year"]) if work.get("year") is not None else None,
            number=str(work["number"]) if work.get("number") is not None else None,
            status=self._work_status(work),
            status_certain=self._work_status_certain(work),
            frbr_uri=work.get("frbr_uri"),
            node_id=node_id,
            node_type=node_type,
            pasal=pasal_str,
            snippet=make_bounded_snippet(raw_snippet_text, highlight_terms, SNIPPET_MAX_CHARS),
            score=round(score, 4),
            match_source=match_source,
            has_consolidation=work_id in self._consolidated_work_ids,
        )

    def search(
        self,
        query: str,
        *,
        law_id: int | None = None,
        regulation_types: list[str] | None = None,
        year: int | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        status: list[str] | None = None,
        limit: int = 10,
    ) -> SearchResultBundle:
        norm_query = normalize_indonesian_query(query)
        safe_limit = max(1, min(int(limit or 10), 20))
        reg_filter = _normalize_reg_type_filter(regulation_types)
        status_filter = {s.strip().lower() for s in status if s and s.strip()} if status else None

        if not norm_query:
            return SearchResultBundle(hits=[], total=0, match_mode="empty", zero_result_reason="empty_query")

        # 1. Explicit within-law search
        if law_id is not None:
            work = self._fetch_work(int(law_id))
            if work is None:
                return SearchResultBundle(
                    hits=[], total=0, match_mode="within_law", zero_result_reason="law_not_found"
                )
            pasal_m = _PASAL_PREFIX_RE.search(norm_query)
            pasal_hint = pasal_m.group(1).upper() if pasal_m else None
            hits = self._within_law_search(
                work, norm_query, limit=safe_limit, pasal_hint=pasal_hint, match_source="within_law"
            )
            return SearchResultBundle(
                hits=hits,
                total=len(hits),
                match_mode="within_law",
                zero_result_reason=None if hits else "no_matching_provisions",
            )

        # 2. Citation fast-path & hybrid "<citation> + <topic>" auto-scoping
        parsed = parse_citation_query(norm_query)
        if parsed is not None:
            matched_works = self._resolve_citation_works(parsed)
            filtered_works = [
                w
                for w in matched_works
                if self._passes_filters(
                    w,
                    reg_types=reg_filter,
                    year=year,
                    year_from=year_from,
                    year_to=year_to,
                    statuses=status_filter,
                )
            ]
            has_topic = bool(parsed.topic_remainder and _content_tokens(parsed.topic_remainder))

            if filtered_works and has_topic:
                # Hybrid <citation> + <topic> auto-scoping!
                primary = filtered_works[0]
                hits = self._within_law_search(
                    primary,
                    parsed.topic_remainder,
                    limit=safe_limit,
                    pasal_hint=parsed.pasal,
                    match_source="auto_scoped",
                )
                if not hits and parsed.pasal:
                    node = self._find_pasal_node(int(primary["id"]), parsed.pasal, parsed.ayat)
                    hits = [
                        self._make_work_hit(
                            primary,
                            score=900.0,
                            match_source="auto_scoped",
                            node=node,
                            highlight_terms=_content_tokens(parsed.topic_remainder),
                        )
                    ]
                return SearchResultBundle(
                    hits=hits,
                    total=len(hits),
                    match_mode="hybrid_auto_scoped",
                    auto_scoped_law={
                        "law_id": int(primary["id"]),
                        "citation": format_work_citation(primary),
                        "title": primary.get("title"),
                    },
                    zero_result_reason=None if hits else "no_matching_provisions",
                )

            if filtered_works and not has_topic:
                hits = []
                for idx, w in enumerate(filtered_works[:safe_limit]):
                    node = (
                        self._find_pasal_node(int(w["id"]), parsed.pasal, parsed.ayat)
                        if parsed.pasal
                        else None
                    )
                    hits.append(
                        self._make_work_hit(
                            w,
                            score=1000.0 - idx,
                            match_source="citation",
                            node=node,
                            highlight_terms=[parsed.pasal] if parsed.pasal else None,
                        )
                    )
                return SearchResultBundle(
                    hits=hits, total=len(hits), match_mode="citation_fast_path"
                )

            # Pure citation missed -> honest empty! Never pollute with unrelated FTS noise.
            if not has_topic:
                return SearchResultBundle(
                    hits=[],
                    total=0,
                    match_mode="citation_miss",
                    zero_result_reason="citation_not_found",
                )

        # 2b. Out-of-scope numbered citation guard (Permen/PMK/Perda/Pergub/POJK/PBI):
        # never fall through to noisy keyword OR search on numbers/years for instruments
        # intentionally excluded from the national retrieval snapshot.
        if re.search(
            r"\b(?:peraturan\s+menteri(?:\s+[a-z][a-z\s-]{0,40})?|permen[a-z]*|pmk|"
            r"peraturan\s+daerah|perda|pergub|perbup|perwali|pojk|pbi)\b"
            r"[\s.,]*(?:nomor|no\.?)?\s*\d+[a-z0-9/.\-]*\s*(?:tahun|/)\s*(?:19|20)\d{2}\b",
            norm_query,
            flags=re.IGNORECASE,
        ):
            return SearchResultBundle(
                hits=[],
                total=0,
                match_mode="out_of_scope_citation",
                zero_result_reason="corpus_gap",
            )

        # 3. Exact approved alias fast-path (only when entire query is a clean alias)
        alias_works = [
            w
            for w in self._resolve_alias_works(norm_query)
            if self._passes_filters(
                w,
                reg_types=reg_filter,
                year=year,
                year_from=year_from,
                year_to=year_to,
                statuses=status_filter,
            )
        ]

        # 4. Synonym expansion + FTS5 BM25 retrieval across works_fts & document_nodes_fts
        expanded_q, added_syns, token_equiv = expand_legal_synonyms(norm_query)
        orig_tokens = _content_tokens(norm_query)
        all_tokens = _content_tokens(expanded_q)
        fts_and_q = " AND ".join(f'"{t}"' for t in orig_tokens[:8]) if orig_tokens else ""
        fts_q = self._build_fts_or_query(all_tokens)

        # Also check if any synonym expansion itself is a statute citation (e.g. "cipta kerja" -> "uu 6/2023")
        syn_citation_works: list[dict[str, Any]] = []
        for syn in added_syns:
            sp = parse_citation_query(syn)
            if sp is not None:
                for w in self._resolve_citation_works(sp):
                    if self._passes_filters(
                        w,
                        reg_types=reg_filter,
                        year=year,
                        year_from=year_from,
                        year_to=year_to,
                        statuses=status_filter,
                    ):
                        syn_citation_works.append(w)

        work_scores: dict[int, float] = {}
        work_best_node: dict[int, dict[str, Any]] = {}
        work_cache: dict[int, dict[str, Any]] = {}
        work_haystack_tokens: dict[int, set[str]] = {}

        def _ensure_work(wid: int) -> dict[str, Any] | None:
            if wid not in work_cache:
                w = self._fetch_work(wid)
                if w is None:
                    return None
                if not self._passes_filters(
                    w,
                    reg_types=reg_filter,
                    year=year,
                    year_from=year_from,
                    year_to=year_to,
                    statuses=status_filter,
                ):
                    return None
                work_cache[wid] = w
            return work_cache[wid]

        for idx, aw in enumerate(alias_works):
            wid = int(aw["id"])
            work_cache[wid] = aw
            work_scores[wid] = max(work_scores.get(wid, 0.0), 80.0 - idx * 2.0)
            work_haystack_tokens.setdefault(wid, set()).update(orig_tokens)

        for idx, sw in enumerate(syn_citation_works):
            wid = int(sw["id"])
            work_cache[wid] = sw
            work_scores[wid] = max(work_scores.get(wid, 0.0), 45.0 - idx * 2.0)
            work_haystack_tokens.setdefault(wid, set()).update(orig_tokens)

        # 4a. works_fts pass (title / about / aliases)
        if fts_q and "works_fts" in self._tables:
            w_title_col = "title_id" if "title_id" in self._works_fts_cols else "title"
            w_about_col = "tentang" if "tentang" in self._works_fts_cols else "about"
            w_alias_col = "alias_text" if "alias_text" in self._works_fts_cols else "aliases"
            w_rows = self._conn.execute(
                f"""
                SELECT work_id, bm25(works_fts) AS rank,
                       {w_title_col} AS fts_title,
                       {w_about_col} AS fts_about,
                       {w_alias_col} AS fts_aliases
                FROM works_fts
                WHERE works_fts MATCH ?
                ORDER BY rank ASC
                LIMIT 120
                """,
                (fts_q,),
            ).fetchall()
            for r in w_rows:
                wid = int(r["work_id"])
                w = _ensure_work(wid)
                if w is None:
                    continue
                bm25_val = max(0.05, -float(r["rank"] or 0.0))
                hay = f"{r['fts_title'] or ''} {r['fts_about'] or ''} {r['fts_aliases'] or ''}"
                toks = set(_tokenize_words(hay))
                work_haystack_tokens.setdefault(wid, set()).update(toks)
                # Exact subject title bonus (#741/#745)
                about_low = str(w.get("about") or "").strip().casefold()
                title_low = str(w.get("title") or "").strip().casefold()
                q_low = norm_query.casefold()
                subject_bonus = 0.0
                if about_low == q_low or (q_low in about_low and len(about_low) <= len(q_low) + 25):
                    subject_bonus = 25.0
                elif q_low in title_low:
                    subject_bonus = 12.0
                work_scores[wid] = work_scores.get(wid, 0.0) + bm25_val * 3.0 + subject_bonus

        # 4b. nodes_fts / document_nodes_fts pass (body content)
        # Run FTS5 MATCH + ORDER BY rank LIMIT inside a subquery FIRST so SQLite never
        # joins hundreds of thousands of rows before sorting; prefer fast AND query first.
        del_clause = "AND COALESCE(n.is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        if (fts_and_q or fts_q) and self._nodes_fts_table:
            fts_tbl = self._nodes_fts_table
            jcol = self._nodes_fts_join_col

            def _query_nodes_fts(match_expr: str, lim: int) -> list[sqlite3.Row]:
                return self._conn.execute(
                    f"""
                    SELECT n.*, f.rank AS rank
                    FROM (
                        SELECT {jcol} AS node_id, rank
                        FROM {fts_tbl}
                        WHERE {fts_tbl} MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                    ) f
                    JOIN document_nodes n ON n.id = f.node_id
                    WHERE 1=1 {del_clause}
                    ORDER BY f.rank ASC
                    """,
                    (match_expr, lim),
                ).fetchall()

            n_rows = _query_nodes_fts(fts_and_q, 200) if fts_and_q else []
            if len(n_rows) < 20 and fts_q and fts_q != fts_and_q:
                seen_nids = {int(r["id"]) for r in n_rows}
                for r in _query_nodes_fts(fts_q, 150):
                    if int(r["id"]) not in seen_nids:
                        n_rows.append(r)
                        seen_nids.add(int(r["id"]))
            for r in n_rows:
                wid = int(r["work_id"])
                w = _ensure_work(wid)
                if w is None:
                    continue
                d = self._row_to_dict(r)
                bm25_val = max(0.05, -float(d.get("rank") or 0.0))
                toks = set(_tokenize_words(f"{d.get('label') or ''} {d.get('content_text') or ''}"))
                work_haystack_tokens.setdefault(wid, set()).update(toks)
                if wid not in work_best_node:
                    work_best_node[wid] = d
                work_scores[wid] = work_scores.get(wid, 0.0) + bm25_val * 1.6

        # 4c. Fallback LIKE scan if FTS tables are absent
        if not work_scores and ("works_fts" not in self._tables or not self._nodes_fts_table):
            rows = self._conn.execute("SELECT * FROM works LIMIT 500").fetchall()
            for r in rows:
                w = self._row_to_dict(r)
                if not self._passes_filters(
                    w,
                    reg_types=reg_filter,
                    year=year,
                    year_from=year_from,
                    year_to=year_to,
                    statuses=status_filter,
                ):
                    continue
                hay = f"{w.get('title') or ''} {w.get('about') or ''}".casefold()
                toks = set(_tokenize_words(hay))
                cov = self._token_coverage(orig_tokens, token_equiv, toks)
                if cov >= 0.5:
                    wid = int(w["id"])
                    work_cache[wid] = w
                    work_haystack_tokens[wid] = toks
                    work_scores[wid] = cov * 10.0

        # 5. Coverage floor + Authority & Status ranking
        ranked_hits: list[SearchHit] = []
        min_cov = 0.70 if len(orig_tokens) >= 2 else 1.0
        for wid, raw_score in work_scores.items():
            w = work_cache[wid]
            # Combine work title/about tokens with matched node tokens
            w_toks = set(_tokenize_words(f"{w.get('title') or ''} {w.get('about') or ''}"))
            combined_toks = w_toks | work_haystack_tokens.get(wid, set())
            cov = self._token_coverage(orig_tokens, token_equiv, combined_toks)
            if orig_tokens and cov < min_cov:
                continue

            auth_w = AUTHORITY_WEIGHTS.get(self._work_reg_type(w), 0.95)
            stat_w = STATUS_WEIGHTS.get(self._work_status(w), 1.0)
            year_val = int(w.get("year") or 1945)
            recency_bonus = 1.0 + max(0.0, min(0.15, (year_val - 1945) / 600.0))
            final_score = raw_score * (0.5 + cov) * auth_w * stat_w * recency_bonus

            source_tag = "alias" if any(int(aw["id"]) == wid for aw in alias_works) else "fts"
            ranked_hits.append(
                self._make_work_hit(
                    w,
                    score=final_score,
                    match_source=source_tag,
                    node=work_best_node.get(wid),
                    highlight_terms=all_tokens,
                )
            )

        ranked_hits.sort(key=lambda h: (-h.score, -(h.year or 0), h.law_id))
        top_hits = ranked_hits[:safe_limit]
        return SearchResultBundle(
            hits=top_hits,
            total=len(ranked_hits),
            match_mode="fts",
            expanded_synonyms=added_syns,
            zero_result_reason=None if top_hits else "no_relevant_matches",
        )
