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

import contextlib
import math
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
    "bpjs": ("badan penyelenggara jaminan sosial",),
    # Defamation / ITE / Criminal
    "pencemaran nama baik": ("penghinaan", "menyerang kehormatan"),
    "penghinaan": ("pencemaran nama baik", "menyerang kehormatan"),
    "kdrt": ("kekerasan dalam rumah tangga",),
    "tpks": ("tindak pidana kekerasan seksual",),
    "tppu": ("tindak pidana pencucian uang",),
    "tipikor": ("tindak pidana korupsi",),
    "narkoba": ("narkotika",),
    "narkotika": ("narkoba",),
    "miras": ("minuman beralkohol",),
    "kuhp": ("kitab undang-undang hukum pidana",),
    "kuhpidana": ("kitab undang-undang hukum pidana",),
    "kuhap": ("kitab undang-undang hukum acara pidana",),
    "kuh perdata": ("kitab undang-undang hukum perdata",),
    "kuhper": ("kitab undang-undang hukum perdata",),
    "kuhperdata": ("kitab undang-undang hukum perdata",),
    "kuhd": ("kitab undang-undang hukum dagang",),
    # Data protection & spelling variants
    "data pribadi": ("pelindungan data pribadi", "perlindungan data pribadi"),
    "perlindungan": ("pelindungan",),
    "pelindungan": ("perlindungan",),
    # Corporate / Tax / Agrarian / Administrative / Finance
    "umkm": ("usaha mikro kecil dan menengah",),
    "bphtb": ("bea perolehan hak atas tanah dan bangunan",),
    "npwp": ("nomor pokok wajib pajak",),
    "pkpu": ("penundaan kewajiban pembayaran utang",),
    "rups": ("rapat umum pemegang saham",),
    "ptun": ("peradilan tata usaha negara",),
    "uupa": ("peraturan dasar pokok-pokok agraria", "pokok-pokok agraria"),
    # Omnibus & major statutes
    "cipta kerja": ("uu 6/2023", "perppu 2/2022", "uu 11/2020"),
    "p2sk": ("pengembangan dan penguatan sektor keuangan",),
    "bumn": ("badan usaha milik negara",),
    "bumd": ("badan usaha milik daerah",),
    "imb": ("persetujuan bangunan gedung",),
    "izin mendirikan bangunan": ("persetujuan bangunan gedung",),
    "amdal": ("analisis mengenai dampak lingkungan",),
    "ojk": ("otoritas jasa keuangan",),
    "pojk": ("peraturan otoritas jasa keuangan",),
    "seojk": ("surat edaran otoritas jasa keuangan",),
    "ppat": ("pejabat pembuat akta tanah",),
    "darah tinggi": ("hipertensi",),
    "kencing manis": ("diabetes melitus",),
    "penyakit gula": ("diabetes melitus",),
    "sakit jiwa": ("gangguan jiwa", "kesehatan jiwa"),
    "apar": ("alat pemadam api ringan",),
    "tnkb": ("tanda nomor kendaraan bermotor",),
    "nrkb": ("nomor registrasi kendaraan bermotor",),
    # General legislative drafting qualifiers (union-not-replace)
    "hari kalender": ("hari",),
    "paling singkat": ("minimal", "sekurang-kurangnya"),
    "minimal": ("paling singkat", "sekurang-kurangnya"),
    "sekurang-kurangnya": ("paling singkat", "minimal"),
    "paling lama": ("jangka waktu", "batas waktu", "paling lambat"),
    "jangka waktu": ("paling lama", "paling singkat", "batas waktu", "paling lambat"),
    "batas waktu": ("jangka waktu", "paling lama", "paling lambat"),
}

# Explicit bidirectional historical EYD / Soewandi orthographic pairs
_EYD_EXPLICIT_PAIRS: dict[str, tuple[str, ...]] = {
    "panitia": ("panitya",),
    "panitya": ("panitia",),
    "perubahan": ("perobahan",),
    "perobahan": ("perubahan",),
    "kualifikasi": ("kwalifikasi",),
    "kwalifikasi": ("kualifikasi",),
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

# Force-status multipliers aligned with live Typesense _STATUS_MULTIPLIER
STATUS_WEIGHTS: dict[str, float] = {
    "berlaku": 1.00,
    "diubah": 0.92,
    "sebagian_dicabut": 0.80,
    "tidak_berlaku": 0.30,
    "dicabut": 0.30,
}

_PRIMARY_SUBJECT_STATUTE_TYPES: frozenset[str] = frozenset({"UU", "PERPPU", "UUDRT"})
_SECONDARY_SUBJECT_STATUTE_TYPES: frozenset[str] = frozenset({"PP", "PERPRES", "PENPRES", "TAP_MPR"})
_INACTIVE_STATUSES: frozenset[str] = frozenset({"dicabut", "tidak_berlaku"})
_DERIVATIVE_SUBJECT_PREFIXES: frozenset[str] = frozenset({
    "perubahan", "perobahan", "pencabutan", "penetapan", "pengesahan",
})

_NON_SUBSTANTIVE_TOKENS: frozenset[str] = frozenset({
    "yang", "dan", "atau", "di", "ke", "dari", "pada", "dalam", "untuk", "dengan",
    "oleh", "tentang", "nomor", "no", "tahun", "pasal", "ayat", "bab", "huruf",
    "angka", "peraturan", "undang", "pemerintah", "menteri", "presiden", "daerah",
    "republik", "indonesia", "atas", "mengenai", "sebagai", "terhadap", "adalah",
    "tidak", "dapat", "harus", "wajib", "bagi", "serta", "antara", "lain", "bahwa",
    "tanpa", "secara",
    "januari", "februari", "pebruari", "maret", "april",
    "mei", "juni", "juli", "agustus", "september", "oktober", "november", "nopember",
    "desember",
})

# Generic Indonesian legislative framing boilerplate nouns excluded from
# substantive token-coverage denominators when >= 2 domain-specific tokens remain.
_BOILERPLATE_FRAMING_TOKENS: frozenset[str] = frozenset({
    "penyelenggaraan",
    "pengelolaan",
    "perizinan",
    "pengaturan",
    "registrasi",
    "pelaksanaan",
    "pembentukan",
    "perubahan",
    "ketentuan",
    "nasional",
    "regional",
    "tata",
    "cara",
    "pedoman",
    "standar",
})

_SUBJECT_STOPWORDS: frozenset[str] = frozenset({
    "peraturan", "nomor", "no", "tahun", "tentang", "pasal", "ayat", "dan",
    "tanggal", "republik", "indonesia", "atas", "di", "yang", "dari",
})

_FIRST_TENTANG_RE = re.compile(r"\btentang\b(.*)$", re.IGNORECASE | re.DOTALL)
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_QUOTED_OR_RE = re.compile(r'"\s+OR\s+"')

_SUBSTANTIVE_BODY_NODE_TYPES: frozenset[str] = frozenset({
    "pasal", "ayat", "huruf", "angka", "butir", "penjelasan_pasal", "penjelasan_ayat", "amar",
})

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
    "tersebut", "bisa", "sudah", "sampai", "secara", "artinya", "harusnya",
    "sehingga", "namun", "apabila", "jika", "maka",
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
    "penjelasan_ayat": 1.12,
    "amar": 1.20,
    "pertimbangan": 1.10,
    "dissent": 1.05,
    "lampiran": 0.85,
    "penjelasan_umum": 0.85,
    "penjelasan": 0.85,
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


def extract_quoted_phrases(raw_query: str) -> tuple[list[str], bool, str]:
    """Extract double-quoted phrases from ``raw_query`` before quote stripping.

    Returns ``(phrases, is_disjunctive_or, unquoted_remainder)``.
    """
    if not raw_query or '"' not in raw_query:
        return ([], False, normalize_indonesian_query(raw_query))
    raw = str(raw_query)
    phrases: list[str] = []
    for m in _QUOTED_PHRASE_RE.finditer(raw):
        cleaned = re.sub(r"\s+", " ", m.group(1)).strip()
        if cleaned and _tokenize_words(cleaned) and cleaned not in phrases:
            phrases.append(cleaned)
    if not phrases:
        return ([], False, normalize_indonesian_query(raw))
    is_or = len(phrases) >= 2 and bool(_QUOTED_OR_RE.search(raw))
    remainder_raw = _QUOTED_PHRASE_RE.sub(" ", raw)
    remainder = normalize_indonesian_query(remainder_raw)
    return (phrases, is_or, remainder)


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def _content_tokens(text: str) -> list[str]:
    raw = _tokenize_words(text)
    filtered = [t for t in raw if len(t) >= 2 and t not in _STOPWORDS]
    return list(dict.fromkeys(filtered or raw))


def eyd_orthographic_variants(token: str) -> set[str]:
    """Generate bounded Indonesian EYD <-> Soewandi/Van Ophuijsen orthographic variants.

    Strictly union-not-replace: always includes the original token and adds
    clean historical equivalents (`panitia<->panitya`, `perubahan<->perobahan`,
    `oe<->u`, `dj<->j`, `tj<->c`) for pre-1972 legislation matching.
    """
    t = token.strip().casefold()
    if not t:
        return set()
    variants: set[str] = {t}
    if t in _EYD_EXPLICIT_PAIRS:
        variants.update(_EYD_EXPLICIT_PAIRS[t])
    if len(t) < 4 or not t.isalpha():
        return variants

    # Old -> Modern (always exact)
    modern = t
    if "oe" in modern:
        v = modern.replace("oe", "u")
        variants.add(v)
        modern = v
    if "dj" in modern:
        v = modern.replace("dj", "j")
        variants.add(v)
        modern = v
    if "tj" in modern:
        v = modern.replace("tj", "c")
        variants.add(v)
        modern = v
    if modern != t:
        variants.add(modern)

    # Modern -> Old (bounded, realistic single/combined substitutions)
    old_candidates: list[str] = []
    if "j" in t and "dj" not in t:
        old_candidates.append(t.replace("j", "dj"))
    if "c" in t and "tj" not in t and "ch" not in t:
        old_candidates.append(t.replace("c", "tj"))
    if "u" in t and "oe" not in t and t.count("u") <= 2:
        old_candidates.append(t.replace("u", "oe"))
    if t.endswith("tia"):
        old_candidates.append(t[:-3] + "tya")
    elif t.endswith("tya"):
        old_candidates.append(t[:-3] + "tia")

    # Combined modern -> old when multiple rules apply (e.g. "cukai" -> "tjukai", "putusan" -> "poetoesan")
    if len(old_candidates) >= 2:
        comb = t
        if "j" in comb and "dj" not in comb:
            comb = comb.replace("j", "dj")
        if "c" in comb and "tj" not in comb and "ch" not in comb:
            comb = comb.replace("c", "tj")
        if "u" in comb and "oe" not in comb and comb.count("u") <= 2:
            comb = comb.replace("u", "oe")
        if comb != t:
            old_candidates.append(comb)

    for cand in old_candidates[:4]:
        if cand != t:
            variants.add(cand)
    return variants


def extract_title_subject(title: str | None) -> str:
    """Extract normalized subject text after the first ``tentang`` in ``title``."""
    if not title:
        return ""
    m = _FIRST_TENTANG_RE.search(str(title))
    if not m:
        return ""
    subj = re.sub(r"\s+", " ", m.group(1)).strip(" \t\r\n\"'“”‘’.:;-")
    return subj


def work_subject_texts(work: dict[str, Any] | None) -> list[str]:
    """Return distinct non-empty subject strings from ``about``/``tentang`` and ``title``."""
    if not work:
        return []
    out: list[str] = []
    about = re.sub(r"\s+", " ", str(work.get("about") or work.get("tentang") or "")).strip(" \t\r\n\"'“”‘’.:;-")
    if about:
        out.append(about)
    title_subj = extract_title_subject(str(work.get("title") or work.get("title_id") or ""))
    if title_subj and title_subj.casefold() not in {s.casefold() for s in out}:
        out.append(title_subj)
    return out


def subject_informative_tokens(text: str | None) -> list[str]:
    """Distinct informative tokens for exact-subject comparison."""
    if not text:
        return []
    out: list[str] = []
    for tok in _tokenize_words(text):
        if len(tok) >= 2 and tok not in _SUBJECT_STOPWORDS and tok not in out:
            out.append(tok)
    return out


def _tokens_match_eyd(tok_a: str, tok_b: str) -> bool:
    if tok_a == tok_b:
        return True
    return bool(eyd_orthographic_variants(tok_a) & eyd_orthographic_variants(tok_b))


def is_exact_subject_match(work: dict[str, Any] | None, query: str) -> bool:
    """True when ``work``'s subject (``about`` or post-``tentang`` title) matches ``query``."""
    if not work or not query:
        return False
    q_norm = normalize_indonesian_query(query).casefold()
    q_toks = subject_informative_tokens(q_norm)
    if not q_toks:
        return False
    for subj in work_subject_texts(work):
        if subj.casefold() == q_norm:
            return True
        s_toks = subject_informative_tokens(subj)
        if not s_toks or len(s_toks) != len(q_toks):
            continue
        if all(any(_tokens_match_eyd(qt, st) for st in s_toks) for qt in q_toks):
            return True
    return False


def is_subject_contained_in_query(
    work: dict[str, Any] | None,
    orig_tokens: list[str],
    token_equiv: dict[str, set[str]],
) -> bool:
    """True when a work's entire non-derivative subject is contained in ``orig_tokens``.

    Enables cross-field queries like ``"Satu Data Indonesia pidana denda"`` or
    ``"Jaminan Kesehatan jangka waktu bulan"`` to identify the governing statute
    whose subject is ``"Satu Data Indonesia"`` / ``"Jaminan Kesehatan"``.
    """
    if not work or not orig_tokens:
        return False
    query_equiv_union: set[str] = set()
    for t in orig_tokens:
        query_equiv_union.update(token_equiv.get(t, {t}))
        query_equiv_union.update(eyd_orthographic_variants(t))
    query_has_deriv = bool(set(orig_tokens) & _DERIVATIVE_SUBJECT_PREFIXES)
    for subj in work_subject_texts(work):
        s_toks = subject_informative_tokens(subj)
        if not s_toks or len(s_toks) > 8:
            continue
        if not query_has_deriv and s_toks[0] in _DERIVATIVE_SUBJECT_PREFIXES:
            continue
        # For single-word subjects (e.g. "Desa"), only treat as subject-contained when
        # the query itself is short (<= 3 tokens) or directly asks about that subject
        if len(s_toks) == 1 and len(orig_tokens) > 3:
            continue
        if all(bool(eyd_orthographic_variants(st) & query_equiv_union) for st in s_toks):
            return True
    return False


def expand_legal_synonyms(query: str) -> tuple[str, list[str], dict[str, set[str]]]:
    """Expand Indonesian legal synonyms and EYD orthographic variants (union-not-replace).

    Returns:
        ``(expanded_query, added_phrases, token_equivalents)`` where
        ``token_equivalents`` maps each original content token to the set of
        equivalent tokens introduced by its matching synonyms / EYD variants
        (used for fair coverage scoring and FTS5 union-within-AND queries).
    """
    norm = normalize_indonesian_query(query)
    low = norm.casefold()
    orig_tokens = _content_tokens(norm)
    added: list[str] = []
    token_equiv: dict[str, set[str]] = {t: {t} for t in orig_tokens}

    for term, expansions in LEGAL_SYNONYMS.items():
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", re.IGNORECASE)
        if not pat.search(low):
            continue
        term_toks = _content_tokens(term)
        for formal in expansions:
            formal_toks = set(_content_tokens(formal))
            # Always wire token equivalence (e.g. "hari kalender" -> "hari" maps
            # "kalender" -> {"kalender", "hari"} even though "hari" is already in low).
            for tt in term_toks:
                token_equiv.setdefault(tt, {tt}).update(formal_toks)
            if formal.casefold() in low:
                continue
            if formal not in added:
                added.append(formal)

    # Historical EYD / Soewandi orthographic variants (union-not-replace)
    for tok in orig_tokens:
        eyd_vars = eyd_orthographic_variants(tok)
        token_equiv.setdefault(tok, {tok}).update(eyd_vars)
        for var in sorted(eyd_vars):
            if var == tok:
                continue
            if var not in low and var not in added:
                added.append(var)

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
    matching_pasals: list[str] = field(default_factory=list)
    snippet: str = ""
    score: float = 0.0
    coverage: float = 1.0
    tokens_matched: int = 0
    tokens_total: int = 0
    match_source: str = "fts"  # "citation" | "alias" | "auto_scoped" | "within_law" | "fts"
    has_consolidation: bool = False
    body_suppressed: bool = False


@dataclass
class SearchResultBundle:
    """Full output of a ``SearchBackend.search()`` call."""

    hits: list[SearchHit] = field(default_factory=list)
    total: int = 0
    match_mode: str = "fts"
    auto_scoped_law: dict[str, Any] | None = None
    expanded_synonyms: list[str] = field(default_factory=list)
    zero_result_reason: str | None = None
    low_confidence: bool = False
    weak_candidates: list[SearchHit] = field(default_factory=list)
    phrase_matched: bool | None = None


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
        offset: int = 0,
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
            with contextlib.suppress(sqlite3.Error):
                c.close()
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
        exclude_reg_types: set[str] | None = None,
        year: int | None,
        year_from: int | None,
        year_to: int | None,
        statuses: set[str] | None,
    ) -> bool:
        rt = self._work_reg_type(work)
        if reg_types is not None and rt not in reg_types:
            return False
        if exclude_reg_types is not None and rt in exclude_reg_types:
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

    def _build_fts_and_query(
        self,
        orig_tokens: list[str],
        token_equiv: dict[str, set[str]] | None = None,
    ) -> str:
        """Build an FTS5 union-within-AND expression preserving EYD/synonym recall."""
        groups: list[str] = []
        for tok in orig_tokens[:8]:
            clean_tok = re.sub(r"[^a-z0-9]", "", tok.casefold())
            if len(clean_tok) < 2:
                continue
            equivs = token_equiv.get(tok, {clean_tok}) if token_equiv else {clean_tok}
            eyd = eyd_orthographic_variants(clean_tok)
            ordered: list[str] = [clean_tok]
            for v in sorted(eyd):
                if v != clean_tok and re.fullmatch(r"[a-z0-9]+", v) and len(v) >= 2 and v not in ordered:
                    ordered.append(v)
            for v in sorted(equivs):
                if re.fullmatch(r"[a-z0-9]+", v) and len(v) >= 2 and v not in ordered:
                    ordered.append(v)
            capped = ordered[:6]
            if len(capped) == 1:
                groups.append(f'"{capped[0]}"')
            else:
                groups.append("(" + " OR ".join(f'"{v}"' for v in capped) + ")")
        return " AND ".join(groups)

    def _build_fts_phrase_query(
        self,
        phrases: list[str],
        *,
        is_or: bool,
        extra_tokens: list[str] | None = None,
    ) -> str:
        phrase_exprs: list[str] = []
        for ph in phrases:
            toks = [re.sub(r"[^a-z0-9]", "", w.casefold()) for w in _tokenize_words(ph)]
            toks = [t for t in toks if t]
            if toks:
                phrase_exprs.append('"' + " ".join(toks) + '"')
        if not phrase_exprs:
            return ""
        if is_or:
            return " OR ".join(phrase_exprs)
        parts = list(phrase_exprs)
        if extra_tokens:
            for t in extra_tokens[:6]:
                ct = re.sub(r"[^a-z0-9]", "", t.casefold())
                if len(ct) >= 2:
                    parts.append(f'"{ct}"')
        return " AND ".join(parts)

    @staticmethod
    def _pasals_from_path(path_str: str | None) -> tuple[list[str], str | None, str | None, str | None]:
        """Parse fallback (pasal_chain, ayat, huruf, angka) from ``path``/``citation_path``."""
        if not path_str:
            return ([], None, None, None)
        s = str(path_str)
        pasals = [
            m.group(1).upper() if re.fullmatch(r"[ivxlcdm]+", m.group(1), re.I) else m.group(1)
            for m in re.finditer(r"(?:^|[./:])pasal[_:](\d+[A-Za-z]{0,2}|[IVXLCDM]+)(?=$|[./:])", s, re.IGNORECASE)
        ]
        ayat_m = re.search(r"(?:^|[./:])ayat[_:](\d+[A-Za-z]?)(?=$|[./:])", s, re.IGNORECASE)
        huruf_m = re.search(r"(?:^|[./:])huruf[_:]([a-z0-9]+)(?=$|[./:])", s, re.IGNORECASE)
        angka_m = re.search(r"(?:^|[./:])angka[_:](\d+[A-Za-z]?)(?=$|[./:])", s, re.IGNORECASE)
        return (
            pasals,
            ayat_m.group(1) if ayat_m else None,
            huruf_m.group(1) if huruf_m else None,
            angka_m.group(1) if angka_m else None,
        )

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

        def _ancestors_by_type(target_type: str) -> list[dict[str, Any]]:
            found: list[dict[str, Any]] = []
            cur_pid = node.get("parent_id")
            depth = 0
            seen_ids: set[int] = set()
            while cur_pid is not None and depth < 8:
                pid_int = int(cur_pid)
                if pid_int in seen_ids:
                    break
                seen_ids.add(pid_int)
                parent = nodes_by_id.get(pid_int)
                if parent is None:
                    break
                if str(parent.get("node_type") or "").strip().lower() == target_type:
                    found.append(parent)
                cur_pid = parent.get("parent_id")
                depth += 1
            return found

        def _ancestor_by_type(target_type: str) -> dict[str, Any] | None:
            ancs = _ancestors_by_type(target_type)
            return ancs[0] if ancs else None

        def _pasal_prefix_from_ancestors() -> str | None:
            anc_pasals = _ancestors_by_type("pasal")
            nums = [
                str(p.get("node_number") or p.get("number") or "").strip()
                for p in reversed(anc_pasals)
                if str(p.get("node_number") or p.get("number") or "").strip()
            ]
            if not nums and node.get("_parent_pasal"):
                nums = [str(node["_parent_pasal"]).strip()]
            if not nums:
                path_pasals, _, _, _ = self._pasals_from_path(
                    node.get("path") or node.get("citation_path")
                )
                nums = path_pasals
            if not nums:
                return None
            if len(nums) >= 2 and nums[0].casefold() != nums[-1].casefold():
                return f"Pasal {nums[0]} > Pasal {nums[-1]}"
            return f"Pasal {nums[-1]}"

        base: str | None = None
        if nt == "pasal" and node_num:
            outer_prefix = _pasal_prefix_from_ancestors()
            if outer_prefix and outer_prefix.casefold() != f"pasal {node_num}".casefold():
                if not outer_prefix.casefold().endswith(f"pasal {node_num}".casefold()):
                    base = f"{outer_prefix} > Pasal {node_num}"
                else:
                    base = outer_prefix
            else:
                base = f"Pasal {node_num}"
        elif nt == "ayat" and node_num:
            p_prefix = _pasal_prefix_from_ancestors()
            base = f"{p_prefix} ayat ({node_num})" if p_prefix else (label or f"Ayat ({node_num})")
        elif nt == "angka" and node_num:
            p_prefix = _pasal_prefix_from_ancestors()
            parent_a = _ancestor_by_type("ayat")
            a_num = str(parent_a.get("node_number") or parent_a.get("number") or "").strip() if parent_a else ""
            if not a_num:
                _, a_num_path, _, _ = self._pasals_from_path(node.get("path") or node.get("citation_path"))
                a_num = a_num_path or ""
            if p_prefix:
                base = f"{p_prefix} ayat ({a_num}) angka {node_num}" if a_num else f"{p_prefix} angka {node_num}"
            else:
                base = label or f"Angka {node_num}"
        elif nt == "huruf" and node_num:
            p_prefix = _pasal_prefix_from_ancestors()
            parent_a = _ancestor_by_type("ayat")
            a_num = str(parent_a.get("node_number") or parent_a.get("number") or "").strip() if parent_a else ""
            if not a_num:
                _, a_num_path, _, _ = self._pasals_from_path(node.get("path") or node.get("citation_path"))
                a_num = a_num_path or ""
            if p_prefix:
                base = f"{p_prefix} ayat ({a_num}) huruf {node_num}" if a_num else f"{p_prefix} huruf {node_num}"
            else:
                base = label or f"Huruf {node_num}"
        elif nt == "butir" and node_num:
            p_prefix = _pasal_prefix_from_ancestors()
            parent_a = _ancestor_by_type("ayat")
            parent_h = _ancestor_by_type("huruf")
            a_num = str(parent_a.get("node_number") or parent_a.get("number") or "").strip() if parent_a else ""
            h_num = str(parent_h.get("node_number") or parent_h.get("number") or "").strip() if parent_h else ""
            if p_prefix:
                parts = [p_prefix]
                if a_num:
                    parts.append(f"ayat ({a_num})")
                if h_num:
                    parts.append(f"huruf {h_num}")
                parts.append(f"butir {node_num}")
                base = " ".join(parts)
            else:
                base = label or f"Butir {node_num}"
        elif nt == "penjelasan_pasal" and node_num:
            base = f"Penjelasan Pasal {node_num}"
        elif nt == "penjelasan_ayat" and node_num:
            parent_pp = _ancestor_by_type("penjelasan_pasal") or _ancestor_by_type("pasal")
            pp_num = str(parent_pp.get("node_number") or parent_pp.get("number") or "").strip() if parent_pp else ""
            if not pp_num:
                path_pasals, _, _, _ = self._pasals_from_path(node.get("path") or node.get("citation_path"))
                pp_num = path_pasals[-1] if path_pasals else ""
            if pp_num:
                base = f"Penjelasan Pasal {pp_num} ayat ({node_num})"
            else:
                base = label or f"Penjelasan Ayat ({node_num})"
        else:
            p_prefix = _pasal_prefix_from_ancestors()
            if p_prefix and nt in ("penjelasan", "penjelasan_pasal"):
                base = f"Penjelasan {p_prefix}"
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
        for _ in range(6):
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
        offset: int = 0,
        pasal_hint: str | None = None,
        match_source: str = "within_law",
        raw_query: str | None = None,
    ) -> tuple[list[SearchHit], int]:
        work_id = int(work["id"])
        safe_offset = max(0, min(int(offset or 0), 200))
        safe_limit = max(1, min(int(limit or 10), 20))
        need_count = safe_offset + safe_limit

        phrases, is_quoted_or, unquoted_rem = extract_quoted_phrases(raw_query or topic_query)
        expanded_q, _, token_equiv = expand_legal_synonyms(topic_query)
        orig_tokens = _content_tokens(topic_query)
        all_tokens = _content_tokens(expanded_q)
        alnum_tokens = list(
            dict.fromkeys(m.group(1).upper() for m in _ALNUM_ARTICLE_TOKEN_RE.finditer(topic_query))
        )
        if pasal_hint is None and alnum_tokens:
            pasal_hint = alnum_tokens[0]
        if not all_tokens and not pasal_hint and not alnum_tokens and not phrases:
            return ([], 0)

        candidates_by_id: dict[int, tuple[float, dict[str, Any], str | None]] = {}
        nodes_by_id: dict[int, dict[str, Any]] = {}
        del_clause = "AND COALESCE(n.is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        ord_col = self._node_order_col

        # 1. Scoped FTS5 search filtered by work_id directly so common terms in large
        #    corpora never get starved out by a global top-K cutoff.
        if self._nodes_fts_table and (all_tokens or phrases):
            fts_tbl = self._nodes_fts_table
            jcol = self._nodes_fts_join_col
            fts_and_q = self._build_fts_and_query(orig_tokens, token_equiv)
            fts_or_q = self._build_fts_or_query(all_tokens)
            has_fts_wid = "work_id" in self._nodes_fts_cols

            def _run_scoped_fts(match_expr: str, lim: int) -> list[sqlite3.Row]:
                if not match_expr:
                    return []
                try:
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
                except sqlite3.OperationalError:
                    return []

            fts_lim = min(500, max(need_count * 4, 60))
            fts_rows: list[sqlite3.Row] = []
            # 1a. Try quoted phrase expression first (fail-open to unquoted tokens if 0 hits)
            if phrases:
                rem_toks = _content_tokens(unquoted_rem) if unquoted_rem else []
                phrase_expr = self._build_fts_phrase_query(
                    phrases, is_or=is_quoted_or, extra_tokens=None if is_quoted_or else rem_toks
                )
                fts_rows = _run_scoped_fts(phrase_expr, fts_lim)
            if not fts_rows:
                fts_rows = _run_scoped_fts(fts_and_q, fts_lim) if fts_and_q else []
                if len(fts_rows) < max(need_count * 2, 30) and fts_or_q and fts_or_q != fts_and_q:
                    seen_fts = {int(r["id"]) for r in fts_rows}
                    for r in _run_scoped_fts(fts_or_q, min(500, max(need_count * 5, 80))):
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
            return ([], 0)

        # Hydrate parent chain so ayat/angka/huruf hits display full Pasal citations
        cand_nodes = [entry[1] for entry in candidates_by_id.values()]
        self._hydrate_ancestors(work_id, cand_nodes, nodes_by_id)

        highlight_terms = (
            [f"Pasal {t}" for t in alnum_tokens]
            + alnum_tokens
            + ([f"Pasal {pasal_hint}"] if pasal_hint else [])
            + phrases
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
            phrase_matched = bool(
                phrases and any(ph.casefold() in f"{label} {text}".casefold() for ph in phrases)
            )
            if orig_tokens and cov < 0.34 and not exact_article_match and not phrase_matched:
                continue

            type_w = _WITHIN_LAW_NODE_TYPE_WEIGHTS.get(nt, 1.0)
            score = base_score * (1.0 + cov) * type_w
            if phrase_matched:
                score += 20.0
            if pasal_hint and nt == "pasal" and node_num and node_num.upper() == pasal_hint.upper():
                score += 60.0
            elif matched_alnum and nt == "angka":
                # Prefer specific angka over outer Pasal container when both contain the token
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
                    coverage=round(cov, 4),
                    tokens_matched=int(round(cov * len(orig_tokens))),
                    tokens_total=len(orig_tokens),
                    match_source=match_source,
                    has_consolidation=work_id in self._consolidated_work_ids,
                )
            )

        scored.sort(key=lambda h: (-h.score, h.node_id or 0))
        return (scored[safe_offset : safe_offset + safe_limit], len(scored))

    @staticmethod
    def _token_coverage_details(
        orig_tokens: list[str],
        token_equiv: dict[str, set[str]],
        haystack_tokens: set[str],
    ) -> tuple[float, int]:
        if not orig_tokens:
            return (1.0, 0)
        matched = 0
        for tok in orig_tokens:
            equivs = token_equiv.get(tok, {tok})
            if any(
                (eq in haystack_tokens)
                or any(ht.startswith(eq) and len(eq) >= 4 for ht in haystack_tokens)
                for eq in equivs
            ):
                matched += 1
        return (matched / len(orig_tokens), matched)

    @classmethod
    def _token_coverage(
        cls,
        orig_tokens: list[str],
        token_equiv: dict[str, set[str]],
        haystack_tokens: set[str],
    ) -> float:
        return cls._token_coverage_details(orig_tokens, token_equiv, haystack_tokens)[0]

    @staticmethod
    def _coverage_floor(num_orig_tokens: int) -> float:
        if num_orig_tokens <= 1:
            return 1.0
        if num_orig_tokens == 2:
            return 0.70
        if num_orig_tokens == 3:
            return 0.66
        # Live server.py _WEAK_COVERAGE_FLOOR = 0.50 for 4+ token queries
        return 0.50

    def _compute_subject_bonus(
        self,
        work: dict[str, Any],
        norm_query: str,
        orig_tokens: list[str],
        token_equiv: dict[str, set[str]],
    ) -> tuple[float, bool, bool]:
        """Compute exact-subject / close-subject / subject-contained bonus.

        Works uniformly even when ``about``/``tentang`` is NULL by extracting
        normalized subject text after the first ``tentang`` in ``title``.
        Promotes active UU/PERPPU/UUDRT first, then active PP/PERPRES behind
        the UU band, and keeps revoked statutes strictly behind active ones.
        """
        reg_type = self._work_reg_type(work)
        status = self._work_status(work)
        is_active = status not in _INACTIVE_STATUSES
        is_primary = reg_type in _PRIMARY_SUBJECT_STATUTE_TYPES
        is_secondary = reg_type in _SECONDARY_SUBJECT_STATUTE_TYPES

        q_low = norm_query.casefold()
        q_subj_toks = subject_informative_tokens(norm_query)
        exact = is_exact_subject_match(work, norm_query)
        if exact:
            if is_active and is_primary:
                return (60.0, True, True)
            if is_active and is_secondary:
                return (46.0, True, True)
            if is_active:
                return (30.0, True, True)
            return (15.0, True, True)

        # Close-subject containment (query inside subject with <= 2 extra words)
        for subj in work_subject_texts(work):
            s_low = subj.casefold()
            s_toks = subject_informative_tokens(subj)
            if q_low and q_low in s_low and len(s_toks) <= len(q_subj_toks) + 2:
                if is_active and is_primary:
                    return (28.0, False, True)
                if is_active and is_secondary:
                    return (22.0, False, True)
                if is_active:
                    return (14.0, False, True)
                return (6.0, False, True)

        # Subject-contained-in-query (cross-field queries: "<subject> <provision attr>")
        if is_subject_contained_in_query(work, orig_tokens, token_equiv):
            if is_active and is_primary:
                return (34.0, False, True)
            if is_active and is_secondary:
                return (28.0, False, True)
            if is_active:
                return (18.0, False, True)
            return (8.0, False, True)

        title_low = str(work.get("title") or "").strip().casefold()
        if q_low and q_low in title_low:
            return (12.0 if is_active else 4.0, False, False)
        return (0.0, False, False)

    def _hydrate_work_locators(
        self,
        work_id: int,
        ranked_nodes: list[dict[str, Any]],
    ) -> tuple[dict[int, dict[str, Any]], list[str]]:
        """Hydrate parent chains for a work's matched nodes and collect up to 3 distinct Pasal labels."""
        nodes_by_id: dict[int, dict[str, Any]] = {int(n["id"]): n for n in ranked_nodes}
        sample_nodes = ranked_nodes[:10]
        if sample_nodes:
            self._hydrate_ancestors(work_id, sample_nodes, nodes_by_id)
        matching_pasals: list[str] = []
        seen_labels: set[str] = set()
        for n in sample_nodes:
            lbl = self._format_within_law_pasal_label(n, nodes_by_id)
            if not lbl:
                continue
            low_lbl = lbl.casefold()
            if not (low_lbl.startswith("pasal ") or low_lbl.startswith("penjelasan pasal ")):
                continue
            if low_lbl not in seen_labels:
                seen_labels.add(low_lbl)
                matching_pasals.append(lbl)
                if len(matching_pasals) >= 3:
                    break
        return (nodes_by_id, matching_pasals)

    def _make_work_hit(
        self,
        work: dict[str, Any],
        *,
        score: float,
        match_source: str,
        node: dict[str, Any] | None = None,
        nodes_by_id: dict[int, dict[str, Any]] | None = None,
        matching_pasals: list[str] | None = None,
        coverage: float = 1.0,
        tokens_matched: int = 0,
        tokens_total: int = 0,
        highlight_terms: list[str] | None = None,
    ) -> SearchHit:
        work_id = int(work["id"])
        body_suppressed = str(work.get("content_integrity") or "").strip().lower() in (
            "body_mismatch",
            "suppressed",
            "corrupt",
        )
        node_id: int | None = None
        node_type: str | None = None
        pasal_str: str | None = None
        raw_snippet_text = str(work.get("about") or extract_title_subject(work.get("title")) or work.get("title") or "")
        if node is not None:
            node_id = int(node["id"])
            node_type = str(node.get("node_type") or "")
            local_map: dict[int, dict[str, Any]] = (
                dict(nodes_by_id) if nodes_by_id is not None else {node_id: node}
            )
            if nodes_by_id is None and node.get("parent_id") is not None:
                self._hydrate_ancestors(work_id, [node], local_map)
            pasal_str = self._format_within_law_pasal_label(node, local_map)
            raw_snippet_text = str(node.get("content_text") or node.get("label") or raw_snippet_text)
        final_matching_pasals = (
            list(matching_pasals[:3])
            if (matching_pasals and len(matching_pasals) >= 2 and not body_suppressed)
            else []
        )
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
            matching_pasals=final_matching_pasals,
            snippet=make_bounded_snippet(raw_snippet_text, highlight_terms, SNIPPET_MAX_CHARS),
            score=round(score, 4),
            coverage=round(coverage, 4),
            tokens_matched=tokens_matched,
            tokens_total=tokens_total,
            match_source=match_source,
            has_consolidation=work_id in self._consolidated_work_ids,
            body_suppressed=body_suppressed,
        )

    def _probe_title_matched_work_nodes(
        self,
        probe_work_residuals: dict[int, list[str]],
        token_equiv: dict[str, set[str]],
        del_clause: str,
    ) -> dict[int, list[tuple[float, dict[str, Any]]]]:
        """Stage 2 cross-field probe: find best body nodes inside title-matched works
        matching the residual non-title query tokens (union-not-replace with Stage 1)."""
        if not probe_work_residuals:
            return {}
        wids = list(probe_work_residuals.keys())
        out: dict[int, list[tuple[float, dict[str, Any]]]] = {}

        # Fast path A: nodes_fts indexes work_id directly (synthetic / test schemas)
        if self._nodes_fts_table and "work_id" in self._nodes_fts_cols:
            fts_tbl = self._nodes_fts_table
            jcol = self._nodes_fts_join_col
            union_residuals = list(dict.fromkeys(
                t for res in probe_work_residuals.values() for t in res
            ))
            expanded_res: list[str] = []
            for t in union_residuals:
                expanded_res.extend(sorted(token_equiv.get(t, {t})))
            res_or_q = self._build_fts_or_query(expanded_res)
            if res_or_q:
                ph = ",".join("?" for _ in wids)
                try:
                    rows = self._conn.execute(
                        f"""
                        SELECT n.*, f.rank AS rank
                        FROM (
                            SELECT {jcol} AS node_id, rank
                            FROM {fts_tbl}
                            WHERE {fts_tbl} MATCH ?
                              AND work_id IN ({ph})
                            ORDER BY rank ASC
                            LIMIT 200
                        ) f
                        JOIN document_nodes n ON n.id = f.node_id
                        WHERE 1=1 {del_clause}
                        ORDER BY f.rank ASC
                        """,
                        [res_or_q, *wids],
                    ).fetchall()
                    for r in rows:
                        d = self._row_to_dict(r)
                        wid = int(d["work_id"])
                        bm25_val = max(0.05, -float(d.get("rank") or 0.0))
                        out.setdefault(wid, []).append((bm25_val, d))
                except sqlite3.OperationalError:
                    pass
            if out:
                return out

        # Fast path B: direct B-tree index read on document_nodes(work_id, sort_order)
        # Avoids full FTS posting scan when work_id is absent from contentless nodes_fts.
        ph = ",".join("?" for _ in wids)
        rows = self._conn.execute(
            f"""
            SELECT * FROM document_nodes n
            WHERE n.work_id IN ({ph}) {del_clause}
            ORDER BY n.work_id ASC, n.{self._node_order_col} ASC, n.id ASC
            LIMIT 15000
            """,
            wids,
        ).fetchall()
        for r in rows:
            d = self._row_to_dict(r)
            wid = int(d["work_id"])
            res_tokens = probe_work_residuals.get(wid)
            if not res_tokens:
                continue
            nt = str(d.get("node_type") or "").strip().lower()
            text = str(d.get("content_text") or "")
            label = str(d.get("label") or "")
            if not text and not label:
                continue
            node_toks = set(_tokenize_words(f"{label} {text}"))
            res_cov, res_matched = self._token_coverage_details(res_tokens, token_equiv, node_toks)
            if res_matched <= 0:
                continue
            type_w = _WITHIN_LAW_NODE_TYPE_WEIGHTS.get(nt, 1.0)
            # Synthesize BM25-comparable relevance score favoring dense residual matches in body nodes
            len_norm = 1.0 / (1.0 + math.log1p(max(0, len(node_toks) - 40) / 40.0))
            syn_bm25 = (3.5 + 8.0 * res_cov + 1.5 * res_matched) * type_w * len_norm
            out.setdefault(wid, []).append((syn_bm25, d))

        # Keep top 15 residual-matched nodes per work
        for wid in list(out.keys()):
            out[wid].sort(key=lambda pair: (-pair[0], int(pair[1]["id"])))
            out[wid] = out[wid][:15]
        return out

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
        offset: int = 0,
    ) -> SearchResultBundle:
        raw_query = str(query or "").strip()
        norm_query = normalize_indonesian_query(raw_query)
        safe_limit = max(1, min(int(limit or 10), 20))
        safe_offset = max(0, min(int(offset or 0), 200))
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
            wl_phrases, _, wl_unquoted_rem = extract_quoted_phrases(raw_query)
            wl_entire_quoted = bool(wl_phrases and not wl_unquoted_rem)
            pasal_m = _PASAL_PREFIX_RE.search(norm_query)
            pasal_hint = pasal_m.group(1).upper() if pasal_m else None
            hits, total_hits = self._within_law_search(
                work,
                norm_query,
                limit=safe_limit,
                offset=safe_offset,
                pasal_hint=pasal_hint,
                match_source="within_law",
                raw_query=raw_query,
            )
            if wl_entire_quoted:
                any_literal_phrase = any(
                    any(ph.casefold() in (h.snippet or "").casefold() for ph in wl_phrases)
                    for h in hits
                )
                # Double-check against full node text for returned hits (snippet may be truncated)
                if not any_literal_phrase and hits:
                    hit_nids = [h.node_id for h in hits if h.node_id is not None]
                    if hit_nids:
                        ph_sql = ",".join("?" for _ in hit_nids)
                        t_rows = self._conn.execute(
                            f"SELECT {self._node_label_col} AS lbl, content_text FROM document_nodes WHERE id IN ({ph_sql})",
                            hit_nids,
                        ).fetchall()
                        for tr in t_rows:
                            full_t = f"{tr['lbl'] or ''} {tr['content_text'] or ''}".casefold()
                            if any(ph.casefold() in full_t for ph in wl_phrases):
                                any_literal_phrase = True
                                break
                if not any_literal_phrase:
                    return SearchResultBundle(
                        hits=[],
                        total=0,
                        match_mode="within_law_phrase_miss",
                        zero_result_reason="no_strong_match",
                        low_confidence=True,
                        weak_candidates=hits[:3],
                        phrase_matched=False,
                    )
            return SearchResultBundle(
                hits=hits,
                total=total_hits,
                match_mode="within_law",
                zero_result_reason=None if hits or total_hits > 0 else "no_matching_provisions",
                phrase_matched=True if wl_entire_quoted else None,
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
                hits, total_hits = self._within_law_search(
                    primary,
                    parsed.topic_remainder,
                    limit=safe_limit,
                    offset=safe_offset,
                    pasal_hint=parsed.pasal,
                    match_source="auto_scoped",
                )
                if not hits and total_hits == 0 and parsed.pasal:
                    node = self._find_pasal_node(int(primary["id"]), parsed.pasal, parsed.ayat)
                    fallback_hit = self._make_work_hit(
                        primary,
                        score=900.0,
                        match_source="auto_scoped",
                        node=node,
                        highlight_terms=_content_tokens(parsed.topic_remainder),
                    )
                    total_hits = 1
                    hits = [fallback_hit] if safe_offset == 0 else []
                return SearchResultBundle(
                    hits=hits,
                    total=total_hits,
                    match_mode="hybrid_auto_scoped",
                    auto_scoped_law={
                        "law_id": int(primary["id"]),
                        "citation": format_work_citation(primary),
                        "title": primary.get("title"),
                    },
                    zero_result_reason=None if hits or total_hits > 0 else "no_matching_provisions",
                )

            if filtered_works and not has_topic:
                total_cit = len(filtered_works)
                sliced = filtered_works[safe_offset : safe_offset + safe_limit]
                hits = []
                for idx, w in enumerate(sliced, start=safe_offset):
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
                    hits=hits, total=total_cit, match_mode="citation_fast_path"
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

        # Default topical search excludes PUTUSAN_MK/PUTUSAN_MA unless explicitly requested
        # (mirrors live search_court_decisions separation; perkara citations handled above).
        exclude_reg_types: set[str] | None = (
            {"PUTUSAN_MK", "PUTUSAN_MA"} if reg_filter is None else None
        )

        # 3. Exact approved alias fast-path (only when entire query is a clean alias)
        alias_works = [
            w
            for w in self._resolve_alias_works(norm_query)
            if self._passes_filters(
                w,
                reg_types=reg_filter,
                exclude_reg_types=exclude_reg_types,
                year=year,
                year_from=year_from,
                year_to=year_to,
                statuses=status_filter,
            )
        ]

        # 4. Quoted phrase preservation + Synonym/EYD expansion + Two-Stage FTS5 retrieval
        quoted_phrases, is_quoted_or, unquoted_rem = extract_quoted_phrases(raw_query)
        expanded_q, added_syns, token_equiv = expand_legal_synonyms(norm_query)
        orig_tokens = _content_tokens(norm_query)
        all_tokens = _content_tokens(expanded_q)
        fts_and_q = self._build_fts_and_query(orig_tokens, token_equiv)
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
                        exclude_reg_types=exclude_reg_types,
                        year=year,
                        year_from=year_from,
                        year_to=year_to,
                        statuses=status_filter,
                    ):
                        syn_citation_works.append(w)

        work_title_scores: dict[int, float] = {}
        work_node_hits: dict[int, dict[int, tuple[float, dict[str, Any]]]] = {}
        work_cache: dict[int, dict[str, Any]] = {}
        work_title_tokens: dict[int, set[str]] = {}
        work_title_meta: dict[int, tuple[bool, bool, int]] = {}  # (exact_subj, subj_contained, title_matched_cnt)
        alias_wid_set: set[int] = set()
        syn_cit_wid_set: set[int] = set()
        phrase_matched_wids: set[int] = set()

        def _ensure_work(wid: int) -> dict[str, Any] | None:
            if wid not in work_cache:
                w = self._fetch_work(wid)
                if w is None:
                    return None
                if not self._passes_filters(
                    w,
                    reg_types=reg_filter,
                    exclude_reg_types=exclude_reg_types,
                    year=year,
                    year_from=year_from,
                    year_to=year_to,
                    statuses=status_filter,
                ):
                    return None
                work_cache[wid] = w
            return work_cache[wid]

        def _record_node_hit(wid: int, bm25_val: float, node_dict: dict[str, Any]) -> None:
            nid = int(node_dict["id"])
            bucket = work_node_hits.setdefault(wid, {})
            prev = bucket.get(nid)
            if prev is None or bm25_val > prev[0]:
                bucket[nid] = (bm25_val, node_dict)

        del_clause = "AND COALESCE(n.is_deleted, 0) = 0" if "is_deleted" in self._node_cols else ""
        w_title_col = "title_id" if "title_id" in self._works_fts_cols else "title"
        w_about_col = "tentang" if "tentang" in self._works_fts_cols else "about"
        w_alias_col = "alias_text" if "alias_text" in self._works_fts_cols else "aliases"

        def _query_works_fts(match_expr: str, lim: int) -> list[sqlite3.Row]:
            if not match_expr or "works_fts" not in self._tables:
                return []
            try:
                return self._conn.execute(
                    f"""
                    SELECT work_id, bm25(works_fts) AS rank,
                           {w_title_col} AS fts_title,
                           {w_about_col} AS fts_about,
                           {w_alias_col} AS fts_aliases
                    FROM works_fts
                    WHERE works_fts MATCH ?
                    ORDER BY rank ASC
                    LIMIT ?
                    """,
                    (match_expr, lim),
                ).fetchall()
            except sqlite3.OperationalError:
                return []

        def _query_nodes_fts(match_expr: str, lim: int) -> list[sqlite3.Row]:
            if not match_expr or not self._nodes_fts_table:
                return []
            fts_tbl = self._nodes_fts_table
            jcol = self._nodes_fts_join_col
            reg_col = "regulation_type_code" if "regulation_type_code" in self._work_cols else "regulation_type"
            inner_lim = min(800, max(lim * 3, 250)) if (reg_filter or exclude_reg_types) else lim
            work_where: list[str] = []
            work_params: list[Any] = []
            if reg_filter:
                ph = ",".join("?" for _ in reg_filter)
                work_where.append(f"UPPER(w.{reg_col}) IN ({ph})")
                work_params.extend(sorted(reg_filter))
            if exclude_reg_types:
                ph = ",".join("?" for _ in exclude_reg_types)
                work_where.append(f"UPPER(w.{reg_col}) NOT IN ({ph})")
                work_params.extend(sorted(exclude_reg_types))
            join_works = ""
            extra_where = ""
            if work_where:
                join_works = f"JOIN works w ON w.{self._work_pk} = n.work_id"
                extra_where = " AND " + " AND ".join(work_where)
            try:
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
                    {join_works}
                    WHERE 1=1 {del_clause}{extra_where}
                    ORDER BY f.rank ASC
                    LIMIT ?
                    """,
                    [match_expr, inner_lim, *work_params, lim],
                ).fetchall()
            except sqlite3.OperationalError:
                return []

        def _token_has_node_hits(tok: str) -> bool:
            if not self._nodes_fts_table:
                return False
            ct = re.sub(r"[^a-z0-9]", "", tok.casefold())
            if len(ct) < 2:
                return False
            try:
                row = self._conn.execute(
                    f"SELECT 1 FROM {self._nodes_fts_table} WHERE {self._nodes_fts_table} MATCH ? LIMIT 1",
                    (f'"{ct}"',),
                ).fetchone()
                return row is not None
            except sqlite3.OperationalError:
                return False

        # 4.0 Quoted phrase match pass (strict phrase first; never silently promote
        #     unflagged bag-of-words hits when the caller wrapped the entire query in quotes!)
        entire_query_quoted = bool(quoted_phrases and not unquoted_rem)
        phrase_short_circuit = False
        if quoted_phrases:
            rem_toks = _content_tokens(unquoted_rem) if unquoted_rem else []
            phrase_expr = self._build_fts_phrase_query(
                quoted_phrases,
                is_or=is_quoted_or,
                extra_tokens=None if is_quoted_or else rem_toks,
            )
            p_w_rows = _query_works_fts(phrase_expr, 80)
            p_n_rows = _query_nodes_fts(phrase_expr, 150)
            for r in p_w_rows:
                wid = int(r["work_id"])
                w = _ensure_work(wid)
                if w is None:
                    continue
                phrase_matched_wids.add(wid)
                bm25_val = max(0.05, -float(r["rank"] or 0.0))
                hay = f"{r['fts_title'] or ''} {r['fts_about'] or ''} {r['fts_aliases'] or ''}"
                work_title_tokens.setdefault(wid, set()).update(_tokenize_words(hay))
                subj_bonus, exact_s, cont_s = self._compute_subject_bonus(w, norm_query, orig_tokens, token_equiv)
                work_title_scores[wid] = max(work_title_scores.get(wid, 0.0), bm25_val * 3.5 + subj_bonus + 20.0)
                _, t_cnt = self._token_coverage_details(orig_tokens, token_equiv, work_title_tokens[wid])
                work_title_meta[wid] = (exact_s, cont_s, t_cnt)
            for r in p_n_rows:
                wid = int(r["work_id"])
                w = _ensure_work(wid)
                if w is None:
                    continue
                phrase_matched_wids.add(wid)
                d = self._row_to_dict(r)
                bm25_val = max(0.05, -float(d.get("rank") or 0.0))
                _record_node_hit(wid, bm25_val + 8.0, d)
            if phrase_matched_wids:
                phrase_short_circuit = True

        if not phrase_short_circuit:
            for idx, aw in enumerate(alias_works):
                wid = int(aw["id"])
                work_cache[wid] = aw
                alias_wid_set.add(wid)
                work_title_scores[wid] = max(work_title_scores.get(wid, 0.0), 90.0 - idx * 2.0)
                work_title_tokens.setdefault(wid, set()).update(orig_tokens)

            for idx, sw in enumerate(syn_citation_works):
                wid = int(sw["id"])
                work_cache[wid] = sw
                syn_cit_wid_set.add(wid)
                work_title_scores[wid] = max(work_title_scores.get(wid, 0.0), 50.0 - idx * 2.0)
                work_title_tokens.setdefault(wid, set()).update(orig_tokens)

            # 4a. works_fts pass (title / about / aliases): AND first, union with OR
            if "works_fts" in self._tables and (fts_and_q or fts_q):
                w_rows = _query_works_fts(fts_and_q, 100) if fts_and_q else []
                seen_wids = {int(r["work_id"]) for r in w_rows}
                if fts_q and fts_q != fts_and_q:
                    for r in _query_works_fts(fts_q, 150):
                        if int(r["work_id"]) not in seen_wids:
                            w_rows.append(r)
                            seen_wids.add(int(r["work_id"]))
                for r in w_rows:
                    wid = int(r["work_id"])
                    w = _ensure_work(wid)
                    if w is None:
                        continue
                    bm25_val = max(0.05, -float(r["rank"] or 0.0))
                    hay = f"{r['fts_title'] or ''} {r['fts_about'] or ''} {r['fts_aliases'] or ''}"
                    toks = set(_tokenize_words(hay))
                    work_title_tokens.setdefault(wid, set()).update(toks)
                    subj_bonus, exact_s, cont_s = self._compute_subject_bonus(
                        w, norm_query, orig_tokens, token_equiv
                    )
                    score_add = bm25_val * 3.0 + subj_bonus
                    work_title_scores[wid] = max(work_title_scores.get(wid, 0.0), score_add)
                    _, t_cnt = self._token_coverage_details(orig_tokens, token_equiv, work_title_tokens[wid])
                    work_title_meta[wid] = (exact_s, cont_s, t_cnt)

            # 4a-2. Two-Stage Cross-Field Probe: for high-affinity title-matched works
            #       that leave residual non-title query tokens, probe their body nodes
            #       directly so "<statute subject> <provision attribute>" locates the exact Pasal!
            if len(orig_tokens) >= 2 and work_title_scores:
                title_candidates: list[tuple[tuple[int, int, int, float, float], int, list[str]]] = []
                for wid, t_score in work_title_scores.items():
                    w = work_cache.get(wid)
                    if w is None:
                        continue
                    w_toks = work_title_tokens.get(wid, set()) | set(
                        _tokenize_words(f"{w.get('title') or ''} {w.get('about') or ''}")
                    )
                    residual = [
                        tok for tok in orig_tokens
                        if self._token_coverage([tok], token_equiv, w_toks) < 1.0
                    ]
                    if not residual:
                        continue
                    exact_s, cont_s, t_cnt = work_title_meta.get(wid, (False, False, 0))
                    matched_in_title = len(orig_tokens) - len(residual)
                    if not (exact_s or cont_s or matched_in_title >= 2):
                        continue
                    auth_w = AUTHORITY_WEIGHTS.get(self._work_reg_type(w), 0.95)
                    stat_w = STATUS_WEIGHTS.get(self._work_status(w), 1.0)
                    rank_key = (
                        1 if exact_s else 0,
                        1 if cont_s else 0,
                        matched_in_title,
                        round(t_score * auth_w * stat_w, 3),
                        auth_w,
                    )
                    title_candidates.append((rank_key, wid, residual))
                if title_candidates:
                    title_candidates.sort(key=lambda item: item[0], reverse=True)
                    probe_map = {wid: res for _, wid, res in title_candidates[:15]}
                    probed_hits = self._probe_title_matched_work_nodes(
                        probe_map, token_equiv, del_clause
                    )
                    for wid, node_pairs in probed_hits.items():
                        for bm25_val, node_dict in node_pairs:
                            _record_node_hit(wid, bm25_val, node_dict)

            # 4b. Global nodes_fts / document_nodes_fts pass (body content) — union with Stage 2!
            if (fts_and_q or fts_q) and self._nodes_fts_table:
                seen_nids: set[int] = set()
                kept_nodes = 0

                def _ingest_node_rows(rows: list[sqlite3.Row]) -> int:
                    nonlocal kept_nodes
                    added_here = 0
                    for r in rows:
                        nid = int(r["id"])
                        if nid in seen_nids:
                            continue
                        seen_nids.add(nid)
                        wid = int(r["work_id"])
                        w = _ensure_work(wid)
                        if w is None:
                            continue
                        d = self._row_to_dict(r)
                        bm25_val = max(0.05, -float(d.get("rank") or 0.0))
                        _record_node_hit(wid, bm25_val, d)
                        kept_nodes += 1
                        added_here += 1
                    return added_here

                if fts_and_q:
                    _ingest_node_rows(_query_nodes_fts(fts_and_q, 200))

                # Multi-term co-occurrence fallback when full AND returned < 10 valid
                # post-filter hits (e.g. mixed-language or long conversational queries):
                # probe present-in-corpus AND subsets before widening to flat OR so
                # high-overlap single-node matches are never starved by OR LIMIT cutoffs.
                if kept_nodes < 10 and len(orig_tokens) >= 4:
                    present_toks = [t for t in orig_tokens[:12] if _token_has_node_hits(t)]
                    present_subst = [
                        t for t in present_toks
                        if t not in _NON_SUBSTANTIVE_TOKENS and not t.isdigit()
                    ]
                    subset_queries: list[list[str]] = []
                    if 2 <= len(present_toks) < len(orig_tokens):
                        subset_queries.append(present_toks[:6])
                    if len(present_subst) >= 4:
                        subset_queries.append(present_subst[:4])
                        subset_queries.append(present_subst[1:5])
                    if len(present_toks) >= 4:
                        subset_queries.append(present_toks[:3])
                        subset_queries.append(present_toks[1:4])
                        if len(present_toks) >= 5:
                            subset_queries.append(present_toks[-3:])
                    seen_exprs: set[str] = {fts_and_q}
                    for sub_toks in subset_queries:
                        sub_expr = self._build_fts_and_query(sub_toks, token_equiv)
                        if sub_expr and sub_expr not in seen_exprs:
                            seen_exprs.add(sub_expr)
                            _ingest_node_rows(_query_nodes_fts(sub_expr, 60))
                            if kept_nodes >= 30:
                                break

                if kept_nodes < 20 and fts_q and fts_q != fts_and_q:
                    _ingest_node_rows(_query_nodes_fts(fts_q, 200))

            # 4c. Fallback LIKE scan if FTS tables are absent
            if not work_title_scores and not work_node_hits and (
                "works_fts" not in self._tables or not self._nodes_fts_table
            ):
                rows = self._conn.execute("SELECT * FROM works LIMIT 500").fetchall()
                for r in rows:
                    w = self._row_to_dict(r)
                    if not self._passes_filters(
                        w,
                        reg_types=reg_filter,
                        exclude_reg_types=exclude_reg_types,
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
                        work_title_tokens[wid] = toks
                        work_title_scores[wid] = cov * 10.0

        # 5. Max-node + bounded log-support scoring, single-node co-occurrence coverage,
        #    and honest strong vs. weak_candidates split!
        all_wids = set(work_title_scores.keys()) | set(work_node_hits.keys())
        floor = self._coverage_floor(len(orig_tokens))
        base_substantive = [
            t for t in orig_tokens if t not in _NON_SUBSTANTIVE_TOKENS and not t.isdigit()
        ]
        domain_specific_orig = [
            t for t in base_substantive if t not in _BOILERPLATE_FRAMING_TOKENS
        ]
        # Exclude generic legislative boilerplate nouns from substantive coverage
        # denominators when at least 2 domain-specific tokens remain in the query.
        substantive_orig = (
            domain_specific_orig if len(domain_specific_orig) >= 2 else base_substantive
        )
        highlight_terms = quoted_phrases + all_tokens

        # Pre-check zero-title-overlap across all candidate works for multi-token regime guard.
        any_candidate_subst_title_match = False
        candidate_title_toks_map: dict[int, set[str]] = {}
        candidate_title_cov_map: dict[int, tuple[float, int, int]] = {}
        for wid in all_wids:
            w = work_cache[wid]
            w_title_toks = work_title_tokens.get(wid, set()) | set(
                _tokenize_words(
                    f"{w.get('title') or ''} {w.get('about') or ''} {extract_title_subject(w.get('title'))}"
                )
            )
            candidate_title_toks_map[wid] = w_title_toks
            t_cov, t_matched = self._token_coverage_details(orig_tokens, token_equiv, w_title_toks)
            _, subst_t_matched = self._token_coverage_details(
                substantive_orig, token_equiv, w_title_toks
            )
            candidate_title_cov_map[wid] = (t_cov, t_matched, subst_t_matched)
            if subst_t_matched > 0 or wid in alias_wid_set or wid in syn_cit_wid_set:
                any_candidate_subst_title_match = True

        quoted_phrase_missed = entire_query_quoted and not phrase_short_circuit

        # Intermediate records: (score, year, wid, work, cov, matched_cnt, ranked_nodes, source_tag)
        strong_records: list[tuple[float, int, int, dict[str, Any], float, int, list[dict[str, Any]], str]] = []
        weak_records: list[tuple[float, float, int, dict[str, Any], float, int, list[dict[str, Any]], str]] = []

        for wid in all_wids:
            w = work_cache[wid]
            w_title_toks = candidate_title_toks_map[wid]
            title_cov, title_matched, subst_title_matched = candidate_title_cov_map[wid]

            # Ensure exact/subject bonus is also computed for works found only via nodes_fts
            t_score = work_title_scores.get(wid, 0.0)
            if wid not in work_title_scores:
                sb, exact_s, cont_s = self._compute_subject_bonus(w, norm_query, orig_tokens, token_equiv)
                t_score += sb
                if exact_s or cont_s:
                    work_title_meta[wid] = (exact_s, cont_s, title_matched)

            node_bucket = work_node_hits.get(wid, {})
            n_hits = len(node_bucket)
            ranked_nodes: list[dict[str, Any]] = []
            best_node: dict[str, Any] | None = None
            best_node_cov = title_cov
            best_node_matched = title_matched
            best_node_toks: set[str] = set()

            if n_hits > 0:
                best_bm25 = max(pair[0] for pair in node_bucket.values())
                body_score = best_bm25 * 1.6 * (1.0 + 0.12 * math.log1p(min(n_hits - 1, 20)))

                # Rank nodes within this work: prioritize single-node co-occurrence +
                # substantive body node types (pasal/ayat/huruf/angka) over preamble/lampiran
                scored_nodes: list[tuple[float, float, int, dict[str, Any], set[str]]] = []
                for bm25_val, node_dict in node_bucket.values():
                    nt = str(node_dict.get("node_type") or "").strip().lower()
                    n_toks = set(_tokenize_words(f"{node_dict.get('label') or ''} {node_dict.get('content_text') or ''}"))
                    s_cov, s_matched = self._token_coverage_details(
                        orig_tokens, token_equiv, w_title_toks | n_toks
                    )
                    type_w = _WITHIN_LAW_NODE_TYPE_WEIGHTS.get(nt, 1.0)
                    body_boost = 1.20 if nt in _SUBSTANTIVE_BODY_NODE_TYPES else 0.75
                    sel_score = (0.35 + s_cov) * type_w * body_boost * (1.0 + math.log1p(bm25_val))
                    scored_nodes.append((sel_score, s_cov, s_matched, node_dict, n_toks))

                scored_nodes.sort(key=lambda item: (-item[0], int(item[3]["id"])))
                ranked_nodes = [item[3] for item in scored_nodes]
                best_node = scored_nodes[0][3]
                best_node_cov = scored_nodes[0][1]
                best_node_matched = scored_nodes[0][2]
                best_node_toks = scored_nodes[0][4]
            else:
                body_score = 0.0

            # Single-node co-occurrence coverage (title_tokens ∪ best_single_node_tokens)
            if wid in alias_wid_set or wid in syn_cit_wid_set or wid in phrase_matched_wids:
                cov = max(best_node_cov, 1.0)
                matched_cnt = max(best_node_matched, len(orig_tokens))
            else:
                cov = best_node_cov
                matched_cnt = best_node_matched

            # Cross-field bonus when a title-matched subject work ALSO matched residual body tokens
            exact_s, cont_s, _ = work_title_meta.get(wid, (False, False, 0))
            cross_field_bonus = 0.0
            if (exact_s or cont_s) and best_node is not None and best_node_cov > title_cov:
                cross_field_bonus = 18.0 * (best_node_cov - title_cov)

            raw_score = t_score + body_score + cross_field_bonus
            auth_w = AUTHORITY_WEIGHTS.get(self._work_reg_type(w), 0.95)
            stat_w = STATUS_WEIGHTS.get(self._work_status(w), 1.0)
            year_val = int(w.get("year") or 1945)
            recency_bonus = 1.0 + max(0.0, min(0.15, (year_val - 1945) / 600.0))
            final_score = raw_score * (0.5 + cov) * auth_w * stat_w * recency_bonus

            # Determine strong vs. weak (single-node/title coverage gate + diffuse-blob guard +
            # quoted-phrase miss guard + zero-title-overlap multi-token regime guard)
            is_strong = not quoted_phrase_missed
            if (
                is_strong
                and orig_tokens
                and wid not in alias_wid_set
                and wid not in syn_cit_wid_set
                and wid not in phrase_matched_wids
            ):
                best_node_len = (
                    len(str(best_node.get("content_text") or ""))
                    if best_node is not None
                    else 0
                )
                subst_cov, subst_matched = self._token_coverage_details(
                    substantive_orig, token_equiv, w_title_toks | best_node_toks
                )
                single_node_subst_cov, _ = self._token_coverage_details(
                    substantive_orig, token_equiv, best_node_toks
                )
                if cov < floor:
                    is_strong = False
                elif best_node_len > 50_000 and not exact_s and not cont_s and title_matched == 0:
                    # Mirror live server.py _FloorConfig.diffuse_node_chars (50 KB):
                    # whole-document appendix/parse blobs are never confident single-node hits.
                    is_strong = False
                elif (
                    len(substantive_orig) >= 4
                    and not any_candidate_subst_title_match
                    and not exact_s
                    and not cont_s
                    and single_node_subst_cov < 0.75
                ):
                    # Zero-title-overlap multi-token regime guard: when no candidate
                    # statute title overlaps any substantive query token and hits only
                    # match scattered/definition/tangential clauses (< 75% single-node
                    # substantive coverage), demote to low_confidence weak_candidates.
                    is_strong = False
                elif len(orig_tokens) >= 4 and not exact_s and not cont_s:
                    if 4 <= len(orig_tokens) <= 7 and len(substantive_orig) >= 2:
                        # Require > 50% of substantive domain terms to co-occur in
                        # (title ∪ best_single_node) for 4-7 token queries so partial
                        # boilerplate/domain collisions on non-existent regimes emit low_confidence.
                        if subst_cov <= 0.50:
                            is_strong = False
                    elif subst_title_matched == 0 and (
                        (cov < 0.60 and subst_matched < 3)
                        or (len(substantive_orig) >= 3 and subst_matched < 2)
                    ):
                        is_strong = False

            source_tag = (
                "alias"
                if wid in alias_wid_set
                else ("phrase" if wid in phrase_matched_wids else "fts")
            )
            if is_strong:
                strong_records.append(
                    (final_score, year_val, wid, w, cov, matched_cnt, ranked_nodes, source_tag)
                )
            elif cov > 0.0:
                weak_records.append(
                    (cov, final_score, wid, w, cov, matched_cnt, ranked_nodes, source_tag)
                )

        if strong_records:
            strong_records.sort(key=lambda rec: (-rec[0], -rec[1], rec[2]))
            total_strong = len(strong_records)
            page_records = strong_records[safe_offset : safe_offset + safe_limit]
            top_hits: list[SearchHit] = []
            for final_score, _yr, wid, w, cov, matched_cnt, ranked_nodes, source_tag in page_records:
                nodes_by_id, matching_pasals = (
                    self._hydrate_work_locators(wid, ranked_nodes)
                    if ranked_nodes
                    else ({}, [])
                )
                top_hits.append(
                    self._make_work_hit(
                        w,
                        score=final_score,
                        match_source=source_tag,
                        node=ranked_nodes[0] if ranked_nodes else None,
                        nodes_by_id=nodes_by_id if ranked_nodes else None,
                        matching_pasals=matching_pasals,
                        coverage=cov,
                        tokens_matched=matched_cnt,
                        tokens_total=len(orig_tokens),
                        highlight_terms=highlight_terms,
                    )
                )
            return SearchResultBundle(
                hits=top_hits,
                total=total_strong,
                match_mode="phrase" if phrase_short_circuit else "fts",
                expanded_synonyms=added_syns,
                zero_result_reason=None,
                phrase_matched=True if phrase_short_circuit else None,
            )

        # No strong matches — return honest low_confidence + weak_candidates if sub-threshold hits exist
        if weak_records or quoted_phrase_missed:
            weak_records.sort(key=lambda rec: (-rec[0], -rec[1], rec[2]))
            weak_hits: list[SearchHit] = []
            for _c, final_score, wid, w, cov, matched_cnt, ranked_nodes, source_tag in weak_records[:3]:
                nodes_by_id, matching_pasals = (
                    self._hydrate_work_locators(wid, ranked_nodes)
                    if ranked_nodes
                    else ({}, [])
                )
                weak_hits.append(
                    self._make_work_hit(
                        w,
                        score=final_score,
                        match_source=source_tag,
                        node=ranked_nodes[0] if ranked_nodes else None,
                        nodes_by_id=nodes_by_id if ranked_nodes else None,
                        matching_pasals=matching_pasals,
                        coverage=cov,
                        tokens_matched=matched_cnt,
                        tokens_total=len(orig_tokens),
                        highlight_terms=highlight_terms,
                    )
                )
            return SearchResultBundle(
                hits=[],
                total=0,
                match_mode="phrase_miss_fallback" if quoted_phrase_missed else "fts",
                expanded_synonyms=added_syns,
                zero_result_reason="no_strong_match",
                low_confidence=True,
                weak_candidates=weak_hits,
                phrase_matched=False if quoted_phrase_missed else None,
            )

        return SearchResultBundle(
            hits=[],
            total=0,
            match_mode="fts",
            expanded_synonyms=added_syns,
            zero_result_reason="no_relevant_matches",
        )
