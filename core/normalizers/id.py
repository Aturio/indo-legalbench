"""Deterministic Indonesian statutory & MK citation normalizer (`v1.0-id` + `v2.0-id` sectoral/court rules).

Implements PLAN.md §6:
- Universal tuple: `(jurisdiction, instrument_type, number, year, section_scope, provision_path)`
- Supports both article-first and statute-first Indonesian syntax
- Supports all ~42 Indonesian `regulation_types` (keeping `PMK` vs `PERATURAN_MK` distinct)
- Enforces frozen 1-to-1 unambiguous alias table and rejects ambiguous bare nicknames
- Rejects unsplit ranges (`Pasal 1-10`, `s.d.`, comma lists), `jo.`/`juncto`, and internal slugs
- Normalizes Putusan MK `perkara_number` (leading zeros & joined-docket expansion)
- Parses Indonesian numeric formatting (`Rp1.000.000,50`, `Rp1,5 miliar`, `12,5%`, `Rp 500 juta`)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


class CitationNormalizationError(ValueError):
    """Typed error raised when a raw legal citation cannot be safely canonicalized."""

    def __init__(self, code: str, message: str, raw: str | None = None) -> None:
        self.code = code
        self.message = message
        self.raw = raw
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True, slots=True)
class CanonicalCitation:
    """Universal jurisdiction-scoped canonical citation tuple."""

    jurisdiction: str
    instrument_type: str
    number: str
    year: int
    section_scope: str | None
    provision_path: str | None
    issuing_body: str | None = field(default=None, compare=False)

    def as_tuple(self) -> tuple[str, str, str, int, str | None, str | None]:
        return (
            self.jurisdiction,
            self.instrument_type,
            self.number,
            self.year,
            self.section_scope,
            self.provision_path,
        )

    def work_key(self) -> tuple[str, str, str, int]:
        return (self.jurisdiction, self.instrument_type, self.number, self.year)

    def canonical_key(self) -> str:
        scope = self.section_scope or ""
        path = self.provision_path or ""
        return f"{self.jurisdiction}|{self.instrument_type}|{self.number}|{self.year}|{scope}|{path}"


# ---------------------------------------------------------------------------
# Recognized Indonesian regulation types (~42+ types across national,
# ministerial, institutional, regional, colonial, and judicial categories)
# ---------------------------------------------------------------------------
RECOGNIZED_REGULATION_TYPES: frozenset[str] = frozenset(
    {
        # National core (v1.0-id task scope)
        "UUD",
        "UUD_AMEND",
        "UUDS",
        "TAP_MPR",
        "UU",
        "UUDRT",
        "PENPRES",
        "PERPPU",
        "PP",
        "PERPRES",
        "PUTUSAN_MK",
        # Presidential / executive & judicial
        "KEPPRES",
        "INPRES",
        "PERMA",
        "PERATURAN_MK",
        "PERKETUA_MK",
        "PERSEKJEN_MK",
        "PUTUSAN_MA",
        # Ministerial / institutional / sectoral (background recognition)
        "PERMEN",
        "PMK",
        "PERMENKUM",
        "PERMENKUMHAM",
        "KEPMEN",
        "PERBAN",
        "POJK",
        "PBI",
        "PKPU",
        "KEPKPU",
        "SE",
        "PERKAP",
        "PERPOL",
        "PEROTORITA",
        "PERDIRJEN_LISTRIK",
        "PERDIRJEN_MIGAS",
        "PERDIRJEN_MINERBA",
        "KEPDIRJEN_GEO_SDM",
        "KEPDIRJEN_LISTRIK",
        "KEPDIRJEN_MIGAS",
        "KEPDIRJEN_MINERBA",
        "KEPDIRJEN_PU",
        "KEPSEKJEN_ESDM",
        "PERSEKJEN_ESDM",
        "INDIRJEN_MINERBA",
        "SEDIRJEN_MINERBA",
        # Regional
        "PERDA",
        "PERDA_PROV",
        "PERDA_KAB",
        "PERDAIS",
        "PERDASUS",
        "QANUN",
        "PERGUB",
        "PERBUP",
        "PERWALI",
        # Historical / colonial codifications & KHI
        "KUHPERDATA",
        "KUHD",
        "HIR",
        "RBG",
        "AB",
        "KHI",
    }
)


# ---------------------------------------------------------------------------
# Frozen 1-to-1 unambiguous alias table (normalized lowercase key -> (type, num, year))
# ---------------------------------------------------------------------------
FROZEN_ALIASES: dict[str, tuple[str, str, int]] = {
    # Old Penal Code (KUHP Lama / WvS / UU 1/1946 / UU 73/1958 / Stb. 1915 No. 732)
    "kuhp lama": ("UU", "1", 1946),
    "wvs": ("UU", "1", 1946),
    "wetboek van strafrecht": ("UU", "1", 1946),
    "wetboek van strafrecht voor nederlandsch indie": ("UU", "1", 1946),
    "stb 1915 no 732": ("UU", "1", 1946),
    "stb 1915 nomor 732": ("UU", "1", 1946),
    "staatsblad 1915 no 732": ("UU", "1", 1946),
    "staatsblad 1915 nomor 732": ("UU", "1", 1946),
    "staatsblad tahun 1915 nomor 732": ("UU", "1", 1946),
    # New Penal Code (KUHP 2023 / KUHP Baru)
    "kuhp 2023": ("UU", "1", 2023),
    "kuhp baru": ("UU", "1", 2023),
    "kuhp nasional": ("UU", "1", 2023),
    # UU PDP (only one Personal Data Protection Law in Indonesia)
    "uu pdp": ("UU", "27", 2022),
    "undang undang pdp": ("UU", "27", 2022),
    "uu pelindungan data pribadi": ("UU", "27", 2022),
    "undang undang pelindungan data pribadi": ("UU", "27", 2022),
    # 1945 Constitution (original/consolidated reference)
    "uud 1945": ("UUD", "1945", 1945),
    "uud tahun 1945": ("UUD", "1945", 1945),
    "uud nri 1945": ("UUD", "1945", 1945),
    "uud nri tahun 1945": ("UUD", "1945", 1945),
    "uud negara republik indonesia tahun 1945": ("UUD", "1945", 1945),
    "uud ri 1945": ("UUD", "1945", 1945),
    "uud ri tahun 1945": ("UUD", "1945", 1945),
    "undang undang dasar 1945": ("UUD", "1945", 1945),
    "undang undang dasar tahun 1945": ("UUD", "1945", 1945),
    "undang undang dasar negara republik indonesia tahun 1945": ("UUD", "1945", 1945),
    "undang undang dasar negara republik indonesia 1945": ("UUD", "1945", 1945),
    # UUD 1945 Amendments (I-IV)
    "perubahan pertama uud 1945": ("UUD_AMEND", "1", 1999),
    "perubahan pertama uud nri 1945": ("UUD_AMEND", "1", 1999),
    "perubahan pertama uud nri tahun 1945": ("UUD_AMEND", "1", 1999),
    "perubahan pertama uud negara republik indonesia tahun 1945": ("UUD_AMEND", "1", 1999),
    "perubahan pertama undang undang dasar negara republik indonesia tahun 1945": ("UUD_AMEND", "1", 1999),
    "perubahan i uud 1945": ("UUD_AMEND", "1", 1999),
    "perubahan ke 1 uud 1945": ("UUD_AMEND", "1", 1999),
    "amandemen i uud 1945": ("UUD_AMEND", "1", 1999),
    "amandemen pertama uud 1945": ("UUD_AMEND", "1", 1999),
    "amandemen ke 1 uud 1945": ("UUD_AMEND", "1", 1999),
    "amandemen 1 uud 1945": ("UUD_AMEND", "1", 1999),
    "perubahan kedua uud 1945": ("UUD_AMEND", "2", 2000),
    "perubahan kedua uud nri 1945": ("UUD_AMEND", "2", 2000),
    "perubahan kedua uud nri tahun 1945": ("UUD_AMEND", "2", 2000),
    "perubahan kedua uud negara republik indonesia tahun 1945": ("UUD_AMEND", "2", 2000),
    "perubahan kedua undang undang dasar negara republik indonesia tahun 1945": ("UUD_AMEND", "2", 2000),
    "perubahan ii uud 1945": ("UUD_AMEND", "2", 2000),
    "perubahan ke 2 uud 1945": ("UUD_AMEND", "2", 2000),
    "amandemen ii uud 1945": ("UUD_AMEND", "2", 2000),
    "amandemen kedua uud 1945": ("UUD_AMEND", "2", 2000),
    "amandemen ke 2 uud 1945": ("UUD_AMEND", "2", 2000),
    "amandemen 2 uud 1945": ("UUD_AMEND", "2", 2000),
    "perubahan ketiga uud 1945": ("UUD_AMEND", "3", 2001),
    "perubahan ketiga uud nri 1945": ("UUD_AMEND", "3", 2001),
    "perubahan ketiga uud nri tahun 1945": ("UUD_AMEND", "3", 2001),
    "perubahan ketiga uud negara republik indonesia tahun 1945": ("UUD_AMEND", "3", 2001),
    "perubahan ketiga undang undang dasar negara republik indonesia tahun 1945": ("UUD_AMEND", "3", 2001),
    "perubahan iii uud 1945": ("UUD_AMEND", "3", 2001),
    "perubahan ke 3 uud 1945": ("UUD_AMEND", "3", 2001),
    "amandemen iii uud 1945": ("UUD_AMEND", "3", 2001),
    "amandemen ketiga uud 1945": ("UUD_AMEND", "3", 2001),
    "amandemen ke 3 uud 1945": ("UUD_AMEND", "3", 2001),
    "amandemen 3 uud 1945": ("UUD_AMEND", "3", 2001),
    "perubahan keempat uud 1945": ("UUD_AMEND", "4", 2002),
    "perubahan keempat uud nri 1945": ("UUD_AMEND", "4", 2002),
    "perubahan keempat uud nri tahun 1945": ("UUD_AMEND", "4", 2002),
    "perubahan keempat uud negara republik indonesia tahun 1945": ("UUD_AMEND", "4", 2002),
    "perubahan keempat undang undang dasar negara republik indonesia tahun 1945": ("UUD_AMEND", "4", 2002),
    "perubahan iv uud 1945": ("UUD_AMEND", "4", 2002),
    "perubahan ke 4 uud 1945": ("UUD_AMEND", "4", 2002),
    "amandemen iv uud 1945": ("UUD_AMEND", "4", 2002),
    "amandemen keempat uud 1945": ("UUD_AMEND", "4", 2002),
    "amandemen ke 4 uud 1945": ("UUD_AMEND", "4", 2002),
    "amandemen 4 uud 1945": ("UUD_AMEND", "4", 2002),
    # UUDS 1950
    "uuds 1950": ("UUDS", "1950", 1950),
    "undang undang dasar sementara 1950": ("UUDS", "1950", 1950),
    "undang undang dasar sementara tahun 1950": ("UUDS", "1950", 1950),
    # Colonial codifications & KHI (for background validation)
    "kuhperdata": ("KUHPERDATA", "23", 1847),
    "kuh perdata": ("KUHPERDATA", "23", 1847),
    "kuhper": ("KUHPERDATA", "23", 1847),
    "kuhpdt": ("KUHPERDATA", "23", 1847),
    "bw": ("KUHPERDATA", "23", 1847),
    "burgerlijk wetboek": ("KUHPERDATA", "23", 1847),
    "kitab undang undang hukum perdata": ("KUHPERDATA", "23", 1847),
    "kuhd": ("KUHD", "23", 1847),
    "wvk": ("KUHD", "23", 1847),
    "wetboek van koophandel": ("KUHD", "23", 1847),
    "kitab undang undang hukum dagang": ("KUHD", "23", 1847),
    "hir": ("HIR", "44", 1941),
    "herziene inlandsch reglement": ("HIR", "44", 1941),
    "rbg": ("RBG", "227", 1927),
    "rechtsreglement voor de buitengewesten": ("RBG", "227", 1927),
    "ab": ("AB", "23", 1847),
    "algemeene bepalingen": ("AB", "23", 1847),
    "khi": ("KHI", "1", 1991),
    "kompilasi hukum islam": ("KHI", "1", 1991),
}

# Post-parse canonical statutory folds (e.g., UU 73/1958 extended UU 1/1946 nationwide)
_POST_PARSE_WORK_FOLDS: dict[tuple[str, str, int], tuple[str, str, int]] = {
    ("UU", "73", 1958): ("UU", "1", 1946),
}

# ---------------------------------------------------------------------------
# Explicitly rejected ambiguous bare nicknames (PLAN.md §2 Law 5 & §6)
# ---------------------------------------------------------------------------
AMBIGUOUS_ALIASES: frozenset[str] = frozenset(
    {
        "kuhp",
        "kitab undang undang hukum pidana",
        "kuhap",
        "kitab undang undang hukum acara pidana",
        "uu cipta kerja",
        "uu ciptaker",
        "undang undang cipta kerja",
        "omnibus law",
        "omnibus law cipta kerja",
        "uu ite",
        "undang undang ite",
        "uu informasi dan transaksi elektronik",
        "uu ketenagakerjaan",
        "undang undang ketenagakerjaan",
        "uu naker",
        "uu kesehatan",
        "undang undang kesehatan",
        "uu asn",
        "undang undang asn",
        "uu aparatur sipil negara",
        "uu pemilu",
        "undang undang pemilu",
        "uu pemilihan umum",
        "uu pemda",
        "uu pemerintahan daerah",
        "undang undang pemerintahan daerah",
        "uud",
        "undang undang dasar",
    }
)


# ---------------------------------------------------------------------------
# Roman numeral utilities
# ---------------------------------------------------------------------------
_ROMAN_VALS = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]
_ROMAN_RE = re.compile(r"^[IVXLCDM]+$", re.IGNORECASE)


def _int_to_roman(n: int) -> str:
    if n <= 0 or n > 3999:
        raise ValueError(f"Cannot convert {n} to Roman numeral")
    out: list[str] = []
    rem = n
    for val, sym in _ROMAN_VALS:
        while rem >= val:
            out.append(sym)
            rem -= val
    return "".join(out)


def _is_valid_roman(s: str) -> bool:
    return bool(
        re.fullmatch(
            r"M{0,3}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})",
            s.upper(),
        )
        and s
    )


def strip_leading_zeros_number(s: str | int) -> str:
    """Strip leading zeros from numeric segments while preserving structure.

    Examples:
        "005" -> "5"
        "001/2023" -> "1/2023"
        "001A" -> "1A"
        "00" -> "0"
        "001-021-022/PUU-I/2003" -> "1-21-22/PUU-I/2003"
        "005/PMK.010/2022" -> "5/PMK.10/2022"
        "XI" -> "XI"
    """
    text = str(s).strip()
    if not text:
        return ""
    return re.sub(r"\d+", lambda m: str(int(m.group(0))), text)


# ---------------------------------------------------------------------------
# Putusan MK perkara_number normalization
# ---------------------------------------------------------------------------
_MK_PREFIX_RE = re.compile(
    r"^\s*(?:(?:putusan|ketetapan)\s+)?(?:mahkamah\s+konstitusi(?:\s+(?:republik\s+indonesia|ri))?|mkri|mk)\s*",
    re.IGNORECASE,
)
_NO_PREFIX_RE = re.compile(r"^\s*(?:nomor|no\.?)\s*", re.IGNORECASE)
_MK_PERKARA_FULL_RE = re.compile(
    r"^(\d{1,4}(?:[.\-]\d{1,4}){0,5})\s*/\s*"
    r"((?:PUU|SKLN|PHPU|PHP)(?:[.\-/][A-Z0-9.\-]+)*?)\s*/\s*"
    r"(\d{4})$",
    re.IGNORECASE,
)
_PN_SEP_RE = re.compile(r"[^A-Z0-9]+")


def normalize_perkara_number(raw: str) -> tuple[str, list[str]]:
    """Normalize a Putusan MK perkara number and expand joined dockets.

    Strips `Putusan MK`, `Mahkamah Konstitusi`, `RI`, `Nomor`/`No.`, trailing
    parentheticals/dates/`tentang ...`, and leading zeros from purely numeric
    segments. Expands joined dockets (e.g. `001-021-022/PUU-I/2003`) into
    individual canonical component numbers.

    Returns:
        `(canonical_perkara, expanded_dockets)`
        e.g. `("3/PUU-IV/2006", ["3/PUU-IV/2006"])`
        e.g. `("1-21-22/PUU-I/2003", ["1/PUU-I/2003", "21/PUU-I/2003", "22/PUU-I/2003"])`
    """
    if not raw or not str(raw).strip():
        raise CitationNormalizationError("empty_input", "Empty Putusan MK perkara number", raw)

    text = str(raw).split("\n", 1)[0].strip()
    # Strip trailing parentheticals, tanggal ..., tentang ...
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    text = re.sub(r"\s+(?:tentang|tanggal|tgl\.?)\b.*$", "", text, flags=re.IGNORECASE).strip()
    # Strip Putusan MK / Mahkamah Konstitusi / RI / Nomor prefixes iteratively
    prev = None
    while prev != text:
        prev = text
        text = _MK_PREFIX_RE.sub("", text).strip()
        text = _NO_PREFIX_RE.sub("", text).strip()
        text = re.sub(r"^(?:ri|republik\s+indonesia)\s+", "", text, flags=re.IGNORECASE).strip()

    # Collapse whitespace around slashes and hyphens
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s*-\s*", "-", text)

    m = _MK_PERKARA_FULL_RE.fullmatch(text)
    if not m:
        raise CitationNormalizationError(
            "unparseable",
            f"Not a valid Putusan MK perkara number: {raw!r}",
            raw,
        )

    seq_raw, lane_raw, year_str = m.group(1), m.group(2).upper(), m.group(3)
    year = int(year_str)
    if year < 2003 or year > 2100:
        raise CitationNormalizationError(
            "unparseable",
            f"Out-of-range MK registration year {year} in {raw!r}",
            raw,
        )

    # Strip leading zeros from numeric tokens in sequence and lane
    # Preserve dot vs hyphen separators inside seq_raw while normalizing zeros
    seq_canon = strip_leading_zeros_number(seq_raw)
    lane_canon = strip_leading_zeros_number(lane_raw)
    canonical = f"{seq_canon}/{lane_canon}/{year_str}"

    # Expand joined dockets like 001-021-022/PUU-I/2003 (purely hyphen-separated integers)
    if "-" in seq_canon and all(part.isdigit() for part in seq_canon.split("-")):
        parts = [str(int(p)) for p in seq_canon.split("-")]
        expanded = []
        for p in parts:
            comp = f"{p}/{lane_canon}/{year_str}"
            if comp not in expanded:
                expanded.append(comp)
        return canonical, expanded

    return canonical, [canonical]


def perkara_key(raw: str) -> str:
    """Return hyphenated comparison key matching Pasal.id `court_decision_meta.perkara_key`."""
    canonical, _ = normalize_perkara_number(raw)
    s = _PN_SEP_RE.sub("-", canonical.upper())
    toks = [t for t in s.split("-") if t]
    return "-".join(str(int(t)) if t.isdigit() else t for t in toks)


def _looks_like_mk_citation(text: str) -> bool:
    t = text.strip()
    if re.match(
        r"^(?:(?:putusan|ketetapan)\s+)?(?:mahkamah\s+konstitusi|mkri\b|mk\s+(?:no\.?|nomor|\d))",
        t,
        re.IGNORECASE,
    ):
        return True
    # Bare perkara number without leading statute/Pasal keyword
    stripped = re.sub(r"\s+(?:tentang|tanggal|tgl\.?)\b.*$", "", t, flags=re.IGNORECASE).strip()
    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", stripped).strip()
    stripped = _NO_PREFIX_RE.sub("", stripped).strip()
    stripped = re.sub(r"\s*/\s*", "/", stripped)
    return bool(_MK_PERKARA_FULL_RE.fullmatch(stripped))


# ---------------------------------------------------------------------------
# Indonesian numeric parser
# ---------------------------------------------------------------------------
_MAGNITUDE_SUFFIXES: list[tuple[re.Pattern[str], float]] = [
    (re.compile(r"\s*(?:triliun|trilyun)\b", re.IGNORECASE), 1_000_000_000_000.0),
    (re.compile(r"\s*(?:miliar|milyar)\b", re.IGNORECASE), 1_000_000_000.0),
    (re.compile(r"\s*juta\b", re.IGNORECASE), 1_000_000.0),
    (re.compile(r"\s*ribu\b", re.IGNORECASE), 1_000.0),
]


def parse_indonesian_number(raw: str | int | float) -> float:
    """Parse Indonesian-formatted numbers accurately without `float()` corruption.

    Examples:
        `Rp1.000.000,50` -> `1000000.5`
        `Rp1.000.000,-`  -> `1000000.0`
        `Rp1,5 miliar`   -> `1500000000.0`
        `12,5%`          -> `12.5`
        `Rp 500 juta`    -> `500000000.0`
    """
    if isinstance(raw, bool):
        raise ValueError("Boolean is not a valid Indonesian numeric value")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite number: {raw!r}")
        return val
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Empty or invalid numeric string: {raw!r}")

    s = raw.strip()
    # Strip leading currency prefixes (Rp, Rp., IDR)
    s = re.sub(r"^(?:rp\.?|idr)\s*", "", s, flags=re.IGNORECASE).strip()
    # Strip trailing rupiah dash notation (,- or ,—)
    s = re.sub(r",\s*[-–—]\s*$", "", s).strip()
    # Strip trailing percent sign / persen
    s = re.sub(r"\s*(?:%|persen)\s*$", "", s, flags=re.IGNORECASE).strip()
    # Strip trailing currency word rupiah
    s = re.sub(r"\s*rupiah\s*$", "", s, flags=re.IGNORECASE).strip()

    # Check magnitude suffix (ribu, juta, miliar, triliun)
    multiplier = 1.0
    for pat, mult in _MAGNITUDE_SUFFIXES:
        m = pat.search(s)
        if m:
            multiplier = mult
            s = (s[: m.start()] + s[m.end() :]).strip()
            break

    # Normalize internal spaces
    s = s.replace(" ", "")
    if not s:
        raise ValueError(f"No numeric digits found in {raw!r}")

    sign = 1.0
    if s.startswith("-"):
        sign = -1.0
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]

    if not re.fullmatch(r"\d[\d.,]*", s):
        raise ValueError(f"Unparseable Indonesian number: {raw!r}")

    # Disambiguate '.' and ',' separators
    if "." in s and "," in s:
        last_dot = s.rfind(".")
        last_comma = s.rfind(",")
        if last_comma > last_dot:
            # Indonesian style: 1.000.000,50
            cleaned = s.replace(".", "").replace(",", ".")
        else:
            # English style: 1,000,000.50
            cleaned = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) > 2:
            # Multiple commas -> thousands separators (English 1,234,567)
            if all(len(p) == 3 for p in parts[1:]):
                cleaned = "".join(parts)
            else:
                raise ValueError(f"Invalid comma grouping in {raw!r}")
        else:
            # Single comma -> Indonesian decimal separator (1,5 or 12,50 or 1,500)
            cleaned = s.replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2:
            # Multiple dots -> Indonesian thousands separators (1.000.000)
            if all(len(p) == 3 for p in parts[1:]):
                cleaned = "".join(parts)
            else:
                raise ValueError(f"Invalid dot grouping in {raw!r}")
        else:
            # Single dot: 3 digits after dot AND leading part <= 3 digits -> Indonesian thousands (e.g. 1.500, 500.000)
            # Otherwise decimal point (e.g. 12.5, 0.25, 1.5)
            head, tail = parts
            cleaned = (
                head + tail
                if len(tail) == 3 and 1 <= len(head) <= 3 and head != "0"
                else s
            )
    else:
        cleaned = s

    val = sign * float(cleaned) * multiplier
    if not math.isfinite(val):
        raise ValueError(f"Non-finite number parsed from {raw!r}")
    return val


# ---------------------------------------------------------------------------
# Statutory citation normalization helpers
# ---------------------------------------------------------------------------
_INTERNAL_SLUG_RE = re.compile(
    r"^(?:/akn/|"
    r"(?:uu|pp|perppu|perpres|uud|tap-mpr|uudrt|penpres|permen|pmk|pojk|pbi|perda|pergub|perbup|perwali|keppres|inpres)-\d+-\d{4}\b|"
    r"1945/P[1-4]\b)",
    re.IGNORECASE,
)
_JUNCTO_RE = re.compile(r"\b(?:jo\.?|juncto|junctis|jis\.?)(?=\s|$)", re.IGNORECASE)

# Provision range / multi-item rejection regexes
_RANGE_PATTERNS: list[re.Pattern[str]] = [
    # Pasal 1-10, Pasal 1 - 10, Pasal 1–10, Pasal 27A-27B
    re.compile(r"\bpasal\s+\d+[A-Za-z]{0,2}\s*[-–—]\s*\d+", re.IGNORECASE),
    re.compile(r"\bpasal\s+[IVXLCDM]+\s*[-–—]\s*[IVXLCDM]+\b", re.IGNORECASE),
    # s.d. / s/d / sampai dengan
    re.compile(r"\b(?:s\.?\s*d\.?|s/d|sampai(?:\s+dengan)?)\b", re.IGNORECASE),
    # ayat (1)-(3) or ayat 1-3
    re.compile(r"\bayat\s*\(?\d+\)?\s*[-–—]\s*\(?\d+\)?", re.IGNORECASE),
    # huruf a-c or angka 1-5
    re.compile(r"\b(?:huruf|butir)\s+[a-z]\s*[-–—]\s*[a-z]\b", re.IGNORECASE),
    re.compile(r"\bangka\s+\d+\s*[-–—]\s*\d+", re.IGNORECASE),
    # Comma / 'dan' multi-provision lists: Pasal 1, 2 | Pasal 1 dan 2 | Pasal 1 dan Pasal 2
    re.compile(r"\bpasal\s+\d+[A-Za-z]{0,2}\s*(?:,|dan|&)\s*(?:pasal\s+)?\d+", re.IGNORECASE),
    re.compile(r"\bayat\s*\(?\d+\)?\s*(?:,|dan|&)\s*(?:ayat\s*)?\(?\d+\)?", re.IGNORECASE),
    re.compile(r"\bhuruf\s+[a-z]\s*(?:,|dan|&)\s*(?:huruf\s+)?[a-z]\b", re.IGNORECASE),
    re.compile(r"\bangka\s+\d+\s*(?:,|dan|&)\s*(?:angka\s+)?\d+", re.IGNORECASE),
    # Semicolon separating multiple citations
    re.compile(r";"),
]

# Ordered instrument type prefixes (longest/most-specific FIRST!)
# Tuple: (regex_pattern, canonical_type_code, allows_issuing_body_qualifier)
_TYPE_SPECS: list[tuple[str, str, bool]] = [
    # Constitutional / MPR
    (r"ketetapan\s+majelis\s+permusyawaratan\s+rakyat\s+sementara", "TAP_MPR", False),
    (r"ketetapan\s+majelis\s+permusyawaratan\s+rakyat", "TAP_MPR", False),
    (r"ketetapan\s+mprs?", "TAP_MPR", False),
    (r"tap\.?\s+mprs?", "TAP_MPR", False),
    (r"tap_mpr", "TAP_MPR", False),
    # Perppu & UU Darurat (MUST precede UU and PP!)
    (r"peraturan\s+pemerintah\s+pengganti\s+undang[\-\s]+undang", "PERPPU", False),
    (r"perppu", "PERPPU", False),
    (r"perpu", "PERPPU", False),
    (r"undang[\-\s]+undang\s+darurat", "UUDRT", False),
    (r"uu\s+darurat", "UUDRT", False),
    (r"uu\s+drt\.?", "UUDRT", False),
    (r"uudrt", "UUDRT", False),
    # Penetapan Presiden
    (r"penetapan\s+presiden", "PENPRES", False),
    (r"penpres", "PENPRES", False),
    (r"pnps", "PENPRES", False),
    # Standard National Statutory Laws
    (r"undang[\-\s]+undang", "UU", False),
    (r"uu", "UU", False),
    (r"peraturan\s+pemerintah", "PP", False),
    (r"pp", "PP", False),
    (r"peraturan\s+presiden", "PERPRES", False),
    (r"perpres", "PERPRES", False),
    (r"keputusan\s+presiden", "KEPPRES", False),
    (r"keppres", "KEPPRES", False),
    (r"instruksi\s+presiden", "INPRES", False),
    (r"inpres", "INPRES", False),
    # Constitutional Court Regulations — STRICTLY DISTINCT FROM PMK (Finance Minister)!
    (r"peraturan\s+ketua\s+mahkamah\s+konstitusi", "PERKETUA_MK", False),
    (r"peraturan\s+ketua\s+mk", "PERKETUA_MK", False),
    (r"perketua_mk", "PERKETUA_MK", False),
    (r"peraturan\s+sekretaris\s+jenderal\s+mahkamah\s+konstitusi", "PERSEKJEN_MK", False),
    (r"peraturan\s+sekjen\s+mk", "PERSEKJEN_MK", False),
    (r"persekjen_mk", "PERSEKJEN_MK", False),
    (r"peraturan\s+mahkamah\s+konstitusi", "PERATURAN_MK", False),
    (r"peraturan\s+mk", "PERATURAN_MK", False),
    (r"peraturan_mk", "PERATURAN_MK", False),
    (r"permk", "PERATURAN_MK", False),
    (
        r"pmk\s*\(\s*(?:mahkamah\s+konstitusi|mk)(?:\s+(?:ri|republik\s+indonesia))?\s*\)",
        "PERATURAN_MK",
        False,
    ),
    (r"pmk\s+(?:mahkamah\s+konstitusi|mk)", "PERATURAN_MK", False),
    # Supreme Court
    (r"peraturan\s+mahkamah\s+agung", "PERMA", False),
    (r"perma", "PERMA", False),
    # Finance Minister Regulation (PMK) — STRICTLY DISTINCT FROM PERATURAN_MK!
    (r"peraturan\s+menteri\s+keuangan", "PMK", False),
    (r"permenkeu", "PMK", False),
    (r"pmk", "PMK", False),
    # Law / Human Rights Ministries
    (r"peraturan\s+menteri\s+hukum\s+dan\s+hak\s+asasi\s+manusia", "PERMENKUMHAM", False),
    (r"permenkumham", "PERMENKUMHAM", False),
    (r"peraturan\s+menteri\s+hukum", "PERMENKUM", False),
    (r"permenkum", "PERMENKUM", False),
    # General Ministerial Regulations & Decisions (with optional ministry qualifier)
    (r"peraturan\s+menteri", "PERMEN", True),
    (r"permen[a-z\-]+", "PERMEN", False),
    (r"permen", "PERMEN", True),
    (r"keputusan\s+menteri", "KEPMEN", True),
    (r"kepmen[a-z]*", "KEPMEN", True),
    # Institutional / Financial / Electoral / Police / IKN
    (r"peraturan\s+otoritas\s+jasa\s+keuangan", "POJK", False),
    (r"peraturan\s+ojk", "POJK", False),
    (r"pojk", "POJK", False),
    (r"peraturan\s+bank\s+indonesia", "PBI", False),
    (r"pbi", "PBI", False),
    (r"peraturan\s+komisi\s+pemilihan\s+umum", "PKPU", False),
    (r"peraturan\s+kpu", "PKPU", False),
    (r"pkpu", "PKPU", False),
    (r"keputusan\s+komisi\s+pemilihan\s+umum", "KEPKPU", False),
    (r"keputusan\s+kpu", "KEPKPU", False),
    (r"kepkpu", "KEPKPU", False),
    (r"peraturan\s+kepolisian(?:\s+negara\s+republik\s+indonesia)?", "PERPOL", False),
    (r"perpol", "PERPOL", False),
    (r"peraturan\s+kapolri", "PERKAP", False),
    (r"perkap", "PERKAP", False),
    (r"peraturan\s+(?:kepala\s+)?otorita\s+ikn", "PEROTORITA", False),
    (r"perotorita", "PEROTORITA", False),
    (r"peraturan\s+(?:badan|lembaga|komisi)", "PERBAN", True),
    (r"peraturan\s+kepala", "PERBAN", True),
    (
        r"peraturan\s+(?:bpom|bpn|lkpp|bkpm|bkn|bnpb|bpk|bpkp|bps|brin|bmkg|bappenas|bssn|basarnas|bnn|kpk|kppu|ombudsman|komnas\s+ham)",
        "PERBAN",
        True,
    ),
    (r"perban", "PERBAN", True),
    # Director-General / Secretary-General ESDM & Circulars
    (r"surat\s+edaran", "SE", True),
    (r"se\.?(?:ma|ojk|bi|mk|men[a-z]*|dirjen[a-z]*)?", "SE", True),
    (r"peraturan\s+direktur\s+jenderal", "PERDIRJEN_MINERBA", True),
    (r"keputusan\s+direktur\s+jenderal", "KEPDIRJEN_MINERBA", True),
    # Regional Regulations (with optional province/city/regency qualifier)
    (r"peraturan\s+daerah\s+istimewa", "PERDAIS", True),
    (r"perdais", "PERDAIS", True),
    (r"peraturan\s+daerah\s+khusus", "PERDASUS", True),
    (r"perdasus", "PERDASUS", True),
    (r"peraturan\s+daerah\s+provinsi", "PERDA_PROV", True),
    (r"perda\s+provinsi", "PERDA_PROV", True),
    (r"peraturan\s+daerah\s+(?:kabupaten|kota)", "PERDA_KAB", True),
    (r"perda\s+(?:kabupaten|kota)", "PERDA_KAB", True),
    (r"peraturan\s+daerah", "PERDA", True),
    (r"perda_prov", "PERDA_PROV", True),
    (r"perda_kab", "PERDA_KAB", True),
    (r"perda", "PERDA", True),
    (r"qanun", "QANUN", True),
    (r"peraturan\s+gubernur", "PERGUB", True),
    (r"pergub", "PERGUB", True),
    (r"peraturan\s+bupati", "PERBUP", True),
    (r"perbup", "PERBUP", True),
    (r"peraturan\s+wali\s*kota", "PERWALI", True),
    (r"perwali", "PERWALI", True),
]

# Precompile numbered instrument regexes
# Number formats supported:
#   - Standard: No. 11 Tahun 2008 | Nomor 11 Tahun 2008 | 11 Tahun 2008 | 11/2008
#   - Intermediate code: 168/PMK.03/2023 | 11/POJK.03/2020 | 1/PNPS/1965 | XI/MPR/1998 | XXV/MPRS/1966 | 1/PNPS/Tahun 1965
#   - Bank Indonesia PBI: 23/6/PBI/2021
_NUMBER_YEAR_TAIL = (
    r"(?:"
    r"(?:(?:nomor|no\.?)\s+)?"
    r"(?P<num_pbi>\d{1,3}/\d{1,3})\s*/\s*PBI\s*/\s*(?:tahun\s+)?(?P<year_pbi>\d{4})"
    r"|"
    r"(?:(?:nomor|no\.?)\s+)?"
    r"(?P<num_bi_se>\d{1,3}/\d{1,3})\s*/\s*(?P<mid_bi_se>[A-Z][A-Z0-9.]{0,11})\s*/\s*(?:tahun\s+)?(?P<year_bi_se>\d{4})"
    r"|"
    r"(?:(?:nomor|no\.?)\s+)?"
    r"(?P<num_mid>(?:\d{1,4}[A-Za-z]?|[IVXLCDM]{1,7}))\s*/\s*"
    r"(?P<mid_code>MPRS?|PNPS|PMK(?:\.\d+)?|POJK(?:\.\d+)?|SE(?:\.[A-Z0-9]+)?|PERMEN[A-Z0-9.]*|KPU|RI|[A-Z]{2,12}(?:\.\d+)?)\s*/\s*"
    r"(?:tahun\s+)?(?P<year_mid>\d{4})"
    r"|"
    r"(?:(?:nomor|no\.?)\s+)?"
    r"(?P<num_th>(?:\d{1,4}[A-Za-z]?|[IVXLCDM]{1,7}))\s+tahun\s+(?P<year_th>\d{4})"
    r"|"
    r"(?:(?:nomor|no\.?)\s+)?"
    r"(?P<num_sl>(?:\d{1,4}[A-Za-z]?|[IVXLCDM]{1,7}))\s*/\s*(?P<year_sl>\d{4})"
    r")"
)

_COMPILED_TYPE_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for _pat, _code, _allows_qual in _TYPE_SPECS:
    if _allows_qual:
        # Optional issuing body qualifier (up to 8 non-digit words before Nomor/No./digit)
        _qual = r"(?:\s+(?!(?:nomor|no\.?|tahun|pasal|ayat|huruf|angka)\b)[A-Za-z][A-Za-z.\-/]*){0,8}"
    else:
        _qual = r"(?:\s+(?:ri|republik\s+indonesia))?"
    _full = re.compile(
        rf"(?<![A-Za-z0-9])(?:{_pat}){_qual}\s+{_NUMBER_YEAR_TAIL}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    _COMPILED_TYPE_PATTERNS.append((_full, _code))

# Historical Indonesian statutory alias: "UU No. X Prp Tahun Y" / "UU X/Prp/Y" -> PERPPU
# (Must run BEFORE standard UU matching so "UU 2/Prp/1960" is not captured as UU.)
_UU_PRP_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:undang[\-\s]+undang|uu)(?:\s+(?:ri|republik\s+indonesia))?\s+"
    r"(?:(?:nomor|no\.?)\s+)?(?P<num>\d{1,4}[A-Za-z]?)"
    r"(?:\s*/\s*prp\.?\s*/\s*|\s+prp\.?\s+(?:tahun\s+)?|\s+prp\.?\s*/\s*)"
    r"(?:tahun\s+)?(?P<year>\d{4})(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Bare / slug-composite sectoral & circular citations without standard leading type words
_BARE_COMPOSITE_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    # Kemenkeu PMK: "214-pmk-04-2008", "PMK 214-pmk-04-2008", "168/PMK.03/2023"
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:(?:pmk|permenkeu)(?:\s+(?:nomor|no\.?))?\s+)?"
            r"(?P<num>\d{1,4}[A-Za-z]?)-pmk-\d{1,3}-(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "PMK",
        "plain",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?P<num>\d{1,4}[A-Za-z]?)\s*/\s*PMK(?:\.\d{1,3})?\s*/\s*(?:tahun\s+)?(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "PMK",
        "plain",
    ),
    # OJK POJK: "63-pojk-05-2016", "POJK 63-pojk-05-2016", "11/POJK.03/2020"
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:(?:pojk|peraturan\s+ojk)(?:\s+(?:nomor|no\.?))?\s+)?"
            r"(?P<num>\d{1,4}[A-Za-z]?)-pojk-\d{1,3}-(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "POJK",
        "plain",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?P<num>\d{1,4}[A-Za-z]?)\s*/\s*POJK(?:\.\d{1,3})?\s*/\s*(?:tahun\s+)?(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "POJK",
        "plain",
    ),
    # Bank Indonesia PBI: "22/23/PBI/2020", "9/PBI/2023", "PBI 22/23/2020"
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?P<num>\d{1,3}/\d{1,3}|\d{1,4}[A-Za-z]?)\s*/\s*PBI\s*/\s*(?:tahun\s+)?(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "PBI",
        "plain",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:peraturan\s+bank\s+indonesia|pbi)(?:\s+(?:ri|republik\s+indonesia))?\s+"
            r"(?:(?:nomor|no\.?)\s+)?(?P<num>\d{1,3}/\d{1,3})\s*/\s*(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "PBI",
        "plain",
    ),
    # SE / SEOJK / SEMA / SEBI composite & slug forms (preserving full composite number!)
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:(?:seojk|se\.?\s*ojk|se)(?:\s+(?:nomor|no\.?))?\s+)?"
            r"(?P<num>\d{1,4}[A-Za-z]?)-?seojk-?(?P<unit>\d{1,3})-?(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "SE",
        "seojk_slug",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?:(?:sema|se\.?\s*ma)(?:\s+(?:nomor|no\.?))?\s+)?"
            r"(?P<num>\d{1,4}[A-Za-z]?)-sema-(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "SE",
        "sema_slug",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])(?P<num>\d{1,4}[A-Za-z]?)\s*/\s*(?P<mid>SE(?:OJK|MA|BI|MK)(?:\.\d{1,3})?)\s*/\s*(?:tahun\s+)?(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "SE",
        "se_mid",
    ),
    (
        re.compile(
            r"(?<![A-Za-z0-9])SE-(?P<num>\d{1,4}[A-Za-z]?)\s*/\s*(?P<mid>[A-Z][A-Z0-9.]{0,11})\s*/\s*(?:tahun\s+)?(?P<year>\d{4})(?![A-Za-z0-9])",
            re.IGNORECASE,
        ),
        "SE",
        "se_mid",
    ),
]


_PERMEN_ISSUER_ALIASES: dict[str, str] = {
    "kes": "kesehatan",
    "kesehatan": "kesehatan",
    "dag": "perdagangan",
    "perdagangan": "perdagangan",
    "hub": "perhubungan",
    "perhubungan": "perhubungan",
    "aker": "ketenagakerjaan",
    "naker": "ketenagakerjaan",
    "akertrans": "ketenagakerjaan",
    "ketenagakerjaan": "ketenagakerjaan",
    "tenaga_kerja": "ketenagakerjaan",
    "tenaga_kerja_dan_transmigrasi": "ketenagakerjaan",
    "keu": "keuangan",
    "keuangan": "keuangan",
    "dikbud": "dikbud",
    "pendidikan_dan_kebudayaan": "dikbud",
    "dikbudristek": "dikbudristek",
    "pendidikan_kebudayaan_riset_dan_teknologi": "dikbudristek",
    "esdm": "esdm",
    "energi_dan_sumber_daya_mineral": "esdm",
    "pupr": "pupr",
    "pekerjaan_umum_dan_perumahan_rakyat": "pupr",
    "lhk": "lhk",
    "lingkungan_hidup_dan_kehutanan": "lhk",
    "lh": "lingkungan_hidup",
    "lingkungan_hidup": "lingkungan_hidup",
    "kominfo": "kominfo",
    "komunikasi_dan_informatika": "kominfo",
    "komdigi": "komdigi",
    "komunikasi_dan_digital": "komdigi",
    "perin": "perindustrian",
    "perindustrian": "perindustrian",
    "ag": "agama",
    "agama": "agama",
    "dagri": "dalam_negeri",
    "dalam_negeri": "dalam_negeri",
    "lu": "luar_negeri",
    "luar_negeri": "luar_negeri",
    "han": "pertahanan",
    "pertahanan": "pertahanan",
    "tan": "pertanian",
    "pertanian": "pertanian",
    "kp": "kkp",
    "kkp": "kkp",
    "kelautan_dan_perikanan": "kkp",
    "panrb": "pan_rb",
    "pan_rb": "pan_rb",
    "pendayagunaan_aparatur_negara_dan_reformasi_birokrasi": "pan_rb",
    "atr": "atr_bpn",
    "atr_bpn": "atr_bpn",
    "agraria_dan_tata_ruang": "atr_bpn",
    "agraria_dan_tata_ruang_kepala_badan_pertanahan_nasional": "atr_bpn",
    "kumham": "kumham",
    "hukum_dan_hak_asasi_manusia": "kumham",
    "kum": "hukum",
    "hukum": "hukum",
    "setneg": "setneg",
    "sos": "sosial",
    "sosial": "sosial",
    "parekraf": "parekraf",
    "pora": "pora",
    "bumn": "bumn",
    "pppa": "pppa",
    "desa": "desa",
    "pkp": "pkp",
    "imipas": "imipas",
}

_PERBAN_ISSUER_ALIASES: dict[str, str] = {
    "bpom": "bpom",
    "pengawas_obat_dan_makanan": "bpom",
    "badan_pengawas_obat_dan_makanan": "bpom",
    "bpn": "bpn",
    "pertanahan_nasional": "bpn",
    "badan_pertanahan_nasional": "bpn",
    "lkpp": "lkpp",
    "kebijakan_pengadaan_barang_jasa_pemerintah": "lkpp",
    "lembaga_kebijakan_pengadaan_barang_jasa_pemerintah": "lkpp",
    "bkpm": "bkpm",
    "koordinasi_penanaman_modal": "bkpm",
    "badan_koordinasi_penanaman_modal": "bkpm",
    "bkn": "bkn",
    "kepegawaian_negara": "bkn",
    "badan_kepegawaian_negara": "bkn",
    "bnpb": "bnpb",
    "nasional_penanggulangan_bencana": "bnpb",
    "badan_nasional_penanggulangan_bencana": "bnpb",
    "bpk": "bpk",
    "pemeriksa_keuangan": "bpk",
    "badan_pemeriksa_keuangan": "bpk",
    "bpkp": "bpkp",
    "pengawasan_keuangan_dan_pembangunan": "bpkp",
    "badan_pengawasan_keuangan_dan_pembangunan": "bpkp",
    "bps": "bps",
    "pusat_statistik": "bps",
    "badan_pusat_statistik": "bps",
    "brin": "brin",
    "riset_dan_inovasi_nasional": "brin",
    "badan_riset_dan_inovasi_nasional": "brin",
    "bmkg": "bmkg",
    "meteorologi_klimatologi_dan_geofisika": "bmkg",
    "badan_meteorologi_klimatologi_dan_geofisika": "bmkg",
    "bnn": "bnn",
    "narkotika_nasional": "bnn",
    "badan_narkotika_nasional": "bnn",
    "bssn": "bssn",
    "siber_dan_sandi_negara": "bssn",
    "badan_siber_dan_sandi_negara": "bssn",
    "kpk": "kpk",
    "pemberantasan_korupsi": "kpk",
    "komisi_pemberantasan_korupsi": "kpk",
    "kppu": "kppu",
    "pengawas_persaingan_usaha": "kppu",
    "komisi_pengawas_persaingan_usaha": "kppu",
    "kpu": "kpu",
    "pemilihan_umum": "kpu",
    "komisi_pemilihan_umum": "kpu",
    "komnas_ham": "komnas_ham",
    "nasional_hak_asasi_manusia": "komnas_ham",
    "komisi_nasional_hak_asasi_manusia": "komnas_ham",
}


def _slugify_issuer(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _extract_issuing_body(instrument_type: str, prefix_text: str) -> str | None:
    """Extract a normalized lowercase issuing ministry/agency slug where applicable."""
    if instrument_type == "PMK":
        return "keuangan"
    if instrument_type == "PERMENKUMHAM":
        return "kumham"
    if instrument_type == "PERMENKUM":
        return "hukum"
    if instrument_type == "PKPU":
        return "kpu"
    if instrument_type not in ("PERMEN", "PERBAN"):
        return None

    p = re.sub(r"\s+", " ", prefix_text.strip())
    p = re.sub(r"\s+(?:nomor|no\.?)\s*$", "", p, flags=re.IGNORECASE).strip()
    p = re.sub(r"\s+(?:ri|republik\s+indonesia)\s*$", "", p, flags=re.IGNORECASE).strip()

    if instrument_type == "PERMEN":
        m = re.match(r"^(?:peraturan\s+menteri|permen)\s*(.*)$", p, re.IGNORECASE)
        if not m:
            return None
        tail = m.group(1).strip(" .-/")
        if not tail:
            return None
        slug = _slugify_issuer(tail)
        if not slug:
            return None
        return _PERMEN_ISSUER_ALIASES.get(slug, slug)

    # PERBAN
    m = re.match(
        r"^(?:peraturan\s+(?:kepala\s+)?|perban\s*)(.*)$",
        p,
        re.IGNORECASE,
    )
    if not m:
        return None
    tail = m.group(1).strip(" .-/")
    if not tail:
        return None
    slug = _slugify_issuer(tail)
    if not slug or slug in ("badan", "lembaga", "komisi"):
        return None
    return _PERBAN_ISSUER_ALIASES.get(slug, slug)


def _extract_se_agency(prefix_text: str) -> str | None:
    p = prefix_text.lower()
    if re.search(r"\bmahkamah\s+agung\b|\bsema\b|\bse\.?\s*ma\b", p):
        return "SEMA"
    if re.search(r"\botoritas\s+jasa\s+keuangan\b|\bseojk\b|\bse\.?\s*ojk\b", p):
        return "SEOJK"
    if re.search(r"\bbank\s+indonesia\b|\bsebi\b|\bse\.?\s*bi\b", p):
        return "SEBI"
    if re.search(r"\bmahkamah\s+konstitusi\b|\bsemk\b|\bse\.?\s*mk\b", p):
        return "SEMK"
    if re.search(r"\b(?:menteri\s+keuangan|kemenkeu)\b|\bsemenkeu\b", p):
        return "SEMENKEU"
    if re.search(r"\b(?:menteri\s+ketenagakerjaan|kemnaker|menaker)\b|\bsemenaker\b", p):
        return "SEMENAKER"
    if re.search(r"\bdirektur\s+jenderal\b|\bdirjen\b|\bsedirjen\b", p):
        return "SEDIRJEN"
    if re.search(r"\bmenteri\b|\bsemen\b", p):
        return "SEMEN"
    return None

# Precompile frozen alias regexes (longest first to avoid partial matches like "uud 1945" before "perubahan kedua uud 1945")
def _alias_to_regex(alias_key: str) -> re.Pattern[str]:
    # Allow spaces, hyphens, or dots between alias tokens
    tokens = alias_key.split()
    sep = r"[\s.\-]+"
    pat = sep.join(re.escape(t) for t in tokens)
    # Optional trailing year in parens or "tahun YYYY" for UUD_AMEND (e.g. "(1999)")
    return re.compile(
        rf"(?<![A-Za-z0-9]){pat}(?:\.?(?:\s*\(\d{{4}}\)|\s+tahun\s+\d{{4}}))?(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


_SORTED_ALIAS_PATTERNS: list[tuple[re.Pattern[str], str, tuple[str, str, int]]] = [
    (_alias_to_regex(k), k, v)
    for k, v in sorted(FROZEN_ALIASES.items(), key=lambda kv: -len(kv[0]))
]

# Precompile ambiguous alias detection regexes (longest first)
_SORTED_AMBIGUOUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (_alias_to_regex(k), k) for k in sorted(AMBIGUOUS_ALIASES, key=lambda s: -len(s))
]

# Scope keywords
_SCOPE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpenjelasan\s+umum\b", re.IGNORECASE), "penjelasan"),
    (re.compile(r"\bpenjelasan\b", re.IGNORECASE), "penjelasan"),
    (re.compile(r"\b(?:aturan|ketentuan)\s+peralihan\b", re.IGNORECASE), "aturan_peralihan"),
    (re.compile(r"\b(?:aturan|ketentuan)\s+tambahan\b", re.IGNORECASE), "aturan_tambahan"),
    (
        re.compile(r"\blampiran(?:\s+(?:[IVXLCDM]{1,6}|\d{1,3}))?\b", re.IGNORECASE),
        "lampiran",
    ),
]


def _strip_tentang_clauses(text: str) -> str:
    """Strip optional `tentang ...` statute title clauses while keeping trailing Pasal clauses."""
    # If `tentang` is followed later by a provision/scope clause in statute-first order
    # (e.g. "UU No. 11 Tahun 2008 tentang ITE Pasal 27 ayat (3)"), strip only up to that clause.
    m = re.search(r"\s+\btentang\b\s+", text, re.IGNORECASE)
    if not m:
        return text
    after = text[m.end() :]
    prov_m = re.search(
        r"\b(?:pasal|penjelasan|lampiran|(?:aturan|ketentuan)\s+(?:peralihan|tambahan))\b",
        after,
        re.IGNORECASE,
    )
    if prov_m:
        return (text[: m.start()] + " " + after[prov_m.start() :]).strip()
    return text[: m.start()].strip()


def _parse_provision_path(prov_text: str, raw: str) -> str | None:
    """Parse an Indonesian provision clause into canonical slash-delimited provision_path.

    Examples:
        `Pasal 27 ayat (3) huruf a angka 1` -> `pasal:27/ayat:3/huruf:a/angka:1`
        `Pasal 27 A`                        -> `pasal:27A`
        `Pasal 27 AA`                       -> `pasal:27AA`
        `Pasal 163 bis`                     -> `pasal:163bis`
        `Pasal VII angka 10`                -> `pasal:VII/angka:10`
        `Pasal 81 angka 12`                 -> `pasal:81/angka:12`
        `Pasal 81 > Pasal 56 ayat (1)`      -> `pasal:81/pasal:56/ayat:1`
        `Pasal 27(3)`                       -> `pasal:27/ayat:3`
    """
    cleaned = re.sub(r"\s+", " ", prov_text).strip(" ,.-")
    if not cleaned:
        return None

    # Handle omnibus `>` nested Pasal syntax by splitting on `>` and concatenating parsed segments
    if ">" in cleaned:
        parts = [p.strip() for p in cleaned.split(">")]
        if any(not p for p in parts):
            raise CitationNormalizationError(
                "unparseable", f"Empty segment around '>' in {raw!r}", raw
            )
        all_segs: list[str] = []
        for part in parts:
            sub = _parse_provision_path(part, raw)
            if not sub:
                raise CitationNormalizationError(
                    "unparseable", f"Unparseable segment {part!r} in {raw!r}", raw
                )
            all_segs.extend(sub.split("/"))
        return "/".join(all_segs)

    pos = 0
    n = len(cleaned)
    segments: list[str] = []

    # Token patterns matched strictly left-to-right; any leftover unconsumed text fails!
    pasal_re = re.compile(
        r"pasal\s+"
        r"(?:"
        r"(?P<num>\d{1,4})"
        r"(?:"
        r"\s*(?P<latin>bis|ter|quater|quinquies)\b"
        r"|(?P<attached>[A-Za-z]{1,2})(?=\s|$|[,;(])"
        r"|\s+(?P<spaced>[A-Z]{1,2})(?=\s|$|[,;(])"
        r")?"
        r"|(?P<roman>[IVXLCDM]{1,7})(?=\s|$|[,;(])"
        r")",
        re.IGNORECASE,
    )
    ayat_kw_re = re.compile(
        r"ayat\s*(?:\(\s*(?P<p>\d{1,3}[a-z]?)\s*\)|(?P<n>\d{1,3}[a-z]?))(?=\s|$|[,;(])",
        re.IGNORECASE,
    )
    ayat_paren_re = re.compile(r"\(\s*(?P<p>\d{1,3}[a-z]?)\s*\)", re.IGNORECASE)
    huruf_re = re.compile(
        r"(?:huruf|subhuruf)\s+(?P<h>[a-z]{1,2})(?=\s|$|[,;.)])",
        re.IGNORECASE,
    )
    bagian_re = re.compile(
        r"(?:bagian)\s+(?P<b>[a-z]{1,2}|\d{1,3}|[IVXLCDM]{1,6})(?=\s|$|[,;.)])",
        re.IGNORECASE,
    )
    ketentuan_re = re.compile(
        r"^(?:ketentuan)\s+(?P<ord>pertama|kedua|ketiga|keempat|kelima)(?=\s|$|[,;(])",
        re.IGNORECASE,
    )
    angka_re = re.compile(
        r"(?:angka|butir)\s+(?P<a>\d{1,4}[a-z]?)(?=\s|$|[,;.)])",
        re.IGNORECASE,
    )
    butir_letter_re = re.compile(
        r"butir\s+(?P<b>[a-z])(?=\s|$|[,;.)])",
        re.IGNORECASE,
    )

    while pos < n:
        # Skip whitespace and benign separators
        while pos < n and cleaned[pos] in " \t,":
            pos += 1
        if pos >= n:
            break

        sub = cleaned[pos:]

        m = ketentuan_re.match(sub)
        if m and not segments:
            segments.append(f"ketentuan:{m.group('ord').lower()}")
            pos += m.end()
            continue

        m = pasal_re.match(sub)
        if m:
            if m.group("num"):
                num_val = str(int(m.group("num")))
                if m.group("latin"):
                    pasal_id = f"{num_val}{m.group('latin').lower()}"
                elif m.group("attached"):
                    pasal_id = f"{num_val}{m.group('attached').upper()}"
                elif m.group("spaced"):
                    # Ensure spaced suffix is genuinely uppercase (e.g. "Pasal 27 A", not "Pasal 27 a")
                    raw_spaced = sub[m.start("spaced") : m.end("spaced")]
                    if raw_spaced.isupper():
                        pasal_id = f"{num_val}{raw_spaced}"
                    else:
                        # Do not consume lowercase token (might be invalid junk)
                        pasal_id = num_val
                        pos += m.end("num")
                        segments.append(f"pasal:{pasal_id}")
                        continue
                else:
                    pasal_id = num_val
            else:
                roman = m.group("roman").upper()
                if not _is_valid_roman(roman):
                    raise CitationNormalizationError(
                        "unparseable", f"Invalid Roman Pasal numeral {roman!r} in {raw!r}", raw
                    )
                pasal_id = roman
            segments.append(f"pasal:{pasal_id}")
            pos += m.end()
            continue

        m = ayat_kw_re.match(sub)
        if m:
            val = (m.group("p") or m.group("n")).lower()
            if val.isdigit():
                val = str(int(val))
            segments.append(f"ayat:{val}")
            pos += m.end()
            continue

        # Shorthand `Pasal 27(3)` or `Pasal 27 (3)` only immediately after a pasal segment
        if segments and segments[-1].startswith("pasal:"):
            m = ayat_paren_re.match(sub)
            if m:
                val = m.group("p").lower()
                if val.isdigit():
                    val = str(int(val))
                segments.append(f"ayat:{val}")
                pos += m.end()
                continue

        m = huruf_re.match(sub)
        if m:
            segments.append(f"huruf:{m.group('h').lower()}")
            pos += m.end()
            continue

        m = angka_re.match(sub)
        if m:
            val = m.group("a").lower()
            if val.isdigit():
                val = str(int(val))
            segments.append(f"angka:{val}")
            pos += m.end()
            continue

        if segments:
            m = butir_letter_re.match(sub)
            if m:
                segments.append(f"huruf:{m.group('b').lower()}")
                pos += m.end()
                continue

            m = bagian_re.match(sub)
            if m:
                bval = m.group("b").lower()
                if bval.isdigit():
                    bval = str(int(bval))
                segments.append(f"bagian:{bval}")
                pos += m.end()
                continue

        raise CitationNormalizationError(
            "unparseable",
            f"Unrecognized provision token near {sub!r} in {raw!r}",
            raw,
        )

    if not segments or not any(
        s.startswith(("pasal:", "ketentuan:")) for s in segments
    ):
        raise CitationNormalizationError(
            "unparseable",
            f"Provision clause missing Pasal in {raw!r}",
            raw,
        )
    return "/".join(segments)


_PENJELASAN_UMUM_SUBCLAUSE_RE = re.compile(
    r"^(?:umum|"
    r"(?:bagian|paragraf|alinea|angka|butir|huruf)\s+(?:\d{1,4}[a-z]?|[IVXLCDM]{1,7}|[a-z])|"
    r"[IVXLCDM]{1,7})$",
    re.IGNORECASE,
)


def _extract_scope_and_clean(text: str) -> tuple[str | None, str, bool]:
    """Extract section_scope keyword(s) and return `(scope, remaining_text, is_penjelasan_umum)`."""
    found_scope: str | None = None
    is_penjelasan_umum = False
    rem = text
    for pat, scope_val in _SCOPE_PATTERNS:
        m = pat.search(rem)
        if m:
            if found_scope is None:
                found_scope = scope_val
            if pat.pattern == r"\bpenjelasan\s+umum\b":
                is_penjelasan_umum = True
            rem = (rem[: m.start()] + " " + rem[m.end() :]).strip()
    # Preserve omnibus/amendment order: "Pasal X ... dalam Pasal Y angka Z" -> "Pasal Y angka Z > Pasal X ..."
    m_dalam = re.match(r"^(pasal\s+.+?)\s+\bdalam\b\s+(pasal\s+.+)$", rem, re.IGNORECASE)
    if m_dalam:
        rem = f"{m_dalam.group(2).strip()} > {m_dalam.group(1).strip()}"
    # Strip benign connecting Indonesian prepositions between provision and statute
    rem = re.sub(r"\b(?:dari|atas|pada|dalam|di)\b", " ", rem, flags=re.IGNORECASE)
    rem = re.sub(r"\s+", " ", rem).strip(" ,.-")
    return found_scope, rem, is_penjelasan_umum


def _canonicalize_number(instrument_type: str, num_raw: str) -> str:
    n = num_raw.strip().upper()
    if instrument_type == "TAP_MPR":
        if n.isdigit():
            return _int_to_roman(int(n))
        if _is_valid_roman(n):
            return n
        raise CitationNormalizationError("unparseable", f"Invalid TAP MPR number: {num_raw!r}")
    if "/" in n:
        # e.g. PBI 23/6
        return "/".join(str(int(p)) if p.isdigit() else p for p in n.split("/"))
    m = re.fullmatch(r"0*(\d+)([A-Z]?)", n)
    if m:
        return f"{int(m.group(1))}{m.group(2)}"
    return n


def normalize_citation(raw: str) -> CanonicalCitation:
    """Normalize any formal Indonesian statutory or Putusan MK citation.

    Raises:
        CitationNormalizationError: with typed `code` (`empty_input`,
            `internal_slug_not_allowed`, `juncto_not_allowed`, `range_not_allowed`,
            `ambiguous_alias`, `unparseable`).
    """
    if not isinstance(raw, str) or not raw.strip():
        raise CitationNormalizationError("empty_input", "Citation string is empty", raw)

    text = re.sub(r"\s+", " ", raw.strip())

    # 1. Reject internal slugs / FRBR URIs
    if _INTERNAL_SLUG_RE.search(text):
        raise CitationNormalizationError(
            "internal_slug_not_allowed",
            f"Internal slugs and FRBR URIs are not permitted: {raw!r}",
            raw,
        )

    # 2. Reject juncto (`jo.`, `juncto`, `jis.`) inside a single entry
    if _JUNCTO_RE.search(text):
        raise CitationNormalizationError(
            "juncto_not_allowed",
            f"Compound juncto ('jo.') citations must be split into atomic entries: {raw!r}",
            raw,
        )

    # 3. Putusan MK citations (check before range rejection so joined dockets 001-021-022/PUU-I/2003 pass!)
    if _looks_like_mk_citation(text):
        canonical_pn, _ = normalize_perkara_number(text)
        year = int(canonical_pn.rsplit("/", 1)[1])
        return CanonicalCitation(
            jurisdiction="id",
            instrument_type="PUTUSAN_MK",
            number=canonical_pn,
            year=year,
            section_scope=None,
            provision_path=None,
        )

    # 4. Strip optional `tentang ...` title clause
    stripped = _strip_tentang_clauses(text)

    # 5. Reject unsplit ranges & multi-item lists
    for rpat in _RANGE_PATTERNS:
        if rpat.search(stripped):
            raise CitationNormalizationError(
                "range_not_allowed",
                f"Citation ranges or multi-item lists are not permitted: {raw!r}",
                raw,
            )

    # 6. Locate instrument anchor:
    #    (a) Formal numbered regulation type (highest priority so "UU No. 11 Tahun 2008" matches before aliases)
    #    (b) Frozen unambiguous 1-to-1 alias (e.g. "Perubahan Kedua UUD 1945", "UUD 1945", "KUHP Lama", "UU PDP")
    #    (c) Ambiguous bare nickname -> explicitly reject with `ambiguous_alias`
    anchor_span: tuple[int, int] | None = None
    instrument_type: str | None = None
    number: str | None = None
    year: int | None = None
    issuing_body: str | None = None

    m_prp = _UU_PRP_PATTERN.search(stripped)
    if m_prp:
        anchor_span = m_prp.span()
        instrument_type = "PERPPU"
        year = int(m_prp.group("year"))
        if year < 1800 or year > 2100:
            raise CitationNormalizationError(
                "unparseable", f"Out-of-range year {year} in {raw!r}", raw
            )
        number = _canonicalize_number("PERPPU", m_prp.group("num"))

    if anchor_span is None:
        for pat, code in _COMPILED_TYPE_PATTERNS:
            m = pat.search(stripped)
            if m:
                if m.group("num_bi_se") and code != "SE":
                    continue
                anchor_span = m.span()
                instrument_type = code
                num_group = (
                    "num_pbi"
                    if m.group("num_pbi")
                    else (
                        "num_bi_se"
                        if m.group("num_bi_se")
                        else (
                            "num_mid"
                            if m.group("num_mid")
                            else ("num_th" if m.group("num_th") else "num_sl")
                        )
                    )
                )
                num_raw = m.group(num_group)
                year_raw = (
                    m.group("year_pbi")
                    or m.group("year_bi_se")
                    or m.group("year_mid")
                    or m.group("year_th")
                    or m.group("year_sl")
                )
                year = int(year_raw)
                if year < 1800 or year > 2100:
                    raise CitationNormalizationError(
                        "unparseable", f"Out-of-range year {year} in {raw!r}", raw
                    )
                prefix_text = stripped[m.start() : m.start(num_group)]
                lead_num = _canonicalize_number(code, num_raw)
                if code == "SE":
                    mid_bi_se = m.group("mid_bi_se")
                    mid_code = m.group("mid_code")
                    if mid_bi_se:
                        number = f"{lead_num}/{mid_bi_se.upper()}/{year}"
                    elif mid_code:
                        number = f"{lead_num}/{mid_code.upper()}/{year}"
                    else:
                        agency = _extract_se_agency(prefix_text)
                        number = f"{lead_num}/{agency}/{year}" if agency else lead_num
                else:
                    number = lead_num
                    if code == "PMK" and not re.search(r"pmk\.\d", m.group(0), re.IGNORECASE):
                        mk_paren = re.match(
                            r"^\s*\(\s*(?:mahkamah\s+konstitusi|mk)(?:\s+(?:ri|republik\s+indonesia))?\s*\)",
                            stripped[anchor_span[1] :],
                            re.IGNORECASE,
                        )
                        if mk_paren:
                            instrument_type = "PERATURAN_MK"
                            anchor_span = (anchor_span[0], anchor_span[1] + mk_paren.end())
                    issuing_body = _extract_issuing_body(instrument_type, prefix_text)
                break

    if anchor_span is None:
        for bpat, bcode, bmode in _BARE_COMPOSITE_PATTERNS:
            m = bpat.search(stripped)
            if m:
                anchor_span = m.span()
                instrument_type = bcode
                year = int(m.group("year"))
                if year < 1800 or year > 2100:
                    raise CitationNormalizationError(
                        "unparseable", f"Out-of-range year {year} in {raw!r}", raw
                    )
                lead_num = _canonicalize_number(bcode, m.group("num"))
                if bmode == "seojk_slug":
                    number = f"{lead_num}/SEOJK.{m.group('unit')}/{year}"
                elif bmode == "sema_slug":
                    number = f"{lead_num}/SEMA/{year}"
                elif bmode == "se_mid":
                    number = f"{lead_num}/{m.group('mid').upper()}/{year}"
                else:
                    number = lead_num
                break

    if anchor_span is None:
        for apat, _akey, (atype, anum, ayear) in _SORTED_ALIAS_PATTERNS:
            m = apat.search(stripped)
            if m:
                anchor_span = m.span()
                instrument_type, number, year = atype, anum, ayear
                break

    if anchor_span is None:
        # Check explicit ambiguous bare nicknames
        for amb_pat, amb_key in _SORTED_AMBIGUOUS_PATTERNS:
            if amb_pat.search(stripped):
                raise CitationNormalizationError(
                    "ambiguous_alias",
                    f"Ambiguous bare nickname '{amb_key}' is rejected; use formal numbered citation: {raw!r}",
                    raw,
                )
        raise CitationNormalizationError(
            "unparseable",
            f"Could not identify a recognized Indonesian legal instrument in {raw!r}",
            raw,
        )

    assert instrument_type is not None and number is not None and year is not None

    # Apply frozen canonical work folds (e.g. UU 73/1958 -> UU 1/1946)
    folded = _POST_PARSE_WORK_FOLDS.get((instrument_type, number, year))
    if folded is not None:
        instrument_type, number, year = folded

    # 7. Extract section_scope & provision_path from text before & after instrument anchor
    left_raw = stripped[: anchor_span[0]].strip(" ,.-")
    right_raw = stripped[anchor_span[1] :].strip(" ,.-")

    # Reject if another statute/instrument appears in leftover text (e.g. "UU 11/2008 dan UU 1/2024")
    left_scope, left_rem, left_umum = _extract_scope_and_clean(left_raw)
    right_scope, right_rem, right_umum = _extract_scope_and_clean(right_raw)

    if left_scope and right_scope and left_scope != right_scope:
        raise CitationNormalizationError(
            "unparseable",
            f"Conflicting section scopes ({left_scope!r} vs {right_scope!r}) in {raw!r}",
            raw,
        )
    section_scope = left_scope or right_scope or "body"
    is_penjelasan_umum = left_umum or right_umum

    if left_rem and right_rem:
        raise CitationNormalizationError(
            "unparseable",
            f"Cannot have separate provision clauses on both sides of statute in {raw!r}",
            raw,
        )
    prov_text = left_rem or right_rem
    if (
        is_penjelasan_umum
        and prov_text
        and not re.search(r"\bpasal\b", prov_text, re.IGNORECASE)
        and _PENJELASAN_UMUM_SUBCLAUSE_RE.fullmatch(re.sub(r"\s+", " ", prov_text).strip(" ,.-"))
    ):
        provision_path = None
    else:
        provision_path = _parse_provision_path(prov_text, raw) if prov_text else None

    return CanonicalCitation(
        jurisdiction="id",
        instrument_type=instrument_type,
        number=number,
        year=year,
        section_scope=section_scope,
        provision_path=provision_path,
        issuing_body=issuing_body,
    )
