"""Unit tests for `core.normalizers.id` (60+ real Indonesian legal citation edge cases)."""

from __future__ import annotations

import pytest

from core.normalizers.id import (
    CanonicalCitation,
    CitationNormalizationError,
    normalize_citation,
    normalize_perkara_number,
    parse_indonesian_number,
    perkara_key,
)


# ---------------------------------------------------------------------------
# 1. Article-first vs Statute-first & trailing `tentang ...`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "Pasal 27 ayat (3) Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
            CanonicalCitation("id", "UU", "11", 2008, "body", "pasal:27/ayat:3"),
        ),
        (
            "UU No. 11 Tahun 2008 Pasal 27 ayat (3)",
            CanonicalCitation("id", "UU", "11", 2008, "body", "pasal:27/ayat:3"),
        ),
        (
            "UU 11/2008 Pasal 27(3)",
            CanonicalCitation("id", "UU", "11", 2008, "body", "pasal:27/ayat:3"),
        ),
        (
            "UU No. 11 Tahun 2008 tentang ITE Pasal 27 ayat (3)",
            CanonicalCitation("id", "UU", "11", 2008, "body", "pasal:27/ayat:3"),
        ),
        (
            "Pasal 27 ayat (3) huruf a angka 1 UU No. 11 Tahun 2008",
            CanonicalCitation("id", "UU", "11", 2008, "body", "pasal:27/ayat:3/huruf:a/angka:1"),
        ),
        (
            "UU No. 13 Tahun 2003 Pasal 56 ayat (1) huruf b",
            CanonicalCitation("id", "UU", "13", 2003, "body", "pasal:56/ayat:1/huruf:b"),
        ),
        (
            "PP No. 35 Tahun 2021 Pasal 16 ayat (1)",
            CanonicalCitation("id", "PP", "35", 2021, "body", "pasal:16/ayat:1"),
        ),
        (
            "Pasal 16 ayat (1) Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT",
            CanonicalCitation("id", "PP", "35", 2021, "body", "pasal:16/ayat:1"),
        ),
        (
            "Perppu No. 2 Tahun 2022 Pasal 81 angka 12",
            CanonicalCitation("id", "PERPPU", "2", 2022, "body", "pasal:81/angka:12"),
        ),
        (
            "Peraturan Pemerintah Pengganti Undang-Undang Nomor 2 Tahun 2022 tentang Cipta Kerja",
            CanonicalCitation("id", "PERPPU", "2", 2022, "body", None),
        ),
        (
            "Perpres No. 82 Tahun 2018 Pasal 19",
            CanonicalCitation("id", "PERPRES", "82", 2018, "body", "pasal:19"),
        ),
        (
            "Peraturan Presiden Nomor 16 Tahun 2018 tentang Pengadaan Barang/Jasa Pemerintah",
            CanonicalCitation("id", "PERPRES", "16", 2018, "body", None),
        ),
    ],
)
def test_article_and_statute_first_standard_laws(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


# ---------------------------------------------------------------------------
# 2. Letter suffixes (`27 A`, `27AA`), Latin ordinals (`bis`/`ter`/`quater`),
#    Roman amendment hosts, and Omnibus hosts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "Pasal 27 A UU No. 1 Tahun 2024",
            CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27A"),
        ),
        (
            "Pasal 27A ayat (1) UU 1/2024",
            CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27A/ayat:1"),
        ),
        (
            "Pasal 27 AA UU No. 1 Tahun 2024",
            CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27AA"),
        ),
        (
            "Pasal 27AA UU 1/2024",
            CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27AA"),
        ),
        (
            "Pasal 163 bis KUHP Lama",
            CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:163bis"),
        ),
        (
            "Pasal 163bis UU 1/1946",
            CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:163bis"),
        ),
        (
            "Pasal 14 ter UU No. 1 Tahun 1946",
            CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:14ter"),
        ),
        (
            "Pasal 14 quater UU 1/1946",
            CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:14quater"),
        ),
        (
            "UU 1/2026 Pasal VII angka 10",
            CanonicalCitation("id", "UU", "1", 2026, "body", "pasal:VII/angka:10"),
        ),
        (
            "Pasal I angka 5 UU No. 1 Tahun 2024",
            CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:I/angka:5"),
        ),
        (
            "UU 6/2023 Pasal 81 angka 12",
            CanonicalCitation("id", "UU", "6", 2023, "body", "pasal:81/angka:12"),
        ),
        (
            "Lampiran UU 6/2023 Pasal 81 angka 12",
            CanonicalCitation("id", "UU", "6", 2023, "lampiran", "pasal:81/angka:12"),
        ),
        (
            "Pasal 81 angka 12 Lampiran UU No. 6 Tahun 2023",
            CanonicalCitation("id", "UU", "6", 2023, "lampiran", "pasal:81/angka:12"),
        ),
        (
            "Pasal 81 > Pasal 56 UU 6/2023",
            CanonicalCitation("id", "UU", "6", 2023, "body", "pasal:81/pasal:56"),
        ),
        (
            "UU 6/2023 Pasal 81 > Pasal 56 ayat (1)",
            CanonicalCitation("id", "UU", "6", 2023, "body", "pasal:81/pasal:56/ayat:1"),
        ),
    ],
)
def test_suffixes_latin_roman_and_omnibus(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


# ---------------------------------------------------------------------------
# 3. Section scopes (Aturan Peralihan, Aturan Tambahan, Penjelasan, Lampiran)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "Pasal II Aturan Peralihan UUD 1945",
            CanonicalCitation("id", "UUD", "1945", 1945, "aturan_peralihan", "pasal:II"),
        ),
        (
            "UUD 1945 Aturan Tambahan Pasal I",
            CanonicalCitation("id", "UUD", "1945", 1945, "aturan_tambahan", "pasal:I"),
        ),
        (
            "Penjelasan Pasal 27 ayat (3) UU No. 11 Tahun 2008",
            CanonicalCitation("id", "UU", "11", 2008, "penjelasan", "pasal:27/ayat:3"),
        ),
        (
            "UU 11/2008 Penjelasan Pasal 27",
            CanonicalCitation("id", "UU", "11", 2008, "penjelasan", "pasal:27"),
        ),
        (
            "Penjelasan Umum UU No. 1 Tahun 2023",
            CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None),
        ),
        (
            "Lampiran I PP No. 35 Tahun 2021",
            CanonicalCitation("id", "PP", "35", 2021, "lampiran", None),
        ),
        (
            "Ketentuan Peralihan Pasal 613 UU No. 1 Tahun 2023",
            CanonicalCitation("id", "UU", "1", 2023, "aturan_peralihan", "pasal:613"),
        ),
    ],
)
def test_section_scopes(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


# ---------------------------------------------------------------------------
# 4. UUD 1945 + UUD_AMEND, TAP MPR/MPRS, UUDRT, PENPRES
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "Pasal 28I ayat (1) UUD 1945",
            CanonicalCitation("id", "UUD", "1945", 1945, "body", "pasal:28I/ayat:1"),
        ),
        (
            "Undang-Undang Dasar Negara Republik Indonesia Tahun 1945 Pasal 1 ayat (3)",
            CanonicalCitation("id", "UUD", "1945", 1945, "body", "pasal:1/ayat:3"),
        ),
        (
            "Perubahan Pertama UUD 1945 Pasal 7",
            CanonicalCitation("id", "UUD_AMEND", "1", 1999, "body", "pasal:7"),
        ),
        (
            "Amandemen II UUD 1945 Pasal 28D ayat (1)",
            CanonicalCitation("id", "UUD_AMEND", "2", 2000, "body", "pasal:28D/ayat:1"),
        ),
        (
            "Perubahan Ketiga UUD NRI Tahun 1945 Pasal 24C",
            CanonicalCitation("id", "UUD_AMEND", "3", 2001, "body", "pasal:24C"),
        ),
        (
            "Amandemen IV UUD 1945",
            CanonicalCitation("id", "UUD_AMEND", "4", 2002, "body", None),
        ),
        (
            "TAP MPR No. XI/MPR/1998",
            CanonicalCitation("id", "TAP_MPR", "XI", 1998, "body", None),
        ),
        (
            "Ketetapan MPR Nomor 11 Tahun 1998",
            CanonicalCitation("id", "TAP_MPR", "XI", 1998, "body", None),
        ),
        (
            "TAP MPRS No. XXV/MPRS/1966",
            CanonicalCitation("id", "TAP_MPR", "XXV", 1966, "body", None),
        ),
        (
            "UU Drt. No. 12 Tahun 1951 Pasal 1 ayat (1)",
            CanonicalCitation("id", "UUDRT", "12", 1951, "body", "pasal:1/ayat:1"),
        ),
        (
            "Undang-Undang Darurat Nomor 12 Tahun 1951",
            CanonicalCitation("id", "UUDRT", "12", 1951, "body", None),
        ),
        (
            "Penpres No. 1/PNPS/1965 Pasal 1",
            CanonicalCitation("id", "PENPRES", "1", 1965, "body", "pasal:1"),
        ),
        (
            "Penetapan Presiden Nomor 1 Tahun 1965",
            CanonicalCitation("id", "PENPRES", "1", 1965, "body", None),
        ),
    ],
)
def test_constitutional_mpr_uudrt_penpres(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


# ---------------------------------------------------------------------------
# 5. Frozen 1-to-1 aliases (KUHP Lama/WvS/UU 73/1958/Stb 1915, KUHP 2023, UU PDP)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Pasal 340 KUHP Lama", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:340")),
        ("Pasal 340 WvS", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:340")),
        ("Pasal 340 UU 1/1946", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:340")),
        ("Pasal 340 UU No. 73 Tahun 1958", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:340")),
        ("Pasal 340 Stb. 1915 No. 732", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:340")),
        ("Pasal 459 KUHP 2023", CanonicalCitation("id", "UU", "1", 2023, "body", "pasal:459")),
        ("Pasal 79 KUHP Baru", CanonicalCitation("id", "UU", "1", 2023, "body", "pasal:79")),
        ("Pasal 67 UU PDP", CanonicalCitation("id", "UU", "27", 2022, "body", "pasal:67")),
        ("Pasal 1365 KUHPerdata", CanonicalCitation("id", "KUHPERDATA", "23", 1847, "body", "pasal:1365")),
        ("Pasal 1365 BW", CanonicalCitation("id", "KUHPERDATA", "23", 1847, "body", "pasal:1365")),
        ("Pasal 1 KUHD", CanonicalCitation("id", "KUHD", "23", 1847, "body", "pasal:1")),
        ("Pasal 118 HIR", CanonicalCitation("id", "HIR", "44", 1941, "body", "pasal:118")),
        ("Pasal 142 RBg", CanonicalCitation("id", "RBG", "227", 1927, "body", "pasal:142")),
    ],
)
def test_frozen_unambiguous_aliases(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


# ---------------------------------------------------------------------------
# 6. Background ~42 regulation_types & strict PMK vs PERATURAN_MK distinction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        (
            "PMK No. 168/PMK.03/2023 Pasal 2",
            CanonicalCitation("id", "PMK", "168", 2023, "body", "pasal:2"),
        ),
        (
            "Peraturan Menteri Keuangan Nomor 168 Tahun 2023",
            CanonicalCitation("id", "PMK", "168", 2023, "body", None),
        ),
        (
            "Peraturan MK No. 2 Tahun 2021 Pasal 10",
            CanonicalCitation("id", "PERATURAN_MK", "2", 2021, "body", "pasal:10"),
        ),
        (
            "Peraturan Mahkamah Konstitusi Nomor 2 Tahun 2021",
            CanonicalCitation("id", "PERATURAN_MK", "2", 2021, "body", None),
        ),
        (
            "POJK No. 11/POJK.03/2020 Pasal 2",
            CanonicalCitation("id", "POJK", "11", 2020, "body", "pasal:2"),
        ),
        (
            "PBI No. 23/6/PBI/2021 Pasal 5",
            CanonicalCitation("id", "PBI", "23/6", 2021, "body", "pasal:5"),
        ),
        (
            "Peraturan Menteri Kesehatan No. 24 Tahun 2022 Pasal 3",
            CanonicalCitation("id", "PERMEN", "24", 2022, "body", "pasal:3"),
        ),
        (
            "Permenaker No. 5 Tahun 2021",
            CanonicalCitation("id", "PERMEN", "5", 2021, "body", None),
        ),
        (
            "Perda Provinsi DKI Jakarta No. 1 Tahun 2024 Pasal 4",
            CanonicalCitation("id", "PERDA_PROV", "1", 2024, "body", "pasal:4"),
        ),
        (
            "Perda No. 5 Tahun 2020",
            CanonicalCitation("id", "PERDA", "5", 2020, "body", None),
        ),
        (
            "Pergub DKI Jakarta No. 33 Tahun 2020 Pasal 2",
            CanonicalCitation("id", "PERGUB", "33", 2020, "body", "pasal:2"),
        ),
        (
            "Keppres No. 12 Tahun 2020",
            CanonicalCitation("id", "KEPPRES", "12", 2020, "body", None),
        ),
        (
            "Inpres No. 1 Tahun 1991",
            CanonicalCitation("id", "INPRES", "1", 1991, "body", None),
        ),
        (
            "SE No. 1 Tahun 2020",
            CanonicalCitation("id", "SE", "1", 2020, "body", None),
        ),
        (
            "PERMA No. 1 Tahun 2016 Pasal 4",
            CanonicalCitation("id", "PERMA", "1", 2016, "body", "pasal:4"),
        ),
        (
            "Qanun Aceh No. 6 Tahun 2014",
            CanonicalCitation("id", "QANUN", "6", 2014, "body", None),
        ),
    ],
)
def test_background_regulation_types_and_pmk_vs_peraturan_mk(
    raw: str, expected: CanonicalCitation
) -> None:
    res = normalize_citation(raw)
    assert res == expected
    # Explicitly assert PMK and PERATURAN_MK never collide
    pmk = normalize_citation("PMK No. 2 Tahun 2021")
    permk = normalize_citation("Peraturan MK No. 2 Tahun 2021")
    assert pmk.instrument_type == "PMK"
    assert permk.instrument_type == "PERATURAN_MK"
    assert pmk != permk


# ---------------------------------------------------------------------------
# 7. Rejections: ambiguous bare nicknames, ranges, juncto, internal slugs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw",
    [
        "Pasal 340 KUHP",
        "KUHP",
        "Pasal 184 KUHAP",
        "Pasal 81 UU Cipta Kerja",
        "Pasal 27 ayat (3) UU ITE",
        "Pasal 56 UU Ketenagakerjaan",
        "Pasal 10 UU Kesehatan",
        "Pasal 5 UU ASN",
        "Pasal 169 UU Pemilu",
        "Pasal 12 UU Pemda",
    ],
)
def test_rejects_ambiguous_bare_nicknames(raw: str) -> None:
    with pytest.raises(CitationNormalizationError) as exc_info:
        normalize_citation(raw)
    assert exc_info.value.code == "ambiguous_alias"


@pytest.mark.parametrize(
    "raw",
    [
        "Pasal 1-10 UU No. 11 Tahun 2008",
        "Pasal 27 s.d. 29 UU 11/2008",
        "Pasal 27 sampai dengan 30 UU 11/2008",
        "Pasal 27 ayat (1)-(3) UU 11/2008",
        "Pasal 27, 28 UU 11/2008",
        "Pasal 27 dan Pasal 28 UU 11/2008",
        "Pasal 27 ayat (1) dan (2) UU 11/2008",
        "UU 11/2008 Pasal 27; UU 1/2024 Pasal 1",
    ],
)
def test_rejects_ranges_and_multi_item_lists(raw: str) -> None:
    with pytest.raises(CitationNormalizationError) as exc_info:
        normalize_citation(raw)
    assert exc_info.value.code == "range_not_allowed"


@pytest.mark.parametrize(
    "raw",
    [
        "Pasal 27 UU 11/2008 jo. UU 1/2024",
        "Pasal 56 UU No. 13 Tahun 2003 juncto UU No. 6 Tahun 2023",
        "UU 11/2008 tentang ITE jo. UU 19/2016",
        "Pasal 27 UU 11/2008 jis. UU 19/2016",
    ],
)
def test_rejects_juncto(raw: str) -> None:
    with pytest.raises(CitationNormalizationError) as exc_info:
        normalize_citation(raw)
    assert exc_info.value.code == "juncto_not_allowed"


@pytest.mark.parametrize(
    "raw",
    [
        "/akn/id/act/uu/2008/11",
        "uu-11-2008",
        "1945/P2",
    ],
)
def test_rejects_internal_slugs(raw: str) -> None:
    with pytest.raises(CitationNormalizationError) as exc_info:
        normalize_citation(raw)
    assert exc_info.value.code == "internal_slug_not_allowed"


# ---------------------------------------------------------------------------
# 8. Putusan MK `normalize_perkara_number` & joined docket expansion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected_canon, expected_expanded",
    [
        ("Putusan MK Nomor 003/PUU-IV/2006", "3/PUU-IV/2006", ["3/PUU-IV/2006"]),
        ("Putusan Mahkamah Konstitusi RI No. 168/PUU-XXI/2023", "168/PUU-XXI/2023", ["168/PUU-XXI/2023"]),
        ("001-021-022/PUU-I/2003", "1-21-22/PUU-I/2003", ["1/PUU-I/2003", "21/PUU-I/2003", "22/PUU-I/2003"]),
        ("MK No. 91/PUU-XVIII/2020 (Pengujian UU Cipta Kerja)", "91/PUU-XVIII/2020", ["91/PUU-XVIII/2020"]),
        ("Putusan MKRI Nomor 27/PUU-XXIV/2026 tanggal 20 Agustus 2026", "27/PUU-XXIV/2026", ["27/PUU-XXIV/2026"]),
        ("Ketetapan MK No. 287/PUU-XXIV/2026", "287/PUU-XXIV/2026", ["287/PUU-XXIV/2026"]),
        ("Ketetapan Mahkamah Konstitusi RI Nomor 012/PUU-XXII/2024", "12/PUU-XXII/2024", ["12/PUU-XXII/2024"]),
        ("01/PHPU.PRES-XXII/2024", "1/PHPU.PRES-XXII/2024", ["1/PHPU.PRES-XXII/2024"]),
    ],
)
def test_normalize_perkara_number(
    raw: str, expected_canon: str, expected_expanded: list[str]
) -> None:
    canon, expanded = normalize_perkara_number(raw)
    assert canon == expected_canon
    assert expanded == expected_expanded

    cc = normalize_citation(raw)
    assert cc.instrument_type == "PUTUSAN_MK"
    assert cc.number == expected_canon
    assert cc.section_scope is None
    assert cc.provision_path is None


def test_perkara_key_matches_server_format() -> None:
    assert perkara_key("Putusan MK Nomor 003/PUU-IV/2006") == "3-PUU-IV-2006"
    assert perkara_key("001-021-022/PUU-I/2003") == "1-21-22-PUU-I-2003"


def test_normalize_perkara_number_rejects_non_mk() -> None:
    with pytest.raises(CitationNormalizationError):
        normalize_perkara_number("11/POJK.03/2020")
    with pytest.raises(CitationNormalizationError):
        normalize_perkara_number("not a decision")


# ---------------------------------------------------------------------------
# 9. Indonesian numeric parser
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Rp1.000.000,50", 1_000_000.50),
        ("Rp 1.000.000,-", 1_000_000.0),
        ("Rp1,5 miliar", 1_500_000_000.0),
        ("Rp 500 juta", 500_000_000.0),
        ("12,5%", 12.5),
        ("Rp2,25 triliun", 2_250_000_000_000.0),
        ("250 ribu", 250_000.0),
        ("1.500", 1500.0),
        ("0.25", 0.25),
        ("12.5", 12.5),
        (500000000, 500_000_000.0),
        (12.5, 12.5),
    ],
)
def test_parse_indonesian_number(raw: str | int | float, expected: float) -> None:
    assert parse_indonesian_number(raw) == pytest.approx(expected)


def test_parse_indonesian_number_rejects_bool_and_garbage() -> None:
    with pytest.raises(ValueError):
        parse_indonesian_number(True)
    with pytest.raises(ValueError):
        parse_indonesian_number("lima ratus juta")
    with pytest.raises(ValueError):
        parse_indonesian_number(float("nan"))
