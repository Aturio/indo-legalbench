"""Comprehensive unit tests for ``ilb.citations`` (Indonesian legal citation & number normalization)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ilb.citations import (
    CanonicalCitation,
    CitationNormalizationError,
    composite_number_key,
    db_type_candidates,
    extract_agency_unit_code,
    format_citation,
    int_to_roman,
    is_same_or_descendant,
    is_valid_roman,
    matches_provision_target,
    normalize_citation,
    normalize_perkara_number,
    normalize_statute_family_key,
    parse_indonesian_number,
    perkara_key,
    strip_leading_zeros_number,
    unit_code_compatible,
    work_matches_composite_key,
    work_matches_instrument_type,
    work_matches_issuing_body,
)


# ---------------------------------------------------------------------------
# 1. Article-first vs statute-first standard laws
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
# 2. Letter suffixes, Latin ordinals, Roman hosts, omnibus, nested `dalam`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Pasal 27 A UU No. 1 Tahun 2024", CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27A")),
        ("Pasal 27A ayat (1) UU 1/2024", CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27A/ayat:1")),
        ("Pasal 27 AA UU No. 1 Tahun 2024", CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27AA")),
        ("Pasal 27AA UU 1/2024", CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:27AA")),
        ("Pasal 163 bis KUHP Lama", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:163bis")),
        ("Pasal 163bis UU 1/1946", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:163bis")),
        ("Pasal 14 ter UU No. 1 Tahun 1946", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:14ter")),
        ("Pasal 14 quater UU 1/1946", CanonicalCitation("id", "UU", "1", 1946, "body", "pasal:14quater")),
        ("UU 1/2026 Pasal VII angka 10", CanonicalCitation("id", "UU", "1", 2026, "body", "pasal:VII/angka:10")),
        ("Pasal I angka 5 UU No. 1 Tahun 2024", CanonicalCitation("id", "UU", "1", 2024, "body", "pasal:I/angka:5")),
        ("UU 6/2023 Pasal 81 angka 12", CanonicalCitation("id", "UU", "6", 2023, "body", "pasal:81/angka:12")),
        ("Lampiran UU 6/2023 Pasal 81 angka 12", CanonicalCitation("id", "UU", "6", 2023, "lampiran", "pasal:81/angka:12")),
        ("Pasal 81 angka 12 Lampiran UU No. 6 Tahun 2023", CanonicalCitation("id", "UU", "6", 2023, "lampiran", "pasal:81/angka:12")),
        ("Pasal 81 > Pasal 56 UU 6/2023", CanonicalCitation("id", "UU", "6", 2023, "body", "pasal:81/pasal:56")),
        ("UU 6/2023 Pasal 81 > Pasal 56 ayat (1)", CanonicalCitation("id", "UU", "6", 2023, "body", "pasal:81/pasal:56/ayat:1")),
        (
            "Pasal 43A ayat (1) dalam Pasal 2 angka 13 UU No. 7 Tahun 2021",
            CanonicalCitation("id", "UU", "7", 2021, "body", "pasal:2/angka:13/pasal:43A/ayat:1"),
        ),
        (
            "Pasal 88C dalam Pasal 81 angka 28 Lampiran UU No. 6 Tahun 2023",
            CanonicalCitation("id", "UU", "6", 2023, "lampiran", "pasal:81/angka:28/pasal:88C"),
        ),
        (
            "Penjelasan Pasal 47 ayat (2) huruf e bagian c UU No. 22 Tahun 2009",
            CanonicalCitation("id", "UU", "22", 2009, "penjelasan", "pasal:47/ayat:2/huruf:e/bagian:c"),
        ),
        (
            "Pasal 2 ayat (1) butir a UU No. 31 Tahun 1999",
            CanonicalCitation("id", "UU", "31", 1999, "body", "pasal:2/ayat:1/huruf:a"),
        ),
    ],
)
def test_suffixes_latin_roman_omnibus_and_nested_dalam(
    raw: str, expected: CanonicalCitation
) -> None:
    assert normalize_citation(raw) == expected


def test_roman_helpers() -> None:
    assert int_to_roman(1) == "I"
    assert int_to_roman(4) == "IV"
    assert int_to_roman(24) == "XXIV"
    assert is_valid_roman("XXI") is True
    assert is_valid_roman("IV") is True
    assert is_valid_roman("IIII") is False
    assert is_valid_roman("ABC") is False


# ---------------------------------------------------------------------------
# 3. Section scopes, Penjelasan Umum, Ketentuan ordinals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Pasal II Aturan Peralihan UUD 1945", CanonicalCitation("id", "UUD", "1945", 1945, "aturan_peralihan", "pasal:II")),
        ("UUD 1945 Aturan Tambahan Pasal I", CanonicalCitation("id", "UUD", "1945", 1945, "aturan_tambahan", "pasal:I")),
        ("Penjelasan Pasal 27 ayat (3) UU No. 11 Tahun 2008", CanonicalCitation("id", "UU", "11", 2008, "penjelasan", "pasal:27/ayat:3")),
        ("UU 11/2008 Penjelasan Pasal 27", CanonicalCitation("id", "UU", "11", 2008, "penjelasan", "pasal:27")),
        ("Penjelasan Umum UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None)),
        ("Penjelasan Umum angka 1 UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None)),
        ("Penjelasan Umum bagian II UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None)),
        ("Penjelasan Umum I UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None)),
        ("Penjelasan Umum huruf a UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None)),
        ("UU No. 1 Tahun 2023 Penjelasan Umum", CanonicalCitation("id", "UU", "1", 2023, "penjelasan", None)),
        ("Lampiran I PP No. 35 Tahun 2021", CanonicalCitation("id", "PP", "35", 2021, "lampiran", None)),
        ("Ketentuan Peralihan Pasal 613 UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "aturan_peralihan", "pasal:613")),
        ("Ketentuan Pertama Keppres No. 1 Tahun 2020", CanonicalCitation("id", "KEPPRES", "1", 2020, "body", "ketentuan:pertama")),
        ("Ketentuan Kedua Perpres No. 5 Tahun 2021", CanonicalCitation("id", "PERPRES", "5", 2021, "body", "ketentuan:kedua")),
        ("Ketentuan Ketiga UU No. 1 Tahun 2023", CanonicalCitation("id", "UU", "1", 2023, "body", "ketentuan:ketiga")),
        ("Ketentuan Pertama angka 2 Keppres No. 1 Tahun 2020", CanonicalCitation("id", "KEPPRES", "1", 2020, "body", "ketentuan:pertama/angka:2")),
    ],
)
def test_section_scopes_penjelasan_umum_and_ketentuan(
    raw: str, expected: CanonicalCitation
) -> None:
    assert normalize_citation(raw) == expected


def test_penjelasan_and_ketentuan_garbage_rejected() -> None:
    with pytest.raises(CitationNormalizationError):
        normalize_citation("Penjelasan ngawur UU No. 1 Tahun 2023")
    with pytest.raises(CitationNormalizationError):
        normalize_citation("Ketentuan ngawur UU No. 1 Tahun 2023")


# ---------------------------------------------------------------------------
# 4. Constitutional, MPR, UUDRT, PENPRES, frozen aliases, UU Prp -> PERPPU
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Pasal 28I ayat (1) UUD 1945", CanonicalCitation("id", "UUD", "1945", 1945, "body", "pasal:28I/ayat:1")),
        ("Undang-Undang Dasar Negara Republik Indonesia Tahun 1945 Pasal 1 ayat (3)", CanonicalCitation("id", "UUD", "1945", 1945, "body", "pasal:1/ayat:3")),
        ("Perubahan Pertama UUD 1945 Pasal 7", CanonicalCitation("id", "UUD_AMEND", "1", 1999, "body", "pasal:7")),
        ("Amandemen II UUD 1945 Pasal 28D ayat (1)", CanonicalCitation("id", "UUD_AMEND", "2", 2000, "body", "pasal:28D/ayat:1")),
        ("Perubahan Ketiga UUD NRI Tahun 1945 Pasal 24C", CanonicalCitation("id", "UUD_AMEND", "3", 2001, "body", "pasal:24C")),
        ("Amandemen IV UUD 1945", CanonicalCitation("id", "UUD_AMEND", "4", 2002, "body", None)),
        ("TAP MPR No. XI/MPR/1998", CanonicalCitation("id", "TAP_MPR", "XI", 1998, "body", None)),
        ("Ketetapan MPR Nomor 11 Tahun 1998", CanonicalCitation("id", "TAP_MPR", "XI", 1998, "body", None)),
        ("TAP MPRS No. XXV/MPRS/1966", CanonicalCitation("id", "TAP_MPR", "XXV", 1966, "body", None)),
        ("UU Drt. No. 12 Tahun 1951 Pasal 1 ayat (1)", CanonicalCitation("id", "UUDRT", "12", 1951, "body", "pasal:1/ayat:1")),
        ("Undang-Undang Darurat Nomor 12 Tahun 1951", CanonicalCitation("id", "UUDRT", "12", 1951, "body", None)),
        ("Penpres No. 1/PNPS/1965 Pasal 1", CanonicalCitation("id", "PENPRES", "1", 1965, "body", "pasal:1")),
        ("Penetapan Presiden Nomor 1 Tahun 1965", CanonicalCitation("id", "PENPRES", "1", 1965, "body", None)),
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
def test_constitutional_and_frozen_aliases(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


@pytest.mark.parametrize(
    "raw, expected_num, expected_year, expected_path",
    [
        ("UU No. 2 Prp Tahun 1960", "2", 1960, None),
        ("UU Nomor 2 Prp. Tahun 1960", "2", 1960, None),
        ("UU 2/Prp/1960", "2", 1960, None),
        ("UU No. 02/Prp/1960", "2", 1960, None),
        ("UU 2/PRP/1960", "2", 1960, None),
        ("UU 2/Prp./1960", "2", 1960, None),
        ("Undang-Undang Nomor 2 Prp Tahun 1960", "2", 1960, None),
        ("Undang-Undang Nomor 2/Prp/1960", "2", 1960, None),
        ("Pasal 3 ayat (1) UU No. 51 Prp Tahun 1960", "51", 1960, "pasal:3/ayat:1"),
        ("UU No. 51 Prp Tahun 1960 tentang Larangan Pemakaian Tanah Tanpa Izin", "51", 1960, None),
        ("UU No. 51 Prp Tahun 1960 Pasal 2", "51", 1960, "pasal:2"),
    ],
)
def test_uu_prp_maps_to_perppu(
    raw: str, expected_num: str, expected_year: int, expected_path: str | None
) -> None:
    cc = normalize_citation(raw)
    assert cc.instrument_type == "PERPPU"
    assert cc.number == expected_num
    assert cc.year == expected_year
    assert cc.provision_path == expected_path
    if expected_path is None:
        assert cc.canonical_key() == normalize_citation(
            f"Perppu No. {expected_num} Tahun {expected_year}"
        ).canonical_key()
    assert normalize_citation("UU No. 2 Tahun 1960").instrument_type == "UU"


# ---------------------------------------------------------------------------
# 5. Sectoral PMK/POJK/PBI/SE/PERMA/PERMEN/PERBAN & issuing_body
# ---------------------------------------------------------------------------
def test_canonical_citation_issuing_body_backwards_compatible() -> None:
    plain = CanonicalCitation("id", "PERMEN", "24", 2022, "body", "pasal:3")
    with_body = CanonicalCitation(
        "id", "PERMEN", "24", 2022, "body", "pasal:3", issuing_body="kesehatan"
    )
    assert plain == with_body
    assert hash(plain) == hash(with_body)
    assert with_body.as_tuple() == ("id", "PERMEN", "24", 2022, "body", "pasal:3")
    assert with_body.canonical_key() == plain.canonical_key() == "id|PERMEN|24|2022|body|pasal:3"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("PMK 168/2023", CanonicalCitation("id", "PMK", "168", 2023, "body", None)),
        ("PMK Nomor 168/PMK.03/2023", CanonicalCitation("id", "PMK", "168", 2023, "body", None)),
        ("168/PMK.03/2023", CanonicalCitation("id", "PMK", "168", 2023, "body", None)),
        ("Pasal 2 168/PMK.03/2023", CanonicalCitation("id", "PMK", "168", 2023, "body", "pasal:2")),
        ("168/PMK.03/2023 Pasal 2 ayat (1)", CanonicalCitation("id", "PMK", "168", 2023, "body", "pasal:2/ayat:1")),
        ("Permenkeu 168/2023", CanonicalCitation("id", "PMK", "168", 2023, "body", None)),
        ("214-pmk-04-2008", CanonicalCitation("id", "PMK", "214", 2008, "body", None)),
        ("PMK Nomor 214/PMK.04/2008 Pasal 3", CanonicalCitation("id", "PMK", "214", 2008, "body", "pasal:3")),
        ("PMK Nomor 005/PMK.010/2022", CanonicalCitation("id", "PMK", "5", 2022, "body", None)),
        ("Peraturan MK Nomor 2 Tahun 2024", CanonicalCitation("id", "PERATURAN_MK", "2", 2024, "body", None)),
        ("PMK (Mahkamah Konstitusi) Nomor 2 Tahun 2024", CanonicalCitation("id", "PERATURAN_MK", "2", 2024, "body", None)),
        ("PMK (MK) 2/2024 Pasal 5", CanonicalCitation("id", "PERATURAN_MK", "2", 2024, "body", "pasal:5")),
        ("PMK Nomor 2 Tahun 2024 (Mahkamah Konstitusi) Pasal 5", CanonicalCitation("id", "PERATURAN_MK", "2", 2024, "body", "pasal:5")),
        ("PMK Nomor 2 Tahun 2024 tentang Anggaran Mahkamah Konstitusi", CanonicalCitation("id", "PMK", "2", 2024, "body", None)),
        ("POJK 11/2020", CanonicalCitation("id", "POJK", "11", 2020, "body", None)),
        ("POJK Nomor 11/POJK.03/2020", CanonicalCitation("id", "POJK", "11", 2020, "body", None)),
        ("63-pojk-05-2016 Pasal 4", CanonicalCitation("id", "POJK", "63", 2016, "body", "pasal:4")),
        ("PBI 22/23/PBI/2020", CanonicalCitation("id", "PBI", "22/23", 2020, "body", None)),
        ("22/23/PBI/2020", CanonicalCitation("id", "PBI", "22/23", 2020, "body", None)),
        ("PBI 22/23/2020", CanonicalCitation("id", "PBI", "22/23", 2020, "body", None)),
        ("PBI Nomor 9 Tahun 2023", CanonicalCitation("id", "PBI", "9", 2023, "body", None)),
        ("9/PBI/2023", CanonicalCitation("id", "PBI", "9", 2023, "body", None)),
        ("Perma 2/2016", CanonicalCitation("id", "PERMA", "2", 2016, "body", None)),
        ("Pasal 4 ayat (1) Peraturan Mahkamah Agung Nomor 13 Tahun 2016", CanonicalCitation("id", "PERMA", "13", 2016, "body", "pasal:4/ayat:1")),
        ("SEMA 3/2023", CanonicalCitation("id", "SE", "3/SEMA/2023", 2023, "body", None)),
        ("Surat Edaran Mahkamah Agung Nomor 3 Tahun 2023", CanonicalCitation("id", "SE", "3/SEMA/2023", 2023, "body", None)),
        ("3/SEMA/2023", CanonicalCitation("id", "SE", "3/SEMA/2023", 2023, "body", None)),
        ("SEOJK 11/SEOJK.03/2017", CanonicalCitation("id", "SE", "11/SEOJK.03/2017", 2017, "body", None)),
        ("11seojk032017", CanonicalCitation("id", "SE", "11/SEOJK.03/2017", 2017, "body", None)),
        ("SEOJK 11/2017", CanonicalCitation("id", "SE", "11/SEOJK/2017", 2017, "body", None)),
        ("SEBI 15/20/DASP/2013", CanonicalCitation("id", "SE", "15/20/DASP/2013", 2013, "body", None)),
        ("SE-10/PJ/2020", CanonicalCitation("id", "SE", "10/PJ/2020", 2020, "body", None)),
        ("SE No. 1 Tahun 2020", CanonicalCitation("id", "SE", "1", 2020, "body", None)),
        ("Perda Provinsi DKI Jakarta No. 1 Tahun 2024 Pasal 4", CanonicalCitation("id", "PERDA_PROV", "1", 2024, "body", "pasal:4")),
        ("Pergub DKI Jakarta No. 33 Tahun 2020 Pasal 2", CanonicalCitation("id", "PERGUB", "33", 2020, "body", "pasal:2")),
        ("Keppres No. 12 Tahun 2020", CanonicalCitation("id", "KEPPRES", "12", 2020, "body", None)),
        ("Inpres No. 1 Tahun 1991", CanonicalCitation("id", "INPRES", "1", 1991, "body", None)),
        ("Qanun Aceh No. 6 Tahun 2014", CanonicalCitation("id", "QANUN", "6", 2014, "body", None)),
    ],
)
def test_sectoral_and_background_regulation_types(raw: str, expected: CanonicalCitation) -> None:
    assert normalize_citation(raw) == expected


def test_se_agencies_pmk_vs_peraturan_mk_and_contradiction() -> None:
    sema = normalize_citation("SEMA 3/2023")
    seojk = normalize_citation("SEOJK 3/2023")
    sebi = normalize_citation("SEBI 3/2023")
    generic = normalize_citation("SE Nomor 3 Tahun 2023")
    assert len({sema.number, seojk.number, sebi.number, generic.number}) == 4
    assert normalize_citation("SEOJK 11/SEOJK.03/2017") != normalize_citation("SEOJK 11/SEOJK.04/2017")

    pmk = normalize_citation("PMK No. 2 Tahun 2021")
    permk = normalize_citation("Peraturan MK No. 2 Tahun 2021")
    assert pmk.instrument_type == "PMK"
    assert permk.instrument_type == "PERATURAN_MK"
    assert pmk != permk

    with pytest.raises(CitationNormalizationError) as exc_info:
        normalize_citation("PMK 2/PMK.03/2024 (Mahkamah Konstitusi)")
    assert exc_info.value.code == "unparseable"


@pytest.mark.parametrize(
    "raw, expected_type, expected_num, expected_year, expected_issuer",
    [
        ("Permenkes 24/2022", "PERMEN", "24", 2022, "kesehatan"),
        ("Permendag 36/2023", "PERMEN", "36", 2023, "perdagangan"),
        ("Permenhub 18/2021", "PERMEN", "18", 2021, "perhubungan"),
        ("Permenaker 5/2021", "PERMEN", "5", 2021, "ketenagakerjaan"),
        ("Permenkeu 168/2023", "PMK", "168", 2023, "keuangan"),
        ("Permendikbudristek 55/2024", "PERMEN", "55", 2024, "dikbudristek"),
        ("Permen ESDM 11/2023", "PERMEN", "11", 2023, "esdm"),
        ("Permen PUPR 10/2021", "PERMEN", "10", 2021, "pupr"),
        ("Permen LHK 6/2021", "PERMEN", "6", 2021, "lhk"),
        ("Permenkominfo 5/2020", "PERMEN", "5", 2020, "kominfo"),
        ("Permenkomdigi 1/2025", "PERMEN", "1", 2025, "komdigi"),
        ("Permenkumham 1/2023", "PERMENKUMHAM", "1", 2023, "kumham"),
        ("Permenkum 1/2025", "PERMENKUM", "1", 2025, "hukum"),
        ("Permenpanrb 1/2023", "PERMEN", "1", 2023, "pan_rb"),
        ("PermenPAN-RB 1/2023", "PERMEN", "1", 2023, "pan_rb"),
        ("Permenkkp 1/2024", "PERMEN", "1", 2024, "kkp"),
        ("Peraturan Menteri Kesehatan Nomor 24 Tahun 2022", "PERMEN", "24", 2022, "kesehatan"),
        (
            "Peraturan Menteri Pariwisata dan Ekonomi Kreatif Nomor 4 Tahun 2021",
            "PERMEN",
            "4",
            2021,
            "pariwisata_dan_ekonomi_kreatif",
        ),
        ("Peraturan Menteri Nomor 1 Tahun 2023", "PERMEN", "1", 2023, None),
        ("Peraturan BPOM Nomor 10 Tahun 2023", "PERBAN", "10", 2023, "bpom"),
        ("Perban BPOM Nomor 10 Tahun 2023", "PERBAN", "10", 2023, "bpom"),
        ("Peraturan Kepala BPOM Nomor 10 Tahun 2023", "PERBAN", "10", 2023, "bpom"),
        ("Peraturan BPN Nomor 1 Tahun 2021", "PERBAN", "1", 2021, "bpn"),
        ("Peraturan KPU Nomor 1 Tahun 2024", "PKPU", "1", 2024, "kpu"),
        ("Peraturan LKPP Nomor 12 Tahun 2021", "PERBAN", "12", 2021, "lkpp"),
        ("Peraturan BKPM Nomor 4 Tahun 2021", "PERBAN", "4", 2021, "bkpm"),
        ("Peraturan Kepala BKN Nomor 3 Tahun 2021", "PERBAN", "3", 2021, "bkn"),
        ("Peraturan Kepala BNPB Nomor 5 Tahun 2020", "PERBAN", "5", 2020, "bnpb"),
        (
            "Peraturan Kepala Lembaga Sandi Negara Nomor 2 Tahun 2017",
            "PERBAN",
            "2",
            2017,
            "lembaga_sandi_negara",
        ),
        ("Peraturan Kepala Otorita IKN Nomor 1 Tahun 2023", "PEROTORITA", "1", 2023, None),
        ("UU No. 13 Tahun 2003", "UU", "13", 2003, None),
    ],
)
def test_permen_perban_issuing_body_extraction(
    raw: str,
    expected_type: str,
    expected_num: str,
    expected_year: int,
    expected_issuer: str | None,
) -> None:
    cc = normalize_citation(raw)
    assert cc.instrument_type == expected_type
    assert cc.number == expected_num
    assert cc.year == expected_year
    assert cc.issuing_body == expected_issuer


# ---------------------------------------------------------------------------
# 6. Rejections: ambiguous aliases, ranges, juncto, internal slugs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, code",
    [
        ("Pasal 340 KUHP", "ambiguous_alias"),
        ("KUHP", "ambiguous_alias"),
        ("Pasal 184 KUHAP", "ambiguous_alias"),
        ("Pasal 81 UU Cipta Kerja", "ambiguous_alias"),
        ("Pasal 27 ayat (3) UU ITE", "ambiguous_alias"),
        ("Pasal 56 UU Ketenagakerjaan", "ambiguous_alias"),
        ("Pasal 10 UU Kesehatan", "ambiguous_alias"),
        ("Pasal 1-10 UU No. 11 Tahun 2008", "range_not_allowed"),
        ("Pasal 27 s.d. 29 UU 11/2008", "range_not_allowed"),
        ("Pasal 27 ayat (1)-(3) UU 11/2008", "range_not_allowed"),
        ("Pasal 27 dan Pasal 28 UU 11/2008", "range_not_allowed"),
        ("UU 11/2008 Pasal 27; UU 1/2024 Pasal 1", "range_not_allowed"),
        ("Pasal 27 UU 11/2008 jo. UU 1/2024", "juncto_not_allowed"),
        ("Pasal 56 UU No. 13 Tahun 2003 juncto UU No. 6 Tahun 2023", "juncto_not_allowed"),
        ("Pasal 27 UU 11/2008 jis. UU 19/2016", "juncto_not_allowed"),
        ("/akn/id/act/uu/2008/11", "internal_slug_not_allowed"),
        ("uu-11-2008", "internal_slug_not_allowed"),
        ("pmk-168-2023", "internal_slug_not_allowed"),
        ("1945/P2", "internal_slug_not_allowed"),
    ],
)
def test_citation_rejections(raw: str, code: str) -> None:
    with pytest.raises(CitationNormalizationError) as exc_info:
        normalize_citation(raw)
    assert exc_info.value.code == code


# ---------------------------------------------------------------------------
# 7. Perkara numbers, joined dockets, format_citation, family key, composite keys
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected_canon, expected_expanded",
    [
        ("Putusan MK Nomor 003/PUU-IV/2006", "3/PUU-IV/2006", ["3/PUU-IV/2006"]),
        ("001-021-022/PUU-I/2003", "1-21-22/PUU-I/2003", ["1/PUU-I/2003", "21/PUU-I/2003", "22/PUU-I/2003"]),
        ("MK No. 91/PUU-XVIII/2020 (Pengujian UU Cipta Kerja)", "91/PUU-XVIII/2020", ["91/PUU-XVIII/2020"]),
        ("Ketetapan MK No. 287/PUU-XXIV/2026", "287/PUU-XXIV/2026", ["287/PUU-XXIV/2026"]),
        ("01/PHPU.PRES-XXII/2024", "1/PHPU.PRES-XXII/2024", ["1/PHPU.PRES-XXII/2024"]),
    ],
)
def test_normalize_perkara_number_and_key(
    raw: str, expected_canon: str, expected_expanded: list[str]
) -> None:
    canon, expanded = normalize_perkara_number(raw)
    assert canon == expected_canon
    assert expanded == expected_expanded
    cc = normalize_citation(raw)
    assert cc.instrument_type == "PUTUSAN_MK"
    assert cc.number == expected_canon
    assert cc.provision_path is None


def test_perkara_key_and_rejections() -> None:
    assert perkara_key("Putusan MK Nomor 003/PUU-IV/2006") == "3-PUU-IV-2006"
    assert perkara_key("001-021-022/PUU-I/2003") == "1-21-22-PUU-I-2003"
    with pytest.raises(CitationNormalizationError):
        normalize_perkara_number("11/POJK.03/2020")
    with pytest.raises(CitationNormalizationError):
        normalize_perkara_number("not a decision")


def test_format_citation_and_statute_family_key() -> None:
    assert format_citation("UU", "11", 2008) == "UU 11/2008"
    assert format_citation("PP", "1", 1989) == "PP 1/1989"
    assert format_citation("PUTUSAN_MK", "62-puu-x-2012", 2012) == "Putusan MK 62/PUU-X/2012"
    assert format_citation("PUTUSAN_MK", "62-phpu.d-x-2012", 2012) == "Putusan MK 62/PHPU.D-X/2012"
    assert format_citation("PMK", "168-pmk.03-2023", 2023) == "PMK 168/PMK.03/2023"
    assert format_citation("PERPRES", "82", 2018) == "Perpres 82/2018"
    assert format_citation("PERATURAN_MK", "2", 2021) == "Peraturan MK 2/2021"
    assert format_citation("SE", "4", 2020) == "SE 4/2020"

    assert normalize_statute_family_key("/akn/id/act/uu/2023/1") == "uu:2023:1"
    assert normalize_statute_family_key("/akn/id/act/perppu/2022/2") == "perppu:2022:2"


def test_composite_unit_code_and_work_matching_helpers() -> None:
    assert composite_number_key("214/PMK.04/2008") == composite_number_key("214-pmk-04-2008")
    assert extract_agency_unit_code("PMK", "PMK Nomor 214/PMK.04/2008") == "4"
    assert "PERMEN" in db_type_candidates("PMK")

    pmk_work = SimpleNamespace(
        instrument_type="PERMEN",
        number="214-pmk-04-2008",
        year=2008,
        frbr_uri="/akn/id/act/permenkeu/2008/214-pmk-04-2008",
        issuing_body_slug="permenkeu",
        issuing_body_name="Kementerian Keuangan",
        title_id="Peraturan Menteri Keuangan Nomor 214/PMK.04/2008",
    )
    assert unit_code_compatible(pmk_work, "PMK", "4") is True
    assert unit_code_compatible(pmk_work, "PMK", "3") is False
    assert work_matches_instrument_type(pmk_work, "PMK") is True
    assert work_matches_instrument_type(pmk_work, "PERATURAN_MK") is False
    assert work_matches_composite_key(pmk_work, composite_number_key("214/PMK.04/2008")) is True
    assert work_matches_composite_key(pmk_work, composite_number_key("214/PMK.03/2008")) is False

    kes_work = SimpleNamespace(
        instrument_type="PERMEN",
        number="24",
        year=2022,
        frbr_uri="/akn/id/act/permen/2022/24-kes",
        title_id="Peraturan Menteri Kesehatan Nomor 24 Tahun 2022",
        issuing_body_slug="permenkes",
        issuing_body_name="Kementerian Kesehatan",
    )
    assert work_matches_issuing_body(kes_work, "kesehatan") is True
    assert work_matches_issuing_body(kes_work, "perdagangan") is False

    parent = normalize_citation("Pasal 27 ayat (3) UU No. 11 Tahun 2008")
    child = normalize_citation("Pasal 27 ayat (3) huruf a UU No. 11 Tahun 2008")
    sibling = normalize_citation("Pasal 27 ayat (1) UU No. 11 Tahun 2008")
    assert is_same_or_descendant(child, parent) is True
    assert is_same_or_descendant(sibling, parent) is False
    assert (
        matches_provision_target(
            child,
            "Pasal 27 ayat (3) UU No. 11 Tahun 2008",
            parent,
            {},
            False,
            default_accept_valid_child=True,
        )
        is True
    )
    assert (
        matches_provision_target(
            child,
            "Pasal 27 ayat (3) UU No. 11 Tahun 2008",
            parent,
            {},
            False,
            default_accept_valid_child=False,
        )
        is False
    )


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("005", "5"),
        ("00", "0"),
        (5, "5"),
        ("005A", "5A"),
        ("022/06/PBI/2021", "22/6/PBI/2021"),
        ("001-021-022/PUU-I/2003", "1-21-22/PUU-I/2003"),
        ("005/PMK.010/2022", "5/PMK.10/2022"),
        ("XI", "XI"),
        ("   ", ""),
    ],
)
def test_strip_leading_zeros_number(raw: str | int, expected: str) -> None:
    assert strip_leading_zeros_number(raw) == expected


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
        (500000000, 500_000_000.0),
        (12.5, 12.5),
    ],
)
def test_parse_indonesian_number(raw: str | int | float, expected: float) -> None:
    assert parse_indonesian_number(raw) == pytest.approx(expected)


def test_parse_indonesian_number_rejections() -> None:
    with pytest.raises(ValueError):
        parse_indonesian_number(True)
    with pytest.raises(ValueError):
        parse_indonesian_number("lima ratus juta")
    with pytest.raises(ValueError):
        parse_indonesian_number(float("nan"))
