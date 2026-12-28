"""Unit tests for Step 2 citation-free discovery retrieval & parity upgrades (RC-1..RC-5).

Uses 100% synthetic Indonesian legal fixtures (zero private benchmark task IDs or prompts).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest
from fastmcp import Client

from mcp_mirror.pasal_frozen_mcp import (
    V2_MAX_JSON_BYTES,
    PasalFrozenMirror,
    create_mcp_server,
)
from mcp_mirror.search_backend import (
    CREATE_RETRIEVAL_SCHEMA_SQL,
    STATUS_WEIGHTS,
    expand_legal_synonyms,
    extract_quoted_phrases,
    extract_title_subject,
    eyd_orthographic_variants,
    is_exact_subject_match,
)


def _insert_work(
    conn: sqlite3.Connection,
    wid: int,
    reg_type: str,
    number: str,
    year: int,
    title: str,
    about: str | None,
    status: str = "berlaku",
    content_integrity: str | None = None,
    aliases: str = "",
) -> None:
    slug = f"{reg_type.lower()}-{number.lower()}-{year}-{wid}"
    frbr = (
        f"/akn/id/judgment/mk/{year}/{number.lower().replace('/', '-')}"
        if reg_type == "PUTUSAN_MK"
        else f"/akn/id/act/{reg_type.lower()}/{year}/{number}"
    )
    conn.execute(
        "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            wid, frbr, slug, reg_type, number, year,
            title, about, status, status, 1, None,
            f"{year}-01-01", None, None, None, None, None,
            0, content_integrity, "published", None,
        ),
    )
    cit = f"Putusan MK {number}" if reg_type == "PUTUSAN_MK" else f"{reg_type} {number}/{year}"
    conn.execute(
        "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?,?,?,?,?)",
        (wid, cit, title, about or "", aliases),
    )


def _insert_node(
    conn: sqlite3.Connection,
    nid: int,
    wid: int,
    parent_id: int | None,
    node_type: str,
    node_number: str | None,
    label: str | None,
    content_text: str,
    order_index: int,
    citation_path: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
        (nid, wid, parent_id, node_type, node_number, label, content_text, order_index, 0, citation_path),
    )
    conn.execute(
        "INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text) VALUES (?,?,?,?,?,?)",
        (nid, wid, node_type, node_number or "", label or "", content_text),
    )


@pytest.fixture(scope="module")
def discovery_mirror(tmp_path_factory: pytest.TempPathFactory) -> PasalFrozenMirror:
    db_path = tmp_path_factory.mktemp("disc") / "discovery_synthetic.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    # --- RC-2 fixture: concise exact-subject UU vs 40-node omnibus UU mentioning same term ---
    _insert_work(
        conn, 101, "UU", "21", 2011,
        "Undang-Undang Nomor 21 Tahun 2011 tentang Pengawasan Sektor Keuangan Independen",
        "Pengawasan Sektor Keuangan Independen",
        status="diubah",
    )
    _insert_node(conn, 1011, 101, None, "pasal", "1", "Pasal 1",
                 "Pengawasan Sektor Keuangan Independen menyelenggarakan sistem pengaturan terintegrasi.", 1, "pasal:1")
    _insert_node(conn, 1012, 101, None, "pasal", "6", "Pasal 6",
                 "Pengawasan Sektor Keuangan Independen melaksanakan tugas pengaturan dan pengawasan perbankan.", 2, "pasal:6")

    _insert_work(
        conn, 102, "UU", "4", 2023,
        "Undang-Undang Nomor 4 Tahun 2023 tentang Reformasi Omnibus Industri Jasa Finansial",
        "Reformasi Omnibus Industri Jasa Finansial",
        status="berlaku",
    )
    for i in range(1, 41):
        _insert_node(
            conn, 10200 + i, 102, None, "pasal", str(i), f"Pasal {i}",
            f"Ketentuan omnibus angka {i} mengenai Pengawasan Sektor Keuangan Independen dan koordinasi lembaga.",
            i, f"pasal:{i}",
        )

    # --- RC-2 fixture: active UU with NULL about vs revoked PERPRES with populated about ---
    _insert_work(
        conn, 201, "UU", "28", 2026,
        "Undang-Undang Nomor 28 Tahun 2026 tentang Tata Kelola Data Nasional Terpadu",
        None,  # NULL tentang!
        status="berlaku",
    )
    _insert_node(conn, 2010, 201, None, "menimbang", None, "Menimbang",
                 "Menimbang bahwa Tata Kelola Data Nasional Terpadu memerlukan payung hukum.", 1, "menimbang")
    _insert_node(conn, 2011, 201, None, "pasal", "12", "Pasal 12",
                 "Penyelenggaraan Tata Kelola Data Nasional Terpadu berpedoman pada standar interoperabilitas.", 2, "pasal:12")
    _insert_node(conn, 2012, 201, 2011, "ayat", "2", "Ayat (2)",
                 "Pelanggaran akses ilegal data terpadu dikenai pidana denda paling tinggi kategori kelima.", 3, "pasal:12/ayat:2")
    _insert_node(conn, 2013, 201, None, "pasal", "13", "Pasal 13",
                 "Setiap korporasi yang menyalahgunakan data terpadu dikenai pidana denda tambahan.", 4, "pasal:13")
    _insert_node(conn, 2014, 201, None, "pasal", "14", "Pasal 14",
                 "Pidana denda dijatuhkan berdasarkan tingkat kerugian negara.", 5, "pasal:14")
    _insert_node(conn, 2015, 201, None, "pasal", "15", "Pasal 15",
                 "Pembayaran pidana denda dilaksanakan dalam waktu paling lama 30 hari.", 6, "pasal:15")

    _insert_work(
        conn, 202, "PERPRES", "39", 2019,
        "Peraturan Presiden Nomor 39 Tahun 2019 tentang Tata Kelola Data Nasional Terpadu",
        "TATA KELOLA DATA NASIONAL TERPADU",
        status="dicabut",
    )
    for i in range(1, 10):
        _insert_node(
            conn, 20200 + i, 202, None, "pasal", str(i), f"Pasal {i}",
            f"Tata Kelola Data Nasional Terpadu lama ketentuan ke-{i}.",
            i, f"pasal:{i}",
        )

    # --- RC-2 fixture: active exact-subject PP vs non-exact UU + PUTUSAN_MK crowding ---
    _insert_work(
        conn, 301, "PP", "30", 1956,
        "Peraturan Pemerintah Nomor 30 Tahun 1956 tentang Cukai Daun Tembakau",
        "CUKAI DAUN TEMBAKAU",
        status="diubah",
    )
    _insert_node(conn, 3011, 301, None, "pasal", "3a", "Pasal 3a",
                 "Tarif Cukai Daun Tembakau ditetapkan menurut mutu hasil panen.", 1, "pasal:3a")

    _insert_work(
        conn, 302, "UU", "39", 2007,
        "Undang-Undang Nomor 39 Tahun 2007 tentang Perubahan Atas Undang-Undang Cukai Umum",
        "Perubahan Atas Undang-Undang Cukai Umum",
        status="diubah",
    )
    for i in range(1, 20):
        _insert_node(
            conn, 30200 + i, 302, None, "pasal", str(i), f"Pasal {i}",
            f"Ketentuan umum barang kena cukai daun tembakau dan pita cukai ke-{i}.",
            i, f"pasal:{i}",
        )

    _insert_work(
        conn, 303, "PUTUSAN_MK", "54/PUU-VI/2008", 2008,
        "Putusan Mahkamah Konstitusi Nomor 54/PUU-VI/2008",
        "Pengujian Cukai Daun Tembakau dan Tata Kelola Data Nasional Terpadu",
        status="berlaku",
    )
    conn.execute(
        "INSERT INTO court_decision_meta VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            303, "54/PUU-VI/2008", "54-PUU-VI-2008", "puu", "putusan",
            "ditolak", "Menolak permohonan pengujian cukai daun tembakau.",
            "materiil", 0, 2008, "2009-04-14", "Pengujian Cukai Daun Tembakau", None,
        ),
    )
    for i in range(1, 15):
        _insert_node(
            conn, 30300 + i, 303, None, "pertimbangan", None, "Pertimbangan Hukum",
            f"Mahkamah menimbang permohonan cukai daun tembakau dan pidana denda ke-{i}.",
            i, f"pertimbangan:{i}",
        )

    # --- RC-2 fixture: active UU vs active PP on SAME exact subject (UU band > PP band) ---
    _insert_work(
        conn, 351, "UU", "14", 2022,
        "Undang-Undang Nomor 14 Tahun 2022 tentang Kearsipan Maritim",
        None,
        status="berlaku",
    )
    _insert_node(conn, 3511, 351, None, "pasal", "1", "Pasal 1",
                 "Kearsipan Maritim diselenggarakan oleh lembaga arsip nasional.", 1, "pasal:1")
    _insert_work(
        conn, 352, "PP", "15", 2024,
        "Peraturan Pemerintah Nomor 15 Tahun 2024 tentang Kearsipan Maritim",
        "Kearsipan Maritim",
        status="berlaku",
    )
    _insert_node(conn, 3521, 352, None, "pasal", "1", "Pasal 1",
                 "Pelaksanaan Kearsipan Maritim oleh instansi pelabuhan.", 1, "pasal:1")

    # --- RC-3 fixture: parent-chain hydration (ayat, huruf, angka, butir, penjelasan_ayat, nested omnibus pasal) ---
    _insert_work(
        conn, 401, "UU", "50", 2025,
        "Undang-Undang Nomor 50 Tahun 2025 tentang Prosedur Perizinan Digital",
        "Prosedur Perizinan Digital",
        status="berlaku",
    )
    _insert_node(conn, 4010, 401, None, "menimbang", None, "Menimbang",
                 "Menimbang bahwa sertifikasi elektronik terverifikasi sangat penting.", 1, "menimbang")
    _insert_node(conn, 4011, 401, None, "pasal", "12", "Pasal 12",
                 "Ketentuan umum mengenai registrasi sistem perizinan.", 2, "pasal:12")
    _insert_node(conn, 4012, 401, 4011, "ayat", "2", "Ayat (2)",
                 "Verifikasi biometrik pemohon wajib dilakukan secara daring.", 3, "pasal:12/ayat:2")
    _insert_node(conn, 4013, 401, 4012, "huruf", "b", "Huruf b",
                 "Melampirkan sertifikasi elektronik terverifikasi dari penyelenggara resmi.", 4, "pasal:12/ayat:2/huruf:b")
    _insert_node(conn, 4014, 401, 4013, "butir", "1", "Butir 1",
                 "Tanda tangan kriptografi asimetris terakreditasi nasional.", 5, "pasal:12/ayat:2/huruf:b/butir:1")
    _insert_node(conn, 4015, 401, 4011, "angka", "3", "Angka 3",
                 "Audit keamanan infrastruktur enkripsi kuartalan.", 6, "pasal:12/angka:3")
    _insert_node(conn, 4016, 401, None, "penjelasan_pasal", "12", "Penjelasan Pasal 12",
                 "Penjelasan ketentuan registrasi perizinan digital.", 7, "penjelasan/pasal:12")
    _insert_node(conn, 4017, 401, 4016, "penjelasan_ayat", "2", "Ayat (2)",
                 "Yang dimaksud verifikasi liveness biometrik adalah pengecekan wajah aktif.", 8, "penjelasan/pasal:12/ayat:2")
    # Nested omnibus Pasal 40 > Pasal 23
    _insert_node(conn, 4018, 401, None, "pasal", "40", "Pasal 40",
                 "Perubahan ketentuan sektor telekomunikasi:", 9, "pasal:40")
    _insert_node(conn, 4019, 401, 4018, "pasal", "23", "Pasal 23",
                 "Frekuensi gelombang milimeter spektrum khusus ditetapkan oleh menteri.", 10, "pasal:40/pasal:23")

    # Many nodes for within-law offset pagination & drafting qualifiers ("hari", "paling singkat", "paling lama")
    for idx in range(1, 31):
        _insert_node(
            conn, 40200 + idx, 401, None, "pasal", str(100 + idx), f"Pasal {100 + idx}",
            f"Permohonan tahap ke-{idx} diproses paling lama {idx} hari sejak berkas diterima dan paling singkat 2 bulan masa uji.",
            20 + idx, f"pasal:{100 + idx}",
        )

    # Body-suppressed work (content_integrity='body_mismatch') must suppress matching_pasals
    _insert_work(
        conn, 402, "UU", "51", 2025,
        "Undang-Undang Nomor 51 Tahun 2025 tentang Pengaturan Koridor Logistik",
        "Pengaturan Koridor Logistik",
        status="berlaku",
        content_integrity="body_mismatch",
    )
    _insert_node(conn, 4021, 402, None, "pasal", "1", "Pasal 1",
                 "Koridor logistik maritim lintas kepulauan.", 1, "pasal:1")
    _insert_node(conn, 4022, 402, None, "pasal", "2", "Pasal 2",
                 "Pengembangan koridor logistik maritim strategis.", 2, "pasal:2")

    # --- RC-4 fixture: scattered tokens across separate articles + >50KB diffuse blob ---
    _insert_work(
        conn, 501, "PP", "22", 2026,
        "Peraturan Pemerintah Nomor 22 Tahun 2026 tentang Penyelenggaraan Keantariksaan",
        "Penyelenggaraan Keantariksaan",
        status="berlaku",
    )
    _insert_node(conn, 5011, 501, None, "pasal", "10", "Pasal 10",
                 "Setiap kegiatan keantariksaan memerlukan perizinan resmi.", 1, "pasal:10")
    _insert_node(conn, 5012, 501, None, "pasal", "20", "Pasal 20",
                 "Pembangunan bandar antariksa memperhatikan keselamatan wilayah.", 2, "pasal:20")
    _insert_node(conn, 5013, 501, None, "pasal", "30", "Pasal 30",
                 "Kegiatan peluncuran wahana luar angkasa wajib dilaporkan.", 3, "pasal:30")
    _insert_node(conn, 5014, 501, None, "pasal", "40", "Pasal 40",
                 "Pengembangan roket eksperimental berada di bawah pengawasan badan riset.", 4, "pasal:40")
    _insert_node(conn, 5015, 501, None, "pasal", "50", "Pasal 50",
                 "Penerbangan sipil menjaga ruang udara terkendali.", 5, "pasal:50")

    _insert_work(
        conn, 502, "PERPRES", "99", 2025,
        "Peraturan Presiden Nomor 99 Tahun 2025 tentang Rencana Kerja Tahunan",
        "Rencana Kerja Tahunan",
        status="berlaku",
    )
    diffuse_blob = (
        "Lampiran tabel program pembangunan nasional. "
        + ("uraian kegiatan lintas sektor pemerintahan daerah dan pusat. " * 900)
        + " catatan mengenai infrastruktur komunikasi satelit geostasioner dalam tabel."
    )
    assert len(diffuse_blob) > 50_000
    _insert_node(conn, 5021, 502, None, "lampiran", None, "LAMPIRAN", diffuse_blob, 1, "lampiran")

    # --- RC-5 fixture: pre-1972 EYD/Soewandi legislation, quoted phrases, PERPPU N/Y ---
    _insert_work(
        conn, 601, "PERPPU", "49", 1960,
        "Peraturan Pemerintah Pengganti Undang-Undang Nomor 49 Tahun 1960 tentang PANITYA URUSAN PIUTANG NEGARA",
        "PANITYA URUSAN PIUTANG NEGARA",
        status="berlaku",
    )
    _insert_node(conn, 6011, 601, None, "pasal", "1", "Pasal 1",
                 "Dibentuk Panitya Urusan Piutang Negara untuk mengurus piutang negara.", 1, "pasal:1")

    _insert_work(
        conn, 602, "UU", "2", 1968,
        "Undang-Undang Nomor 2 Tahun 1968 tentang Perobahan Padjak dan Tjukai",
        None,
        status="berlaku",
    )
    _insert_node(conn, 6021, 602, None, "pasal", "1", "Pasal 1",
                 "Perobahan atas ketentuan padjak dan tjukai sebagaimana diatur dalam Nomor 2 Tahun 1968.", 1, "pasal:1")

    # Unrelated 1968 laws to test quoted OR phrase precision
    for i in range(1, 6):
        _insert_work(
            conn, 610 + i, "PP", str(30 + i), 1968,
            f"Peraturan Pemerintah Nomor {30 + i} Tahun 1968 tentang Perusahaan Negara Bagian {i}",
            f"Perusahaan Negara Bagian {i}",
            status="berlaku",
        )
        _insert_node(
            conn, 6100 + i, 610 + i, None, "pasal", "2", "Pasal 2",
            f"Ketentuan modal perusahaan negara tahun 1968 ayat ke-2 untuk unit {i}.", 1, "pasal:2",
        )

    conn.commit()
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.close()

    mirror = PasalFrozenMirror(db_path)
    yield mirror
    mirror.close()


# ===========================================================================
# RC-2 Tests: Max-node BM25, MK separation, revoked penalty, NULL tentang
# ===========================================================================

def test_rc2_bounded_bm25_beats_omnibus_and_protects_resolve_law(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    assert STATUS_WEIGHTS["dicabut"] == 0.30
    assert STATUS_WEIGHTS["tidak_berlaku"] == 0.30

    # Concise exact-subject UU 21/2011 (2 nodes) MUST beat 40-node omnibus UU 4/2023
    res = discovery_mirror.search_legal("Pengawasan Sektor Keuangan Independen", regulation_types=["UU"])
    assert res["results"]
    assert res["results"][0]["law_id"] == 101
    assert res["results"][0]["citation"] == "UU 21/2011"

    # resolve_law must never auto-select non-title-matching omnibus UU 4/2023 over exact subject UU 21/2011
    resolved = discovery_mirror.resolve_law("Pengawasan Sektor Keuangan Independen")
    if resolved.get("resolved"):
        assert resolved["law"]["law_id"] == 101
    else:
        assert resolved["candidates"][0]["law_id"] == 101


def test_rc2_null_tentang_active_uu_beats_revoked_perpres_and_pp_banding(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # NULL tentang extraction helper
    assert extract_title_subject("Undang-Undang Nomor 28 Tahun 2026 tentang Tata Kelola Data Nasional Terpadu") == (
        "Tata Kelola Data Nasional Terpadu"
    )
    assert is_exact_subject_match(
        {"title": "Undang-Undang Nomor 28 Tahun 2026 tentang Tata Kelola Data Nasional Terpadu", "about": None},
        "Tata Kelola Data Nasional Terpadu",
    )

    # Active UU 28/2026 (NULL about) MUST outrank revoked PERPRES 39/2019 (populated about + more nodes)
    res = discovery_mirror.search_legal("Tata Kelola Data Nasional Terpadu")
    assert res["results"]
    assert res["results"][0]["law_id"] == 201
    assert res["results"][0]["status"] == "berlaku"

    # Active exact-subject PP 30/1956 beats non-exact 19-node UU 39/2007 AND Putusan MK is excluded by default
    res_pp = discovery_mirror.search_legal("Cukai Daun Tembakau")
    assert res_pp["results"]
    assert all(r["regulation_type"] != "PUTUSAN_MK" for r in res_pp["results"])
    assert res_pp["results"][0]["law_id"] == 301

    # Active exact-subject UU stays ahead of active exact-subject PP on the same subject
    res_band = discovery_mirror.search_legal("Kearsipan Maritim")
    assert [r["law_id"] for r in res_band["results"][:2]] == [351, 352]


def test_rc2_putusan_mk_excluded_by_default_but_explicit_opt_in_and_perkara_work(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # Default topical search excludes PUTUSAN_MK
    res_default = discovery_mirror.search_legal("Cukai Daun Tembakau")
    assert all(r["regulation_type"] != "PUTUSAN_MK" for r in res_default["results"])

    # Explicit regulation_types=["PUTUSAN_MK"] succeeds
    res_mk = discovery_mirror.search_legal("Cukai Daun Tembakau", regulation_types=["PUTUSAN_MK"])
    assert res_mk["results"]
    assert res_mk["results"][0]["law_id"] == 303
    assert res_mk["results"][0]["regulation_type"] == "PUTUSAN_MK"

    # Explicit MK perkara citation succeeds without regulation_types
    res_perkara = discovery_mirror.search_legal("54/PUU-VI/2008")
    assert res_perkara["results"]
    assert res_perkara["results"][0]["law_id"] == 303


# ===========================================================================
# RC-1 Tests: Two-Stage Cross-Field (Title + Body) Fusion & 0.50 Coverage Floor
# ===========================================================================

def test_rc1_two_stage_cross_field_title_plus_body_locates_exact_pasal(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # "Tata Kelola Data Nasional Terpadu" is in UU 28/2026's title (about=NULL);
    # "pidana denda" is ONLY in its body Pasals 12-15.
    res = discovery_mirror.search_legal("Tata Kelola Data Nasional Terpadu pidana denda")
    assert res["results"]
    top = res["results"][0]
    assert top["law_id"] == 201
    assert top.get("pasal") and top["pasal"].startswith("Pasal ")
    assert "matching_pasals" in top
    assert 2 <= len(top["matching_pasals"]) <= 3


# ===========================================================================
# RC-3 Tests: Parent-Chain Hydration, matching_pasals, Body Priority & offset
# ===========================================================================

def test_rc3_complete_parent_chain_locators_body_priority_and_matching_pasals(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # Huruf child -> "Pasal 12 ayat (2) huruf b", beating menimbang preamble on same phrase!
    res_huruf = discovery_mirror.search_legal("sertifikasi elektronik terverifikasi")
    assert res_huruf["results"]
    assert res_huruf["results"][0]["pasal"] == "Pasal 12 ayat (2) huruf b"

    # Ayat child -> "Pasal 12 ayat (2)" (never bare "Ayat (2)")
    res_ayat = discovery_mirror.search_legal("verifikasi biometrik pemohon")
    assert res_ayat["results"][0]["pasal"] == "Pasal 12 ayat (2)"

    # Butir child -> "Pasal 12 ayat (2) huruf b butir 1"
    res_butir = discovery_mirror.search_legal("kriptografi asimetris terakreditasi")
    assert res_butir["results"][0]["pasal"] == "Pasal 12 ayat (2) huruf b butir 1"

    # Angka child -> "Pasal 12 angka 3"
    res_angka = discovery_mirror.search_legal("infrastruktur enkripsi kuartalan")
    assert res_angka["results"][0]["pasal"] == "Pasal 12 angka 3"

    # Penjelasan ayat child -> "Penjelasan Pasal 12 ayat (2)"
    res_penj = discovery_mirror.search_legal("verifikasi liveness biometrik")
    assert res_penj["results"][0]["pasal"] == "Penjelasan Pasal 12 ayat (2)"

    # Omnibus nested Pasal -> "Pasal 40 > Pasal 23"
    res_nested = discovery_mirror.search_legal("gelombang milimeter spektrum khusus")
    assert res_nested["results"][0]["pasal"] == "Pasal 40 > Pasal 23"

    # matching_pasals omitted when len < 2 (single matching Pasal)
    assert "matching_pasals" not in res_nested["results"][0]

    # matching_pasals suppressed when content_integrity == 'body_mismatch'
    res_supp = discovery_mirror.search_legal("koridor logistik maritim")
    assert res_supp["results"]
    assert res_supp["results"][0]["law_id"] == 402
    assert "matching_pasals" not in res_supp["results"][0]


def test_rc3_offset_pagination_within_law_and_fastmcp_schema(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # Within-law search has 30 matching nodes for "permohonan tahap"
    p1 = discovery_mirror.search_legal(query="permohonan tahap", law=401, limit=5, offset=0)
    assert p1["total"] == 30
    assert len(p1["results"]) == 5
    assert p1["has_more"] is True
    assert p1["next_offset"] == 5
    assert "offset" not in p1

    p2 = discovery_mirror.search_legal(query="permohonan tahap", law=401, limit=5, offset=5)
    assert p2["total"] == 30
    assert len(p2["results"]) == 5
    assert p2["offset"] == 5
    assert p2["has_more"] is True
    assert p2["next_offset"] == 10
    assert {r["pasal"] for r in p1["results"]}.isdisjoint({r["pasal"] for r in p2["results"]})

    # Clamping offset > 200 and < 0
    p_neg = discovery_mirror.search_legal(query="permohonan tahap", law=401, limit=5, offset=-10)
    assert p_neg["results"] == p1["results"]
    p_high = discovery_mirror.search_legal(query="permohonan tahap", law=401, limit=5, offset=999)
    assert p_high["offset"] == 200
    assert p_high["results"] == []
    assert p_high["has_more"] is False
    assert "next_offset" not in p_high

    # Verify FastMCP exposes offset and stays within compact tools/list + 26 KiB wire cap
    mcp = create_mcp_server(mirror=discovery_mirror)

    async def _check_mcp() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            sl_tool = next(t for t in tools if t.name == "search_legal")
            schema = getattr(sl_tool, "input_schema", None) or sl_tool.inputSchema
            assert "offset" in (schema.get("properties") or {})
            tools_payload = json.dumps(
                [t.model_dump() for t in tools], ensure_ascii=False, separators=(",", ":")
            )
            assert len((tools_payload + (mcp.instructions or "")).encode("utf-8")) <= 9500

            wire = await client.call_tool(
                "search_legal",
                {"query": "permohonan tahap", "law": 401, "limit": 5, "offset": 5},
                raise_on_error=False,
            )
            assert wire.is_error is False
            raw_text = wire.content[0].text
            assert len(raw_text.encode("utf-8")) <= V2_MAX_JSON_BYTES
            parsed = json.loads(raw_text)
            assert parsed["offset"] == 5
            assert parsed["next_offset"] == 10
            assert parsed["has_more"] is True

    asyncio.run(_check_mcp())


# ===========================================================================
# RC-4 Tests: Honest low_confidence / weak_candidates Envelope
# ===========================================================================

def test_rc4_scattered_tokens_and_diffuse_blobs_emit_low_confidence(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # PP 22/2026 has all 5 tokens scattered across 5 DIFFERENT articles (1/5 per node!)
    res_scatter = discovery_mirror.search_legal("Perizinan Bandar Peluncuran Roket Sipil")
    assert res_scatter["results"] == []
    assert res_scatter["total"] == 0
    assert res_scatter["low_confidence"] is True
    assert res_scatter["zero_result_reason"] == "no_strong_match"
    assert res_scatter["weak_candidates"]
    assert len(res_scatter["weak_candidates"]) <= 3
    assert res_scatter["weak_candidates"][0]["match_quality"]["coverage"] < 0.50
    assert "guidance" in res_scatter

    # >50KB diffuse appendix blob must NOT return as a confident hit
    res_blob = discovery_mirror.search_legal("Infrastruktur Komunikasi Satelit Geostasioner")
    assert res_blob["results"] == []
    assert res_blob["low_confidence"] is True
    assert res_blob["zero_result_reason"] == "no_strong_match"

    # Honest-empty citation & out-of-scope guards remain intact
    res_cit_miss = discovery_mirror.search_legal("UU 999/2099")
    assert res_cit_miss["results"] == []
    assert res_cit_miss["zero_result_reason"] == "citation_not_found"
    assert "low_confidence" not in res_cit_miss

    res_oos = discovery_mirror.search_legal("Peraturan Menteri Nomor 12 Tahun 2023")
    assert res_oos["results"] == []
    assert res_oos["zero_result_reason"] == "corpus_gap"


# ===========================================================================
# RC-5 Tests: Quoted Phrases, EYD Orthography, Drafting Qualifiers, Synonyms & PERPPU Hint
# ===========================================================================

def test_rc5_quoted_phrases_eyd_orthography_drafting_qualifiers_and_perppu_hint(
    discovery_mirror: PasalFrozenMirror,
) -> None:
    # 1. Quoted phrase extraction & disjunctive OR phrase search
    phrases, is_or, rem = extract_quoted_phrases('"Nomor 2 Tahun 1968" OR "No. 2 Tahun 1968"')
    assert phrases == ["Nomor 2 Tahun 1968", "No. 2 Tahun 1968"]
    assert is_or is True
    assert rem == ""

    res_q = discovery_mirror.search_legal('"Nomor 2 Tahun 1968" OR "No. 2 Tahun 1968"')
    assert res_q["results"]
    assert res_q["results"][0]["law_id"] == 602
    # Unrelated 1968 PP laws must NOT pollute exact quoted phrase search
    assert all(r["law_id"] == 602 for r in res_q["results"])

    # Fail-open fallback when quoted phrase has 0 literal hits
    res_failopen = discovery_mirror.search_legal('"Tata Kelola Data" interoperabilitas')
    assert res_failopen["results"]
    assert res_failopen["results"][0]["law_id"] == 201

    # 2. Historical EYD / Soewandi orthographic equivalence (union-not-replace)
    assert "panitya" in eyd_orthographic_variants("panitia")
    assert "perobahan" in eyd_orthographic_variants("perubahan")
    assert "padjak" in eyd_orthographic_variants("pajak")
    assert "tjukai" in eyd_orthographic_variants("cukai")
    assert "poetoesan" in eyd_orthographic_variants("putusan")

    res_eyd_panitia = discovery_mirror.search_legal("Panitia Urusan Piutang Negara")
    assert res_eyd_panitia["results"]
    assert res_eyd_panitia["results"][0]["law_id"] == 601

    res_eyd_old = discovery_mirror.search_legal("Perubahan Pajak Cukai")
    assert any(r["law_id"] == 602 for r in res_eyd_old["results"])

    # 3. General legislative drafting qualifiers (union-not-replace)
    _, _, teq_hk = expand_legal_synonyms("hari kalender")
    assert "hari" in teq_hk["kalender"]
    res_hk = discovery_mirror.search_legal("hari kalender", law=401, limit=5)
    assert res_hk["results"]
    assert res_hk["total"] >= 5

    res_min = discovery_mirror.search_legal("minimal 2 bulan", law=401, limit=5)
    assert res_min["results"]

    res_jw = discovery_mirror.search_legal("jangka waktu hari", law=401, limit=5)
    assert res_jw["results"]

    # 4. Synced expanded COLLOQUIAL_SYNONYMS (word-boundary matched)
    expected_syn_terms = {
        "pekerja kontrak": "perjanjian kerja waktu tertentu",
        "karyawan tetap": "perjanjian kerja waktu tidak tertentu",
        "cuti melahirkan": "istirahat melahirkan",
        "pencemaran nama baik": "penghinaan",
        "kdrt": "kekerasan dalam rumah tangga",
        "tpks": "tindak pidana kekerasan seksual",
        "tppu": "tindak pidana pencucian uang",
        "tipikor": "tindak pidana korupsi",
        "umkm": "usaha mikro kecil dan menengah",
        "bphtb": "bea perolehan hak atas tanah dan bangunan",
        "npwp": "nomor pokok wajib pajak",
        "pkpu": "penundaan kewajiban pembayaran utang",
        "rups": "rapat umum pemegang saham",
        "ptun": "peradilan tata usaha negara",
        "bpjs": "badan penyelenggara jaminan sosial",
        "kuhd": "kitab undang-undang hukum dagang",
        "uupa": "pokok-pokok agraria",
    }
    for term, expected_phrase in expected_syn_terms.items():
        exp_q, added, _ = expand_legal_synonyms(term)
        assert expected_phrase in exp_q.casefold(), f"{term!r} failed to expand to {expected_phrase!r}"
        assert any(expected_phrase in a.casefold() for a in added)

    # 5. resolve_law UU N/Y miss surfaces PERPPU N/Y as low-confidence candidate hint
    r_hint = discovery_mirror.resolve_law("UU 49/1960")
    assert r_hint["error_code"] == "law_not_found"
    assert r_hint["resolved"] is False
    assert r_hint["candidates"]
    assert r_hint["candidates"][0]["law_id"] == 601
    assert r_hint["candidates"][0]["citation"] == "PERPPU 49/1960"
    assert r_hint["candidates"][0]["confidence"] == "low"
    assert r_hint["candidates"][0]["match_hint"] == "cross_instrument_perppu"
