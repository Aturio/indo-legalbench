"""Unit tests for v2.0-id sectoral/court-rule support in the frozen MCP mirror.

Verifies:
1. 100% backwards-compatibility on v1.0-id national-only snapshots (all sectoral
   and regional citations still return honest-empty ``corpus_gap``).
2. Full ``resolve_law``, ``search_legal``, ``get_law_context``, and ``read_law``
   support on v2.0-id snapshots containing ``PMK``, ``PERATURAN_MK``, ``POJK``,
   ``PBI``, ``PERMA``, ``SE``, ``PERMEN``, ``PERMENKUMHAM``, and ``PERMENKUM``,
   including Phase C1 live DB FRBR/code shapes.
3. Strict ``PMK`` vs ``PERATURAN_MK`` separation, composite-number matching,
   unambiguous-only leading-number fallback, and always-guarded regional types.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mcp_mirror.pasal_frozen_mcp import PasalFrozenMirror
from mcp_mirror.search_backend import CREATE_RETRIEVAL_SCHEMA_SQL, parse_citation_query


def _insert_work(
    conn: sqlite3.Connection,
    *,
    work_id: int,
    frbr_uri: str,
    reg_type: str,
    number: str,
    year: int,
    title: str,
    about: str,
    nodes: list[tuple[int, str, str, str, str]],
    status: str = "berlaku",
) -> None:
    slug = frbr_uri.strip("/").replace("/", "-")
    conn.execute(
        """
        INSERT INTO works (
            id, frbr_uri, slug, regulation_type_code, number, year, title, about,
            status, derived_status, status_certain, publication_state
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'published')
        """,
        (work_id, frbr_uri, slug, reg_type, number, year, title, about, status, status),
    )
    conn.execute(
        "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?, ?, ?, ?, ?)",
        (work_id, f"{reg_type} {number}/{year}", title, about, ""),
    )
    for order_idx, (node_id, node_type, node_num, label, content_text) in enumerate(nodes):
        conn.execute(
            """
            INSERT INTO document_nodes (
                id, work_id, parent_id, node_type, node_number, label, content_text,
                order_index, is_deleted, citation_path
            ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                node_id,
                work_id,
                node_type,
                node_num,
                label,
                content_text,
                order_idx,
                f"{node_type}:{node_num}",
            ),
        )
        conn.execute(
            """
            INSERT INTO document_nodes_fts (
                node_id, work_id, node_type, node_number, label, content_text
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (node_id, work_id, node_type, node_num, label, content_text),
        )


def _build_v1_national_db(db_path: Path) -> Path:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)
    _insert_work(
        conn,
        work_id=1,
        frbr_uri="/akn/id/act/uu/2022/27",
        reg_type="UU",
        number="27",
        year=2022,
        title="Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
        about="Pelindungan Data Pribadi",
        nodes=[
            (101, "pasal", "1", "Pasal 1", "Data Pribadi adalah data tentang orang perseorangan yang teridentifikasi."),
            (102, "pasal", "2", "Pasal 2", "Undang-Undang ini berlaku bagi setiap orang dan badan hukum."),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def _build_v2_sectoral_db(db_path: Path, *, include_stray_perda: bool = False) -> Path:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    # National baseline
    _insert_work(
        conn,
        work_id=1,
        frbr_uri="/akn/id/act/uu/2022/27",
        reg_type="UU",
        number="27",
        year=2022,
        title="Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
        about="Pelindungan Data Pribadi",
        nodes=[
            (101, "pasal", "1", "Pasal 1", "Data Pribadi adalah data tentang orang perseorangan."),
        ],
    )

    # PMK 168/2023 (stored directly under PMK)
    _insert_work(
        conn,
        work_id=201,
        frbr_uri="/akn/id/act/pmk/2023/168",
        reg_type="PMK",
        number="168",
        year=2023,
        title="Peraturan Menteri Keuangan Nomor 168 Tahun 2023 tentang Petunjuk Pelaksanaan Pemotongan Pajak",
        about="Petunjuk Pelaksanaan Pemotongan Pajak Penghasilan Pasal 21",
        nodes=[
            (2011, "pasal", "2", "Pasal 2", "Tarif efektif bulanan diterapkan untuk pemotongan pajak penghasilan pegawai tetap."),
            (2012, "pasal", "3", "Pasal 3", "Pemberi kerja wajib memotong pajak setiap masa pajak."),
        ],
    )

    # Kemenkeu PMK 214/PMK.04/2008 stored under live Phase C1 shape (PERMEN + /permenkeu/ + slug number)
    _insert_work(
        conn,
        work_id=202,
        frbr_uri="/akn/id/act/permenkeu/2008/214-pmk-04-2008",
        reg_type="PERMEN",
        number="214-pmk-04-2008",
        year=2008,
        title="Peraturan Menteri Keuangan Nomor 214/PMK.04/2008 tentang Pemungutan Bea Keluar",
        about="Pemungutan Bea Keluar Barang Ekspor",
        nodes=[
            (2021, "pasal", "3", "Pasal 3", "Bea keluar dihitung berdasarkan harga ekspor dan tarif bea keluar."),
        ],
    )

    # Ambiguous Kemenkeu PMK 50/2019 pair (.03 vs .04)
    _insert_work(
        conn,
        work_id=203,
        frbr_uri="/akn/id/act/permenkeu/2019/50-pmk-03-2019",
        reg_type="PERMEN",
        number="50-pmk-03-2019",
        year=2019,
        title="Peraturan Menteri Keuangan Nomor 50/PMK.03/2019 tentang Perpajakan Divisi 03",
        about="Perpajakan Divisi 03",
        nodes=[(2031, "pasal", "1", "Pasal 1", "Ketentuan perpajakan divisi tiga.")],
    )
    _insert_work(
        conn,
        work_id=204,
        frbr_uri="/akn/id/act/permenkeu/2019/50-pmk-04-2019",
        reg_type="PERMEN",
        number="50-pmk-04-2019",
        year=2019,
        title="Peraturan Menteri Keuangan Nomor 50/PMK.04/2019 tentang Kepabeanan Divisi 04",
        about="Kepabeanan Divisi 04",
        nodes=[(2041, "pasal", "1", "Pasal 1", "Ketentuan kepabeanan divisi empat.")],
    )

    # Coexisting Kemenkeu PMK 2/2024 & PERATURAN_MK 2/2024 (BOTH stored with code='PMK'!)
    _insert_work(
        conn,
        work_id=205,
        frbr_uri="/akn/id/act/pmk/2024/2",
        reg_type="PMK",
        number="2",
        year=2024,
        title="Peraturan Menteri Keuangan Nomor 2 Tahun 2024 tentang Anggaran Mahkamah Konstitusi",
        about="Anggaran Mahkamah Konstitusi",
        nodes=[(2051, "pasal", "5", "Pasal 5", "Alokasi anggaran operasional Mahkamah Konstitusi tahun anggaran 2024 Kemenkeu.")],
    )
    _insert_work(
        conn,
        work_id=206,
        frbr_uri="/akn/id/act/peraturan-mk/2024/2",
        reg_type="PMK",
        number="2",
        year=2024,
        title="Peraturan Mahkamah Konstitusi Nomor 2 Tahun 2024 tentang Tata Beracara Pengujian Undang-Undang",
        about="Tata Beracara Pengujian Undang-Undang",
        nodes=[(2061, "pasal", "5", "Pasal 5", "Permohonan pengujian diajukan secara tertulis ke Mahkamah Konstitusi.")],
    )

    # POJK composite slug & plain
    _insert_work(
        conn,
        work_id=207,
        frbr_uri="/akn/id/act/peraturan-ojk/2016/63-pojk-05-2016",
        reg_type="POJK",
        number="63-pojk-05-2016",
        year=2016,
        title="Peraturan Otoritas Jasa Keuangan Nomor 63/POJK.05/2016 tentang Perubahan Bentuk Usaha",
        about="Perubahan Bentuk Usaha Dana Pensiun",
        nodes=[(2071, "pasal", "4", "Pasal 4", "Laporan perubahan bentuk usaha wajib disampaikan kepada OJK.")],
    )
    _insert_work(
        conn,
        work_id=208,
        frbr_uri="/akn/id/act/peraturan-ojk/2022/24",
        reg_type="POJK",
        number="24",
        year=2022,
        title="Peraturan Otoritas Jasa Keuangan Nomor 24 Tahun 2022 tentang Pengembangan Kualitas SDM Bank",
        about="Pengembangan Kualitas SDM Bank",
        nodes=[(2081, "pasal", "2", "Pasal 2", "Bank wajib menyediakan dana pengembangan kompetensi pegawai.")],
    )

    # PBI composite & plain
    _insert_work(
        conn,
        work_id=209,
        frbr_uri="/akn/id/act/peraturan-bi/2020/22-23-pbi-2020",
        reg_type="PBI",
        number="22-23-pbi-2020",
        year=2020,
        title="Peraturan Bank Indonesia Nomor 22/23/PBI/2020 tentang Sistem Pembayaran",
        about="Sistem Pembayaran",
        nodes=[(2091, "pasal", "6", "Pasal 6", "Penyelenggara jasa pembayaran wajib memperoleh izin Bank Indonesia.")],
    )
    _insert_work(
        conn,
        work_id=210,
        frbr_uri="/akn/id/act/peraturan-bi/2023/9",
        reg_type="PBI",
        number="9",
        year=2023,
        title="Peraturan Bank Indonesia Nomor 9 Tahun 2023 tentang Pasar Uang",
        about="Pasar Uang",
        nodes=[(2101, "pasal", "10", "Pasal 10", "Transaksi pasar uang wajib dilaporkan secara elektronik.")],
    )

    # PERMA
    _insert_work(
        conn,
        work_id=211,
        frbr_uri="/akn/id/act/peraturan-ma/2016/1",
        reg_type="PERMA",
        number="1",
        year=2016,
        title="Peraturan Mahkamah Agung Nomor 1 Tahun 2016 tentang Prosedur Mediasi di Pengadilan",
        about="Prosedur Mediasi di Pengadilan",
        nodes=[(2111, "pasal", "4", "Pasal 4", "Semua sengketa perdata wajib lebih dahulu diupayakan penyelesaian melalui mediasi.")],
    )

    # SE: SEOJK compact slug + SEMA & SEOJK sharing bare number '3' in 2023
    _insert_work(
        conn,
        work_id=212,
        frbr_uri="/akn/id/act/se-ojk/2017/11seojk032017",
        reg_type="SE",
        number="11seojk032017",
        year=2017,
        title="Surat Edaran Otoritas Jasa Keuangan Nomor 11/SEOJK.03/2017 tentang Penilaian Kemampuan",
        about="Penilaian Kemampuan dan Kepatutan",
        nodes=[(2121, "pasal", "1", "Ketentuan 1", "Pedoman penilaian kemampuan dan kepatutan bagi bank umum.")],
    )
    _insert_work(
        conn,
        work_id=213,
        frbr_uri="/akn/id/act/se-ma/2023/3",
        reg_type="SE",
        number="3",
        year=2023,
        title="Surat Edaran Mahkamah Agung Nomor 3 Tahun 2023 tentang Rumusan Hukum Kamar",
        about="Rumusan Hukum Kamar Mahkamah Agung",
        nodes=[(2131, "pasal", "1", "Rumusan 1", "Rumusan hukum kamar perdata dan pidana tahun 2023.")],
    )
    _insert_work(
        conn,
        work_id=214,
        frbr_uri="/akn/id/act/se-ojk/2023/3",
        reg_type="SE",
        number="3",
        year=2023,
        title="Surat Edaran Otoritas Jasa Keuangan Nomor 3 Tahun 2023 tentang Pelaporan Keuangan",
        about="Pelaporan Keuangan Sektor Jasa Keuangan",
        nodes=[(2141, "pasal", "1", "Ketentuan 1", "Mekanisme pelaporan keuangan berkala kepada OJK.")],
    )

    # PERMEN, PERMENKUMHAM, PERMENKUM
    _insert_work(
        conn,
        work_id=215,
        frbr_uri="/akn/id/act/permen/2021/5",
        reg_type="PERMEN",
        number="5",
        year=2021,
        title="Peraturan Menteri Ketenagakerjaan Nomor 5 Tahun 2021 tentang Tata Cara Penyelenggaraan JKK",
        about="Tata Cara Penyelenggaraan Program JKK",
        nodes=[(2151, "pasal", "2", "Pasal 2", "Pendaftaran kepesertaan program jaminan kecelakaan kerja.")],
    )
    _insert_work(
        conn,
        work_id=216,
        frbr_uri="/akn/id/act/permenkumham/2023/1",
        reg_type="PERMENKUMHAM",
        number="1",
        year=2023,
        title="Peraturan Menteri Hukum dan Hak Asasi Manusia Nomor 1 Tahun 2023 tentang Layanan Hukum",
        about="Layanan Hukum",
        nodes=[(2161, "pasal", "2", "Pasal 2", "Prosedur layanan administrasi hukum umum.")],
    )
    _insert_work(
        conn,
        work_id=217,
        frbr_uri="/akn/id/act/permenkum/2025/1",
        reg_type="PERMENKUM",
        number="1",
        year=2025,
        title="Peraturan Menteri Hukum Nomor 1 Tahun 2025 tentang Harmonisasi Peraturan",
        about="Harmonisasi Peraturan",
        nodes=[(2171, "pasal", "2", "Pasal 2", "Tahapan pengharmonisasian rancangan peraturan perundang-undangan.")],
    )

    if include_stray_perda:
        _insert_work(
            conn,
            work_id=999,
            frbr_uri="/akn/id/act/perda/2020/1",
            reg_type="PERDA",
            number="1",
            year=2020,
            title="Peraturan Daerah Nomor 1 Tahun 2020 tentang Pajak Daerah",
            about="Pajak Daerah",
            nodes=[(9991, "pasal", "1", "Pasal 1", "Objek pajak daerah.")],
        )

    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def v1_mirror(tmp_path: Path) -> Any:
    mirror = PasalFrozenMirror(_build_v1_national_db(tmp_path / "v1_national.sqlite"))
    yield mirror
    mirror.close()


@pytest.fixture
def v2_mirror(tmp_path: Path) -> Any:
    mirror = PasalFrozenMirror(_build_v2_sectoral_db(tmp_path / "v2_sectoral.sqlite", include_stray_perda=True))
    yield mirror
    mirror.close()


# ---------------------------------------------------------------------------
# 1. v1.0-id backwards compatibility: honest-empty corpus_gap MUST still fire
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "query",
    [
        "PMK 168/2023",
        "PMK Nomor 168/PMK.03/2023",
        "214-pmk-04-2008",
        "PMK 168/2023 tarif pemotongan",
        "POJK 24/2022",
        "63-pojk-05-2016",
        "Permenaker 5/2021",
        "Peraturan Menteri Nomor 12 Tahun 2023",
        "Permenkumham 1/2023",
        "Permenkum 1/2025",
        "Peraturan MK 2/2024",
        "PMK (Mahkamah Konstitusi) 2/2024",
        "PBI 22/23/PBI/2020",
        "PERMA 1/2016",
        "SEMA 3/2023",
        "11/SEOJK.03/2017",
        "Perda 1/2020",
        "Pergub 33/2022",
        "Perbup 2/2021",
        "Perwali 5/2022",
    ],
)
def test_v1_national_snapshot_still_guards_sectoral_and_regional(
    v1_mirror: PasalFrozenMirror, query: str
) -> None:
    res = v1_mirror.search_legal(query, response_format="detailed")
    assert res["results"] == []
    assert res["total"] == 0
    assert res["zero_result_reason"] == "corpus_gap"
    assert res["diagnostics"]["match_mode"] == "out_of_scope_citation"


def test_v1_national_snapshot_keeps_national_fast_path(v1_mirror: PasalFrozenMirror) -> None:
    assert v1_mirror._sqlite_backend._present_reg_types == frozenset({"UU"})
    res_ok = v1_mirror.search_legal("UU 27/2022")
    assert len(res_ok["results"]) == 1
    assert res_ok["results"][0]["law_id"] == 1

    # Missing national core type still reports citation_not_found (never corpus_gap)
    res_miss = v1_mirror.search_legal("PP 99/2099")
    assert res_miss["results"] == []
    assert res_miss["zero_result_reason"] == "citation_not_found"


def test_partial_sectoral_snapshot_only_unlocks_present_types(tmp_path: Path) -> None:
    db_path = tmp_path / "partial_v2.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)
    _insert_work(
        conn,
        work_id=10,
        frbr_uri="/akn/id/act/permenkeu/2008/214-pmk-04-2008",
        reg_type="PERMEN",
        number="214-pmk-04-2008",
        year=2008,
        title="Peraturan Menteri Keuangan Nomor 214/PMK.04/2008 tentang Bea Keluar",
        about="Bea Keluar",
        nodes=[(101, "pasal", "3", "Pasal 3", "Tarif bea keluar.")],
    )
    conn.commit()
    conn.close()

    mirror = PasalFrozenMirror(db_path)
    try:
        # /permenkeu/ maps to PMK (NOT generic PERMEN)
        assert "PMK" in mirror._sqlite_backend._present_reg_types
        assert "PERMEN" not in mirror._sqlite_backend._present_reg_types
        assert "POJK" not in mirror._sqlite_backend._present_reg_types

        assert mirror.search_legal("214/PMK.04/2008")["results"][0]["law_id"] == 10
        assert mirror.search_legal("Permenaker 5/2021")["zero_result_reason"] == "corpus_gap"
        assert mirror.search_legal("POJK 24/2022")["zero_result_reason"] == "corpus_gap"
    finally:
        mirror.close()


# ---------------------------------------------------------------------------
# 2. v2.0-id full sectoral/court-rule tool flow
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "ref, expected_id, expected_type, selector, expected_substr",
    [
        ("PMK 168/2023", 201, "PMK", "Pasal 2", "Tarif efektif bulanan"),
        ("PMK Nomor 168/PMK.03/2023", 201, "PMK", "Pasal 3", "memotong pajak"),
        ("Permenkeu 168/2023", 201, "PMK", "Pasal 2", "Tarif efektif bulanan"),
        ("214/PMK.04/2008", 202, "PMK", "Pasal 3", "harga ekspor"),
        ("214-pmk-04-2008", 202, "PMK", "Pasal 3", "harga ekspor"),
        ("PMK 214/2008", 202, "PMK", "Pasal 3", "harga ekspor"),
        ("PMK 2/2024", 205, "PMK", "Pasal 5", "Alokasi anggaran operasional"),
        ("Peraturan MK 2/2024", 206, "PERATURAN_MK", "Pasal 5", "Permohonan pengujian"),
        ("PMK (Mahkamah Konstitusi) Nomor 2 Tahun 2024", 206, "PERATURAN_MK", "Pasal 5", "Permohonan pengujian"),
        ("PMK Nomor 2 Tahun 2024 (Mahkamah Konstitusi)", 206, "PERATURAN_MK", "Pasal 5", "Permohonan pengujian"),
        ("63/POJK.05/2016", 207, "POJK", "Pasal 4", "perubahan bentuk usaha"),
        ("63-pojk-05-2016", 207, "POJK", "Pasal 4", "perubahan bentuk usaha"),
        ("POJK 24/2022", 208, "POJK", "Pasal 2", "pengembangan kompetensi"),
        ("22/23/PBI/2020", 209, "PBI", "Pasal 6", "jasa pembayaran"),
        ("PBI 22/23/2020", 209, "PBI", "Pasal 6", "jasa pembayaran"),
        ("PBI 9/2023", 210, "PBI", "Pasal 10", "pasar uang"),
        ("PERMA 1/2016", 211, "PERMA", "Pasal 4", "mediasi"),
        ("11/SEOJK.03/2017", 212, "SE", "Pasal 1", "penilaian kemampuan"),
        ("SEOJK 11seojk032017", 212, "SE", "Pasal 1", "penilaian kemampuan"),
        ("3/SEMA/2023", 213, "SE", "Pasal 1", "kamar perdata"),
        ("SEMA 3/2023", 213, "SE", "Pasal 1", "kamar perdata"),
        ("SEOJK 3/2023", 214, "SE", "Pasal 1", "pelaporan keuangan"),
        ("Permenaker 5/2021", 215, "PERMEN", "Pasal 2", "kecelakaan kerja"),
        ("Permenkumham 1/2023", 216, "PERMENKUMHAM", "Pasal 2", "administrasi hukum umum"),
        ("Permenkum 1/2025", 217, "PERMENKUM", "Pasal 2", "pengharmonisasian"),
    ],
)
def test_v2_all_tools_resolve_search_context_and_read(
    v2_mirror: PasalFrozenMirror,
    ref: str,
    expected_id: int,
    expected_type: str,
    selector: str,
    expected_substr: str,
) -> None:
    resolved = v2_mirror.resolve_law(ref)
    assert resolved["resolved"] is True, (ref, resolved)
    assert resolved["law"]["law_id"] == expected_id
    assert resolved["law"]["regulation_type"] == expected_type

    searched = v2_mirror.search_legal(ref)
    assert searched["results"], (ref, searched)
    assert searched["results"][0]["law_id"] == expected_id
    assert searched["results"][0]["regulation_type"] == expected_type

    ctx = v2_mirror.get_law_context(ref, detail="summary")
    assert ctx["law"]["law_id"] == expected_id
    assert ctx["law"]["regulation_type"] == expected_type

    read = v2_mirror.read_law(ref, selector=selector)
    assert "error_code" not in read, (ref, read)
    assert read["law"]["law_id"] == expected_id
    combined_text = "\n".join(str(sec.get("text") or "") for sec in read["sections"])
    assert expected_substr.lower() in combined_text.lower()


def test_v2_pmk_vs_peraturan_mk_and_topic_scoping_and_filters(
    v2_mirror: PasalFrozenMirror,
) -> None:
    # Topic referencing "Mahkamah Konstitusi" after "tentang" stays Kemenkeu PMK
    res_pmk_topic = v2_mirror.search_legal(
        "PMK Nomor 2 Tahun 2024 tentang Anggaran Mahkamah Konstitusi"
    )
    assert res_pmk_topic["auto_scoped_law"]["law_id"] == 205
    assert res_pmk_topic["results"][0]["law_id"] == 205

    # Regulation type filter keeps PMK and PERATURAN_MK strictly distinct even with shared DB code='PMK'
    res_only_mk = v2_mirror.search_legal("pengujian", regulation_types=["PERATURAN_MK"])
    assert [r["law_id"] for r in res_only_mk["results"]] == [206]

    res_only_pmk = v2_mirror.search_legal("anggaran", regulation_types=["PMK"])
    assert [r["law_id"] for r in res_only_pmk["results"]] == [205]

    # Hybrid <citation> + <topic> auto-scoping for sectoral PMK
    res_hybrid = v2_mirror.search_legal("168/PMK.03/2023 tarif pemotongan")
    assert res_hybrid["auto_scoped_law"]["law_id"] == 201
    assert res_hybrid["results"][0]["law_id"] == 201

    # Pasal-prefixed MK parenthetical parses cleanly with empty topic remainder
    parsed_mk = parse_citation_query("Pasal 5 PMK Nomor 2 Tahun 2024 (Mahkamah Konstitusi)")
    assert parsed_mk is not None
    assert parsed_mk.regulation_type == "PERATURAN_MK"
    assert parsed_mk.pasal == "5"
    assert parsed_mk.topic_remainder == ""

    # Contradictory Kemenkeu unit + MK parenthetical rejected
    assert parse_citation_query("PMK 2/PMK.03/2024 (Mahkamah Konstitusi)") is None


def test_v2_composite_disambiguation_and_unambiguous_fallback(
    v2_mirror: PasalFrozenMirror,
) -> None:
    # Ambiguous bare PMK 50/2019 across .03 and .04 must NOT silently pick one
    res_amb_pmk = v2_mirror.resolve_law("PMK 50/2019")
    assert res_amb_pmk["resolved"] is False
    assert v2_mirror.search_legal("PMK 50/2019")["results"] == []
    # Exact unit code resolves uniquely
    assert v2_mirror.resolve_law("50/PMK.03/2019")["law"]["law_id"] == 203
    assert v2_mirror.resolve_law("50-pmk-04-2019")["law"]["law_id"] == 204

    # Wrong unit / division codes MUST NOT fall back to a different unit
    assert v2_mirror.resolve_law("214/PMK.03/2008")["resolved"] is False
    assert v2_mirror.resolve_law("63/POJK.03/2016")["resolved"] is False
    assert v2_mirror.resolve_law("11/SEOJK.04/2017")["resolved"] is False

    # PBI 23/2020 must NOT collide with 22-23-pbi-2020
    assert v2_mirror.resolve_law("PBI 23/2020")["resolved"] is False

    # Generic agency-less SE 3/2023 is ambiguous across SEMA & SEOJK
    amb_se = v2_mirror.resolve_law("SE Nomor 3 Tahun 2023")
    assert amb_se["resolved"] is False
    assert amb_se["error_code"] == "ambiguous_law"
    assert {c["law_id"] for c in amb_se["candidates"]} == {213, 214}


@pytest.mark.parametrize(
    "query",
    [
        "Perda 1/2020",
        "Peraturan Daerah Nomor 1 Tahun 2020",
        "Pergub 33/2022",
        "Perbup 2/2021",
        "Perwali 5/2022",
    ],
)
def test_v2_regional_types_always_return_corpus_gap(
    v2_mirror: PasalFrozenMirror, query: str
) -> None:
    res = v2_mirror.search_legal(query, response_format="detailed")
    assert res["results"] == []
    assert res["total"] == 0
    assert res["zero_result_reason"] == "corpus_gap"
    assert res["diagnostics"]["match_mode"] == "out_of_scope_citation"


def test_alphanumeric_sub_ayat_selector_support(tmp_path: Path) -> None:
    db_path = tmp_path / "sub_ayat.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)
    _insert_work(
        conn,
        work_id=301,
        frbr_uri="/akn/id/act/permenkeu/2016/146-pmk-05-2016",
        reg_type="PMK",
        number="146/PMK.05/2016",
        year=2016,
        title="Peraturan Menteri Keuangan Nomor 146/PMK.05/2016 tentang Pedoman",
        about="Pedoman Pelaksanaan",
        nodes=[
            (3011, "pasal", "10", "Pasal 10", "(1) Ketentuan umum.\n(1a) Ketentuan tambahan khusus."),
        ],
    )
    conn.commit()
    conn.close()

    mirror = PasalFrozenMirror(db_path)
    try:
        res = mirror.read_law(301, selector="Pasal 10 ayat (1A)")
        assert "error_code" not in res
        sections = res.get("sections") or []
        assert len(sections) == 1
        assert "tambahan khusus" in sections[0]["text"]
    finally:
        mirror.close()

