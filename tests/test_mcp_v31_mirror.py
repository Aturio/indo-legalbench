"""Unit tests for Frozen Mirror v3.1 (MCP v3.1 P0 + P1 + P2 + P3)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from mcp_mirror.pasal_frozen_mcp import (
    V2_MAX_JSON_BYTES,
    PasalFrozenMirror,
    create_mcp_server,
)
from mcp_mirror.search_backend import (
    CREATE_RETRIEVAL_SCHEMA_SQL,
    _clean_slug_number,
    format_canonical_work_citation,
    format_work_citation,
)


def _wire_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _insert_work(
    conn: sqlite3.Connection,
    work_id: int,
    reg_type: str,
    number: str | None,
    year: int | None,
    title: str,
    *,
    about: str | None = None,
    status: str = "berlaku",
    derived_status: str | None = None,
    status_certain: int = 1,
    frbr_uri: str | None = None,
    content_integrity: str | None = None,
    uud_amendment_order: int | None = None,
) -> None:
    uri = frbr_uri or f"/akn/id/act/{reg_type.lower()}/{year or 2000}/{number or work_id}"
    conn.execute(
        """
        INSERT INTO works (
            id, frbr_uri, slug, regulation_type_code, number, year, title, about,
            status, derived_status, status_certain, content_integrity, uud_amendment_order
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            work_id,
            uri,
            f"{reg_type.lower()}-{number or work_id}-{year or 2000}",
            reg_type,
            number,
            year,
            title,
            about,
            status,
            derived_status or status,
            status_certain,
            content_integrity,
            uud_amendment_order,
        ),
    )
    cit = format_work_citation(
        {
            "id": work_id,
            "regulation_type_code": reg_type,
            "number": number,
            "year": year,
            "frbr_uri": uri,
            "title": title,
            "uud_amendment_order": uud_amendment_order,
        }
    )
    conn.execute(
        "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?, ?, ?, ?, ?)",
        (work_id, cit, title, about or "", ""),
    )


def _insert_node(
    conn: sqlite3.Connection,
    node_id: int,
    work_id: int,
    node_type: str,
    node_number: str,
    content_text: str,
    *,
    parent_id: int | None = None,
    label: str = "",
    order_index: int | None = None,
) -> None:
    ord_i = order_index if order_index is not None else node_id
    conn.execute(
        """
        INSERT INTO document_nodes (
            id, work_id, parent_id, node_type, node_number, label, content_text, order_index, is_deleted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
        """,
        (node_id, work_id, parent_id, node_type, node_number, label, content_text, ord_i),
    )
    conn.execute(
        """
        INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (node_id, work_id, node_type, node_number, label, content_text),
    )


def _insert_rel(
    conn: sqlite3.Connection,
    src_id: int,
    tgt_id: int,
    rel_type: str,
    *,
    scope: str = "unknown",
    affected_pasal: list[str] | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO work_relationships (source_work_id, target_work_id, relationship_type, scope, affected_pasal)
        VALUES (?, ?, ?, ?, ?)
        """,
        (src_id, tgt_id, rel_type, scope, json.dumps(affected_pasal) if affected_pasal else None),
    )


def _insert_mk(
    conn: sqlite3.Connection,
    work_id: int,
    perkara: str,
    *,
    decision_kind: str = "putusan",
    amar: str | None = "dikabulkan_sebagian",
    decided_at: str = "2024-10-31",
    year: int = 2024,
    amar_text: str = "Mengabulkan permohonan Pemohon untuk sebagian.",
) -> None:
    pk_key = perkara.upper().replace("/", "-")
    _insert_work(
        conn,
        work_id,
        "PUTUSAN_MK",
        perkara,
        year,
        f"Putusan MK {perkara}",
        frbr_uri=f"/akn/id/judgment/mk/{year}/{pk_key}",
    )
    conn.execute(
        """
        INSERT INTO court_decision_meta (
            work_id, perkara_number, perkara_key, lane, decision_kind, amar, amar_text, year, decided_at
        ) VALUES (?, ?, ?, 'puu', ?, ?, ?, ?, ?)
        """,
        (work_id, perkara, pk_key, decision_kind, amar, amar_text, year, decided_at),
    )


@pytest.fixture()
def v31_mirror(tmp_path: Path) -> PasalFrozenMirror:
    db_path = tmp_path / "v31_snapshot.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    # 1. Standard UU (in force, with cross-refs and MK ditolak + inkonstitusional_bersyarat)
    _insert_work(
        conn, 10, "UU", "11", 2008,
        "Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
        about="Informasi dan Transaksi Elektronik",
        status="berlaku",
    )
    _insert_node(conn, 1001, 10, "pasal", "1", "Ketentuan umum sistem elektronik dan perlindungan data pribadi.", label="Pasal 1 Ketentuan Umum")
    _insert_node(conn, 1002, 10, "pasal", "2", "Ketentuan sanksi administratif berlaku paling lama 30 hari kalender.", label="Pasal 2")
    _insert_node(conn, 1003, 10, "pasal", "27", "Ketentuan pidana elektronik.", label="Pasal 27")
    _insert_node(conn, 1004, 10, "ayat", "1", "Setiap orang dilarang mendistribusikan informasi melanggar kesusilaan sesuai Pasal 13 UU Nomor 13 Tahun 2003.", parent_id=1003, label="Ayat (1)")
    _insert_node(conn, 1005, 10, "ayat", "2", "Larangan perjudian elektronik mengacu pada PP 35/2021 dan Perpres 12/2021.", parent_id=1003, label="Ayat (2)")
    _insert_node(conn, 1006, 10, "ayat", "3", "Pengecualian diatur dalam Perppu 2/2022, Peraturan Menteri Keuangan Nomor 168/PMK.03/2023, Peraturan Otoritas Jasa Keuangan Nomor 11/POJK.03/2020, Peraturan Bank Indonesia Nomor 11/33/PBI/2009, dan UU 99/2025.", parent_id=1003, label="Ayat (3)")
    _insert_node(conn, 1007, 10, "pasal", "28", "Larangan ujaran kebencian.", label="Pasal 28")
    _insert_node(conn, 1008, 10, "pasal", "29", "Ancaman kekerasan elektronik.", label="Pasal 29")
    _insert_node(conn, 1009, 10, "pasal", "30", "Akses ilegal.", label="Pasal 30")
    _insert_node(conn, 1010, 10, "pasal", "40", "Kewajiban paling lama 14 hari untuk perlindungan data pribadi.", label="Pasal 40")
    _insert_node(conn, 1011, 10, "pasal", "41", "Pengawasan tanpa batas waktu eksplisit terkait perlindungan data pribadi.", label="Pasal 41")
    # Also a pasal that cites self + body-suppressed work + uncertain-status work
    _insert_node(conn, 1012, 10, "pasal", "42", "Rujuk internal Pasal 27 UU 11/2008, referensi rusak UU 99/2025, dan UU 50/2018.", label="Pasal 42")

    # 2. Revoked UU (wholly revoked by UU 6/2023)
    _insert_work(
        conn, 13, "UU", "13", 2003,
        "Undang-Undang Nomor 13 Tahun 2003 tentang Ketenagakerjaan",
        about="Ketenagakerjaan",
        status="dicabut",
    )
    _insert_node(conn, 1301, 13, "pasal", "1", "Pekerja adalah setiap orang yang bekerja dengan menerima upah dan pesangon.", label="Pasal 1")
    _insert_node(conn, 1302, 13, "pasal", "13", "Pelatihan kerja nasional dan uang pesangon.", label="Pasal 13")
    _insert_node(conn, 1303, 13, "pasal", "156", "Pengusaha wajib membayar uang pesangon paling lama 30 hari.", label="Pasal 156")

    # 3. Superseding UU 6/2023
    _insert_work(conn, 20, "UU", "6", 2023, "Undang-Undang Nomor 6 Tahun 2023 tentang Penetapan Perppu Cipta Kerja", status="berlaku")
    _insert_rel(conn, 13, 20, "dicabut_oleh", scope="total")

    # 4. PERPPU 2/2022 ratified by UU 6/2023
    _insert_work(conn, 21, "PERPPU", "2", 2022, "Peraturan Pemerintah Pengganti Undang-Undang Nomor 2 Tahun 2022 tentang Cipta Kerja", status="berlaku")
    _insert_node(conn, 2101, 21, "pasal", "1", "Ketentuan umum cipta kerja.", label="Pasal 1")
    _insert_rel(conn, 21, 20, "ditetapkan_menjadi_uu")

    # 5. Partially revoked statute (both status='diubah' partial AND status='dicabut' strictly partial-only)
    _insert_work(conn, 30, "UU", "7", 2021, "Undang-Undang Nomor 7 Tahun 2021 tentang Harmonisasi Peraturan Perpajakan", status="berlaku")
    _insert_node(conn, 3001, 30, "pasal", "5", "Ketentuan pajak.", label="Pasal 5")
    _insert_node(conn, 3002, 30, "pasal", "8", "Ketentuan yang dicabut sebagian.", label="Pasal 8")
    _insert_rel(conn, 30, 20, "dicabut_oleh", scope="partial", affected_pasal=["8"])

    _insert_work(conn, 31, "UU", "8", 2019, "Undang-Undang Nomor 8 Tahun 2019 tentang Pengujian Status Parsial", status="dicabut")
    _insert_rel(conn, 31, 20, "dicabut_oleh", scope="partial", affected_pasal=["3"])

    # 6. Amended statute with structured & unstructured amenders + consolidation metadata
    _insert_work(conn, 40, "UU", "40", 2007, "Undang-Undang Nomor 40 Tahun 2007 tentang Perseroan Terbatas", status="diubah")
    _insert_node(conn, 4001, 40, "pasal", "1", "Definisi perseroan.", label="Pasal 1")
    _insert_node(conn, 4002, 40, "pasal", "7", "Pendirian perseroan.", label="Pasal 7")
    _insert_node(conn, 4003, 40, "pasal", "9", "Pasal yang dihapus lewat konsolidasi.", label="Pasal 9")
    _insert_node(conn, 4004, 40, "pasal", "12", "Pasal tak disebut di edge terstruktur.", label="Pasal 12")
    _insert_work(conn, 41, "UU", "41", 2020, "Undang-Undang Nomor 41 Tahun 2020 tentang Perubahan atas Undang-Undang Nomor 40 Tahun 2007", status="berlaku")
    _insert_work(conn, 42, "UU", "42", 2021, "Undang-Undang Nomor 42 Tahun 2021 tentang Perubahan Kedua atas Undang-Undang Nomor 40 Tahun 2007", status="berlaku")
    _insert_rel(conn, 40, 41, "diubah_oleh", affected_pasal=["7"])
    _insert_rel(conn, 40, 42, "diubah_oleh", affected_pasal=None)
    conn.execute(
        """
        INSERT INTO consolidation_versions (id, work_id, version_no, status, tree)
        VALUES (?, ?, ?, 'published', ?)
        """,
        (
            1, 40, 1,
            json.dumps({
                "nodes": [
                    {"id": 4001, "node_type": "pasal", "node_number": "1", "content_text": "Definisi."},
                    {"id": 4002, "node_type": "pasal", "node_number": "7", "content_text": "Diubah."},
                ],
                "changed_parts": ["Pasal 7"],
                "deleted_same_number": ["Pasal 9"],
                "article_amendments": {"9": {"change_kind": "deleted"}},
            }),
        ),
    )

    # 6b. Amended statute where ALL amenders have affected_pasal (non-matching pasal stays in_force)
    _insert_work(conn, 45, "UU", "45", 2010, "Undang-Undang Nomor 45 Tahun 2010 tentang Pengujian Amender Terstruktur", status="diubah")
    _insert_node(conn, 4501, 45, "pasal", "1", "Tetap berlaku.", label="Pasal 1")
    _insert_node(conn, 4502, 45, "pasal", "2", "Diubah.", label="Pasal 2")
    _insert_work(conn, 46, "UU", "46", 2015, "Undang-Undang Nomor 46 Tahun 2015 tentang Perubahan atas Undang-Undang Nomor 45 Tahun 2010", status="berlaku")
    _insert_rel(conn, 45, 46, "diubah_oleh", affected_pasal=["2"])

    # 7. Uncertain-status statute (status_certain=0)
    _insert_work(conn, 50, "UU", "50", 2018, "Undang-Undang Nomor 50 Tahun 2018 tentang Status Belum Pasti", status="berlaku", status_certain=0)
    _insert_node(conn, 5001, 50, "pasal", "3", "Ketentuan tidak pasti.", label="Pasal 3")

    # 8. Sectoral slug-encoded PMK -> PP -> UU hierarchy + POJK + PBI + Perpres
    _insert_work(conn, 60, "PP", "35", 2021, "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT", status="berlaku")
    _insert_work(conn, 61, "PERPRES", "12", 2021, "Peraturan Presiden Nomor 12 Tahun 2021 tentang Pengadaan", status="berlaku")
    _insert_work(
        conn, 62, "PMK", "168-pmk-03-2023", 2023,
        "Peraturan Menteri Keuangan Nomor 168/PMK.03/2023",
        frbr_uri="/akn/id/act/permenkeu/2023/168-pmk-03-2023",
        status="berlaku",
    )
    _insert_work(
        conn, 63, "POJK", "11-pojk-03-2020", 2020,
        "Peraturan Otoritas Jasa Keuangan Nomor 11/POJK.03/2020",
        frbr_uri="/akn/id/act/peraturan-ojk/2020/11-pojk-03-2020",
        status="berlaku",
    )
    _insert_work(
        conn, 64, "PBI", "11-33-pbi-2009", 2009,
        "Peraturan Bank Indonesia Nomor 11/33/PBI/2009",
        frbr_uri="/akn/id/act/peraturan-bi/2009/11-33-pbi-2009",
        status="berlaku",
    )
    _insert_work(
        conn, 65, "PMK", "10-pmk-02-2017", 2017,
        "Peraturan Menteri Keuangan Nomor 10/PMK.02/2017",
        frbr_uri="/akn/id/act/permenkeu/2017/10-pmk-02-2017",
        status="dicabut",
    )
    # 2-hop: PMK 62 -> PP 60 -> UU 20
    _insert_rel(conn, 62, 60, "melaksanakan")
    _insert_rel(conn, 60, 20, "melaksanakan")
    # PP 60 implemented by active PMK 62 and revoked PMK 65
    _insert_rel(conn, 65, 60, "melaksanakan")
    # Outgoing merujuk edges (12 valid + 1 body-suppressed)
    for idx in range(12):
        ref_wid = 200 + idx
        _insert_work(conn, ref_wid, "PP", str(idx + 1), 2010 + (idx % 5), f"PP Referensi {idx + 1}")
        _insert_rel(conn, 62, ref_wid, "merujuk")

    # 9. Body-suppressed work (MUST NEVER appear in revoked_by/ratified_by/implements/grandparent/references/detected_external_refs)
    _insert_work(
        conn, 99, "UU", "99", 2025,
        "Undang-Undang Nomor 99 Tahun 2025 tentang Salah Badan",
        status="berlaku",
        content_integrity="body_mismatch",
    )
    _insert_rel(conn, 62, 99, "melaksanakan")
    _insert_rel(conn, 60, 99, "melaksanakan")
    _insert_rel(conn, 62, 99, "merujuk")
    _insert_rel(conn, 10, 99, "dicabut_oleh", scope="total")
    _insert_rel(conn, 21, 99, "ditetapkan_menjadi_uu")

    # 10. MK Decisions touching UU 11/2008 (id=10)
    # - inkonstitusional_bersyarat (judicially_modified) on Pasal 27
    _insert_mk(conn, 9001, "101/PUU-XXII/2024", amar="inkonstitusional_bersyarat", decided_at="2024-11-01")
    conn.execute(
        "INSERT INTO court_decision_affected_pasal (decision_work_id, target_work_id, pasal, effect_type, verdict_note) VALUES (?, ?, ?, ?, ?)",
        (9001, 10, "27", "conditionally_unconstitutional", "sepanjang tidak dimaknai tertentu"),
    )
    # - dikabulkan_seluruh with struck (judicially_invalidated) on Pasal 28
    _insert_mk(conn, 9002, "102/PUU-XXII/2024", amar="dikabulkan_seluruh", decided_at="2024-10-01")
    conn.execute(
        "INSERT INTO court_decision_affected_pasal (decision_work_id, target_work_id, pasal, effect_type) VALUES (?, ?, ?, ?)",
        (9002, 10, "28", "struck"),
    )
    # - dikabulkan_sebagian with partially_struck (judicially_modified, NOT invalidated!) on Pasal 29
    _insert_mk(conn, 9003, "103/PUU-XXII/2024", amar="dikabulkan_sebagian", decided_at="2024-09-01")
    conn.execute(
        "INSERT INTO court_decision_affected_pasal (decision_work_id, target_work_id, pasal, effect_type) VALUES (?, ?, ?, ?)",
        (9003, 10, "29", "partially_struck"),
    )
    # - ditolak putusan (upheld_on_merits) on Pasal 27 — placed within top-10!
    _insert_mk(conn, 9004, "104/PUU-XXII/2024", amar="ditolak", decided_at="2024-12-01")
    conn.execute(
        "INSERT INTO court_decision_affected_pasal (decision_work_id, target_work_id, pasal, effect_type) VALUES (?, ?, ?, ?)",
        (9004, 10, "27", "upheld"),
    )
    # - Procedural dismissals (MUST NOT count in upheld_on_merits_count!)
    _insert_mk(conn, 9005, "105/PUU-XXII/2024", amar="tidak_diterima", decided_at="2024-08-01")
    _insert_mk(conn, 9006, "106/PUU-XXII/2024", amar="gugur", decided_at="2024-07-01")
    _insert_mk(conn, 9007, "107/PUU-XXII/2024", decision_kind="ketetapan", amar="ditolak", decided_at="2024-06-01")
    for did in range(9001, 9008):
        _insert_rel(conn, did, 10, "menguji")

    # 11. Heavy statute with > 20 KB of relationships/references for wire-budget stress test
    _insert_work(conn, 500, "UU", "500", 2022, "Undang-Undang Nomor 500 Tahun 2022 tentang Stress Test")
    for idx in range(80):
        cwid = 600 + idx
        _insert_work(
            conn, cwid, "PP", str(idx + 1), 2022,
            f"Peraturan Pemerintah Nomor {idx + 1} Tahun 2022 tentang Pelaksanaan Peraturan Panjang Sekali Untuk Stress Test Wire Budget {idx}",
        )
        _insert_rel(conn, 500, cwid, "dilaksanakan_oleh")
        if idx < 15:
            _insert_rel(conn, 500, cwid, "merujuk")

    # 12. Extra statute for P1 coverage / zero-hit telemetry (EYD variant check too)
    _insert_work(
        conn, 700, "UU", "70", 2020,
        "Undang-Undang Nomor 70 Tahun 2020 tentang Pekerja Kontrak dan Jaminan Sosial",
        about="Pekerja Kontrak dan Jaminan Sosial",
    )
    _insert_node(conn, 7001, 700, "pasal", "1", "Pekerja kontrak berhak atas pesangon dan jaminan sosial.")
    _insert_node(conn, 7002, 700, "pasal", "2", "Pengaturan panitya nasional untuk pekerja kontrak.")

    # 13. Extra statute for P3 detected_external_refs > 8 cap & wire-budget trimming
    _insert_work(conn, 800, "UU", "80", 2024, "Undang-Undang Nomor 80 Tahun 2024 tentang Uji Rujukan Banyak")
    many_refs_text = " ".join(
        f"Lihat PP {i + 1}/2010." for i in range(10)
    ) + " " + " ".join(
        f"Lihat UU {i}/2008." for i in [11]
    ) + " " + ("Teks panjang pengisi anggaran byte. " * 600)
    _insert_node(conn, 8001, 800, "pasal", "1", many_refs_text, label="Pasal 1")

    # Add PP 1..10/2010? Already have 200..211 with years 2010..2014; add 12 distinct 2015 PPs for clear refs
    ext_ref_lines = []
    for i in range(12):
        wid_e = 850 + i
        _insert_work(conn, wid_e, "PP", str(i + 1), 2015, f"PP Uji Rujukan {i + 1} Tahun 2015")
        ext_ref_lines.append(f"PP {i + 1}/2015")
    _insert_node(conn, 8002, 800, "pasal", "2", "Merujuk pada " + ", ".join(ext_ref_lines) + ".", label="Pasal 2")

    conn.commit()
    conn.close()

    mirror = PasalFrozenMirror(db_path)
    yield mirror
    mirror.close()


# ---------------------------------------------------------------------------
# P2: Slug cleaning & canonical_citation everywhere
# ---------------------------------------------------------------------------

def test_slug_number_cleaning_and_canonical_citations(v31_mirror: PasalFrozenMirror) -> None:
    assert _clean_slug_number("PMK", "168-pmk-03-2023", 2023) == "168/PMK.03/2023"
    assert _clean_slug_number("POJK", "11-pojk-03-2020", 2020) == "11/POJK.03/2020"
    assert _clean_slug_number("POJK", "11-pjok-03-2020", 2020) == "11/POJK.03/2020"
    assert _clean_slug_number("PBI", "11-33-pbi-2009", 2009) == "11/33/PBI/2009"
    assert _clean_slug_number("PBI", "+11-29-pbi-2009", 2009) == "11/29/PBI/2009"
    assert _clean_slug_number("UU", "13", 2003) == "13"

    # Backward compatibility for normal statutes
    assert format_work_citation({"regulation_type_code": "UU", "number": "13", "year": 2003}) == "UU 13/2003"
    assert format_canonical_work_citation({"regulation_type_code": "UU", "number": "13", "year": 2003}) == "UU No. 13 Tahun 2003"
    assert format_canonical_work_citation({"regulation_type_code": "PP", "number": "35", "year": 2021}) == "PP No. 35 Tahun 2021"
    assert format_canonical_work_citation({"regulation_type_code": "PERPRES", "number": "12", "year": 2021}) == "Perpres No. 12 Tahun 2021"
    assert format_canonical_work_citation({"regulation_type_code": "PERPPU", "number": "2", "year": 2022}) == "Perppu No. 2 Tahun 2022"
    assert format_canonical_work_citation({"regulation_type_code": "UUD", "year": 1945}) == "UUD NRI Tahun 1945"
    assert format_canonical_work_citation({"regulation_type_code": "TAP_MPR", "number": "III", "year": 2000}) == "TAP MPR No. III Tahun 2000"
    assert format_canonical_work_citation({"regulation_type_code": "PUTUSAN_MK", "perkara_number": "168/PUU-XXI/2023"}) == "Putusan MK No. 168/PUU-XXI/2023"
    assert format_canonical_work_citation({"regulation_type_code": "PUTUSAN_MA", "perkara_number": "12 K/Pdt/2024"}) == "Putusan MA No. 12 K/Pdt/2024"

    # Cleaned citations in live mirror responses
    r_pmk = v31_mirror.resolve_law(62)
    assert r_pmk["law"]["citation"] == "PMK 168/PMK.03/2023"
    assert r_pmk["law"]["canonical_citation"] == "PMK No. 168/PMK.03/2023"

    r_pojk = v31_mirror.resolve_law(63)
    assert r_pojk["law"]["citation"] == "POJK 11/POJK.03/2020"
    assert r_pojk["law"]["canonical_citation"] == "POJK No. 11/POJK.03/2020"

    r_pbi = v31_mirror.resolve_law(64)
    assert r_pbi["law"]["citation"] == "PBI 11/33/PBI/2009"
    assert r_pbi["law"]["canonical_citation"] == "PBI No. 11/33/PBI/2009"

    # canonical_citation on search_legal hits & read_law sections
    s_res = v31_mirror.search_legal("Ketenagakerjaan")
    assert s_res["results"][0]["canonical_citation"] == "UU No. 13 Tahun 2003"

    rd = v31_mirror.read_law(10, "pasal 27 ayat (1)")
    assert rd["law"]["canonical_citation"] == "UU No. 11 Tahun 2008"
    assert rd["sections"][0]["canonical_citation"] == "Pasal 27 ayat (1) UU No. 11 Tahun 2008"

    # Minimal metadata mode stays backward compatible
    rd_min = v31_mirror.read_law(10, "pasal 27", include_law_metadata=False)
    assert set(rd_min["law"].keys()) == {"law_id", "citation"}


# ---------------------------------------------------------------------------
# P0: Lifecycle, MK upheld_on_merits & judicial_effect, pasal_context
# ---------------------------------------------------------------------------

def test_p0_lifecycle_revoked_partially_revoked_ratified_and_uncertain(v31_mirror: PasalFrozenMirror) -> None:
    # Wholly revoked
    ctx_rev = v31_mirror.get_law_context(13, detail="summary")
    assert ctx_rev["effective_legislative_status"] == "revoked"
    assert ctx_rev["revoked_by"][0]["canonical_citation"] == "UU No. 6 Tahun 2023"
    assert ctx_rev["revoked_by"][0]["scope"] == "total"
    assert "partially_revoked" in ctx_rev["lifecycle_note"]
    assert "UU No. 6 Tahun 2023" in ctx_rev["lifecycle_note"]

    # Ratified PERPPU (body-suppressed UU 99/2025 MUST be excluded from ratified_by!)
    ctx_ppu = v31_mirror.get_law_context(21, detail="summary")
    assert ctx_ppu["effective_legislative_status"] == "ratified_into_uu"
    assert [e["law_id"] for e in ctx_ppu["ratified_by"]] == [20]
    assert ctx_ppu["ratified_by"][0]["canonical_citation"] == "UU No. 6 Tahun 2023"
    assert "PERPPU" in ctx_ppu["lifecycle_note"]
    assert "UU No. 6 Tahun 2023" in ctx_ppu["lifecycle_note"]

    # Partially revoked (both active+partial edge and dicabut+strictly-partial-only edge)
    ctx_part = v31_mirror.get_law_context(30, detail="summary")
    assert ctx_part["effective_legislative_status"] == "partially_revoked"
    assert "tetap berlaku" in ctx_part["lifecycle_note"].lower()

    ctx_strict_part = v31_mirror.get_law_context(31, detail="summary")
    assert ctx_strict_part["effective_legislative_status"] == "partially_revoked"

    # Uncertain hedge invariant: status_certain=False MUST return "uncertain"
    ctx_unc = v31_mirror.get_law_context(50, detail="summary", pasal="3")
    assert ctx_unc["effective_legislative_status"] == "uncertain"
    assert ctx_unc["pasal_context"]["pasal_legislative_status"] == "uncertain"

    # In-force statute with no revocations or amendments
    ctx_in_force = v31_mirror.get_law_context(20, detail="summary")
    assert ctx_in_force["effective_legislative_status"] == "in_force"
    assert "revoked_by" not in ctx_in_force
    assert "ratified_by" not in ctx_in_force
    assert "lifecycle_note" not in ctx_in_force


def test_p0_mk_upheld_on_merits_and_judicial_effects(v31_mirror: PasalFrozenMirror) -> None:
    # Include dismissed so ditolak ruling 104/PUU-XXII/2024 IS in served_summary_rulings top-10!
    ctx_sum = v31_mirror.get_law_context(10, detail="summary", include_dismissed=True)
    ctx_rel = v31_mirror.get_law_context(10, detail="relationships", include_dismissed=True)

    for ctx in (ctx_sum, ctx_rel):
        # Strictly counts ditolak + putusan (104/PUU-XXII/2024), NOT tidak_diterima/gugur/ketetapan!
        assert ctx["upheld_on_merits_count"] == 1
        assert ctx["upheld_on_merits_rulings"] == [
            {
                "law_id": 9004,
                "perkara_number": "104/PUU-XXII/2024",
                "decided_at": "2024-12-01",
                "amar": "ditolak",
                "judicial_effect": "upheld_on_merits",
            }
        ]
        by_pk = {r["perkara_number"]: r for r in ctx["constitutional_court_rulings"]}
        assert by_pk["101/PUU-XXII/2024"]["judicial_effect"] == "judicially_modified"
        assert "modifying" in by_pk["101/PUU-XXII/2024"]["judicial_effect_note"]
        assert by_pk["102/PUU-XXII/2024"]["judicial_effect"] == "judicially_invalidated"
        assert by_pk["103/PUU-XXII/2024"]["judicial_effect"] == "judicially_modified"
        assert by_pk["104/PUU-XXII/2024"]["judicial_effect"] == "upheld_on_merits"

    # Inline read_law MK warnings also carry judicial_effect & note
    rd_27 = v31_mirror.read_law(10, "pasal 27")
    w27 = rd_27["sections"][0]["mk_warnings"][0]
    assert w27["perkara_number"] == "101/PUU-XXII/2024"
    assert w27["judicial_effect"] == "judicially_modified"
    assert "modifying" in w27["judicial_effect_note"]

    rd_28 = v31_mirror.read_law(10, "pasal 28")
    assert rd_28["sections"][0]["mk_warnings"][0]["judicial_effect"] == "judicially_invalidated"


def test_p0_pasal_context_all_statuses_and_missing(v31_mirror: PasalFrozenMirror) -> None:
    # Pasal 27 on UU 11/2008: exists, sorted ayats, exact MK reviews (101 + 104)
    c27 = v31_mirror.get_law_context(10, detail="summary", pasal="pasal 27")["pasal_context"]
    assert c27["pasal"] == "27"
    assert c27["pasal_exists"] is True
    assert c27["canonical_citation"] == "Pasal 27 UU No. 11 Tahun 2008"
    assert c27["available_ayats"] == ["1", "2", "3"]
    assert c27["pasal_legislative_status"] == "in_force"
    assert c27["law_upheld_on_merits_count"] == 1
    assert {r["perkara_number"] for r in c27["pasal_constitutional_reviews"]} == {
        "101/PUU-XXII/2024",
        "104/PUU-XXII/2024",
    }

    # Missing pasal on UU 11/2008
    cmiss = v31_mirror.get_law_context(10, detail="summary", pasal="99")["pasal_context"]
    assert cmiss["pasal_exists"] is False
    assert "available_ayats" not in cmiss
    assert cmiss["valid_pasal_range"] == "1-42"
    assert cmiss["nearest_pasals"][0] == "42"
    assert len(cmiss["nearest_pasals"]) == 4

    # Revoked (via whole-law revocation and via partial-edge affected_pasal)
    assert v31_mirror.get_law_context(13, pasal="13")["pasal_context"]["pasal_legislative_status"] == "revoked"
    assert v31_mirror.get_law_context(30, pasal="8")["pasal_context"]["pasal_legislative_status"] == "revoked"
    assert v31_mirror.get_law_context(30, pasal="5")["pasal_context"]["pasal_legislative_status"] == "in_force"

    # Ratified PERPPU
    assert v31_mirror.get_law_context(21, pasal="1")["pasal_context"]["pasal_legislative_status"] == "ratified_into_uu"

    # Amended with changed_by, deleted_by_amendment, law_amended_check_amenders
    c7 = v31_mirror.get_law_context(40, pasal="7")["pasal_context"]
    assert c7["pasal_legislative_status"] == "amended"
    assert "UU No. 41 Tahun 2020" in c7["changed_by"]
    assert v31_mirror.get_law_context(40, pasal="9")["pasal_context"]["pasal_legislative_status"] == "deleted_by_amendment"
    assert v31_mirror.get_law_context(40, pasal="12")["pasal_context"]["pasal_legislative_status"] == "law_amended_check_amenders"

    # All amenders have structured affected_pasal -> untouched pasal stays in_force
    assert v31_mirror.get_law_context(45, pasal="1")["pasal_context"]["pasal_legislative_status"] == "in_force"
    assert v31_mirror.get_law_context(45, pasal="2")["pasal_context"]["pasal_legislative_status"] == "amended"


# ---------------------------------------------------------------------------
# P0 + FastMCP tool schema & instructions budget
# ---------------------------------------------------------------------------

def test_fastmcp_exposes_pasal_param_within_schema_budget(v31_mirror: PasalFrozenMirror) -> None:
    mcp = create_mcp_server(mirror=v31_mirror)

    async def _run() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            ctx_tool = next(t for t in tools if t.name == "get_law_context")
            assert "pasal" in ctx_tool.input_schema["properties"]
            assert ctx_tool.input_schema["properties"]["pasal"]["description"] == "Optional Pasal for status & MK reviews."
            tools_payload = json.dumps(
                [t.model_dump() for t in tools], ensure_ascii=False, separators=(",", ":")
            )
            assert len((tools_payload + (mcp.instructions or "")).encode("utf-8")) <= 9500

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Hard Invariant 3: Body suppression
# ---------------------------------------------------------------------------

def test_body_suppression_across_all_surfaces(v31_mirror: PasalFrozenMirror) -> None:
    # UU 99/2025 (id=99) has content_integrity='body_mismatch'
    ctx_ite = v31_mirror.get_law_context(10, detail="summary")
    assert all(e["law_id"] != 99 for e in ctx_ite.get("revoked_by", []))

    ctx_ppu = v31_mirror.get_law_context(21, detail="summary")
    assert all(e["law_id"] != 99 for e in ctx_ppu.get("ratified_by", []))

    ctx_pmk_sum = v31_mirror.get_law_context(62, detail="summary")
    assert all(e["law_id"] != 99 for e in ctx_pmk_sum.get("implements", []))
    assert all(e["law_id"] != 99 for e in ctx_pmk_sum.get("implements_grandparent", []))

    ctx_pmk_rel = v31_mirror.get_law_context(62, detail="relationships")
    assert all(e["law_id"] != 99 for e in ctx_pmk_rel["relationships"].get("references", []))

    rd_42 = v31_mirror.read_law(10, "pasal 42")
    # Self-ref (10) AND body-suppressed (99) are both withheld; uncertain work (50) hedges to "uncertain"
    ext_42 = rd_42["detected_external_refs"]
    assert [e["target_law_id"] for e in ext_42] == [50]
    assert ext_42[0]["target_effective_status"] == "uncertain"


# ---------------------------------------------------------------------------
# P1: Transparent query coverage & corpus zero-hit telemetry
# ---------------------------------------------------------------------------

def test_p1_corpus_zero_hit_demotion_and_warning(v31_mirror: PasalFrozenMirror) -> None:
    # 3 substantive tokens, 2 match top hit (0.67 < 0.70), 1 is zero-hit -> DEMOTED!
    r_dem = v31_mirror.search_legal("pekerja kontrak kuantumxyz")
    assert r_dem["low_confidence"] is True
    assert r_dem["zero_result_reason"] == "no_strong_match"
    assert r_dem["results"] == []
    assert r_dem["total"] == 0
    assert len(r_dem["weak_candidates"]) >= 1
    diag = r_dem["diagnostics"]
    assert diag["corpus_zero_hit_terms"] == ["kuantumxyz"]
    assert "kuantumxyz" in diag["unmatched_terms"]
    assert diag["top_match_coverage"] == 0.67
    assert "verify" in diag["coverage_warning"].lower()

    # 4 substantive tokens, 3 match top hit (0.75 >= 0.70), 1 zero-hit -> NOT demoted, BUT warned in concise mode!
    r_warn = v31_mirror.search_legal("pekerja kontrak jaminan kuantumxyz")
    assert r_warn.get("low_confidence") is not True
    assert r_warn["total"] >= 1
    diag_w = r_warn["diagnostics"]
    assert diag_w["corpus_zero_hit_terms"] == ["kuantumxyz"]
    assert diag_w["top_match_coverage"] == 0.75
    assert "kuantumxyz" in diag_w["coverage_warning"]

    # EYD variant exists in corpus ("panitya" matches "panitia" query!) -> NOT flagged zero-hit
    r_eyd = v31_mirror.search_legal("pekerja kontrak jaminan panitia")
    assert "corpus_zero_hit_terms" not in r_eyd.get("diagnostics", {})


# ---------------------------------------------------------------------------
# P2: read_law structural guardrails
# ---------------------------------------------------------------------------

def test_p2_read_law_available_ayats_and_missing_pasal_hints(v31_mirror: PasalFrozenMirror) -> None:
    rd = v31_mirror.read_law(10, "pasal 27")
    assert rd["sections"][0]["available_ayats"] == ["1", "2", "3"]

    rd_ayat = v31_mirror.read_law(10, "pasal 27 ayat (1)")
    assert rd_ayat["sections"][0]["available_ayats"] == ["1", "2", "3"]

    rd_ayat_miss = v31_mirror.read_law(10, "pasal 27 ayat (9)")
    assert rd_ayat_miss["sections"] == []
    assert rd_ayat_miss["pasal_exists"] is True
    assert rd_ayat_miss["available_ayats"] == ["1", "2", "3"]
    assert "nearest_pasals" not in rd_ayat_miss

    rd_miss = v31_mirror.read_law(10, "pasal 99")
    assert rd_miss["sections"] == []
    assert rd_miss["missing"] == ["pasal 99"]
    assert rd_miss["pasal_exists"] is False
    assert rd_miss["valid_pasal_range"] == "1-42"
    assert rd_miss["nearest_pasals"] == ["42", "41", "40", "30"]


# ---------------------------------------------------------------------------
# P3: External cross-ref resolution, 2-hop hierarchy, merujuk, find ranking
# ---------------------------------------------------------------------------

def test_p3_inline_external_refs_and_caps(v31_mirror: PasalFrozenMirror) -> None:
    rd = v31_mirror.read_law(10, "pasal 27")
    refs = rd["detected_external_refs"]
    by_id = {r["target_law_id"]: r for r in refs}
    assert set(by_id.keys()) == {13, 60, 61, 21, 62, 63, 64}
    assert by_id[13]["target_pasal"] == "13"
    assert by_id[13]["target_canonical_citation"] == "UU No. 13 Tahun 2003"
    assert by_id[13]["target_effective_status"] == "revoked"
    assert by_id[21]["target_effective_status"] == "ratified_into_uu"
    assert by_id[62]["target_citation"] == "PMK 168/PMK.03/2023"
    assert by_id[63]["target_citation"] == "POJK 11/POJK.03/2020"
    assert by_id[64]["target_citation"] == "PBI 11/33/PBI/2009"
    # Body-suppressed UU 99/2025 excluded!
    assert 99 not in by_id

    # Auto-attach capped at 8 on targeted pasal read; include_cross_refs=True allows >8 (up to 30)
    rd_auto = v31_mirror.read_law(800, "pasal 2")
    assert len(rd_auto["detected_external_refs"]) == 8
    rd_full = v31_mirror.read_law(800, "pasal 2", include_cross_refs=True)
    assert len(rd_full["detected_external_refs"]) == 12
    assert "cross_refs" in rd_full

    # Wire budget strictly respected even when body text is large + many external refs
    rd_heavy = v31_mirror.read_law(800, "pasal 1")
    assert _wire_bytes(rd_heavy) <= V2_MAX_JSON_BYTES


def test_p3_implementing_hierarchy_and_references(v31_mirror: PasalFrozenMirror) -> None:
    ctx_pmk = v31_mirror.get_law_context(62, detail="summary")
    assert [e["law_id"] for e in ctx_pmk["implements"]] == [60]
    assert ctx_pmk["implements"][0]["canonical_citation"] == "PP No. 35 Tahun 2021"
    assert [e["law_id"] for e in ctx_pmk["implements_grandparent"]] == [20]
    assert ctx_pmk["implements_grandparent"][0]["canonical_citation"] == "UU No. 6 Tahun 2023"

    # Active-only implemented_by_sample on PP 60 (PMK 62 active, PMK 65 revoked!)
    ctx_pp = v31_mirror.get_law_context(60, detail="summary")
    assert ctx_pp["implemented_by_count"] == 2
    assert [e["law_id"] for e in ctx_pp["implemented_by_sample"]] == [62]

    # Outgoing merujuk -> references capped at 10, excluding body-suppressed work 99
    ctx_rel = v31_mirror.get_law_context(62, detail="relationships")
    refs = ctx_rel["relationships"]["references"]
    assert len(refs) == 10
    assert all(e["law_id"] != 99 for e in refs)
    assert all("canonical_citation" in e for e in refs)

    # Heavy statute stays <= 26 KiB and trims references first under 24 KB
    ctx_heavy_rel = v31_mirror.get_law_context(500, detail="relationships")
    assert _wire_bytes(ctx_heavy_rel) <= V2_MAX_JSON_BYTES
    assert len(ctx_heavy_rel["relationships"]["references"]) < 15
    ctx_heavy_sum = v31_mirror.get_law_context(500, detail="summary")
    assert _wire_bytes(ctx_heavy_sum) <= V2_MAX_JSON_BYTES


def test_p3_find_downweights_pasal_1_and_boosts_numeric_units(v31_mirror: PasalFrozenMirror) -> None:
    # "pesangon": Pasal 1 (def), Pasal 13 (no deadline), Pasal 156 ("30 hari") -> Pasal 1 MUST NOT be first!
    rd = v31_mirror.read_law(13, "find pesangon")
    labels = [s["number"] for s in rd["sections"]]
    assert labels[0] == "156"
    assert labels[-1] == "1"

    # "perlindungan data pribadi" + deadline token "14 hari" on Pasal 40 vs Pasal 41 & Pasal 1
    rd2 = v31_mirror.read_law(10, "find perlindungan data pribadi")
    nums2 = [s["number"] for s in rd2["sections"]]
    assert nums2[0] == "40"
    assert nums2[-1] == "1"
