"""Tests for IndoLegalBench Frozen Mirror MCP v4.1 upgrades (F1-F5).

Uses synthetic SQLite fixtures only (no private data) to verify:
- F1: Unified ``effective_judicial_status`` (+ ``judicial_status_note`` for
  ``upheld_on_merits``) on ``get_law_context`` summary/relationships and
  ``pasal_judicial_status`` on ``pasal_context`` (incl. whole-law rulings and
  trim preservation).
- F2: Pasal-level vs law-level ``partially_revoked`` disambiguation across
  ``get_law_context(pasal=...)``, ``verify_legal_citations``, and ``read_law``.
- F3: ``effective_legislative_status`` on ``resolve_law`` (single & batch) and
  non-``all`` ``read_law`` (with compact edges, ``all`` omission, suppression
  guard, and ``status_certain=False -> 'uncertain'``).
- F4: ``verify_legal_citations`` unmistakable ``provision_exists=False`` signal,
  unindexed ``huruf``/``angka`` ``suggested_citation`` truncation + inline note,
  and ``BAB``-only ``normalization_note``.
- F5: ``search_court_decisions(reviewed_law=...)`` substantive-first ranking,
  newest-first tie-break within tier, exact ``amar_summary``, and ``has_more``.
- FastMCP 6-tool surface wire byte length stays ``<= 9,500 B``.
"""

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
from mcp_mirror.search_backend import CREATE_RETRIEVAL_SCHEMA_SQL


def _wire_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _build_v41_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    works = [
        # F1: unaffected active statute
        (10, "/akn/id/act/uu/2020/1", "uu-1-2020", "UU", "1", 2020,
         "Undang-Undang Nomor 1 Tahun 2020 tentang Norma Tanpa Uji MK",
         "Norma Tanpa Uji MK", "berlaku", "berlaku", 1, None,
         "https://peraturan.go.id/uu-1-2020", None, None),
        # F1: upheld_on_merits statute (2 ditolak putusan + 1 tidak_diterima)
        (11, "/akn/id/act/uu/2020/2", "uu-2-2020", "UU", "2", 2020,
         "Undang-Undang Nomor 2 Tahun 2020 tentang Norma Diuji Ditolak",
         "Norma Diuji Ditolak", "berlaku", "berlaku", 1, None, None, None, None),
        # F1: judicially_modified statute (bersyarat)
        (12, "/akn/id/act/uu/2020/3", "uu-3-2020", "UU", "3", 2020,
         "Undang-Undang Nomor 3 Tahun 2020 tentang Norma Bersyarat",
         "Norma Bersyarat", "berlaku", "berlaku", 1, None, None, None, None),
        # F1: judicially_invalidated statute (whole_law_struck + ditolak)
        (13, "/akn/id/act/uu/2020/4", "uu-4-2020", "UU", "4", 2020,
         "Undang-Undang Nomor 4 Tahun 2020 tentang Norma Dibatalkan",
         "Norma Dibatalkan", "berlaku", "berlaku", 1, None, None, None, None),
        # F1: suspended_unconstitutional statute (precedence over invalidated/modified/upheld)
        (14, "/akn/id/act/uu/2020/5", "uu-5-2020", "UU", "5", 2020,
         "Undang-Undang Nomor 5 Tahun 2020 tentang Norma Ditangguhkan",
         "Norma Ditangguhkan", "berlaku", "berlaku", 1, None, None, None, None),
        # F1: partial dikabulkan_sebagian statute (Pasal 2 struck, Pasal 1 upheld)
        (15, "/akn/id/act/uu/2020/6", "uu-6-2020", "UU", "6", 2020,
         "Undang-Undang Nomor 6 Tahun 2020 tentang Pengujian Parsial",
         "Pengujian Parsial", "berlaku", "berlaku", 1, None, None, None, None),
        # F1: whole-law ditolak (empty affected_pasals)
        (16, "/akn/id/act/uu/2020/7", "uu-7-2020", "UU", "7", 2020,
         "Undang-Undang Nomor 7 Tahun 2020 tentang Uji Seluruh UU Ditolak",
         "Uji Seluruh UU Ditolak", "berlaku", "berlaku", 1, None, None, None, None),
        # F1: whole_law_conditional
        (17, "/akn/id/act/uu/2020/8", "uu-8-2020", "UU", "8", 2020,
         "Undang-Undang Nomor 8 Tahun 2020 tentang Uji Bersyarat Menyeluruh",
         "Uji Bersyarat Menyeluruh", "berlaku", "berlaku", 1, None, None, None, None),
        # F2: partially_revoked law (Pasal 5 revoked, Pasal 6 untouched, Pasal 7 deleted_by_cv, Pasal 8 amended)
        (20, "/akn/id/act/uu/2015/10", "uu-10-2015", "UU", "10", 2015,
         "Undang-Undang Nomor 10 Tahun 2015 tentang Pencabutan Sebagian",
         "Pencabutan Sebagian", "berlaku", "berlaku", 1, None, None, None, None),
        # F2: partial revoker of Pasal 5
        (21, "/akn/id/act/uu/2023/15", "uu-15-2023", "UU", "15", 2023,
         "Undang-Undang Nomor 15 Tahun 2023 tentang Pencabut Pasal 5",
         "Pencabut Pasal 5", "berlaku", "berlaku", 1, None, None, None, None),
        # F2: amender of Pasal 8 in UU 10/2015
        (22, "/akn/id/act/uu/2022/12", "uu-12-2022", "UU", "12", 2022,
         "Undang-Undang Nomor 12 Tahun 2022 tentang Perubahan atas Undang-Undang Nomor 10 Tahun 2015",
         "Perubahan UU 10/2015", "berlaku", "berlaku", 1, None, None, None, None),
        # F2: partially_revoked law where revoker lacks affected_pasal (read_law must NOT mark in_force)
        (23, "/akn/id/act/uu/2014/9", "uu-9-2014", "UU", "9", 2014,
         "Undang-Undang Nomor 9 Tahun 2014 tentang Pencabutan Sebagian Umum",
         "Pencabutan Sebagian Umum", "berlaku", "berlaku", 1, None, None, None, None),
        # F2/F3: uncertain status law (status_certain=0)
        (24, "/akn/id/act/uu/2016/4", "uu-4-2016", "UU", "4", 2016,
         "Undang-Undang Nomor 4 Tahun 2016 tentang Status Belum Pasti",
         "Status Belum Pasti", "berlaku", "diubah", 0, "Perlu verifikasi status.", None, None, None),
        # F2: partially_revoked law whose Pasal 5 was also judicially_invalidated by MK
        (25, "/akn/id/act/uu/2013/7", "uu-7-2013", "UU", "7", 2013,
         "Undang-Undang Nomor 7 Tahun 2013 tentang Sebagian Dicabut Dan Dibatalkan MK",
         "Sebagian Dicabut Dan Dibatalkan MK", "berlaku", "berlaku", 1, None, None, None, None),
        # F3: ratified PERPPU + ratifying UU + wholly revoked UU + amended UU + suppressed UU
        (30, "/akn/id/act/perppu/2021/1", "perppu-1-2021", "PERPPU", "1", 2021,
         "Peraturan Pemerintah Pengganti Undang-Undang Nomor 1 Tahun 2021 tentang Darurat",
         "Darurat", "berlaku", "berlaku", 1, None, None, None, None),
        (31, "/akn/id/act/uu/2021/11", "uu-11-2021", "UU", "11", 2021,
         "Undang-Undang Nomor 11 Tahun 2021 tentang Penetapan Perppu Nomor 1 Tahun 2021",
         "Penetapan Perppu", "berlaku", "berlaku", 1, None, None, None, None),
        (32, "/akn/id/act/uu/2005/3", "uu-3-2005", "UU", "3", 2005,
         "Undang-Undang Nomor 3 Tahun 2005 tentang Lama Dicabut",
         "Lama Dicabut", "dicabut", "dicabut", 1, None, None, None, None),
        (33, "/akn/id/act/uu/2024/3", "uu-3-2024", "UU", "3", 2024,
         "Undang-Undang Nomor 3 Tahun 2024 tentang Pengganti UU Lama",
         "Pengganti UU Lama", "berlaku", "berlaku", 1, None, None, None, None),
        (34, "/akn/id/act/uu/2018/2", "uu-2-2018", "UU", "2", 2018,
         "Undang-Undang Nomor 2 Tahun 2018 tentang Diubah",
         "Diubah", "berlaku", "diubah", 1, None, None, None, None),
        (35, "/akn/id/act/uu/2023/2", "uu-2-2023", "UU", "2", 2023,
         "Undang-Undang Nomor 2 Tahun 2023 tentang Perubahan atas Undang-Undang Nomor 2 Tahun 2018",
         "Perubahan UU 2/2018", "berlaku", "berlaku", 1, None, None, None, None),
        (39, "/akn/id/act/uu/2025/99", "uu-99-2025", "UU", "99", 2025,
         "Undang-Undang Nomor 99 Tahun 2025 tentang Bermasalah",
         "Bermasalah", "berlaku", "berlaku", 1, None,
         "https://example.invalid/bad.pdf", None, "body_mismatch"),
        # F4: statute with indexed ayat (1) + inline huruf bb, indexed huruf under Pasal 6, indexed angka under Pasal 7
        (40, "/akn/id/act/uu/2021/20", "uu-20-2021", "UU", "20", 2021,
         "Undang-Undang Nomor 20 Tahun 2021 tentang Struktur Pasal",
         "Struktur Pasal", "berlaku", "berlaku", 1, None, None, None, None),
        # F5: heavily reviewed statute (>20 MK decisions across all amar tiers)
        (50, "/akn/id/act/uu/2019/50", "uu-50-2019", "UU", "50", 2019,
         "Undang-Undang Nomor 50 Tahun 2019 tentang Banyak Pengujian MK",
         "Banyak Pengujian MK", "berlaku", "berlaku", 1, None, None, None, None),
        # F1 heavy trim check statute (30 ditolak rulings)
        (60, "/akn/id/act/uu/2022/60", "uu-60-2022", "UU", "60", 2022,
         "Undang-Undang Nomor 60 Tahun 2022 tentang Uji Pangkas Anggaran",
         "Uji Pangkas Anggaran", "berlaku", "berlaku", 1, None, None, None, None),
        # MK decisions for F1
        (9011, "/akn/id/judgment/mk/2023/11", "mk-11-2023", "PUTUSAN_MK", "11/PUU-XXI/2023", 2023,
         "Putusan MK 11/PUU-XXI/2023", "Ditolak 1", "berlaku", "berlaku", 1, None, None, None, None),
        (9012, "/akn/id/judgment/mk/2024/12", "mk-12-2024", "PUTUSAN_MK", "12/PUU-XXII/2024", 2024,
         "Putusan MK 12/PUU-XXII/2024", "Ditolak 2", "berlaku", "berlaku", 1, None, None, None, None),
        (9013, "/akn/id/judgment/mk/2024/13", "mk-13-2024", "PUTUSAN_MK", "13/PUU-XXII/2024", 2024,
         "Putusan MK 13/PUU-XXII/2024", "NO", "berlaku", "berlaku", 1, None, None, None, None),
        (9014, "/akn/id/judgment/mk/2024/14", "mk-14-2024", "PUTUSAN_MK", "14/PUU-XXII/2024", 2024,
         "Putusan MK 14/PUU-XXII/2024", "Bersyarat", "berlaku", "berlaku", 1, None, None, None, None),
        (9015, "/akn/id/judgment/mk/2024/15", "mk-15-2024", "PUTUSAN_MK", "15/PUU-XXII/2024", 2024,
         "Putusan MK 15/PUU-XXII/2024", "Whole law struck", "berlaku", "berlaku", 1, None, None, None, None),
        (9016, "/akn/id/judgment/mk/2024/16", "mk-16-2024", "PUTUSAN_MK", "16/PUU-XXII/2024", 2024,
         "Putusan MK 16/PUU-XXII/2024", "Suspended", "berlaku", "berlaku", 1, None, None, None, None),
        (9017, "/akn/id/judgment/mk/2024/17", "mk-17-2024", "PUTUSAN_MK", "17/PUU-XXII/2024", 2024,
         "Putusan MK 17/PUU-XXII/2024", "Parsial", "berlaku", "berlaku", 1, None, None, None, None),
        (9018, "/akn/id/judgment/mk/2024/18", "mk-18-2024", "PUTUSAN_MK", "18/PUU-XXII/2024", 2024,
         "Putusan MK 18/PUU-XXII/2024", "Whole law ditolak", "berlaku", "berlaku", 1, None, None, None, None),
        (9019, "/akn/id/judgment/mk/2024/19", "mk-19-2024", "PUTUSAN_MK", "19/PUU-XXII/2024", 2024,
         "Putusan MK 19/PUU-XXII/2024", "Whole law conditional", "berlaku", "berlaku", 1, None, None, None, None),
        (9025, "/akn/id/judgment/mk/2024/25", "mk-25-2024", "PUTUSAN_MK", "25/PUU-XXII/2024", 2024,
         "Putusan MK 25/PUU-XXII/2024", "Invalidates Pasal 5 of UU 7/2013", "berlaku", "berlaku", 1, None, None, None, None),
    ]

    # F5: 25 rulings across tiers (intentionally newer NO & ditolak, older dikabulkan_seluruh)
    f5_specs: list[tuple[int, str, str, str, int, str]] = [
        # (work_id, perkara, decision_kind, amar, year, decided_at)
        (9501, "1/PUU-XX/2022", "putusan", "dikabulkan_seluruh", 2022, "2022-03-01"),
        (9502, "2/PUU-XX/2022", "putusan", "dikabulkan_seluruh", 2022, "2022-08-15"),
        (9503, "3/PUU-XXI/2023", "putusan", "dikabulkan_sebagian", 2023, "2023-02-01"),
        (9504, "4/PUU-XXI/2023", "putusan", "inkonstitusional_bersyarat", 2023, "2023-09-10"),
        (9505, "5/PUU-XXI/2023", "putusan", "konstitusional_bersyarat", 2023, "2023-05-20"),
    ]
    for i in range(8):
        f5_specs.append((9510 + i, f"{10+i}/PUU-XXII/2024", "putusan", "ditolak", 2024, f"2024-0{(i%9)+1}-10"))
    for i in range(10):
        f5_specs.append((9520 + i, f"{20+i}/PUU-XXIII/2025", "putusan", "tidak_diterima", 2025, f"2025-01-{10+i:02d}"))
    f5_specs.append((9530, "30/PUU-XXIII/2025", "ketetapan", "", 2025, "2025-06-01"))
    f5_specs.append((9531, "31/PUU-XXIII/2025", "ketetapan", "ditolak", 2025, "2025-07-01"))

    for wid, pk, _dk, _am, yr, _dt in f5_specs:
        works.append((
            wid, f"/akn/id/judgment/mk/{yr}/{wid}", f"mk-{wid}", "PUTUSAN_MK", pk, yr,
            f"Putusan MK {pk}", "Pengujian UU 50/2019", "berlaku", "berlaku", 1, None, None, None, None,
        ))

    # F1 heavy trim check decisions
    for i in range(30):
        works.append((
            9600 + i, f"/akn/id/judgment/mk/2023/{600+i}", f"mk-{600+i}", "PUTUSAN_MK",
            f"{600+i}/PUU-XXI/2023", 2023, f"Putusan MK {600+i}/PUU-XXI/2023",
            "Ditolak panjang " * 12, "berlaku", "berlaku", 1, None, None, None, None,
        ))

    conn.executemany(
        """
        INSERT INTO works (
            id, frbr_uri, slug, regulation_type_code, number, year, title, about,
            status, derived_status, status_certain, status_note, source_url, source_pdf_url, content_integrity
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        works,
    )

    nodes = [
        # F1 statutes (minimal Pasal 1-2)
        (1001, 10, None, "pasal", "1", "Pasal 1", "Norma aktif.", 1, 0),
        (1002, 11, None, "pasal", "1", "Pasal 1", "Norma ditolak.", 1, 0),
        (1003, 11, None, "pasal", "2", "Pasal 2", "Norma tidak disentuh.", 2, 0),
        (1004, 12, None, "pasal", "1", "Pasal 1", "Norma bersyarat.", 1, 0),
        (1005, 13, None, "pasal", "1", "Pasal 1", "Norma batal.", 1, 0),
        (1006, 14, None, "pasal", "1", "Pasal 1", "Norma ditangguhkan.", 1, 0),
        (1007, 15, None, "pasal", "1", "Pasal 1", "Pasal satu dipertahankan.", 1, 0),
        (1008, 15, None, "pasal", "2", "Pasal 2", "Pasal dua dibatalkan.", 2, 0),
        (1009, 16, None, "pasal", "1", "Pasal 1", "Norma seluruh UU ditolak.", 1, 0),
        (1010, 17, None, "pasal", "1", "Pasal 1", "Norma bersyarat menyeluruh.", 1, 0),
        # F2: UU 10/2015 (Pasal 5 revoked, Pasal 6 untouched, Pasal 7 deleted_by_cv, Pasal 8 amended)
        (2005, 20, None, "pasal", "5", "Pasal 5", "Ketentuan yang dicabut.", 1, 0),
        (2006, 20, None, "pasal", "6", "Pasal 6", "Ketentuan yang tetap berlaku.", 2, 0),
        (2007, 20, None, "pasal", "7", "Pasal 7", "Ketentuan yang dihapus perubahan.", 3, 0),
        (2008, 20, None, "pasal", "8", "Pasal 8", "Ketentuan yang diubah.", 4, 0),
        (2009, 20, None, "pasal", "9", "Pasal 9", "Ayat saja dihapus bukan pasal.", 5, 0),
        # F2: UU 9/2014 (revoker lacks affected_pasal)
        (2305, 23, None, "pasal", "5", "Pasal 5", "Ketentuan umum.", 1, 0),
        # F2/F3: UU 4/2016 (status_certain=0)
        (2405, 24, None, "pasal", "5", "Pasal 5", "Ketentuan status tidak pasti.", 1, 0),
        # F2: UU 7/2013
        (2505, 25, None, "pasal", "5", "Pasal 5", "Ketentuan dicabut dan batal MK.", 1, 0),
        # F3 statutes
        (3001, 30, None, "pasal", "1", "Pasal 1", "Perppu isi.", 1, 0),
        (3201, 32, None, "pasal", "1", "Pasal 1", "UU dicabut isi.", 1, 0),
        (3401, 34, None, "pasal", "1", "Pasal 1", "UU diubah isi.", 1, 0),
        (3901, 39, None, "pasal", "1", "Pasal 1", "Suppressed body.", 1, 0),
        # F4: UU 20/2021
        # Pasal 5: indexed ayat (1), inline huruf bb (NO huruf nodes!)
        (4001, 40, None, "bab", "I", "KETENTUAN UMUM", "", 1, 0),
        (4005, 40, 4001, "pasal", "5", "Pasal 5", "", 2, 0),
        (4006, 40, 4005, "ayat", "1", "", "(1) Kewajiban meliputi:\naa. dokumen awal;\nbb. dokumen tambahan.", 3, 0),
        # Pasal 6: indexed ayat (1) AND indexed huruf a
        (4010, 40, 4001, "pasal", "6", "Pasal 6", "", 4, 0),
        (4011, 40, 4010, "ayat", "1", "", "(1) Rincian:", 5, 0),
        (4012, 40, 4011, "huruf", "a", "", "a. unsur terindeks.", 6, 0),
        # Pasal 7: indexed ayat (1), inline angka 2 (NO angka nodes!)
        (4020, 40, 4001, "pasal", "7", "Pasal 7", "", 7, 0),
        (4021, 40, 4020, "ayat", "1", "", "(1) Daftar:\n1. satu;\n2. dua.", 8, 0),
        # F1 heavy trim
        (6001, 60, None, "pasal", "1", "Pasal 1", "Ketentuan utama.", 1, 0),
    ]
    conn.executemany(
        """
        INSERT INTO document_nodes (
            id, work_id, parent_id, node_type, node_number, label, content_text, order_index, is_deleted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        nodes,
    )

    # Consolidation metadata for UU 10/2015: Pasal 7 deleted, Pasal 9 ayat (2) deleted (must NOT mark Pasal 9 deleted!)
    cv_tree = {
        "changed_parts": ["Pasal 8"],
        "deleted_same_number": ["Pasal 7", "Pasal 9 ayat (2)"],
        "article_amendments": {},
    }
    conn.execute(
        "INSERT INTO consolidation_versions (id, work_id, version_no, status, tree) VALUES (?, ?, ?, ?, ?)",
        (1, 20, 1, "published", json.dumps(cv_tree)),
    )

    cdm_rows = [
        (9011, "11/PUU-XXI/2023", "11-PUU-XXI-2023", "puu", "putusan", "ditolak", "Menolak.", "materiil", 0, 2023, "2023-05-01", "Ditolak 1", "[]"),
        (9012, "12/PUU-XXII/2024", "12-PUU-XXII-2024", "puu", "putusan", "ditolak", "Menolak.", "materiil", 0, 2024, "2024-06-01", "Ditolak 2", "[]"),
        (9013, "13/PUU-XXII/2024", "13-PUU-XXII-2024", "puu", "putusan", "tidak_diterima", "NO.", "materiil", 0, 2024, "2024-07-01", "NO", "[]"),
        (9014, "14/PUU-XXII/2024", "14-PUU-XXII-2024", "puu", "putusan", "inkonstitusional_bersyarat", "Bersyarat.", "materiil", 0, 2024, "2024-08-01", "Bersyarat", "[]"),
        (9015, "15/PUU-XXII/2024", "15-PUU-XXII-2024", "puu", "putusan", "dikabulkan_seluruh", "Batal.", "materiil", 0, 2024, "2024-08-10", "Batal", "[]"),
        (9016, "16/PUU-XXII/2024", "16-PUU-XXII-2024", "puu", "putusan", "inkonstitusional_bersyarat", "Ditangguhkan 2 tahun.", "formil", 0, 2024, "2024-09-01", "Suspended", "[]"),
        (9017, "17/PUU-XXII/2024", "17-PUU-XXII-2024", "puu", "putusan", "dikabulkan_sebagian", "Pasal 2 batal.", "materiil", 0, 2024, "2024-09-15", "Parsial", "[]"),
        (9018, "18/PUU-XXII/2024", "18-PUU-XXII-2024", "puu", "putusan", "ditolak", "Menolak seluruhnya.", "materiil", 0, 2024, "2024-09-20", "Whole ditolak", "[]"),
        (9019, "19/PUU-XXII/2024", "19-PUU-XXII-2024", "puu", "putusan", "inkonstitusional_bersyarat", "Seluruh UU bersyarat.", "formil", 0, 2024, "2024-09-25", "Whole conditional", "[]"),
        (9025, "25/PUU-XXII/2024", "25-PUU-XXII-2024", "puu", "putusan", "dikabulkan_seluruh", "Pasal 5 batal.", "materiil", 0, 2024, "2024-10-01", "Batal Pasal 5", "[]"),
    ]
    for wid, pk, dk, am, yr, dt in ((w, p, k, a, y, d) for w, p, k, a, y, d in f5_specs):
        cdm_rows.append((
            wid, pk, pk.replace("/", "-"), "puu", dk, am or None,
            f"Amar {am or 'ketetapan'}.", "materiil", 0, yr, dt, f"Summary {pk}", "[]",
        ))
    for i in range(30):
        cdm_rows.append((
            9600 + i, f"{600+i}/PUU-XXI/2023", f"{600+i}-PUU-XXI-2023", "puu", "putusan", "ditolak",
            "Menolak permohonan pengujian panjang. " * 12, "materiil", 0, 2023,
            f"2023-02-{(i%28)+1:02d}", "Ditolak", "[]",
        ))
    conn.executemany(
        """
        INSERT INTO court_decision_meta (
            work_id, perkara_number, perkara_key, lane, decision_kind, amar, amar_text,
            jenis_pengujian, has_dissent, year, decided_at, summary, joined_dockets
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        cdm_rows,
    )

    cdap_rows = [
        (1, 9011, 11, "1", "upheld", "Pasal 1 upheld."),
        (2, 9012, 11, "1", "upheld", "Pasal 1 upheld again."),
        (3, 9014, 12, "1", "conditionally_unconstitutional", "Makna bersyarat."),
        (4, 9015, 13, "ALL", "whole_law_struck", "Seluruh UU batal."),
        (5, 9016, 14, "ALL", "suspended_unconstitutional", "Ditangguhkan 2 tahun."),
        (6, 9017, 15, "1", "upheld", "Pasal 1 tetap berlaku."),
        (7, 9017, 15, "2", "struck", "Pasal 2 batal."),
        (8, 9019, 17, "ALL", "whole_law_conditional", "Perbaikan dalam 2 tahun."),
        (9, 9025, 25, "5", "struck", "Pasal 5 UU 7/2013 batal."),
    ]
    conn.executemany(
        """
        INSERT INTO court_decision_affected_pasal (
            id, decision_work_id, target_work_id, pasal, effect_type, verdict_note
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        cdap_rows,
    )

    rels = [
        # F1 MK links
        (11, 9011, "diuji_oleh", "partial", None, None),
        (11, 9012, "diuji_oleh", "partial", None, None),
        (11, 9013, "diuji_oleh", "partial", None, None),
        (12, 9014, "diuji_oleh", "partial", None, None),
        (13, 9015, "diuji_oleh", "partial", None, None),
        (13, 9011, "diuji_oleh", "partial", None, None),  # invalidated beats upheld
        (14, 9016, "diuji_oleh", "partial", None, None),
        (14, 9015, "diuji_oleh", "partial", None, None),  # suspended beats invalidated
        (15, 9017, "diuji_oleh", "partial", None, None),
        (16, 9018, "diuji_oleh", "partial", None, None),
        (17, 9019, "diuji_oleh", "partial", None, None),
        # F2 partially_revoked UU 10/2015
        (20, 21, "dicabut_oleh", "partial", json.dumps(["5"]), None),
        (22, 20, "mengubah", "partial", json.dumps(["8"]), None),
        # F2 partially_revoked UU 9/2014 without affected_pasal
        (23, 21, "dicabut_oleh", "partial", None, None),
        # F2/F3 uncertain UU 4/2016
        (24, 21, "dicabut_oleh", "partial", json.dumps(["5"]), None),
        # F2 UU 7/2013 partially revoked + Pasal 5 struck by MK
        (25, 21, "dicabut_oleh", "partial", json.dumps(["5"]), None),
        (25, 9025, "diuji_oleh", "partial", None, None),
        # F3 lifecycle edges
        (30, 31, "ditetapkan_menjadi_uu", "total", None, None),
        (32, 33, "dicabut_oleh", "total", None, None),
        (35, 34, "mengubah", "partial", json.dumps(["1"]), None),
        # F5 heavily reviewed UU 50/2019
        *[(50, wid, "diuji_oleh", "partial", None, None) for wid, *_ in f5_specs],
        # F1 heavy trim UU 60/2022
        *[(60, 9600 + i, "diuji_oleh", "partial", None, None) for i in range(30)],
    ]
    conn.executemany(
        """
        INSERT INTO work_relationships (
            source_work_id, target_work_id, relationship_type, scope, affected_pasal, notes
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        rels,
    )

    for w in works:
        wid, _frbr, _slug, reg, num, yr, title, about, *_ = w
        conn.execute(
            "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?, ?, ?, ?, ?)",
            (wid, f"{reg} {num}/{yr}", title, about or "", ""),
        )
    for n in nodes:
        nid, wid, _pid, nt, nn, lbl, txt, _ord, _del = n
        conn.execute(
            "INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text) VALUES (?, ?, ?, ?, ?, ?)",
            (nid, wid, nt, nn, lbl, txt),
        )
    conn.commit()
    conn.close()


@pytest.fixture
def v41_mirror(tmp_path: Path) -> PasalFrozenMirror:
    db = tmp_path / "v41.sqlite"
    _build_v41_db(db)
    mirror = PasalFrozenMirror(db)
    yield mirror
    mirror.close()


# ---------------------------------------------------------------------------
# F1: effective_judicial_status & pasal_judicial_status
# ---------------------------------------------------------------------------

def test_f1_effective_and_pasal_judicial_status(v41_mirror: PasalFrozenMirror) -> None:
    expected_cases = [
        (10, "unaffected"),
        (11, "upheld_on_merits"),
        (12, "judicially_modified"),
        (13, "judicially_invalidated"),
        (14, "suspended_unconstitutional"),
    ]
    for law_id, exp_status in expected_cases:
        for detail in ("summary", "relationships"):
            ctx = v41_mirror.get_law_context(law_id, detail=detail, include_dismissed=True)
            assert ctx["effective_judicial_status"] == exp_status
            if exp_status == "upheld_on_merits":
                assert ctx["judicial_status_note"] == (
                    "Statute was reviewed on the merits by MK (2 rejected/ditolak petition(s)) "
                    "and upheld (effective_judicial_status='upheld_on_merits', not 'unaffected')."
                )
            else:
                assert "judicial_status_note" not in ctx

    # Pasal-level upheld vs unaffected (pasal-specific ditolak)
    ctx_11_p1 = v41_mirror.get_law_context(11, detail="summary", pasal="1", include_dismissed=True)
    ctx_11_p2 = v41_mirror.get_law_context(11, detail="summary", pasal="2", include_dismissed=True)
    assert ctx_11_p1["pasal_context"]["pasal_judicial_status"] == "upheld_on_merits"
    assert ctx_11_p2["pasal_context"]["pasal_judicial_status"] == "unaffected"

    # Whole-law ditolak (empty affected_pasals) propagates upheld_on_merits to pasal_context
    ctx_16 = v41_mirror.get_law_context(16, detail="summary", pasal="1")
    assert ctx_16["effective_judicial_status"] == "upheld_on_merits"
    assert ctx_16["pasal_context"]["pasal_judicial_status"] == "upheld_on_merits"

    # Whole-law struck / whole_law_conditional propagate to pasal_context
    assert v41_mirror.get_law_context(13, detail="summary", pasal="1")["pasal_context"]["pasal_judicial_status"] == "judicially_invalidated"
    assert v41_mirror.get_law_context(17, detail="summary", pasal="1")["pasal_context"]["pasal_judicial_status"] == "judicially_modified"

    # In a dikabulkan_sebagian ruling touching Pasal 1 (upheld) and Pasal 2 (struck),
    # Pasal 2 is invalidated while Pasal 1 is NOT falsely invalidated.
    assert v41_mirror.get_law_context(15, detail="summary", pasal="2")["pasal_context"]["pasal_judicial_status"] == "judicially_invalidated"
    assert v41_mirror.get_law_context(15, detail="summary", pasal="1")["pasal_context"]["pasal_judicial_status"] == "unaffected"

    # Body-suppressed statute omits effective_judicial_status
    sup_ctx = v41_mirror.get_law_context(39, detail="summary")
    assert "effective_judicial_status" not in sup_ctx

    # Budget trim NEVER strips effective_judicial_status or pasal_context
    heavy = v41_mirror.get_law_context(60, detail="relationships", include_dismissed=True, pasal="1")
    assert _wire_bytes(heavy) <= V2_MAX_JSON_BYTES
    assert heavy["effective_judicial_status"] == "upheld_on_merits"
    assert "judicial_status_note" in heavy
    assert heavy["pasal_context"]["pasal"] == "1"
    # Law 60's 30 ditolak rulings have empty affected_pasals (whole-law ditolak)
    assert heavy["pasal_context"]["pasal_judicial_status"] == "upheld_on_merits"

    # verify_legal_citations mirrors suspended_unconstitutional precedence over invalidated
    ver_susp = v41_mirror.verify_legal_citations(citations=["Pasal 1 UU 5/2020"])["results"][0]
    assert ver_susp["effective_judicial_status"] == "suspended_unconstitutional"
    assert ver_susp["still_in_force"] is True
    assert ver_susp["is_untouched_active"] is False
    assert "suspended" in ver_susp["effect_summary"].lower()


# ---------------------------------------------------------------------------
# F2: Pasal-level vs law-level partially_revoked disambiguation
# ---------------------------------------------------------------------------

def test_f2_partially_revoked_disambiguation_across_tools(v41_mirror: PasalFrozenMirror, tmp_path: Path) -> None:
    # 1. get_law_context(pasal=...)
    c5 = v41_mirror.get_law_context(20, detail="summary", pasal="5")
    assert c5["effective_legislative_status"] == "partially_revoked"
    assert c5["pasal_context"]["pasal_legislative_status"] == "revoked"
    assert c5["pasal_context"]["scope_note"] == (
        "Parent law is partially revoked overall, but Pasal 5 itself was specifically revoked "
        "(pasal_legislative_status='revoked')."
    )
    assert c5["lifecycle_note"].count(c5["pasal_context"]["scope_note"]) == 1

    c6 = v41_mirror.get_law_context(20, detail="relationships", pasal="6")
    assert c6["pasal_context"]["pasal_legislative_status"] == "in_force"
    assert c6["pasal_context"]["scope_note"] == (
        "Parent law is partially revoked overall, but Pasal 6 itself remains in force "
        "(untouched; pasal_legislative_status='in_force')."
    )
    assert c6["lifecycle_note"].count(c6["pasal_context"]["scope_note"]) == 1

    c7 = v41_mirror.get_law_context(20, detail="summary", pasal="7")
    assert c7["pasal_context"]["pasal_legislative_status"] == "deleted_by_amendment"
    assert "deleted by amendment" in c7["pasal_context"]["scope_note"]

    c8 = v41_mirror.get_law_context(20, detail="summary", pasal="8")
    assert c8["pasal_context"]["pasal_legislative_status"] == "amended"
    assert "was amended" in c8["pasal_context"]["scope_note"]

    # 2. verify_legal_citations
    ver = v41_mirror.verify_legal_citations(citations=[
        "Pasal 5 UU 10/2015",
        "Pasal 6 UU 10/2015",
        "Pasal 7 UU 10/2015",
        "Pasal 8 UU 10/2015",
        "Pasal 5 UU 4/2016",   # uncertain hedge
        "Pasal 5 UU 7/2013",   # judicially_invalidated takes precedence
    ])
    by_raw = {r["raw"]: r for r in ver["results"]}

    r5 = by_raw["Pasal 5 UU 10/2015"]
    assert r5["pasal_legislative_status"] == "revoked"
    assert r5["pasal_changed_by"] == ["UU No. 15 Tahun 2023"]
    assert r5["still_in_force"] is False
    assert r5["is_untouched_active"] is False
    assert r5["verification_status"] == "revoked"
    assert r5["effect_summary"] == (
        "Pasal 5 was specifically revoked by UU No. 15 Tahun 2023 "
        "(parent law is partially revoked overall)."
    )

    r6 = by_raw["Pasal 6 UU 10/2015"]
    assert r6["pasal_legislative_status"] == "in_force"
    assert "pasal_changed_by" not in r6
    assert r6["still_in_force"] is True
    assert r6["is_untouched_active"] is True
    assert r6["verification_status"] == "verified"
    assert r6["effect_summary"] == (
        "Pasal 6 remains in force (untouched), though other provisions of this law were partially revoked."
    )

    r7 = by_raw["Pasal 7 UU 10/2015"]
    assert r7["pasal_legislative_status"] == "deleted_by_amendment"
    assert r7["still_in_force"] is False
    assert r7["effect_summary"] == (
        "Pasal 7 was deleted by amendment (parent law is partially revoked overall)."
    )

    r8 = by_raw["Pasal 8 UU 10/2015"]
    assert r8["pasal_legislative_status"] == "amended"
    assert r8["pasal_changed_by"] == ["UU No. 12 Tahun 2022"]
    assert r8["still_in_force"] is True
    assert r8["effect_summary"] == (
        "Pasal 8 was amended by UU No. 12 Tahun 2022 "
        "(parent law is partially revoked overall)."
    )

    r_unc = by_raw["Pasal 5 UU 4/2016"]
    assert r_unc["effective_legislative_status"] == "uncertain"
    assert r_unc["pasal_legislative_status"] == "uncertain"
    assert r_unc["still_in_force"] is None
    assert r_unc["is_untouched_active"] is False

    r_mk_inv = by_raw["Pasal 5 UU 7/2013"]
    assert r_mk_inv["effective_judicial_status"] == "judicially_invalidated"
    assert r_mk_inv["still_in_force"] is False

    # 3. read_law (targeted non-all reads)
    rl5 = v41_mirror.read_law(20, "pasal 5")
    assert rl5["sections"][0]["pasal_legislative_status"] == "revoked"
    assert rl5["sections"][0]["pasal_changed_by"] == ["UU No. 15 Tahun 2023"]

    rl6 = v41_mirror.read_law(20, "pasal 6")
    assert rl6["sections"][0]["pasal_legislative_status"] == "in_force"

    rl7 = v41_mirror.read_law(20, "pasal 7")
    assert rl7["sections"][0]["pasal_legislative_status"] == "deleted_by_amendment"

    rl8 = v41_mirror.read_law(20, "pasal 8")
    assert rl8["sections"][0]["pasal_legislative_status"] == "amended"
    assert rl8["sections"][0]["pasal_changed_by"] == ["UU No. 12 Tahun 2022"]

    rl9 = v41_mirror.read_law(20, "pasal 9")
    assert rl9["sections"][0]["pasal_legislative_status"] == "in_force"

    # Unscoped partial revoker (lacks affected_pasal) must NOT mark Pasal 5 as in_force
    rl_unscoped = v41_mirror.read_law(23, "pasal 5")
    assert "pasal_legislative_status" not in rl_unscoped["sections"][0]

    # Partially revoked with scoped revoker + unscoped amender must NOT mark untouched Pasal as in_force
    rw = sqlite3.connect(tmp_path / "v41.sqlite")
    rw.execute(
        "UPDATE work_relationships SET affected_pasal = NULL "
        "WHERE source_work_id = 22 AND target_work_id = 20 AND relationship_type = 'mengubah'"
    )
    rw.commit()
    rw.close()
    fresh_mirror = PasalFrozenMirror(tmp_path / "v41.sqlite")
    try:
        rl_unscoped_am = fresh_mirror.read_law(20, "pasal 6")
    finally:
        fresh_mirror.close()
    assert "pasal_legislative_status" not in rl_unscoped_am["sections"][0]

    # Hedge-safe status_certain=False never marks in_force
    rl_unc = v41_mirror.read_law(24, "pasal 5")
    assert rl_unc["law"]["effective_legislative_status"] == "uncertain"
    assert rl_unc["sections"][0].get("pasal_legislative_status") != "in_force"


# ---------------------------------------------------------------------------
# F3: effective_legislative_status on resolve_law and read_law
# ---------------------------------------------------------------------------

def test_f3_effective_legislative_status_resolve_and_read(v41_mirror: PasalFrozenMirror) -> None:
    expected = {
        30: "ratified_into_uu",
        20: "partially_revoked",
        32: "revoked",
        34: "amended",
        24: "uncertain",
        10: "in_force",
    }
    # Single resolve_law
    for wid, exp in expected.items():
        res = v41_mirror.resolve_law(reference=wid)
        assert res["resolved"] is True
        assert res["law"]["effective_legislative_status"] == exp

    # Batch resolve_law
    batch = v41_mirror.resolve_law(references=[30, 20, 32, 34, 24, 39])
    by_id = {r["law"]["law_id"]: r["law"] for r in batch["results"]}
    assert by_id[30]["effective_legislative_status"] == "ratified_into_uu"
    assert by_id[20]["effective_legislative_status"] == "partially_revoked"
    assert by_id[32]["effective_legislative_status"] == "revoked"
    assert by_id[34]["effective_legislative_status"] == "amended"
    assert by_id[24]["effective_legislative_status"] == "uncertain"
    assert "effective_legislative_status" not in by_id[39]  # body_mismatch suppressed

    # read_law non-all emits effective_legislative_status + compact edges
    r_rat = v41_mirror.read_law(30, "pasal 1")
    assert r_rat["law"]["effective_legislative_status"] == "ratified_into_uu"
    assert r_rat["law"]["ratified_by"] == [{"law_id": 31, "canonical_citation": "UU No. 11 Tahun 2021"}]
    assert _wire_bytes(r_rat) <= V2_MAX_JSON_BYTES

    r_rev = v41_mirror.read_law(32, "pasal 1")
    assert r_rev["law"]["effective_legislative_status"] == "revoked"
    assert r_rev["law"]["revoked_by"] == [{"law_id": 33, "canonical_citation": "UU No. 3 Tahun 2024"}]

    r_par = v41_mirror.read_law(20, "pasal 6")
    assert r_par["law"]["effective_legislative_status"] == "partially_revoked"
    assert r_par["law"]["revoked_by"] == [{"law_id": 21, "canonical_citation": "UU No. 15 Tahun 2023"}]
    assert r_par["law"]["amended_by"] == [{"law_id": 22, "canonical_citation": "UU No. 12 Tahun 2022"}]

    r_am = v41_mirror.read_law(34, "pasal 1")
    assert r_am["law"]["effective_legislative_status"] == "amended"
    assert r_am["law"]["amended_by"] == [{"law_id": 35, "canonical_citation": "UU No. 2 Tahun 2023"}]

    # read_law selector='all' omits effective_legislative_status
    r_all = v41_mirror.read_law(20, "all")
    assert "effective_legislative_status" not in r_all["law"]

    # Suppressed work omits effective_legislative_status and relationship edges
    r_sup = v41_mirror.read_law(39, "pasal 1")
    assert "effective_legislative_status" not in r_sup["law"]
    assert "revoked_by" not in r_sup["law"]
    assert "amended_by" not in r_sup["law"]
    assert "ratified_by" not in r_sup["law"]


# ---------------------------------------------------------------------------
# F4: verify_legal_citations PROVISION NOT FOUND + unindexed huruf/angka + BAB
# ---------------------------------------------------------------------------

def test_f4_provision_not_found_unindexed_subunit_and_bab(v41_mirror: PasalFrozenMirror) -> None:
    res = v41_mirror.verify_legal_citations(citations=[
        "Pasal 99 UU 20/2021",                 # missing Pasal
        "Pasal 5 ayat (9) UU 20/2021",         # missing ayat
        "Pasal 5 ayat (1) huruf bb UU 20/2021",  # indexed ayat, inline huruf
        "Pasal 6 ayat (1) huruf a UU 20/2021",   # indexed ayat AND indexed huruf
        "Pasal 7 ayat (1) angka 2 UU 20/2021",   # indexed ayat, inline angka
        "BAB I UU 20/2021",                      # BAB-only reference
    ])
    by_raw = {r["raw"]: r for r in res["results"]}
    valid_7 = {"verified", "modified_by_mk", "amended", "revoked", "suppressed", "ambiguous", "not_found"}
    for r in res["results"]:
        assert r["verification_status"] in valid_7

    for missing_raw in ("Pasal 99 UU 20/2021", "Pasal 5 ayat (9) UU 20/2021"):
        rm = by_raw[missing_raw]
        assert rm["provision_check"]["provision_exists"] is False
        assert rm["still_in_force"] is None
        assert rm["is_untouched_active"] is False
        assert rm["provision_warning"].startswith("PROVISION NOT FOUND")
        assert rm["effect_summary"] == rm["provision_warning"]
        assert rm["provision_warning"] in rm["notes"]

    # Inline huruf bb -> suggested_citation truncates to Pasal 5 ayat (1) <LAW>
    r_inline_h = by_raw["Pasal 5 ayat (1) huruf bb UU 20/2021"]
    assert r_inline_h["provision_check"]["provision_exists"] is True
    assert r_inline_h["provision_check"]["suggested_citation"] == "Pasal 5 ayat (1) UU No. 20 Tahun 2021"
    assert (
        "Requested sub-unit (angka/huruf) is inline prose only (not separately indexed); "
        "cite provision_check.suggested_citation."
    ) in r_inline_h["notes"]

    # Indexed huruf a -> keeps full suggested_citation and omits inline note
    r_idx_h = by_raw["Pasal 6 ayat (1) huruf a UU 20/2021"]
    assert r_idx_h["provision_check"]["provision_exists"] is True
    assert r_idx_h["provision_check"]["suggested_citation"] == "Pasal 6 ayat (1) huruf a UU No. 20 Tahun 2021"
    assert all("inline prose only" not in n for n in r_idx_h["notes"])

    # Inline angka 2 -> suggested_citation truncates to Pasal 7 ayat (1) <LAW>
    r_inline_a = by_raw["Pasal 7 ayat (1) angka 2 UU 20/2021"]
    assert r_inline_a["provision_check"]["provision_exists"] is True
    assert r_inline_a["provision_check"]["suggested_citation"] == "Pasal 7 ayat (1) UU No. 20 Tahun 2021"
    assert any("inline prose only" in n for n in r_inline_a["notes"])

    # BAB-only emits explicit normalization_note and appends to notes
    r_bab = by_raw["BAB I UU 20/2021"]
    exp_bab_note = (
        "Chapter-level reference (BAB I) is not a verifiable Pasal provision; "
        "cite the statute canonical_citation or a specific Pasal."
    )
    assert r_bab["normalization_note"] == exp_bab_note
    assert exp_bab_note in r_bab["notes"]


# ---------------------------------------------------------------------------
# F5: search_court_decisions substantive-first ranking & amar_summary
# ---------------------------------------------------------------------------

def test_f5_search_court_decisions_substantive_ranking_and_amar_summary(v41_mirror: PasalFrozenMirror) -> None:
    res = v41_mirror.search_court_decisions(reviewed_law=50, limit=20)
    assert res["total"] == 25
    assert len(res["results"]) == 20
    assert res["has_more"] is True
    assert _wire_bytes(res) <= V2_MAX_JSON_BYTES
    assert res["amar_summary"] == {
        "dikabulkan_seluruh": 2,
        "dikabulkan_sebagian": 1,
        "inkonstitusional_bersyarat": 1,
        "konstitusional_bersyarat": 1,
        "ditolak": 9,          # 8 putusan + 1 ketetapan with amar='ditolak'
        "tidak_diterima": 10,
        "ketetapan": 1,
    }

    def _tier(item: dict[str, Any]) -> int:
        am = str(item.get("amar") or "").strip().lower()
        kd = str(item.get("decision_kind") or "putusan").strip().lower()
        if am == "dikabulkan_seluruh":
            return 0
        if am in ("dikabulkan_sebagian", "inkonstitusional_bersyarat", "konstitusional_bersyarat", "dikabulkan"):
            return 1
        if am == "ditolak" and kd == "putusan":
            return 2
        return 3

    tiers = [_tier(r) for r in res["results"]]
    assert tiers == sorted(tiers)
    assert [r["perkara_number"] for r in res["results"][:2]] == [
        "2/PUU-XX/2022",
        "1/PUU-XX/2022",
    ]
    assert [r["perkara_number"] for r in res["results"][2:5]] == [
        "4/PUU-XXI/2023",
        "5/PUU-XXI/2023",
        "3/PUU-XXI/2023",
    ]
    # Within ditolak putusan tier (indices 5..12), newest decided_at comes first
    ditolak_dates = [r["decided_at"] for r in res["results"][5:13]]
    assert ditolak_dates == sorted(ditolak_dates, reverse=True)
    # Ketetapan with amar='ditolak' belongs to tier 3 (after putusan ditolak)
    tier3_items = res["results"][13:]
    assert tier3_items[0]["perkara_number"] == "31/PUU-XXIII/2025"


# ---------------------------------------------------------------------------
# Wire surface budget check
# ---------------------------------------------------------------------------

def test_fastmcp_six_tool_surface_stays_within_9500_bytes(v41_mirror: PasalFrozenMirror) -> None:
    mcp = create_mcp_server(mirror=v41_mirror)

    async def _run() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            assert [t.name for t in tools] == [
                "resolve_law",
                "search_legal",
                "get_law_context",
                "read_law",
                "search_court_decisions",
                "verify_legal_citations",
            ]
            tools_payload = json.dumps(
                [t.model_dump() for t in tools], ensure_ascii=False, separators=(",", ":")
            )
            assert len((tools_payload + (mcp.instructions or "")).encode("utf-8")) <= 9500

    asyncio.run(_run())
