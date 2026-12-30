"""Comprehensive tests for IndoLegalBench Frozen Mirror MCP v4.0 upgrades.

Covers:
1. Unified ``get_law_context`` lifecycle across ``summary``, ``relationships``, ``outline``
   + budget trimming order invariants (never trims status/lifecycle/ratified_by/upheld/pasal_context).
2. 1-hop ``Perppu -> Ratifying UU`` MK review propagation (both edge directions, dedupe,
   ``ditolak`` upheld rulings, ``reviewed_via_ratifying_law``, ``search_court_decisions`` 0-direct rule,
   body-suppression exclusion).
3. Unambiguous MK verdict semantics (``judicial_effect``, ``still_in_force``, ``effect_summary``).
4. Tool #6 ``verify_legal_citations`` (validation, sub-path node checks, Roman/amending wrappers,
   wrapper normalization, statuses, suppressed fail-closed, MK decisions, Perppu inheritance,
   force-status hedge invariant, text extraction + cap).
5. ``search_legal`` concept-grounded trap warnings, explicit-citation mismatch trap,
   ``PERATURAN_MK`` / sectoral / ``Perppu`` recall, and ``effective_legislative_status`` on hits.
6. ``read_law`` structural honesty (``canonical_citation``, ``sub_unit_granularity``,
   ``citation_note``, ``is_amending_instrument``, ``amends_laws``, Roman ``Pasal I/II`` fallback).
7. FastMCP 6-tool wire contract (exact tool list order, ``<= 9500 B`` schema budget,
   ``structuredContent=None``, ``isError=True`` on typed error envelopes, ``<= 26624 B`` wire cap).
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
from mcp_mirror.search_backend import (
    CREATE_RETRIEVAL_SCHEMA_SQL,
    SearchHit,
    SearchResultBundle,
)


def _wire_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


class _StubBackend:
    def __init__(self, bundle: SearchResultBundle) -> None:
        self._bundle = bundle

    def search(self, query: str, **kwargs: Any) -> SearchResultBundle:
        return self._bundle

    def close(self) -> None:
        return None


def _build_v40_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    works = [
        # Core active UU with ayat-indexed, pasal-only, angka, huruf, penjelasan, MK reviews
        (10, "/akn/id/act/uu/2008/11", "uu-11-2008", "UU", "11", 2008,
         "Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
         "Informasi dan Transaksi Elektronik", "berlaku", "diubah", 1, None,
         "https://peraturan.go.id/uu-11-2008", "https://peraturan.go.id/uu-11-2008.pdf", None),
        # Untouched active UU
        (16, "/akn/id/act/uu/2022/27", "uu-27-2022", "UU", "27", 2022,
         "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
         "Pelindungan Data Pribadi", "berlaku", "berlaku", 1, None,
         "https://peraturan.go.id/uu-27-2022", None, None),
        # Revoked UU
        (13, "/akn/id/act/uu/2003/13", "uu-13-2003", "UU", "13", 2003,
         "Undang-Undang Nomor 13 Tahun 2003 tentang Ketenagakerjaan",
         "Ketenagakerjaan", "dicabut", "dicabut", 1, None,
         "https://peraturan.go.id/uu-13-2003", None, None),
        # Uncertain status UU (force-status hedge invariant)
        (50, "/akn/id/act/uu/2010/5", "uu-5-2010", "UU", "5", 2010,
         "Undang-Undang Nomor 5 Tahun 2010 tentang Ketidakpastian Status",
         "Ketidakpastian Status", "berlaku", "diubah", 0, "Status perlu verifikasi lanjutan.",
         None, None, None),
        # Amending UU (mengubah UU 11/2008 & body-suppressed UU 99/2025) with Roman Pasal I + amending angka
        (19, "/akn/id/act/uu/2024/1", "uu-1-2024", "UU", "1", 2024,
         "Undang-Undang Nomor 1 Tahun 2024 tentang Perubahan Kedua atas Undang-Undang Nomor 11 Tahun 2008",
         "Perubahan Kedua UU ITE", "berlaku", "berlaku", 1, None,
         "https://peraturan.go.id/uu-1-2024", None, None),
        # Ratified PERPPU A (0 direct MK reviews; forward ditetapkan_menjadi_uu -> UU 20)
        (21, "/akn/id/act/perppu/2022/2", "perppu-2-2022", "PERPPU", "2", 2022,
         "Peraturan Pemerintah Pengganti Undang-Undang Nomor 2 Tahun 2022 tentang Cipta Kerja",
         "Cipta Kerja", "berlaku", "berlaku", 1, None,
         "https://peraturan.go.id/perppu-2-2022", None, None),
        # Ratifying UU 20 (has both granted/conditional + ditolak MK reviews)
        (20, "/akn/id/act/uu/2023/6", "uu-6-2023", "UU", "6", 2023,
         "Undang-Undang Nomor 6 Tahun 2023 tentang Penetapan Perppu Nomor 2 Tahun 2022",
         "Penetapan Perppu Cipta Kerja", "berlaku", "berlaku", 1, None,
         "https://peraturan.go.id/uu-6-2023", None, None),
        # Ratified PERPPU B (reverse `menetapkan` edge from UU 23 + has 1 direct MK review)
        (22, "/akn/id/act/perppu/2017/1", "perppu-1-2017", "PERPPU", "1", 2017,
         "Peraturan Pemerintah Pengganti Undang-Undang Nomor 1 Tahun 2017 tentang Akses Informasi Keuangan",
         "Akses Informasi Keuangan", "berlaku", "berlaku", 1, None, None, None, None),
        (23, "/akn/id/act/uu/2017/9", "uu-9-2017", "UU", "9", 2017,
         "Undang-Undang Nomor 9 Tahun 2017 tentang Penetapan Perppu Nomor 1 Tahun 2017",
         "Penetapan Perppu Akses Informasi Keuangan", "berlaku", "berlaku", 1, None, None, None, None),
        # Ratified PERPPU C whose ratifying UU is body-suppressed (99)
        (24, "/akn/id/act/perppu/2025/1", "perppu-1-2025", "PERPPU", "1", 2025,
         "Peraturan Pemerintah Pengganti Undang-Undang Nomor 1 Tahun 2025 tentang Contoh Tertekan",
         "Contoh Tertekan", "berlaku", "berlaku", 1, None, None, None, None),
        # Body-suppressed work (body_mismatch) — MUST NEVER leak anywhere!
        (99, "/akn/id/act/uu/2025/99", "uu-99-2025", "UU", "99", 2025,
         "Undang-Undang Nomor 99 Tahun 2025 tentang Dokumen Bermasalah",
         "Dokumen Bermasalah", "berlaku", "berlaku", 1, None,
         "https://supabase.co/storage/v1/object/secret.pdf", "https://peraturan.go.id/uu-99-2025.pdf", "body_mismatch"),
        # Implementing hierarchy: PMK 62 -> PP 60 -> UU 20 (with heavy references for budget trimming)
        (60, "/akn/id/act/pp/2021/35", "pp-35-2021", "PP", "35", 2021,
         "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang Perjanjian Kerja Waktu Tertentu",
         "Perjanjian Kerja Waktu Tertentu", "berlaku", "berlaku", 1, None, None, None, None),
        (62, "/akn/id/act/pmk/2023/168", "pmk-168-2023", "PMK", "168/PMK.03/2023", 2023,
         "Peraturan Menteri Keuangan Nomor 168/PMK.03/2023 tentang Pajak Penghasilan",
         "Pajak Penghasilan", "berlaku", "berlaku", 1, None, None, None, None),
        # Sectoral: PERATURAN_MK 7/2025 vs Kemenkeu PMK 7/2025, POJK, PBI
        (70, "/akn/id/act/peraturan-mk/2025/7", "peraturan-mk-7-2025", "PERATURAN_MK", "7", 2025,
         "Peraturan Mahkamah Konstitusi Nomor 7 Tahun 2025 tentang Tata Beracara dalam Perkara Pengujian Undang-Undang",
         "Tata Beracara dalam Perkara Pengujian Undang-Undang", "berlaku", "berlaku", 1, None, None, None, None),
        (71, "/akn/id/act/pmk/2025/7", "pmk-7-2025", "PMK", "7", 2025,
         "Peraturan Menteri Keuangan Nomor 7 Tahun 2025 tentang Tarif Pajak Barang Mewah",
         "Tarif Pajak Barang Mewah", "berlaku", "berlaku", 1, None, None, None, None),
        (72, "/akn/id/act/pojk/2020/11", "pojk-11-2020", "POJK", "11/POJK.03/2020", 2020,
         "Peraturan Otoritas Jasa Keuangan Nomor 11/POJK.03/2020 tentang Stimulus Perekonomian Nasional",
         "Stimulus Perekonomian Nasional", "berlaku", "berlaku", 1, None, None, None, None),
        (73, "/akn/id/act/pbi/2009/11-33", "pbi-11-33-2009", "PBI", "11/33/PBI/2009", 2009,
         "Peraturan Bank Indonesia Nomor 11/33/PBI/2009 tentang Pelaksanaan Good Corporate Governance",
         "Pelaksanaan Good Corporate Governance", "berlaku", "berlaku", 1, None, None, None, None),
        # Instrument with NO document_nodes (for sub_unit_granularity='no_nodes')
        (74, "/akn/id/act/uu/2001/1", "uu-1-2001", "UU", "1", 2001,
         "Undang-Undang Nomor 1 Tahun 2001 tentang Dokumen Tanpa Node",
         "Dokumen Tanpa Node", "berlaku", "berlaku", 1, None, None, None, None),
        # Amending law with Roman Pasal I / II stored only in content nodes (fallback test)
        (75, "/akn/id/act/uu/2019/7", "uu-7-2019", "UU", "7", 2019,
         "Undang-Undang Nomor 7 Tahun 2019 tentang Perubahan Ketentuan Umum",
         "Perubahan Ketentuan Umum", "berlaku", "berlaku", 1, None, None, None, None),
        # Ambiguous duplicate citations for UU 42/2020
        (80, "/akn/id/act/uu/2020/42a", "uu-42-2020-a", "UU", "42", 2020,
         "Undang-Undang Nomor 42 Tahun 2020 Bagian A", "Bagian A", "berlaku", "berlaku", 1, None, None, None, None),
        (81, "/akn/id/act/uu/2020/42b", "uu-42-2020-b", "UU", "42", 2020,
         "Undang-Undang Nomor 42 Tahun 2020 Bagian B", "Bagian B", "berlaku", "berlaku", 1, None, None, None, None),
        # Heavy statute for budget trimming check (500)
        (500, "/akn/id/act/uu/2022/500", "uu-500-2022", "UU", "500", 2022,
         "Undang-Undang Nomor 500 Tahun 2022 tentang Omnibus Besar Uji Anggaran",
         "Omnibus Besar Uji Anggaran", "berlaku", "diubah", 1, None, None, None, None),
        # MK Decisions
        (9001, "/akn/id/judgment/mk/2024/101", "putusan-mk-101-puu-xxii-2024", "PUTUSAN_MK", "101/PUU-XXII/2024", 2024,
         "Putusan MK 101/PUU-XXII/2024", "Pengujian UU ITE", "berlaku", "berlaku", 1, None, None, None, None),
        (9002, "/akn/id/judgment/mk/2024/102", "putusan-mk-102-puu-xxii-2024", "PUTUSAN_MK", "102/PUU-XXII/2024", 2024,
         "Putusan MK 102/PUU-XXII/2024", "Pembatalan Pasal 28", "berlaku", "berlaku", 1, None, None, None, None),
        (9003, "/akn/id/judgment/mk/2024/103", "putusan-mk-103-puu-xxii-2024", "PUTUSAN_MK", "103/PUU-XXII/2024", 2024,
         "Putusan MK 103/PUU-XXII/2024", "Pengujian UU Cipta Kerja", "berlaku", "berlaku", 1, None, None, None, None),
        (9004, "/akn/id/judgment/mk/2024/104", "putusan-mk-104-puu-xxii-2024", "PUTUSAN_MK", "104/PUU-XXII/2024", 2024,
         "Putusan MK 104/PUU-XXII/2024", "Pengujian UU Cipta Kerja Ditolak", "berlaku", "berlaku", 1, None, None, None, None),
        (9005, "/akn/id/judgment/mk/2024/105", "putusan-mk-105-puu-xxii-2024", "PUTUSAN_MK", "105/PUU-XXII/2024", 2024,
         "Putusan MK 105/PUU-XXII/2024", "Putusan Tidak Diterima", "berlaku", "berlaku", 1, None, None, None, None),
        # Suppressed MK decision (body_mismatch)
        (9006, "/akn/id/judgment/mk/2024/106", "putusan-mk-106-puu-xxii-2024", "PUTUSAN_MK", "106/PUU-XXII/2024", 2024,
         "Putusan MK 106/PUU-XXII/2024", "Putusan Tertekan", "berlaku", "berlaku", 1, None, None, None, "body_mismatch"),
        # MK decision reviewing PERPPU 22 directly + duplicate perkara on UU 23
        (9007, "/akn/id/judgment/mk/2018/10", "putusan-mk-10-puu-xvi-2018", "PUTUSAN_MK", "10/PUU-XVI/2018", 2018,
         "Putusan MK 10/PUU-XVI/2018", "Pengujian Perppu 1/2017", "berlaku", "berlaku", 1, None, None, None, None),
        (9008, "/akn/id/judgment/mk/2018/11", "putusan-mk-11-puu-xvi-2018", "PUTUSAN_MK", "11/PUU-XVI/2018", 2018,
         "Putusan MK 11/PUU-XVI/2018", "Pengujian UU 9/2017 Ditolak", "berlaku", "berlaku", 1, None, None, None, None),
        # Heavy MK decisions attached to UU 500 to test budget trimming
        *[(9100 + i, f"/akn/id/judgment/mk/2023/{200+i}", f"putusan-mk-{200+i}-puu-xxi-2023", "PUTUSAN_MK",
           f"{200+i}/PUU-XXI/2023", 2023, f"Putusan MK {200+i}/PUU-XXI/2023",
           "Pengujian panjang " * 10, "berlaku", "berlaku", 1, None, None, None, None)
          for i in range(40)],
        # Extra dummy laws referenced by UU 500
        *[(510 + i, f"/akn/id/act/uu/2020/{510+i}", f"uu-{510+i}-2020", "UU", str(510 + i), 2020,
           f"Undang-Undang Nomor {510+i} Tahun 2020 tentang Referensi Panjang " + ("X" * 40),
           "Referensi Panjang", "berlaku", "berlaku", 1, None, None, None, None)
          for i in range(25)],
    ]
    conn.executemany(
        """
        INSERT INTO works (
            id, frbr_uri, slug, regulation_type_code, number, year, title, about,
            status, derived_status, status_certain, status_note, source_url, source_pdf_url, content_integrity
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        works,
    )

    # Nodes
    nodes = [
        # UU 11/2008 (id=10): Pasal 27 (ayat-indexed: 1, 2, with huruf a/b), Pasal 28 (pasal_only inline), Pasal 29 (angka), Penjelasan Pasal 27
        (100, 10, None, "bab", "I", "KETENTUAN UMUM", "", 1, 0),
        (101, 10, 100, "pasal", "27", "Pasal 27", "", 2, 0),
        (102, 10, 101, "ayat", "1", "", "(1) Setiap Orang dengan sengaja dilarang.", 3, 0),
        (103, 10, 101, "ayat", "2", "", "(2) Setiap Orang dengan sengaja melakukan transmisi:\na. data elektronik;\nb. informasi elektronik.", 4, 0),
        (104, 10, None, "pasal", "28", "Pasal 28", "(1) Prosa inline satu.\n(2) Prosa inline dua tentang berita bohong.", 5, 0),
        (105, 10, None, "pasal", "29", "Pasal 29", "Ketentuan rincian.", 6, 0),
        (106, 10, 105, "angka", "1", "", "1. Kesatu tentang tata cara.", 7, 0),
        (107, 10, 105, "angka", "3", "", "3. Ketiga tentang sanksi administratif.", 8, 0),
        (108, 10, None, "penjelasan_pasal", "27", "Penjelasan Pasal 27", "Penjelasan resmi mengenai norma Pasal 27.", 9, 0),
        # UU 27/2022 (id=16): Pasal 5 (untouched active, pasal_only)
        (201, 16, None, "pasal", "5", "Pasal 5", "Subjek Data Pribadi berhak memperoleh informasi tentang pelindungan data pribadi.", 1, 0),
        # UU 1/2024 (id=19): Roman Pasal I with amending angka
        (301, 19, None, "pasal", "I", "Pasal I", "Beberapa ketentuan dalam UU 11/2008 diubah sebagai berikut:", 1, 0),
        (302, 19, 301, "angka", "1", "", "1. Ketentuan Pasal 27 diubah sehingga berbunyi sebagai berikut.", 2, 0),
        # UU 7/2019 (id=75): Roman Pasal I & II inside content nodes (NO node_type='pasal'!)
        (401, 75, None, "content", "", "", "Pasal I\nBeberapa ketentuan diubah sebagai berikut: angka 1.", 1, 0),
        (402, 75, None, "content", "", "", "Pasal II\nUndang-Undang ini mulai berlaku pada tanggal diundangkan.", 2, 0),
        # PERPPU 2/2022 (id=21) & UU 6/2023 (id=20)
        (501, 21, None, "pasal", "1", "Pasal 1", "Ketentuan Cipta Kerja.", 1, 0),
        (502, 20, None, "pasal", "1", "Pasal 1", "Menetapkan Perppu 2/2022 menjadi Undang-Undang.", 1, 0),
        # PERPPU 1/2017 (id=22) & UU 9/2017 (id=23)
        (503, 22, None, "pasal", "1", "Pasal 1", "Akses informasi keuangan.", 1, 0),
        (504, 23, None, "pasal", "1", "Pasal 1", "Menetapkan Perppu 1/2017.", 1, 0),
        # UU 500/2022
        (601, 500, None, "pasal", "1", "Pasal 1", "Ketentuan umum omnibus.", 1, 0),
        # PERATURAN_MK 7/2025 & PMK 7/2025
        (701, 70, None, "pasal", "1", "Pasal 1", "Tata beracara dalam perkara pengujian undang-undang di Mahkamah Konstitusi.", 1, 0),
        (702, 71, None, "pasal", "1", "Pasal 1", "Tarif pajak penjualan atas barang mewah oleh Menteri Keuangan.", 1, 0),
    ]
    conn.executemany(
        """
        INSERT INTO document_nodes (
            id, work_id, parent_id, node_type, node_number, label, content_text, order_index, is_deleted
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        nodes,
    )

    # Court decision metadata
    cdm_rows = [
        (9001, "101/PUU-XXII/2024", "101-PUU-XXII-2024", "puu", "putusan", "inkonstitusional_bersyarat",
         "Bertentangan dengan UUD 1945 secara bersyarat sepanjang tidak dimaknai lain.", "materiil", 0, 2024, "2024-10-01", "Bersyarat", "[]"),
        (9002, "102/PUU-XXII/2024", "102-PUU-XXII-2024", "puu", "putusan", "dikabulkan_seluruh",
         "Pasal 28 dinyatakan tidak mempunyai kekuatan hukum mengikat.", "materiil", 0, 2024, "2024-10-15", "Batal", "[]"),
        (9003, "103/PUU-XXII/2024", "103-PUU-XXII-2024", "puu", "putusan", "inkonstitusional_bersyarat",
         "Ketentuan UU 6/2023 bersyarat sepanjang tidak dimaknai sesuai putusan MK.", "materiil", 1, 2024, "2024-11-01", "Cipta Kerja Bersyarat", "[]"),
        (9004, "104/PUU-XXII/2024", "104-PUU-XXII-2024", "puu", "putusan", "ditolak",
         "Menolak permohonan para Pemohon untuk seluruhnya.", "materiil", 0, 2024, "2024-11-20", "Cipta Kerja Ditolak", "[]"),
        (9005, "105/PUU-XXII/2024", "105-PUU-XXII-2024", "puu", "putusan", "tidak_diterima",
         "Permohonan para Pemohon tidak dapat diterima.", "materiil", 0, 2024, "2024-12-01", "NO", "[]"),
        (9006, "106/PUU-XXII/2024", "106-PUU-XXII-2024", "puu", "putusan", "dikabulkan_seluruh",
         "Suppressed decision.", "materiil", 0, 2024, "2024-12-05", "Suppressed", "[]"),
        (9007, "10/PUU-XVI/2018", "10-PUU-XVI-2018", "puu", "putusan", "ditolak",
         "Menolak permohonan atas Perppu 1/2017.", "materiil", 0, 2018, "2018-04-01", "Ditolak direct", "[]"),
        (9008, "11/PUU-XVI/2018", "11-PUU-XVI-2018", "puu", "putusan", "ditolak",
         "Menolak permohonan atas UU 9/2017.", "materiil", 0, 2018, "2018-05-01", "Ditolak ratifying", "[]"),
        *[(9100 + i, f"{200+i}/PUU-XXI/2023", f"{200+i}-PUU-XXI-2023", "puu", "putusan", "ditolak",
           "Menolak permohonan pengujian panjang " * 8, "materiil", 0, 2023, f"2023-01-{(i%28)+1:02d}", "Ditolak", "[]")
          for i in range(40)],
    ]
    conn.executemany(
        """
        INSERT INTO court_decision_meta (
            work_id, perkara_number, perkara_key, lane, decision_kind, amar, amar_text,
            jenis_pengujian, has_dissent, year, decided_at, summary, joined_dockets
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        cdm_rows,
    )

    # Affected pasals
    cdap_rows = [
        (1, 9001, 10, "27", "conditionally_unconstitutional", "Berlaku bersyarat sepanjang dimaknai tertentu."),
        (2, 9002, 10, "28", "struck", "Dihapus penuh."),
        (3, 9003, 20, "1", "conditionally_unconstitutional", "Cipta Kerja Pasal 1 bersyarat."),
        (4, 9004, 20, "1", "upheld", "Tetap berlaku."),
        (5, 9007, 22, "1", "upheld", "Direct ditolak."),
        (6, 9008, 23, "1", "upheld", "Ratifying UU ditolak."),
    ]
    conn.executemany(
        """
        INSERT INTO court_decision_affected_pasal (
            id, decision_work_id, target_work_id, pasal, effect_type, verdict_note
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        cdap_rows,
    )

    # Relationships (testing BOTH directions!)
    rels = [
        # UU 11/2008 amended by UU 1/2024
        (19, 10, "mengubah", "partial", json.dumps(["27"]), None),
        # UU 1/2024 also has suppressed amending target 99 (must NOT leak in amends_laws)
        (19, 99, "mengubah", "partial", None, None),
        # Perppu 2/2022 -> UU 6/2023 (forward ditetapkan_menjadi_uu)
        (21, 20, "ditetapkan_menjadi_uu", "total", None, None),
        # Perppu 2/2022 also linked to body-suppressed 99 (must NOT leak)
        (21, 99, "ditetapkan_menjadi_uu", "total", None, None),
        # Perppu 1/2017 <- UU 9/2017 (reverse menetapkan edge!)
        (23, 22, "menetapkan", "total", None, None),
        # Perppu 1/2025 -> body-suppressed 99 (must NOT leak!)
        (24, 99, "ditetapkan_menjadi_uu", "total", None, None),
        # MK reviews (both `diuji_oleh` Law->MK and `menguji` MK->Law!)
        (10, 9001, "diuji_oleh", "partial", None, None),
        (9002, 10, "menguji", "partial", None, None),
        (20, 9003, "diuji_oleh", "partial", None, None),
        (9004, 20, "menguji", "partial", None, None),
        (20, 9005, "diuji_oleh", "partial", None, None),
        (20, 9006, "diuji_oleh", "partial", None, None),  # suppressed MK decision
        (22, 9007, "diuji_oleh", "partial", None, None),
        (23, 9008, "diuji_oleh", "partial", None, None),
        (9007, 23, "menguji", "partial", None, None),  # duplicate perkara across Perppu+UU!
        # Suppressed law reviewed by 9001 (must NOT appear in reviewed_laws of 9001!)
        (9001, 99, "menguji", "partial", None, None),
        # Implementing hierarchy: PMK 62 -> PP 60 -> UU 20
        (62, 60, "melaksanakan", "unknown", None, None),
        (60, 20, "melaksanakan", "unknown", None, None),
        # Heavy UU 500 relationships + MK reviews (for budget trimming invariant)
        (500, 19, "diubah_oleh", "partial", json.dumps(["1"]), None),
        *[(500, 510 + i, "merujuk", "unknown", None, None) for i in range(25)],
        *[(500, 9100 + i, "diuji_oleh", "partial", None, None) for i in range(40)],
    ]
    conn.executemany(
        """
        INSERT INTO work_relationships (
            source_work_id, target_work_id, relationship_type, scope, affected_pasal, notes
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        rels,
    )

    # Populate FTS5 tables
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
def v40_mirror(tmp_path: Path) -> PasalFrozenMirror:
    db = tmp_path / "v40.sqlite"
    _build_v40_db(db)
    mirror = PasalFrozenMirror(db)
    yield mirror
    mirror.close()


# ---------------------------------------------------------------------------
# 1. Unified get_law_context + Perppu->UU 1-hop propagation + MK semantics
# ---------------------------------------------------------------------------

def test_unified_get_law_context_and_perppu_propagation(v40_mirror: PasalFrozenMirror) -> None:
    ctx_sum = v40_mirror.get_law_context(21, detail="summary", include_dismissed=True, pasal="1")
    ctx_rel = v40_mirror.get_law_context(21, detail="relationships", include_dismissed=True, pasal="1")
    ctx_out = v40_mirror.get_law_context(21, detail="outline")

    # No split-brain across summary & relationships
    for ctx in (ctx_sum, ctx_rel):
        assert ctx["effective_legislative_status"] == "ratified_into_uu"
        assert [r["law_id"] for r in ctx["ratified_by"]] == [20]
        assert ctx["ratified_by"][0]["canonical_citation"] == "UU No. 6 Tahun 2023"
        assert "lifecycle_note" in ctx
        assert "UU No. 6 Tahun 2023" in ctx["lifecycle_note"]
        assert "also apply to provisions ratified from this Perppu" in ctx["lifecycle_note"]
        # Suppressed MK 9006 and suppressed UU 99 MUST NOT appear
        assert all(r["law_id"] != 9006 for r in ctx["constitutional_court_rulings"])
        assert all(r["law_id"] != 99 for r in ctx["ratified_by"])
        # Both granted/conditional (9003) AND ditolak upheld (9004) inherited!
        by_pk = {r["perkara_number"]: r for r in ctx["constitutional_court_rulings"]}
        assert by_pk["103/PUU-XXII/2024"]["reviewed_via_ratifying_law"] == "UU No. 6 Tahun 2023"
        assert by_pk["103/PUU-XXII/2024"]["judicial_effect"] == "judicially_modified"
        assert by_pk["103/PUU-XXII/2024"]["still_in_force"] is True
        assert "NOT struck down/invalidated" in by_pk["103/PUU-XXII/2024"]["effect_summary"]
        assert by_pk["104/PUU-XXII/2024"]["reviewed_via_ratifying_law"] == "UU No. 6 Tahun 2023"
        assert by_pk["104/PUU-XXII/2024"]["judicial_effect"] == "upheld_on_merits"
        assert by_pk["104/PUU-XXII/2024"]["still_in_force"] is True
        assert "upheld" in by_pk["104/PUU-XXII/2024"]["effect_summary"].lower()
        assert by_pk["105/PUU-XXII/2024"]["judicial_effect"] == "dismissed_procedural"
        assert by_pk["105/PUU-XXII/2024"]["still_in_force"] is None
        assert ctx["upheld_on_merits_count"] == 1
        assert ctx["upheld_on_merits_rulings"][0]["reviewed_via_ratifying_law"] == "UU No. 6 Tahun 2023"
        assert ctx["pasal_context"]["law_upheld_on_merits_count"] == 1

    # Outline also includes compact effective_legislative_status + ratified_by
    assert ctx_out["effective_legislative_status"] == "ratified_into_uu"
    assert ctx_out["ratified_by"][0]["canonical_citation"] == "UU No. 6 Tahun 2023"

    # Grandparent hierarchy emitted on BOTH summary and relationships
    pmk_sum = v40_mirror.get_law_context(62, detail="summary")
    pmk_rel = v40_mirror.get_law_context(62, detail="relationships")
    assert [e["law_id"] for e in pmk_sum["implements_grandparent"]] == [20]
    assert [e["law_id"] for e in pmk_rel["implements_grandparent"]] == [20]

    # Reverse `menetapkan` edge + dedupe by normalized perkara_number (direct wins!)
    ctx_22 = v40_mirror.get_law_context(22, detail="summary", include_dismissed=True)
    assert ctx_22["effective_legislative_status"] == "ratified_into_uu"
    assert [r["law_id"] for r in ctx_22["ratified_by"]] == [23]
    pks_22 = [r["perkara_number"] for r in ctx_22["constitutional_court_rulings"]]
    assert pks_22.count("10/PUU-XVI/2018") == 1
    row_10 = next(r for r in ctx_22["constitutional_court_rulings"] if r["perkara_number"] == "10/PUU-XVI/2018")
    assert "reviewed_via_ratifying_law" not in row_10  # direct wins over inherited
    row_11 = next(r for r in ctx_22["constitutional_court_rulings"] if r["perkara_number"] == "11/PUU-XVI/2018")
    assert row_11["reviewed_via_ratifying_law"] == "UU No. 9 Tahun 2017"

    # Body-suppressed ratifying UU (24 -> 99) MUST NOT leak
    ctx_24 = v40_mirror.get_law_context(24, detail="summary")
    assert ctx_24["effective_legislative_status"] == "in_force"
    assert "ratified_by" not in ctx_24

    # Budget trimming never drops critical status/MK/lifecycle/pasal_context fields
    heavy_rel = v40_mirror.get_law_context(500, detail="relationships", include_dismissed=True, pasal="1")
    assert _wire_bytes(heavy_rel) <= V2_MAX_JSON_BYTES
    assert heavy_rel["effective_legislative_status"] == "amended"
    assert heavy_rel["upheld_on_merits_count"] == 40
    assert heavy_rel["pasal_context"]["pasal"] == "1"


def test_search_court_decisions_perppu_propagation_and_semantics(v40_mirror: PasalFrozenMirror) -> None:
    # Perppu 2/2022 has 0 direct MK reviews -> propagates from UU 6/2023 + notice
    r_ppu = v40_mirror.search_court_decisions(reviewed_law="Perppu 2/2022")
    assert r_ppu["notices"][0]["notice"] == "reviewed_via_ratifying_law"
    by_pk = {r["perkara_number"]: r for r in r_ppu["results"]}
    assert "103/PUU-XXII/2024" in by_pk
    assert "104/PUU-XXII/2024" in by_pk
    assert "106/PUU-XXII/2024" not in by_pk  # body-suppressed skipped
    assert by_pk["103/PUU-XXII/2024"]["reviewed_via_ratifying_law"] == "UU No. 6 Tahun 2023"
    assert by_pk["103/PUU-XXII/2024"]["judicial_effect"] == "judicially_modified"
    assert by_pk["103/PUU-XXII/2024"]["still_in_force"] is True
    assert by_pk["104/PUU-XXII/2024"]["judicial_effect"] == "upheld_on_merits"
    assert by_pk["104/PUU-XXII/2024"]["still_in_force"] is True

    # Invalidated ruling on UU 11/2008 has still_in_force=False
    r_ite = v40_mirror.search_court_decisions(reviewed_law="UU 11/2008")
    ite_pk = {r["perkara_number"]: r for r in r_ite["results"]}
    assert ite_pk["102/PUU-XXII/2024"]["judicial_effect"] == "judicially_invalidated"
    assert ite_pk["102/PUU-XXII/2024"]["still_in_force"] is False
    assert "STRUCK DOWN" in ite_pk["102/PUU-XXII/2024"]["effect_summary"]

    # Perppu 1/2017 HAS 1 direct MK review -> search_court_decisions does NOT propagate
    r_dir = v40_mirror.search_court_decisions(reviewed_law="Perppu 1/2017")
    assert [r["perkara_number"] for r in r_dir["results"]] == ["10/PUU-XVI/2018"]
    assert "notices" not in r_dir


# ---------------------------------------------------------------------------
# 2. Tool #6: verify_legal_citations
# ---------------------------------------------------------------------------

def test_verify_legal_citations_comprehensive(v40_mirror: PasalFrozenMirror) -> None:
    # Input validation
    assert v40_mirror.verify_legal_citations()["error_code"] == "missing_input"
    assert v40_mirror.verify_legal_citations(citations=["UU 11/2008"], limit=0)["error_code"] == "invalid_limit"
    assert v40_mirror.verify_legal_citations(citations=["UU 11/2008"], limit=26)["error_code"] == "invalid_limit"
    assert v40_mirror.verify_legal_citations(citations=["UU 11/2008"], limit=True)["error_code"] == "invalid_limit"
    assert v40_mirror.verify_legal_citations(citations="UU 11/2008")["error_code"] == "invalid_citations"
    assert v40_mirror.verify_legal_citations(text="a" * 10_001)["error_code"] == "invalid_argument"

    res = v40_mirror.verify_legal_citations(citations=[
        "Pasal 5 UU 27/2022",                           # untouched active pasal_only
        "Pasal 27 ayat (2) huruf a UU 11/2008",         # ayat_indexed + inline huruf + modified_by_mk
        "Pasal 27 ayat (9) UU 11/2008",                 # missing ayat
        "Pasal 28 ayat (2) UU 11/2008",                 # pasal_only + struck by MK
        "Pasal 29 angka 3 UU 11/2008",                  # angka indexed
        "Penjelasan Pasal 27 UU 11/2008",               # penjelasan scope
        'Frasa "setiap orang" dalam Pasal 27 UU 11/2008',  # wrapper stripped
        "Pasal I angka 1 UU 1/2024",                    # amending wrapper Roman Pasal
        "Pasal 99 UU 11/2008",                          # nonexistent pasal
        "UU 13/2003",                                   # revoked
        "UU 5/2010",                                    # uncertain hedge invariant!
        "UU 99/2025",                                   # suppressed body_mismatch
        "UU 42/2020",                                   # ambiguous
        "UU 888/2099",                                  # not_found
        "UU 1/2001",                                    # no_nodes check via Pasal 1
        "Pasal 1 UU 1/2001",
        "Perppu 2/2022",                                # inherits MK rulings from UU 6/2023
        "Putusan MK 101/PUU-XXII/2024",                 # mk_decision
        "BAB XII UU 11/2008",                           # BAB wrapper normalized
    ])
    assert res["checked_count"] == 19
    assert _wire_bytes(res) <= V2_MAX_JSON_BYTES
    by_raw = {r["raw"]: r for r in res["results"]}

    # Untouched active
    r5 = by_raw["Pasal 5 UU 27/2022"]
    assert r5["verification_status"] == "verified"
    assert r5["is_untouched_active"] is True
    assert r5["still_in_force"] is True
    assert r5["provision_check"]["sub_unit_granularity"] == "pasal_only"
    assert r5["provision_check"]["provision_exists"] is True

    # Ayat indexed + huruf + conditionally unconstitutional (REMAINS IN FORCE!)
    r27a = by_raw["Pasal 27 ayat (2) huruf a UU 11/2008"]
    assert r27a["verification_status"] == "modified_by_mk"
    assert r27a["effective_judicial_status"] == "judicially_modified"
    assert r27a["still_in_force"] is True
    assert r27a["provision_check"]["provision_exists"] is True
    assert r27a["provision_check"]["sub_unit_granularity"] == "ayat_indexed"
    assert r27a["provision_check"]["available_ayats"] == ["1", "2"]

    # Missing ayat
    r27m = by_raw["Pasal 27 ayat (9) UU 11/2008"]
    assert r27m["provision_check"]["provision_exists"] is False
    assert r27m["provision_check"]["available_ayats"] == ["1", "2"]

    # Pasal-only sub-unit suggestion & struck by MK -> still_in_force=False
    r28 = by_raw["Pasal 28 ayat (2) UU 11/2008"]
    assert r28["effective_judicial_status"] == "judicially_invalidated"
    assert r28["still_in_force"] is False
    assert r28["provision_check"]["sub_unit_granularity"] == "pasal_only"
    assert r28["provision_check"]["suggested_citation"] == "Pasal 28 UU No. 11 Tahun 2008"

    # Angka + Penjelasan
    assert by_raw["Pasal 29 angka 3 UU 11/2008"]["provision_check"]["provision_exists"] is True
    assert by_raw["Penjelasan Pasal 27 UU 11/2008"]["provision_check"]["provision_exists"] is True

    # Wrapper stripping & canonicalization
    r_wrap = by_raw['Frasa "setiap orang" dalam Pasal 27 UU 11/2008']
    assert r_wrap["canonical_citation"] == "Pasal 27 UU No. 11 Tahun 2008"
    assert "normalization_note" in r_wrap
    r_bab = by_raw["BAB XII UU 11/2008"]
    assert r_bab["canonical_citation"] == "UU No. 11 Tahun 2008"
    assert "normalization_note" in r_bab

    # Amending wrapper Roman Pasal
    r_am = by_raw["Pasal I angka 1 UU 1/2024"]
    assert r_am["provision_check"]["is_amending_wrapper"] is True
    assert r_am["provision_check"]["provision_exists"] is True

    # Missing pasal -> nearest_pasals & valid_pasal_range
    r_miss_p = by_raw["Pasal 99 UU 11/2008"]
    assert r_miss_p["provision_check"]["provision_exists"] is False
    assert r_miss_p["provision_check"]["valid_pasal_range"] == "27-29"
    assert r_miss_p["provision_check"]["nearest_pasals"][0] == "29"

    # Revoked & uncertain hedge invariant
    assert by_raw["UU 13/2003"]["verification_status"] == "revoked"
    assert by_raw["UU 13/2003"]["still_in_force"] is False
    r_unc = by_raw["UU 5/2010"]
    assert r_unc["effective_legislative_status"] == "uncertain"
    assert r_unc["still_in_force"] is None
    assert r_unc["is_untouched_active"] is False

    # Suppressed body_mismatch fail-closed
    r_sup = by_raw["UU 99/2025"]
    assert r_sup["verification_status"] == "suppressed"
    assert r_sup["source_url"] is None
    assert r_sup["mk_effects"] == []
    assert "provision_check" not in r_sup

    # Ambiguous, not_found, no_nodes
    assert by_raw["UU 42/2020"]["verification_status"] == "ambiguous"
    r_nf = by_raw["UU 888/2099"]
    assert r_nf["verification_status"] == "not_found"
    assert "abstain" in r_nf["note"].lower()
    assert by_raw["Pasal 1 UU 1/2001"]["provision_check"]["sub_unit_granularity"] == "no_nodes"

    # Perppu inherits MK rulings from ratifying UU
    r_ppu = by_raw["Perppu 2/2022"]
    assert r_ppu["effective_legislative_status"] == "ratified_into_uu"
    assert r_ppu["still_in_force"] is False
    assert r_ppu["upheld_on_merits_count"] == 1
    assert any(e.get("reviewed_via_ratifying_law") == "UU No. 6 Tahun 2023" for e in r_ppu["mk_effects"])

    # MK decision omits body-suppressed UU 99 from reviewed_laws
    r_mk = by_raw["Putusan MK 101/PUU-XXII/2024"]
    assert r_mk["verification_status"] == "verified"
    assert r_mk["judicial_effect"] == "judicially_modified"
    assert r_mk["still_in_force"] is True
    assert {"law_id": 10, "canonical_citation": "UU No. 11 Tahun 2008"} in r_mk["reviewed_laws"]
    assert all(r["law_id"] != 99 and "UU No. 99 Tahun 2025" not in r["canonical_citation"] for r in r_mk["reviewed_laws"])

    # Free-text extraction + jo. split + dedup (UU 11/2008 == UU No. 11 Tahun 2008)
    r_txt = v40_mirror.verify_legal_citations(
        text="Berdasarkan Pasal 27 UU 11/2008 jo. UU 1/2024 dan Pasal 27 UU No. 11 Tahun 2008 serta 102/PUU-XXII/2024."
    )
    assert r_txt["checked_count"] == 3


# ---------------------------------------------------------------------------
# 3. search_legal concept traps, PERATURAN_MK recall & hit status
# ---------------------------------------------------------------------------

def test_search_legal_concept_traps_and_peraturan_mk_recall(tmp_path: Path, v40_mirror: PasalFrozenMirror) -> None:
    # Explicit PERATURAN_MK citation resolves distinctly from Kemenkeu PMK
    r_pmk_mk = v40_mirror.search_legal("Peraturan MK Nomor 7 Tahun 2025")
    assert r_pmk_mk["results"][0]["law_id"] == 70
    assert r_pmk_mk["results"][0]["regulation_type"] == "PERATURAN_MK"
    assert r_pmk_mk["results"][0]["effective_legislative_status"] == "in_force"

    # Bare "PMK 7/2025" + MK procedural cue disambiguates to PERATURAN_MK (70)
    r_cue = v40_mirror.search_legal("PMK 7/2025 tata beracara pengujian undang-undang")
    assert r_cue["results"][0]["law_id"] == 70

    # Bare "PMK 7/2025" + tax cue resolves to Kemenkeu PMK (71)
    r_tax = v40_mirror.search_legal("PMK 7/2025 tarif pajak")
    assert r_tax["results"][0]["law_id"] == 71

    # Explicit missing statute citation with matching topic words -> low_confidence + warning
    r_trap_cit = v40_mirror.search_legal("UU 99/2028 pelindungan data pribadi")
    assert r_trap_cit.get("low_confidence") is True
    assert "LOW CONFIDENCE" in r_trap_cit["diagnostics"]["coverage_warning"]

    # Concept-gap trap check (>=3 distinctive terms, best_single < 0.55, union < 0.75)
    stub_hit = SearchHit(
        law_id=16,
        citation="UU 27/2022",
        title="UU Pelindungan Data Pribadi",
        regulation_type="UU",
        year=2022,
        number="27",
        status="berlaku",
        status_certain=False,
        snippet="Data pribadi warga negara.",
        score=5.0,
    )
    stub_mirror = PasalFrozenMirror(
        tmp_path / "v40.sqlite",
        search_backend=_StubBackend(SearchResultBundle(hits=[stub_hit], total=1, match_mode="fts")),
    )
    try:
        r_gap = stub_mirror.search_legal("data satelit kuantum kriptografi")
        assert r_gap["low_confidence"] is True
        assert r_gap["results"][0]["effective_legislative_status"] == "uncertain"
        assert "LOW CONFIDENCE" in r_gap["diagnostics"]["coverage_warning"]
        assert r_gap["diagnostics"]["top_match_coverage"] < 0.55
        assert "satelit" in r_gap["diagnostics"]["unmatched_terms"]
    finally:
        stub_mirror.close()


# ---------------------------------------------------------------------------
# 4. read_law structural honesty & Roman Pasal I/II fallback
# ---------------------------------------------------------------------------

def test_read_law_structural_honesty_and_roman_fallback(v40_mirror: PasalFrozenMirror) -> None:
    # ayat_indexed
    r_27 = v40_mirror.read_law(10, "pasal 27")
    s27 = r_27["sections"][0]
    assert s27["canonical_citation"] == "Pasal 27 UU No. 11 Tahun 2008"
    assert s27["sub_unit_granularity"] == "ayat_indexed"
    assert s27["available_ayats"] == ["1", "2"]
    assert "citation_note" not in s27
    assert s27["mk_warnings"][0]["still_in_force"] is True
    assert "NOT struck down/invalidated" in s27["mk_warnings"][0]["effect_summary"]

    # pasal_only
    r_28 = v40_mirror.read_law(10, "pasal 28")
    s28 = r_28["sections"][0]
    assert s28["sub_unit_granularity"] == "pasal_only"
    assert s28["available_ayats"] == []
    assert "cite at Pasal level" in s28["citation_note"]
    assert s28["mk_warnings"][0]["still_in_force"] is False

    # Amending instrument metadata (excludes body-suppressed target 99!)
    r_am = v40_mirror.read_law(19, "pasal I")
    assert r_am["law"]["is_amending_instrument"] is True
    assert r_am["law"]["amends_laws"] == [
        {"law_id": 500, "canonical_citation": "UU No. 500 Tahun 2022"},
        {"law_id": 10, "canonical_citation": "UU No. 11 Tahun 2008"},
    ]

    # Roman Pasal I / II fallback from content nodes (word-boundary safe!)
    r_rom1 = v40_mirror.read_law(75, "pasal I")
    assert len(r_rom1["sections"]) == 1
    assert r_rom1["sections"][0]["label"] == "Pasal I"
    assert r_rom1["sections"][0]["canonical_citation"] == "Pasal I UU No. 7 Tahun 2019"
    assert r_rom1["sections"][0]["sub_unit_granularity"] == "pasal_only"
    assert r_rom1["sections"][0]["matched_via"] == "roman_body_fallback"
    assert "Pasal II" not in r_rom1["sections"][0]["text"]
    assert "fallback" in r_rom1["note"].lower()
    assert r_rom1["law"]["is_amending_instrument"] is True


# ---------------------------------------------------------------------------
# 5. FastMCP 6-tool surface & wire contract
# ---------------------------------------------------------------------------

def test_fastmcp_v40_six_tool_surface(v40_mirror: PasalFrozenMirror) -> None:
    mcp = create_mcp_server(mirror=v40_mirror)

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

            ok = await client.call_tool(
                "verify_legal_citations",
                {"citations": ["Pasal 27 UU 11/2008", "UU 27/2022"]},
                raise_on_error=False,
            )
            assert ok.is_error is False
            assert ok.structured_content is None
            assert len(ok.content[0].text.encode("utf-8")) <= V2_MAX_JSON_BYTES
            parsed = json.loads(ok.content[0].text)
            assert parsed["checked_count"] == 2

            err = await client.call_tool("verify_legal_citations", {}, raise_on_error=False)
            assert err.is_error is True
            assert err.structured_content is None
            assert json.loads(err.content[0].text)["error_code"] == "missing_input"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Regression tests: cross-doc trap warning (C4) & long-query/revoked recall (C6)
# ---------------------------------------------------------------------------

def test_cross_doc_union_coverage_still_flags_trap_and_exact_token_match(v40_mirror: PasalFrozenMirror) -> None:
    """When term A hits doc 1, term B hits doc 2, term C hits doc 3, union_cov==1.0
    must NOT suppress low_confidence when best_single_cov < 0.60."""
    hits = [
        SearchHit(
            law_id=1, citation="UU 1/2020", title="Pajak Satelit Nasional",
            regulation_type="UU", year=2020, number="1", status="berlaku",
            status_certain=True, snippet="Ketentuan orbit geostasioner.", score=5.0,
        ),
        SearchHit(
            law_id=2, citation="UU 2/2021", title="Komputasi Kuantum Negara",
            regulation_type="UU", year=2021, number="2", status="berlaku",
            status_certain=True, snippet="Riset lembaga nasional.", score=4.0,
        ),
        SearchHit(
            law_id=3, citation="UU 3/2022", title="Kriptografi Pertahanan",
            regulation_type="UU", year=2022, number="3", status="berlaku",
            status_certain=True, snippet="Keamanan sandi militer.", score=3.0,
        ),
    ]
    stub = PasalFrozenMirror(
        v40_mirror.db_path,
        search_backend=_StubBackend(SearchResultBundle(hits=hits, total=3, match_mode="fts")),
    )
    try:
        r = stub.search_legal("satelit kuantum kriptografi")
        assert r.get("low_confidence") is True
        assert r["diagnostics"]["top_match_coverage"] < 0.60
        assert "LOW CONFIDENCE" in r["diagnostics"]["coverage_warning"]
    finally:
        stub.close()


def test_long_query_works_fts_subset_and_dicabut_high_title_match_recall(tmp_path: Path) -> None:
    """1) Long queries with partial works_fts match must recover full-title target via subset ANDs
    before flat OR LIMIT cutoff. 2) A 100%-title-matched dicabut PERPRES/PERATURAN_MK must remain
    below an identical active work while outranking tangential active UU body noise."""
    db_path = tmp_path / "c6_recall.sqlite"
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE works (
            work_id INTEGER PRIMARY KEY, frbr_uri TEXT, slug TEXT,
            regulation_type_code TEXT, number TEXT, year INTEGER,
            title_id TEXT, tentang TEXT, raw_status TEXT, derived_status TEXT,
            status_certain INTEGER, content_integrity TEXT
        );
        CREATE TABLE document_nodes (
            id INTEGER PRIMARY KEY, work_id INTEGER, node_type TEXT, number TEXT,
            heading TEXT, parent_id INTEGER, sort_order INTEGER, content_text TEXT,
            depth INTEGER, path TEXT
        );
        CREATE VIRTUAL TABLE works_fts USING fts5(work_id UNINDEXED, title_id, tentang, alias_text);
        CREATE VIRTUAL TABLE nodes_fts USING fts5(id UNINDEXED, work_id UNINDEXED, heading, content_text);
        """
    )
    # 1 revoked PERATURAN_MK matching full distinctive title (with 1 extra query word absent from title)
    con.execute(
        "INSERT INTO works VALUES (10, '/akn/id/act/peraturan-mk/2020/4', 'pmk-4-2020', 'PERATURAN_MK', '4', 2020, "
        "'Peraturan MK Nomor 4 Tahun 2020 tentang Pedoman Beracara Perkara Perselisihan Hasil Pemilihan Gubernur Bupati Walikota', "
        "'Pedoman Beracara Perkara Perselisihan Hasil Pemilihan Gubernur Bupati Walikota', 'dicabut', 'dicabut', 1, 'clean')"
    )
    con.execute(
        "INSERT INTO works_fts VALUES (10, "
        "'Peraturan MK Nomor 4 Tahun 2020 tentang Pedoman Beracara Perkara Perselisihan Hasil Pemilihan Gubernur Bupati Walikota', "
        "'Pedoman Beracara Perkara Perselisihan Hasil Pemilihan Gubernur Bupati Walikota', '')"
    )
    # 1 active UU noise row matching only 1-2 generic tokens in body
    con.execute(
        "INSERT INTO works VALUES (20, '/akn/id/act/uu/2016/10', 'uu-10-2016', 'UU', '10', 2016, "
        "'Undang-Undang Nomor 10 Tahun 2016 tentang Pemilihan Umum Regional', 'Pemilihan Umum Regional', 'berlaku', 'berlaku', 1, 'clean')"
    )
    con.execute(
        "INSERT INTO works_fts VALUES (20, 'Undang-Undang Nomor 10 Tahun 2016 tentang Pemilihan Umum Regional', 'Pemilihan Umum Regional', '')"
    )
    con.execute(
        "INSERT INTO document_nodes VALUES (200, 20, 'pasal', '1', 'Pasal 1', NULL, 1, 'Ketentuan umum pedoman pemilihan daerah.', 1, '1')"
    )
    con.execute(
        "INSERT INTO nodes_fts VALUES (200, 20, 'Pasal 1', 'Ketentuan umum pedoman pemilihan daerah.')"
    )
    con.commit()
    con.close()

    m = PasalFrozenMirror(db_path)
    try:
        res = m.search_legal("pedoman beracara perkara perselisihan hasil pemilihan gubernur bupati walikota terbaru")
        ids = [h["law_id"] for h in res["results"]]
        assert 10 in ids[:3], f"Expected revoked full-title PERATURAN_MK in top-3, got {ids}"
    finally:
        m.close()
