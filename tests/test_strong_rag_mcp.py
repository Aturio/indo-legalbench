"""Unit tests for the Strong Same-Corpus RAG MCP server & stripped DB builder."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sqlite3
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from mcp_mirror.search_backend import CREATE_RETRIEVAL_SCHEMA_SQL
from mcp_mirror.strong_rag_mcp import (
    SEARCH_IN_DOC_MAX_JSON_BYTES,
    WINDOW_HARD_MAX_CHARS,
    StrongSameCorpusRAGMirror,
    build_stripped_rag_db,
    create_mcp_server,
    format_citation,
)

FORBIDDEN_TABLES = frozenset(
    {
        "work_relationships",
        "consolidation_versions",
        "court_decision_meta",
        "court_decision_affected_pasal",
        "court_decision_citations",
        "work_status_reviews",
        "work_aliases",
        "works",
        "document_nodes",
        "document_appendices",
        "work_source_documents",
    }
)

FORBIDDEN_RAG_WORK_COLS = frozenset(
    {
        "derived_status",
        "raw_status",
        "status",
        "status_certain",
        "status_note",
        "status_reason",
        "frbr_uri",
    }
)


def _build_rich_source_db(db_path: Path, *, production_schema: bool = False) -> Path:
    """Create a realistic source DB with distracting rulings, preambles, >100 nodes,
    and rich graph/status/court-meta tables that MUST be physically stripped."""
    conn = sqlite3.connect(str(db_path))

    if not production_schema:
        conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS court_decision_citations (
                source_work_id INTEGER NOT NULL,
                target_work_id INTEGER NOT NULL,
                target_perkara_number TEXT NOT NULL,
                mention_count INTEGER NOT NULL,
                PRIMARY KEY (source_work_id, target_work_id)
            )
            """
        )
        works_sql = "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
        works_rows = [
            (
                3019,
                "/akn/id/act/uu/2008/11",
                "uu-11-2008",
                "UU",
                "11",
                2008,
                "Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
                "Informasi dan Transaksi Elektronik",
                "diubah",
                "diubah",
                1,
                "SECRET_STATUS_NOTE_ITE",
                "2008-04-21",
                "2008-04-21",
                "2008-04-21",
                "LN 2008/58",
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            (
                3999,
                "/akn/id/act/uu/2016/19",
                "uu-19-2016",
                "UU",
                "19",
                2016,
                "Undang-Undang Nomor 19 Tahun 2016 tentang Perubahan atas Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
                "Perubahan atas UU No. 11 Tahun 2008",
                "berlaku",
                "berlaku",
                1,
                None,
                "2016-11-25",
                "2016-11-25",
                "2016-11-25",
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            (
                12934,
                "/akn/id/act/pp/1989/1",
                "pp-1-1989",
                "PP",
                "1",
                1989,
                "Peraturan Pemerintah Nomor 1 Tahun 1989 tentang Penerjemahan dan/atau Perbanyakan Ciptaan untuk Kepentingan Pendidikan",
                "Penerjemahan dan/atau Perbanyakan Ciptaan",
                "dicabut",
                "dicabut",
                1,
                "SECRET_STATUS_NOTE_PP",
                "1989-01-14",
                "1989-01-14",
                "1989-01-14",
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            (
                12999,
                "/akn/id/act/pp/2020/56",
                "pp-56-2020",
                "PP",
                "56",
                2020,
                "Peraturan Pemerintah Nomor 56 Tahun 2020 tentang Pelaksanaan Hak Cipta Pendidikan",
                "Pelaksanaan Hak Cipta",
                "berlaku",
                "berlaku",
                1,
                None,
                "2020-10-01",
                "2020-10-01",
                "2020-10-01",
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            # 3 distracting Putusan MK rulings that heavily mention UU No. 11 Tahun 2008
            (
                500001,
                "/akn/id/judgment/mk/2009/2-puu-vii-2009",
                "mk-2-puu-vii-2009",
                "PUTUSAN_MK",
                "2-puu-vii-2009",
                2009,
                "Putusan MK Nomor 2/PUU-VII/2009 — Pengujian UU No. 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
                "Pengujian UU No. 11 Tahun 2008",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            (
                500002,
                "/akn/id/judgment/mk/2008/50-puu-vi-2008",
                "mk-50-puu-vi-2008",
                "PUTUSAN_MK",
                "50-puu-vi-2008",
                2008,
                "Putusan MK Nomor 50/PUU-VI/2008 — Pengujian UU No. 11 Tahun 2008 tentang ITE Pasal 27 ayat (3)",
                "Pengujian UU No. 11 Tahun 2008",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            (
                500003,
                "/akn/id/judgment/mk/2015/20-puu-xiv-2016",
                "mk-20-puu-xiv-2016",
                "PUTUSAN_MK",
                "20-puu-xiv-2016",
                2016,
                "Putusan MK Nomor 20/PUU-XIV/2016 — Pengujian Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
                "Pengujian UU 11/2008",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            # Target MK ruling stored with hyphenated number '62-puu-x-2012'
            (
                515272,
                "/akn/id/judgment/mk/2012/62-puu-x-2012",
                "mk-62-puu-x-2012",
                "PUTUSAN_MK",
                "62-puu-x-2012",
                2012,
                "Putusan MK Nomor 62/PUU-X/2012 — Pengujian Undang-Undang Nomor 25 Tahun 2002 tentang Pembentukan Provinsi Kepulauan Riau",
                "Pembentukan Provinsi Kepulauan Riau",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            # Distracting MK ruling same number & year, different lane
            (
                531875,
                "/akn/id/judgment/mk/2012/62-phpu.d-x-2012",
                "mk-62-phpu-d-x-2012",
                "PUTUSAN_MK",
                "62-phpu.d-x-2012",
                2012,
                "Putusan MK Nomor 62/PHPU.D-X/2012 — Perselisihan Hasil Pemilihan Umum Kota Cimahi",
                "PHPU Kota Cimahi",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            # Distracting MK ruling citing 62/PUU-X/2012 heavily in body & title
            (
                540000,
                "/akn/id/judgment/mk/2017/99-puu-xv-2017",
                "mk-99-puu-xv-2017",
                "PUTUSAN_MK",
                "99-puu-xv-2017",
                2017,
                "Putusan MK Nomor 99/PUU-XV/2017 — Pertimbangan terkait Putusan MK No. 62/PUU-X/2012",
                "Terkait Putusan MK 62/PUU-X/2012",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            # Target PMK 168/PMK.03/2023
            (
                700168,
                "/akn/id/act/pmk/2023/168-pmk-03-2023",
                "pmk-168-2023",
                "PMK",
                "168/PMK.03/2023",
                2023,
                "Peraturan Menteri Keuangan Nomor 168/PMK.03/2023 tentang Petunjuk Pelaksanaan Pemotongan Pajak atas Penghasilan Sehubungan dengan Pekerjaan",
                "Petunjuk Pelaksanaan Pemotongan Pajak PPh 21",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
            # Distracting newer PMK mentioning 168/PMK.03/2023
            (
                700200,
                "/akn/id/act/pmk/2024/200-pmk-03-2024",
                "pmk-200-2024",
                "PMK",
                "200/PMK.03/2024",
                2024,
                "Peraturan Menteri Keuangan Nomor 200/PMK.03/2024 tentang Evaluasi PMK 168/PMK.03/2023",
                "Evaluasi PMK 168/PMK.03/2023",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
        ]
        conn.executemany(works_sql, works_rows)

        # Populate graph/status/alias/court-meta tables that MUST be completely stripped
        conn.execute(
            "INSERT INTO work_relationships (id, source_work_id, target_work_id, relationship_type) VALUES (1, 3999, 3019, 'amends')"
        )
        conn.execute(
            "INSERT INTO work_aliases (id, work_id, alias, alias_normalized) VALUES (1, 3019, 'UU_SECRET_ALIAS_ITE', 'uu secret alias ite')"
        )
        conn.execute(
            "INSERT INTO work_status_reviews (id, work_id, status, note) VALUES (1, 3019, 'diubah', 'SECRET_REVIEW_NOTE')"
        )
        conn.execute(
            "INSERT INTO consolidation_versions (id, work_id, version_no, tree) VALUES (1, 3019, 1, '{}')"
        )
        conn.execute(
            "INSERT INTO court_decision_meta (work_id, perkara_number, perkara_key, lane, amar) VALUES (515272, '62/PUU-X/2012', '62-PUU-X-2012', 'puu', 'ditolak')"
        )
        conn.execute(
            "INSERT INTO court_decision_affected_pasal (id, decision_work_id, target_work_id, pasal, effect_type) VALUES (1, 500002, 3019, '27', 'conditional')"
        )
        conn.execute(
            "INSERT INTO court_decision_citations VALUES (540000, 515272, '62/PUU-X/2012', 9)"
        )

        def _ins_node(
            nid: int,
            wid: int,
            nt: str,
            num: str,
            head: str,
            body: str | None,
            sord: int,
            is_del: int = 0,
        ) -> None:
            conn.execute(
                "INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
                (nid, wid, None, nt, num, head, body, sord, is_del, f"{nt}:{num}"),
            )

        # Build >110 nodes inside UU 11/2008 (3019), mimicking live Pasal 27 with empty
        # pasal.content_text followed by ayat (1)..(4) children!
        next_id = 1000
        sord = 1
        _ins_node(next_id, 3019, "bab", "I", "KETENTUAN UMUM", "", sord)
        next_id += 1
        sord += 1
        for p in range(1, 27):
            _ins_node(next_id, 3019, "pasal", str(p), "", None, sord)
            next_id += 1
            sord += 1
            _ins_node(
                next_id,
                3019,
                "ayat",
                "1",
                "",
                f"Ketentuan umum informasi elektronik nomor butir {p} dalam transaksi elektronik.",
                sord,
            )
            next_id += 1
            sord += 1
            _ins_node(
                next_id,
                3019,
                "ayat",
                "2",
                "",
                f"Penyelenggara sistem elektronik wajib menjaga keamanan sistem bagian {p}.",
                sord,
            )
            next_id += 1
            sord += 1

        _ins_node(next_id, 3019, "bab", "VII", "PERBUATAN YANG DILARANG", "", sord)
        next_id += 1
        sord += 1
        pasal_27_id = next_id
        _ins_node(pasal_27_id, 3019, "pasal", "27", "", None, sord)
        next_id += 1
        sord += 1
        _ins_node(
            next_id,
            3019,
            "ayat",
            "1",
            "",
            "Setiap Orang dengan sengaja dan tanpa hak mendistribusikan muatan yang melanggar kesusilaan.",
            sord,
        )
        next_id += 1
        sord += 1
        _ins_node(
            next_id,
            3019,
            "ayat",
            "2",
            "",
            "Setiap Orang dengan sengaja dan tanpa hak mendistribusikan muatan perjudian.",
            sord,
        )
        next_id += 1
        sord += 1
        _ins_node(
            next_id,
            3019,
            "ayat",
            "3",
            "",
            "Setiap Orang dengan sengaja dan tanpa hak mendistribusikan informasi yang memiliki muatan penghinaan dan/atau pencemaran nama baik.",
            sord,
        )
        next_id += 1
        sord += 1
        _ins_node(
            next_id,
            3019,
            "ayat",
            "4",
            "",
            "Setiap Orang dengan sengaja dan tanpa hak mendistribusikan muatan pemerasan dan/atau pengancaman.",
            sord,
        )
        next_id += 1
        sord += 1

        for p in range(28, 45):
            _ins_node(next_id, 3019, "pasal", str(p), "", None, sord)
            next_id += 1
            sord += 1
            _ins_node(
                next_id,
                3019,
                "ayat",
                "1",
                "",
                f"Ketentuan lanjutan mengenai transaksi elektronik dan tanda tangan digital pasal {p}.",
                sord,
            )
            next_id += 1
            sord += 1

        # Explanation node for Pasal 27
        _ins_node(
            next_id,
            3019,
            "penjelasan_pasal",
            "27",
            "Penjelasan Pasal 27",
            "Ketentuan ayat (3) mengacu pada norma pencemaran nama baik dalam KUHP.",
            sord,
        )
        next_id += 1
        sord += 1
        # Soft-deleted node must NOT be copied into stripped DB
        _ins_node(
            next_id,
            3019,
            "pasal",
            "99",
            "Pasal 99",
            "DELETED_GHOST_TOKEN_MUST_NOT_APPEAR",
            sord,
            is_del=1,
        )
        next_id += 1

        # Distracting UU 19/2016 mentioning UU No. 11 Tahun 2008 heavily
        _ins_node(
            next_id,
            3999,
            "pasal",
            "I",
            "Pasal I",
            "Beberapa ketentuan dalam Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik diubah.",
            1,
        )
        next_id += 1

        # PP 1/1989 target + distracting PP 56/2020 whose preamble heavily cites PP No. 1 Tahun 1989
        _ins_node(
            next_id,
            12934,
            "pasal",
            "1",
            "Pasal 1",
            "Penerjemahan dan/atau perbanyakan ciptaan untuk kepentingan pendidikan, ilmu pengetahuan, penelitian dan pengembangan.",
            1,
        )
        next_id += 1
        _ins_node(
            next_id,
            12999,
            "preamble",
            "mengingat",
            "Mengingat",
            "Mengingat Peraturan Pemerintah Nomor 1 Tahun 1989 (PP No. 1 Tahun 1989) tentang Penerjemahan dan/atau Perbanyakan Ciptaan. PP No. 1 Tahun 1989 dicatat berulang kali: PP No. 1 Tahun 1989.",
            1,
        )
        next_id += 1

        # 3 distracting Putusan MK rulings citing UU No. 11 Tahun 2008 repeatedly
        for mk_wid in (500001, 500002, 500003):
            for j in range(5):
                _ins_node(
                    next_id,
                    mk_wid,
                    "pertimbangan",
                    str(j + 1),
                    f"Pertimbangan {j + 1}",
                    "Pemohon menguji konstitusionalitas UU No. 11 Tahun 2008 Undang-Undang Nomor 11 Tahun 2008 Pasal 27 ayat (3) tentang penghinaan dan pencemaran nama baik.",
                    j + 1,
                )
                next_id += 1

        # Target MK 62/PUU-X/2012 + distracting MK 62/PHPU.D-X/2012 + citing MK 99/PUU-XV/2017
        _ins_node(
            next_id,
            515272,
            "amar",
            "1",
            "Amar Putusan",
            "Menolak permohonan pengujian Undang-Undang Nomor 25 Tahun 2002 tentang Pembentukan Provinsi Kepulauan Riau.",
            1,
        )
        next_id += 1
        _ins_node(
            next_id,
            531875,
            "amar",
            "1",
            "Amar Putusan",
            "Menolak permohonan perselisihan hasil pemilihan umum Kepala Daerah Kota Cimahi.",
            1,
        )
        next_id += 1
        for j in range(4):
            _ins_node(
                next_id,
                540000,
                "pertimbangan",
                str(j + 1),
                f"Pertimbangan {j + 1}",
                "Merujuk pada pertimbangan hukum Putusan MK No. 62/PUU-X/2012 dan Putusan MK 62/PUU-X/2012 sebelumnya.",
                j + 1,
            )
            next_id += 1

        # PMK 168/PMK.03/2023 + distracting PMK 200/PMK.03/2024
        _ins_node(
            next_id,
            700168,
            "pasal",
            "2",
            "Pasal 2",
            "Pemotong pajak wajib memotong PPh Pasal 21 menggunakan tarif efektif bulanan sesuai kategori penghasilan bruto.",
            1,
        )
        next_id += 1
        _ins_node(
            next_id,
            700200,
            "pasal",
            "1",
            "Pasal 1",
            "Evaluasi atas PMK 168/PMK.03/2023 dan PMK 168/PMK.03/2023 dilakukan setiap semester.",
            1,
        )
        next_id += 1

        # Long document for read_document_window pagination tests (>45,000 chars)
        long_wid = 800001
        conn.execute(
            works_sql,
            (
                long_wid,
                "/akn/id/act/perpres/2022/10",
                "perpres-10-2022",
                "PERPRES",
                "10",
                2022,
                "Peraturan Presiden Nomor 10 Tahun 2022 tentang Dokumen Panjang untuk Uji Paginasi",
                "Dokumen Panjang",
                "berlaku",
                "berlaku",
                1,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                0,
                None,
                "published",
                None,
            ),
        )
        for seg in range(1, 26):
            big_para = f"SEGMEN-{seg:02d} " + ("uraian panjang peraturan pemerintah digital. " * 45)
            _ins_node(next_id, long_wid, "pasal", str(seg), f"Pasal {seg}", big_para, seg)
            next_id += 1

    else:
        # Production retrieval_snapshot.sqlite schema
        conn.executescript(
            """
            CREATE TABLE works (
                work_id INTEGER PRIMARY KEY,
                frbr_uri TEXT NOT NULL UNIQUE,
                regulation_type_code TEXT NOT NULL,
                number TEXT,
                year INTEGER,
                title_id TEXT,
                tentang TEXT,
                derived_status TEXT NOT NULL DEFAULT 'dicabut',
                status_certain INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE document_nodes (
                id INTEGER PRIMARY KEY,
                work_id INTEGER NOT NULL,
                node_type TEXT NOT NULL,
                number TEXT,
                heading TEXT,
                parent_id INTEGER,
                sort_order INTEGER NOT NULL,
                content_text TEXT
            );
            CREATE TABLE work_relationships (
                id INTEGER PRIMARY KEY,
                source_work_id INTEGER,
                target_work_id INTEGER
            );
            """
        )
        conn.executemany(
            "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    515272,
                    "/akn/id/judgment/mk/2012/62",
                    "PUTUSAN_MK",
                    "62",
                    2012,
                    "Putusan MK Nomor 62/PUU-X/2012 — Pengujian UU 25/2002",
                    "Pengujian UU 25/2002",
                    "berlaku",
                    1,
                ),
                (
                    531875,
                    "/akn/id/judgment/mk/2012/62-phpu",
                    "PUTUSAN_MK",
                    "62",
                    2012,
                    "Putusan MK Nomor 62/PHPU.D-X/2012 — PHPU Kota Cimahi",
                    "PHPU Kota Cimahi",
                    "berlaku",
                    1,
                ),
                (
                    540000,
                    "/akn/id/judgment/mk/2017/99",
                    "PUTUSAN_MK",
                    "99",
                    2017,
                    "Putusan MK Nomor 99/PUU-XV/2017 — Terkait Putusan MK Nomor 62/PUU-X/2012",
                    "Terkait 62/PUU-X/2012",
                    "berlaku",
                    1,
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?)",
            [
                (1, 515272, "amar", "1", "Amar", None, 1, "Menolak permohonan Provinsi Kepulauan Riau."),
                (2, 531875, "amar", "1", "Amar", None, 1, "Menolak permohonan PHPU Kota Cimahi."),
                (3, 540000, "pertimbangan", "1", "Pertimbangan", None, 1, "Menyebut 62/PUU-X/2012."),
            ],
        )

    conn.commit()
    conn.close()
    return db_path


def test_format_citation_normalization() -> None:
    assert format_citation("UU", "11", 2008) == "UU 11/2008"
    assert format_citation("PP", "1", 1989) == "PP 1/1989"
    assert format_citation("PUTUSAN_MK", "62-puu-x-2012", 2012) == "Putusan MK 62/PUU-X/2012"
    assert format_citation("PUTUSAN_MK", "168-puu-xxi-2023", 2023) == "Putusan MK 168/PUU-XXI/2023"
    assert format_citation("PUTUSAN_MK", "62-phpu.d-x-2012", 2012) == "Putusan MK 62/PHPU.D-X/2012"
    assert format_citation("PMK", "168/PMK.03/2023", 2023) == "PMK 168/PMK.03/2023"
    assert format_citation("PMK", "168-pmk.03-2023", 2023) == "PMK 168/PMK.03/2023"
    assert format_citation("PERPRES", "82", 2018) == "Perpres 82/2018"
    assert format_citation("PERATURAN_MK", "2", 2021) == "Peraturan MK 2/2021"
    assert format_citation("SE", "4", 2020) == "SE 4/2020"


def test_physical_table_and_column_isolation(tmp_path: Path) -> None:
    src = _build_rich_source_db(tmp_path / "src.sqlite")
    out = tmp_path / "stripped_rag.sqlite"
    summary = build_stripped_rag_db(src, out)

    assert summary["works_count"] == 13
    assert summary["nodes_count"] > 100
    assert out.exists()

    conn = sqlite3.connect(f"file:{out}?mode=ro&immutable=1", uri=True)
    try:
        all_tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        overlap = FORBIDDEN_TABLES.intersection(all_tables)
        assert not overlap, f"Forbidden tables found in stripped RAG DB: {sorted(overlap)}"
        assert {"rag_works", "rag_nodes", "rag_works_fts", "rag_nodes_fts"}.issubset(all_tables)

        work_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(rag_works)").fetchall()}
        assert work_cols == {
            "work_id",
            "regulation_type_code",
            "number",
            "year",
            "title_id",
            "tentang",
            "total_chars",
        }
        assert not FORBIDDEN_RAG_WORK_COLS.intersection(work_cols)

        node_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(rag_nodes)").fetchall()}
        assert node_cols == {
            "id",
            "work_id",
            "node_type",
            "number",
            "heading",
            "sort_order",
            "content_text",
        }

        # Confirm index rag_nodes(work_id, sort_order, id) exists
        idx_names = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        }
        assert "idx_rag_nodes_work_order" in idx_names

        # Confirm soft-deleted node & forbidden alias/status notes were NOT copied
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM rag_nodes WHERE content_text LIKE '%DELETED_GHOST_TOKEN%'"
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM rag_works_fts WHERE rag_works_fts MATCH 'UU_SECRET_ALIAS_ITE'"
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM rag_works_fts WHERE rag_works_fts MATCH 'SECRET_STATUS_NOTE_ITE'"
            ).fetchone()[0]
            == 0
        )
        # Confirm MK citation normalization happened inside rag_works_fts
        assert (
            conn.execute(
                "SELECT work_id FROM rag_works_fts WHERE citation MATCH '\"62\" \"PUU\" \"X\" \"2012\"'"
            ).fetchone()[0]
            == 515272
        )
    finally:
        conn.close()


def test_citation_and_topical_retrieval_beats_distractors(tmp_path: Path) -> None:
    src = _build_rich_source_db(tmp_path / "src.sqlite")
    out = tmp_path / "stripped_rag.sqlite"
    build_stripped_rag_db(src, out)

    mirror = StrongSameCorpusRAGMirror(out)
    try:
        # 1) UU No. 11 Tahun 2008 beats 3 Putusan MK rulings + UU 19/2016
        r1 = mirror.search_documents("UU No. 11 Tahun 2008", top_k=5)
        assert r1["results"][0]["work_id"] == 3019
        assert r1["results"][0]["regulation_type_code"] == "UU"
        assert set(r1["results"][0].keys()) == {
            "work_id",
            "regulation_type_code",
            "number",
            "year",
            "title_id",
            "snippet",
            "total_chars",
        }

        # 2) PP No. 1 Tahun 1989 beats distracting newer PP 56/2020 preamble
        r2 = mirror.search_documents("PP No. 1 Tahun 1989", top_k=5)
        assert r2["results"][0]["work_id"] == 12934

        # 3) Putusan MK No. 62/PUU-X/2012 beats 62/PHPU.D-X/2012 and 99/PUU-XV/2017
        r3 = mirror.search_documents("Putusan MK No. 62/PUU-X/2012", top_k=5)
        assert r3["results"][0]["work_id"] == 515272

        # 4) Pasal 27 ayat (3) UU No. 11 Tahun 2008 returns UU 11/2008 #1 with Pasal 27 ayat (3) snippet
        r4 = mirror.search_documents("Pasal 27 ayat (3) UU No. 11 Tahun 2008", top_k=5)
        assert r4["results"][0]["work_id"] == 3019
        assert "penghinaan" in r4["results"][0]["snippet"].lower()

        # 5) PMK 168/PMK.03/2023 beats PMK 200/PMK.03/2024
        r5 = mirror.search_documents("PMK 168/PMK.03/2023", top_k=5)
        assert r5["results"][0]["work_id"] == 700168

        # 6) Topical query blends rag_works_fts + rag_nodes_fts
        r6 = mirror.search_documents("tarif efektif bulanan PPh 21", top_k=5)
        assert r6["results"][0]["work_id"] == 700168
        assert "tarif efektif" in r6["results"][0]["snippet"].lower()

        # 7) Full-form Indonesian statute query works identically
        r7 = mirror.search_documents("Undang-Undang Nomor 11 Tahun 2008", top_k=3)
        assert r7["results"][0]["work_id"] == 3019
    finally:
        mirror.close()


def test_production_schema_numeric_mk_number_ranks_first(tmp_path: Path) -> None:
    src = _build_rich_source_db(tmp_path / "prod.sqlite", production_schema=True)
    out = tmp_path / "prod_rag.sqlite"
    build_stripped_rag_db(src, out)

    mirror = StrongSameCorpusRAGMirror(out)
    try:
        res = mirror.search_documents("Putusan MK No. 62/PUU-X/2012", top_k=3)
        assert res["results"][0]["work_id"] == 515272
        assert all(r["work_id"] != 531875 for r in res["results"][:1])
    finally:
        mirror.close()


def test_search_in_document_single_call_pasal_27_and_wire_cap(tmp_path: Path) -> None:
    src = _build_rich_source_db(tmp_path / "src.sqlite")
    out = tmp_path / "stripped_rag.sqlite"
    build_stripped_rag_db(src, out)

    mirror = StrongSameCorpusRAGMirror(out)
    try:
        # Confirm UU 11/2008 has >100 nodes
        node_count = mirror._get_conn().execute(
            "SELECT COUNT(*) FROM rag_nodes WHERE work_id = 3019"
        ).fetchone()[0]
        assert node_count > 100

        # 1 single call finds Pasal 27 AND assembles its ayat (1)..(4) text!
        res = mirror.search_in_document(3019, "Pasal 27", top_k=5)
        assert res["work_id"] == 3019
        assert len(res["results"]) >= 1
        top = res["results"][0]
        assert top["node_type"] == "pasal"
        assert top["number"] == "27"
        assert "kesusilaan" in top["text"].lower()
        assert "pencemaran nama baik" in top["text"].lower()
        assert "pemerasan" in top["text"].lower()
        raw_bytes = len(json.dumps(res, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert raw_bytes <= SEARCH_IN_DOC_MAX_JSON_BYTES

        # Specific ayat boost
        res_ayat = mirror.search_in_document(3019, "Pasal 27 ayat (3)", top_k=3)
        assert res_ayat["results"][0]["node_type"] == "ayat"
        assert res_ayat["results"][0]["number"] == "3"
        assert "pencemaran nama baik" in res_ayat["results"][0]["text"].lower()

        # BAB lookup with Roman numeral
        res_bab = mirror.search_in_document(3019, "BAB VII", top_k=3)
        assert res_bab["results"][0]["node_type"] == "bab"
        assert res_bab["results"][0]["number"] == "VII"

        # Penjelasan lookup
        res_penj = mirror.search_in_document(3019, "Penjelasan Pasal 27", top_k=3)
        assert res_penj["results"][0]["node_type"] == "penjelasan_pasal"
        assert res_penj["results"][0]["number"] == "27"

        # Cross-document isolation: keyword from PMK 168 must NOT leak into UU 11/2008
        res_iso = mirror.search_in_document(3019, "tarif efektif bulanan", top_k=5)
        assert res_iso["results"] == []

        # Wire cap strictly enforced on huge document search
        res_big = mirror.search_in_document(800001, "uraian panjang peraturan pemerintah digital", top_k=20)
        big_bytes = len(json.dumps(res_big, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert big_bytes <= SEARCH_IN_DOC_MAX_JSON_BYTES
        assert len(res_big["results"]) >= 1

        # Missing doc returns typed error
        err = mirror.search_in_document(9999999, "Pasal 1")
        assert err["error"] == "document_not_found"
    finally:
        mirror.close()


def test_read_document_window_pagination(tmp_path: Path) -> None:
    src = _build_rich_source_db(tmp_path / "src.sqlite")
    out = tmp_path / "stripped_rag.sqlite"
    build_stripped_rag_db(src, out)

    mirror = StrongSameCorpusRAGMirror(out)
    try:
        # Requesting max_chars > 20000 must clamp cleanly to 20000
        w1 = mirror.read_document_window(800001, offset_chars=0, max_chars=99999)
        assert w1["work_id"] == 800001
        assert w1["offset_chars"] == 0
        assert w1["max_chars"] == WINDOW_HARD_MAX_CHARS
        assert len(w1["text"]) == WINDOW_HARD_MAX_CHARS
        assert w1["total_chars"] > 40_000
        assert w1["next_offset_chars"] == WINDOW_HARD_MAX_CHARS
        assert "SEGMEN-01" in w1["text"]

        # Verify rag_works.total_chars matches read_document_window total_chars
        stored_total = mirror._get_conn().execute(
            "SELECT total_chars FROM rag_works WHERE work_id = 800001"
        ).fetchone()[0]
        assert stored_total == w1["total_chars"]

        chunks = [w1["text"]]
        cursor = w1["next_offset_chars"]
        steps = 1
        while cursor is not None:
            wi = mirror.read_document_window(800001, offset_chars=cursor, max_chars=20000)
            assert wi["offset_chars"] == cursor
            chunks.append(wi["text"])
            cursor = wi["next_offset_chars"]
            steps += 1
            assert steps <= 10

        joined = "".join(chunks)
        assert len(joined) == w1["total_chars"]
        assert "SEGMEN-25" in joined

        # Missing doc error
        err = mirror.read_document_window(9999999)
        assert err["error"] == "document_not_found"
    finally:
        mirror.close()


def test_fastmcp_server_tools_and_concurrency(tmp_path: Path) -> None:
    src = _build_rich_source_db(tmp_path / "src.sqlite")
    out = tmp_path / "stripped_rag.sqlite"
    build_stripped_rag_db(src, out)

    mcp = create_mcp_server(out)

    async def _exercise() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            names = [t.name for t in tools]
            assert names == [
                "search_documents",
                "search_in_document",
                "read_document_window",
            ]

            r_doc = await client.call_tool(
                "search_documents", {"query": "UU No. 11 Tahun 2008", "top_k": 3}
            )
            assert r_doc.structured_content is None
            data = json.loads(r_doc.content[0].text)
            assert data["results"][0]["work_id"] == 3019

            r_in = await client.call_tool(
                "search_in_document", {"work_id": 3019, "query": "Pasal 27", "top_k": 3}
            )
            assert r_in.structured_content is None
            in_data = json.loads(r_in.content[0].text)
            assert in_data["results"][0]["number"] == "27"

            r_win = await client.call_tool(
                "read_document_window", {"work_id": 800001, "offset_chars": 0, "max_chars": 5000}
            )
            assert r_win.structured_content is None
            win_data = json.loads(r_win.content[0].text)
            assert win_data["next_offset_chars"] == 5000

            with pytest.raises(ToolError):
                await client.call_tool("read_document_window", {"work_id": 9999999})

    asyncio.run(_exercise())

    mirror = StrongSameCorpusRAGMirror(out)
    try:
        def _worker(i: int) -> int:
            if i % 3 == 0:
                return mirror.search_documents("UU No. 11 Tahun 2008", top_k=3)["results"][0]["work_id"]
            if i % 3 == 1:
                return int(mirror.search_in_document(3019, "Pasal 27")["results"][0]["number"])
            return len(mirror.read_document_window(800001, offset_chars=0, max_chars=1000)["text"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            outs = list(pool.map(_worker, range(36)))
        assert len(outs) == 36
        assert outs[0] == 3019
        assert outs[1] == 27
        assert outs[2] == 1000
    finally:
        mirror.close()
