"""Comprehensive tests for Track 3 frozen Pasal.id v2 MCP mirror, search backend,
parity evaluation suite, FastMCP wire contract, and non-BuildKit Dockerfiles.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import sqlite3
import threading
from pathlib import Path

import httpx
import pytest
from fastmcp import Client

from mcp_mirror.parity_eval import ParityEvalRunner, build_national_parity_suite
from mcp_mirror.pasal_frozen_mcp import (
    MAX_CURSOR_LEN,
    V2_MAX_JSON_BYTES,
    PasalFrozenMirror,
    _is_genuine_amender,
    create_mcp_server,
)
from mcp_mirror.search_backend import (
    CREATE_RETRIEVAL_SCHEMA_SQL,
    SNIPPET_MAX_CHARS,
    SearchBackend,
    SqliteFts5SearchBackend,
    detect_perkara_number,
    expand_legal_synonyms,
    joined_docket_component_keys,
    normalize_perkara_number,
    parse_citation_query,
)

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_snapshot(db_path: Path) -> Path:
    """Create a realistic frozen retrieval_snapshot.sqlite fixture."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    works_rows = [
        # UUD 1945 (5 works: original + Perubahan I-IV)
        (1, "/akn/id/act/uud/1945/0", "uud-1945", "UUD", "1945", 1945,
         "Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
         "Undang-Undang Dasar 1945", "diubah", "diubah", 1, None,
         "1945-08-18", "1945-08-18", "1945-08-18", None,
         "https://peraturan.bpk.go.id/Details/101646", None, 0, None, "published", 0),
        (2, "/akn/id/act/uud/1999/1", "uud-1945-perubahan-1", "UUD", "1", 1999,
         "Perubahan Pertama Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
         "Perubahan Pertama UUD 1945", "berlaku", "berlaku", 1, None,
         "1999-10-19", None, "1999-10-19", None, None, None, 0, None, "published", 1),
        (3, "/akn/id/act/uud/2000/2", "uud-1945-perubahan-2", "UUD", "2", 2000,
         "Perubahan Kedua Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
         "Perubahan Kedua UUD 1945", "berlaku", "berlaku", 1, None,
         "2000-08-18", None, "2000-08-18", None, None, None, 0, None, "published", 2),
        (4, "/akn/id/act/uud/2001/3", "uud-1945-perubahan-3", "UUD", "3", 2001,
         "Perubahan Ketiga Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
         "Perubahan Ketiga UUD 1945", "berlaku", "berlaku", 1, None,
         "2001-11-09", None, "2001-11-09", None, None, None, 0, None, "published", 3),
        (5, "/akn/id/act/uud/2002/4", "uud-1945-perubahan-4", "UUD", "4", 2002,
         "Perubahan Keempat Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
         "Perubahan Keempat UUD 1945", "berlaku", "berlaku", 1, None,
         "2002-08-10", None, "2002-08-10", None, None, None, 0, None, "published", 4),
        # UU 27/2022 (PDP)
        (16, "/akn/id/act/uu/2022/27", "uu-no-27-tahun-2022", "UU", "27", 2022,
         "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
         "Pelindungan Data Pribadi", "berlaku", "berlaku", 1, None,
         "2022-10-17", "2022-10-17", "2022-10-17", "LN 2022/196",
         "https://peraturan.bpk.go.id/Details/229798", None, 0, None, "published", None),
        # UU 11/2008 (UU ITE — amended, with consolidation)
        (11, "/akn/id/act/uu/2008/11", "uu-no-11-tahun-2008", "UU", "11", 2008,
         "Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
         "Informasi dan Transaksi Elektronik", "berlaku", "diubah", 1, None,
         "2008-04-21", "2008-04-21", "2008-04-21", "LN 2008/58",
         "https://peraturan.bpk.go.id/Details/37589", None, 0, None, "published", None),
        # UU 1/2024 (Second Amendment to UU ITE)
        (124, "/akn/id/act/uu/2024/1", "uu-no-1-tahun-2024", "UU", "1", 2024,
         "Undang-Undang Nomor 1 Tahun 2024 tentang Perubahan Kedua atas UU 11/2008",
         "Perubahan Kedua Informasi dan Transaksi Elektronik", "berlaku", "berlaku", 1, None,
         "2024-01-02", "2024-01-02", "2024-01-02", "LN 2024/1",
         "https://peraturan.bpk.go.id/Details/274494", None, 0, None, "published", None),
        # UU 13/2003 (Ketenagakerjaan — dicabut, uncertain status flag for testing)
        (20, "/akn/id/act/uu/2003/13", "uu-no-13-tahun-2003", "UU", "13", 2003,
         "Undang-Undang Nomor 13 Tahun 2003 tentang Ketenagakerjaan",
         "Ketenagakerjaan", "dicabut", "dicabut", 0,
         "Sebagian ketentuan diubah UU 6/2023 dan dicabut kemudian; verifikasi relasi.",
         "2003-03-25", "2003-03-25", "2003-03-25", "LN 2003/39",
         "https://peraturan.bpk.go.id/Details/43013", None, 0, None, "published", None),
        # UU 6/2023 (Cipta Kerja omnibus)
        (60, "/akn/id/act/uu/2023/6", "uu-no-6-tahun-2023", "UU", "6", 2023,
         "Undang-Undang Nomor 6 Tahun 2023 tentang Penetapan Perppu 2/2022 Cipta Kerja Menjadi UU",
         "Cipta Kerja", "berlaku", "berlaku", 1, None,
         "2023-03-31", "2023-03-31", "2023-03-31", "LN 2023/41",
         "https://peraturan.bpk.go.id/Details/246523", None, 0, None, "published", None),
        # PP 35/2021 (PKWT & Pesangon — includes huge Pasal for 26 KiB cap test)
        (35, "/akn/id/act/pp/2021/35", "pp-no-35-tahun-2021", "PP", "35", 2021,
         "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT, Alih Daya, Waktu Kerja, dan PHK",
         "Perjanjian Kerja Waktu Tertentu dan Pemutusan Hubungan Kerja", "berlaku", "berlaku", 1, None,
         "2021-02-02", "2021-02-02", "2021-02-02", "LN 2021/45",
         "https://peraturan.bpk.go.id/Details/161904", None, 0, None, "published", None),
        # MK Decision 168/PUU-XXI/2023 (dikabulkan_sebagian)
        (9001, "/akn/id/judgment/mk/2023/168-puu-xxi-2023", "putusan-mk-168-puu-xxi-2023",
         "PUTUSAN_MK", "168/PUU-XXI/2023", 2023,
         "Putusan Mahkamah Konstitusi Nomor 168/PUU-XXI/2023",
         "Pengujian UU 6/2023 tentang Cipta Kerja (Ketenagakerjaan)", "berlaku", "berlaku", 1, None,
         "2024-10-31", None, None, None, "https://mkri.id/168-puu-xxi-2023", None, 0, None, "published", None),
        # MK Decision 001-021-022/PUU-I/2003 (joined docket!)
        (9002, "/akn/id/judgment/mk/2003/001-021-022-puu-i-2003", "putusan-mk-001-021-022-puu-i-2003",
         "PUTUSAN_MK", "001-021-022/PUU-I/2003", 2003,
         "Putusan Mahkamah Konstitusi Nomor 001-021-022/PUU-I/2003",
         "Pengujian UU Ketenagalistrikan", "berlaku", "berlaku", 1, None,
         "2004-12-15", None, None, None, "https://mkri.id/001-021-022-puu-i-2003", None, 0, None, "published", None),
        # MK Decision 99/PUU-XXI/2023 (ditolak — merits rejection, dismissed bucket)
        (9003, "/akn/id/judgment/mk/2023/99-puu-xxi-2023", "putusan-mk-99-puu-xxi-2023",
         "PUTUSAN_MK", "99/PUU-XXI/2023", 2023,
         "Putusan Mahkamah Konstitusi Nomor 99/PUU-XXI/2023",
         "Pengujian UU 13/2003 (ditolak)", "berlaku", "berlaku", 1, None,
         "2024-02-20", None, None, None, "https://mkri.id/99-puu-xxi-2023", None, 0, None, "published", None),
        # MK Decision 105/PUU-XXI/2023 (tidak_diterima — procedural dismissal)
        (9004, "/akn/id/judgment/mk/2023/105-puu-xxi-2023", "putusan-mk-105-puu-xxi-2023",
         "PUTUSAN_MK", "105/PUU-XXI/2023", 2023,
         "Putusan Mahkamah Konstitusi Nomor 105/PUU-XXI/2023",
         "Pengujian UU 13/2003 (tidak diterima)", "berlaku", "berlaku", 1, None,
         "2024-03-10", None, None, None, "https://mkri.id/105-puu-xxi-2023", None, 0, None, "published", None),
    ]
    conn.executemany(
        """
        INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        works_rows,
    )

    # Approved aliases
    conn.executemany(
        "INSERT INTO work_aliases (id, work_id, alias, alias_normalized, is_approved) VALUES (?,?,?,?,?)",
        [
            (1, 16, "UU PDP", "uu pdp", 1),
            (2, 16, "Undang-Undang PDP", "undang-undang pdp", 1),
        ],
    )

    # Document nodes
    huge_text = " ".join(
        [f"Ketentuan perhitungan uang pesangon pekerja butir ke-{i} sesuai masa kerja." for i in range(600)]
    )
    nodes_rows = [
        # UU 27/2022 nodes
        (100, 16, None, "menimbang", None, "Menimbang",
         "Menimbang bahwa pelindungan data pribadi merupakan hak asasi warga negara.", 1, 0, "menimbang"),
        (101, 16, None, "bab", "III", "BAB III: JENIS DATA PRIBADI", "Jenis Data Pribadi", 2, 0, "bab:III"),
        (102, 16, 101, "pasal", "4", "Pasal 4",
         "Data Pribadi terdiri atas Data Pribadi yang bersifat spesifik dan bersifat umum.", 3, 0, "pasal:4"),
        (103, 16, None, "bab", "V", "BAB V: SANKSI ADMINISTRATIF", "Sanksi Administratif", 4, 0, "bab:V"),
        (104, 16, 103, "pasal", "57", "Pasal 57",
         "Pelanggaran kewajiban pengendali data pribadi dikenai sanksi administratif berupa denda maksimal 2 persen dari pendapatan tahunan sebagaimana dimaksud dalam Pasal 4.",
         5, 0, "pasal:57"),
        (105, 16, 104, "ayat", "1", "Ayat (1)",
         "Pelanggaran ketentuan dikenai sanksi administratif berupa peringatan tertulis dan denda administratif.", 6, 0, "pasal:57/ayat:1"),
        (106, 16, 104, "ayat", "2", "Ayat (2)",
         "Denda administratif paling tinggi 2 persen dari pendapatan tahunan atau penerimaan tahunan.", 7, 0, "pasal:57/ayat:2"),
        (107, 16, None, "penjelasan_pasal", "57", "Penjelasan Pasal 57",
         "Cukup jelas mengenai besaran denda administratif pelindungan data pribadi.", 8, 0, "penjelasan/pasal:57"),
        (108, 16, None, "penutup", None, "Penutup",
         "Undang-Undang ini mulai berlaku pada tanggal diundangkan.", 9, 0, "penutup"),

        # UU 11/2008 nodes (asli)
        (201, 11, None, "bab", "VII", "BAB VII: PERBUATAN YANG DILARANG", "Perbuatan yang Dilarang", 1, 0, "bab:VII"),
        (202, 11, 201, "pasal", "27", "Pasal 27",
         "Setiap Orang dengan sengaja dan tanpa hak mendistribusikan Informasi Elektronik.", 2, 0, "pasal:27"),
        (203, 11, 202, "ayat", "3", "Ayat (3)",
         "Setiap Orang dengan sengaja dan tanpa hak mendistribusikan Informasi Elektronik yang memiliki muatan penghinaan dan/atau pencemaran nama baik.",
         3, 0, "pasal:27/ayat:3"),
        (204, 11, 201, "pasal", "28", "Pasal 28",
         "Setiap Orang dengan sengaja menyebarkan berita bohong sebagaimana dimaksud dalam Pasal 27 ayat (3).", 4, 0, "pasal:28"),

        # UU 6/2023 omnibus nodes (including nested pasal 2 > pasal 8!)
        (301, 60, None, "pasal", "2", "Pasal 2",
         "Ketentuan omnibus perubahan perizinan berusaha berbasis risiko.", 1, 0, "pasal:2"),
        (302, 60, 301, "pasal", "8", "Pasal 8",
         "Norma khusus Pasal 8 di dalam ruang lingkup Pasal 2 Undang-Undang Cipta Kerja.", 2, 0, "pasal:2/pasal:8"),
        (303, 60, 301, "pasal", "9", "Pasal 9",
         "Norma khusus Pasal 9 di dalam ruang lingkup Pasal 2 Undang-Undang Cipta Kerja.", 3, 0, "pasal:2/pasal:9"),

        # PP 35/2021 nodes (including huge Pasal 40 for 26 KiB wire-cap test)
        (401, 35, None, "bab", "V", "BAB V: PEMUTUSAN HUBUNGAN KERJA", "Pemutusan Hubungan Kerja", 1, 0, "bab:V"),
        (402, 35, 401, "pasal", "40", "Pasal 40", huge_text, 2, 0, "pasal:40"),
        (403, 35, None, "bab", "VI", "BAB VI: UANG KOMPENSASI", "Uang Kompensasi PKWT", 3, 0, "bab:VI"),
        (404, 35, None, "bab", "VII", "BAB VII: PENUTUP", "Ketentuan Penutup", 4, 0, "bab:VII"),

        # MK Decision 168/PUU-XXI/2023 nodes
        (501, 9001, None, "pertimbangan", None, "Pertimbangan Hukum",
         "Mahkamah menimbang hak pekerja atas kepastian hukum upah minimum dan jangka waktu PKWT.", 1, 0, "pertimbangan"),
        (502, 9001, None, "amar", None, "Amar Putusan",
         "Mengadili: Mengabulkan permohonan para Pemohon untuk sebagian terhadap Pasal 56 UU Ketenagakerjaan dalam UU 6/2023.", 2, 0, "amar"),
    ]
    conn.executemany(
        "INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
        nodes_rows,
    )

    # Document appendices (Lampiran I on UU 6/2023)
    conn.execute(
        """
        INSERT INTO document_appendices (id, work_id, appendix_index, title, content_text, lampiran_work_id)
        VALUES (1, 60, 'I', 'Lampiran I — Pengaturan Ketenagakerjaan',
                'Pasal 81 angka 12 mengubah ketentuan Pasal 56 UU 13/2003 mengenai jangka waktu PKWT.', NULL)
        """
    )

    # Published consolidation for UU 11/2008 (versi='terkini')
    consolidated_tree = {
        "nodes": [
            {
                "id": 1001,
                "parent_id": None,
                "node_type": "pasal",
                "node_number": "27",
                "label": "Pasal 27 (Terkini)",
                "content_text": "Teks terkonsolidasi Pasal 27 setelah UU 1/2024: ayat (3) dihapus dan dipindahkan ke Pasal 27A.",
                "amended_by": "UU 1/2024",
                "change_kind": "modified",
            },
            {
                "id": 1002,
                "parent_id": None,
                "node_type": "pasal",
                "node_number": "27A",
                "label": "Pasal 27A (Disisipkan UU 1/2024)",
                "content_text": "Setiap Orang dengan sengaja menyerang kehormatan atau nama baik orang lain dengan cara menuduhkan suatu hal.",
                "amended_by": "UU 1/2024",
                "change_kind": "inserted",
            },
        ],
        "changed_parts": ["Pasal 27", "Pasal 27A"],
        "deleted_same_number": ["Pasal 27 ayat (3) (lama)"],
        "article_amendments": {"27": ["UU 19/2016", "UU 1/2024"], "27A": ["UU 1/2024"]},
    }
    conn.execute(
        """
        INSERT INTO consolidation_versions
        (id, work_id, version_no, status, tree, completeness, provenance, applied_amender_ids, effective_date, created_at)
        VALUES (701, 11, 2, 'published', ?, ?, ?, ?, '2024-01-02', '2026-12-01')
        """,
        (
            json.dumps(consolidated_tree),
            json.dumps({"partial": False, "pending_amenders_count": 0}),
            json.dumps({"base_law": "UU 11/2008", "applied": ["UU 1/2024"]}),
            json.dumps([124]),
        ),
    )

    # Relationships
    conn.executemany(
        "INSERT INTO work_relationships (id, source_work_id, target_work_id, relationship_type, scope, affected_pasal, notes) VALUES (?,?,?,?,?,?,?)",
        [
            (1, 11, 124, "diubah_oleh", "partial", json.dumps(["27", "27A"]), "Perubahan kedua UU ITE"),
            (2, 20, 60, "diubah_oleh", "partial", json.dumps(["56", "61A"]), "Omnibus Cipta Kerja"),
            (3, 9001, 20, "menguji", "partial", json.dumps(["56"]), "MK 168/PUU-XXI/2023"),
            (4, 9001, 60, "menguji", "partial", json.dumps(["81"]), "MK 168/PUU-XXI/2023"),
            (5, 9003, 20, "menguji", "unknown", None, "MK ditolak"),
            (6, 9004, 20, "menguji", "unknown", None, "MK tidak diterima"),
        ],
    )

    # Court decision metadata
    conn.executemany(
        "INSERT INTO court_decision_meta VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (9001, "168/PUU-XXI/2023", "168-PUU-XXI-2023", "puu", "putusan",
             "dikabulkan_sebagian",
             "Mengabulkan permohonan para Pemohon untuk sebagian atas klaster ketenagakerjaan UU Cipta Kerja.",
             "materiil", 1, 2023, "2024-10-31", "Pengujian materiil UU Cipta Kerja ketenagakerjaan", None),
            (9002, "001-021-022/PUU-I/2003", "1-21-22-PUU-I-2003", "puu", "putusan",
             "dikabulkan_seluruh",
             "Menyatakan UU Ketenagalistrikan bertentangan dengan UUD 1945.",
             "materiil", 0, 2003, "2004-12-15", "Pengujian UU Ketenagalistrikan (perkara gabungan)",
             json.dumps(["001/PUU-I/2003", "021/PUU-I/2003", "022/PUU-I/2003"])),
            (9003, "99/PUU-XXI/2023", "99-PUU-XXI-2023", "puu", "putusan",
             "ditolak", "Menolak permohonan para Pemohon untuk seluruhnya.",
             "materiil", 0, 2023, "2024-02-20", "Permohonan ditolak pada pokok perkara", None),
            (9004, "105/PUU-XXI/2023", "105-PUU-XXI-2023", "puu", "putusan",
             "tidak_diterima", "Menyatakan permohonan para Pemohon tidak dapat diterima.",
             "formil", 0, 2023, "2024-03-10", "Permohonan tidak dapat diterima", None),
        ],
    )

    conn.executemany(
        "INSERT INTO court_decision_affected_pasal VALUES (?,?,?,?,?,?)",
        [
            (1, 9001, 20, "Pasal 56 ayat (3)", "conditionally_unconstitutional", "Jangka waktu PKWT maksimal 5 tahun"),
            (2, 9001, 60, "Pasal 81 angka 12", "conditionally_unconstitutional", "Mengubah Pasal 56 UU 13/2003"),
        ],
    )

    # Populate FTS5 tables
    for w in works_rows:
        wid, _, _, reg, num, yr, title, about = w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]
        cit = f"{reg} {num}/{yr}" if reg != "UUD" else "UUD 1945"
        aliases = "UU PDP" if wid == 16 else ""
        conn.execute(
            "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?,?,?,?,?)",
            (wid, cit, title, about or "", aliases),
        )

    for n in nodes_rows:
        conn.execute(
            "INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text) VALUES (?,?,?,?,?,?)",
            (n[0], n[1], n[3], n[4] or "", n[5] or "", n[6] or ""),
        )

    conn.commit()
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("VACUUM;")
    conn.close()
    return db_path


@pytest.fixture(scope="module")
def snapshot_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db = tmp_path_factory.mktemp("snap") / "retrieval_snapshot.sqlite"
    return _build_synthetic_snapshot(db)


@pytest.fixture(scope="module")
def mirror(snapshot_db: Path) -> PasalFrozenMirror:
    m = PasalFrozenMirror(snapshot_db)
    yield m
    m.close()


# ---------------------------------------------------------------------------
# Search backend unit tests
# ---------------------------------------------------------------------------

def test_search_backend_protocol_and_immutable_ro(snapshot_db: Path) -> None:
    backend = SqliteFts5SearchBackend(snapshot_db)
    try:
        assert isinstance(backend, SearchBackend)
        # Immutable RO connection must reject writes
        with pytest.raises(sqlite3.OperationalError):
            backend.connection.execute("DELETE FROM works WHERE id = 16")
    finally:
        backend.close()


def test_citation_parser_and_synonym_expansion() -> None:
    p1 = parse_citation_query("Pasal 27 UU 11/2008 pencemaran nama baik")
    assert p1 is not None
    assert p1.regulation_type == "UU"
    assert p1.number == "11"
    assert p1.year == 2008
    assert p1.pasal == "27"
    assert "pencemaran" in p1.topic_remainder.lower()

    p2 = parse_citation_query("168/PUU-XXI/2023")
    assert p2 is not None and p2.kind == "perkara" and p2.perkara_key == "168-PUU-XXI-2023"

    p3 = parse_citation_query("UUD 1945")
    assert p3 is not None and p3.kind == "uud"

    assert normalize_perkara_number("Nomor 003/PUU-IV/2006") == "3-PUU-IV-2006"
    assert detect_perkara_number("Putusan MK 001-021-022/PUU-I/2003") == ("001-021-022/PUU-I/2003", 2003)
    assert joined_docket_component_keys("001-021-022/PUU-I/2003") == [
        "1-PUU-I-2003", "21-PUU-I-2003", "22-PUU-I-2003"
    ]

    exp_q, added, _ = expand_legal_synonyms("pesangon pekerja")
    assert "uang pesangon" in added or "pemutusan hubungan kerja" in added
    assert "pemutusan hubungan kerja" in exp_q.lower()

    # Word-boundary guard: 'imb' must NOT match inside 'menimbang'
    _, added_imb, _ = expand_legal_synonyms("menimbang hukum")
    assert not any("bangunan gedung" in s for s in added_imb)


# ---------------------------------------------------------------------------
# Tool 1: resolve_law
# ---------------------------------------------------------------------------

def test_resolve_law_single_batch_aliases_mk_and_uud(mirror: PasalFrozenMirror) -> None:
    # Single + approved alias
    r_pdp = mirror.resolve_law(reference="UU PDP")
    assert r_pdp["resolved"] is True
    assert r_pdp["law"]["law_id"] == 16

    # UUD 1945 returns 5-work amendments array
    r_uud = mirror.resolve_law(reference="UUD 1945")
    assert r_uud["resolved"] is True
    assert r_uud["law"]["law_id"] == 1
    assert len(r_uud["amendments"]) == 5

    # MK perkara_key + joined docket
    r_mk = mirror.resolve_law(reference="21/PUU-I/2003")
    assert r_mk["resolved"] is True
    assert r_mk["law"]["law_id"] == 9002
    assert r_mk["perkara_number"] == "001-021-022/PUU-I/2003"

    # Batch <= 10
    batch = mirror.resolve_law(references=["UU 27/2022", "PP 35/2021", "168/PUU-XXI/2023", "UU 999/2099"])
    assert batch["batch"] is True
    assert batch["total"] == 4
    assert batch["resolved_count"] == 3
    assert batch["results"][3]["resolved"] is False

    # Batch > 10 rejected
    too_many = mirror.resolve_law(references=[f"UU {i}/2020" for i in range(1, 12)])
    assert too_many["error_code"] == "too_many_references"


# ---------------------------------------------------------------------------
# Tool 2: search_legal
# ---------------------------------------------------------------------------

def test_search_legal_filters_synonyms_hybrid_and_honest_empty(mirror: PasalFrozenMirror) -> None:
    # year_from / year_to + status[]
    r_filt = mirror.search_legal(
        query="pelindungan data pribadi",
        regulation_types=["UU"],
        year_from=2020,
        year_to=2024,
        status=["berlaku"],
    )
    assert r_filt["results"]
    assert r_filt["results"][0]["law_id"] == 16
    assert all(len(item["snippet"]) <= SNIPPET_MAX_CHARS for item in r_filt["results"])

    # Inverted year range error
    r_inv = mirror.search_legal(query="data pribadi", year_from=2024, year_to=2020)
    assert r_inv["error_code"] == "invalid_year_range"

    # Hybrid <citation> + <topic> auto-scoping
    r_hyb = mirror.search_legal(query="UU 27/2022 sanksi administratif")
    assert r_hyb["auto_scoped_law"]["law_id"] == 16
    assert any(item["law_id"] == 16 and item.get("pasal") == "Pasal 57" for item in r_hyb["results"])

    # Citation fast-path with Pasal
    r_pasal = mirror.search_legal(query="Pasal 27 UU 11/2008")
    assert r_pasal["results"][0]["law_id"] == 11
    assert "edition_note" in r_pasal  # UU 11/2008 has published consolidation!

    # Synonym expansion (pesangon -> PHK / PP 35/2021; cipta kerja -> UU 6/2023)
    r_pesangon = mirror.search_legal(query="pesangon")
    assert any(item["law_id"] == 35 for item in r_pesangon["results"])

    r_ck = mirror.search_legal(query="cipta kerja")
    assert any(item["law_id"] == 60 for item in r_ck["results"])

    # Honest empty for plausible-absent citation & gibberish
    assert mirror.search_legal(query="PP 987/2015")["results"] == []
    assert mirror.search_legal(query="zzxq qvwxjk fjzxqp")["results"] == []


# ---------------------------------------------------------------------------
# Tool 3: get_law_context
# ---------------------------------------------------------------------------

def test_get_law_context_status_consolidation_and_include_dismissed(mirror: PasalFrozenMirror) -> None:
    # Summary on UU 13/2003 (uncertain status, active + dismissed MK rulings)
    ctx_def = mirror.get_law_context(law="UU 13/2003", detail="summary", include_dismissed=False)
    assert ctx_def["status"] == "dicabut"
    assert ctx_def["status_certain"] is False
    assert "status_note" in ctx_def
    assert ctx_def["latest_amendment"]["law_id"] == 60
    assert ctx_def["dismissed_count"] == 2
    assert len(ctx_def["constitutional_court_rulings"]) == 1
    assert ctx_def["constitutional_court_rulings"][0]["perkara_number"] == "168/PUU-XXI/2023"

    # include_dismissed=True expands ditolak + tidak_diterima rulings
    ctx_rel = mirror.get_law_context(law="UU 13/2003", detail="relationships", include_dismissed=True)
    assert ctx_rel["dismissed_count"] == 2
    assert len(ctx_rel["constitutional_court_rulings"]) == 3

    # Consolidation block on UU 11/2008
    ctx_ite = mirror.get_law_context(law="UU 11/2008", detail="summary")
    assert ctx_ite["consolidation"]["available"] is True
    assert ctx_ite["consolidation"]["version_no"] == 2
    assert ctx_ite["consolidation"]["partial"] is False

    # Outline on UU 27/2022
    ctx_out = mirror.get_law_context(law=16, detail="outline")
    assert any("BAB III" in line for line in ctx_out["outline"])
    assert ctx_out["structure"]["has_penjelasan"] is True


# ---------------------------------------------------------------------------
# Tool 4: read_law
# ---------------------------------------------------------------------------

def test_read_law_selectors_terkini_omnibus_lampiran_amar_and_wire_cap(mirror: PasalFrozenMirror) -> None:
    # Pasal + ayat + include_penjelasan + include_cross_refs
    r_ayat = mirror.read_law(
        law="UU 27/2022",
        selector="pasal 57 ayat (2)",
        include_penjelasan=True,
        include_cross_refs=True,
    )
    assert any("2 persen" in s["text"] for s in r_ayat["sections"])
    assert any(s["type"] == "penjelasan_pasal" for s in r_ayat["sections"])

    # bab V-VII range
    r_bab = mirror.read_law(law="PP 35/2021", selector="bab VI-VII")
    assert len(r_bab["sections"]) == 2

    # Omnibus scoped selector `pasal 2 > pasal 8` + narrower_selectors on outer `pasal 2`
    r_omni_outer = mirror.read_law(law="UU 6/2023", selector="pasal 2")
    assert "pasal 2 > pasal 8" in r_omni_outer["narrower_selectors"]

    r_omni = mirror.read_law(law="UU 6/2023", selector="pasal 2 > pasal 8")
    assert len(r_omni["sections"]) == 1
    assert "Pasal 8" in r_omni["sections"][0]["text"]

    # Lampiran I
    r_lamp = mirror.read_law(law="UU 6/2023", selector="lampiran I")
    assert len(r_lamp["sections"]) == 1
    assert "Pasal 81 angka 12" in r_lamp["sections"][0]["text"]

    # MK amar & pertimbangan & comma list
    r_mk = mirror.read_law(law="168/PUU-XXI/2023", selector="amar, pertimbangan")
    assert {s["type"] for s in r_mk["sections"]} == {"amar", "pertimbangan"}

    # versi='terkini' from consolidation_versions.tree
    r_terkini = mirror.read_law(law="UU 11/2008", selector="pasal 27, pasal 27A", versi="terkini")
    assert r_terkini["versi"] == "terkini"
    assert r_terkini["served_version_no"] == 2
    assert r_terkini["served_version_id"] == 701
    assert "Pasal 27A" in r_terkini["changed_parts"]
    assert "Pasal 27 ayat (3) (lama)" in r_terkini["deleted_same_number"]
    assert "27A" in r_terkini["article_amendments"]
    assert len(r_terkini["sections"]) == 2

    # Markdown format + include_law_metadata=False
    r_md = mirror.read_law(
        law=16, selector="menimbang, penutup", include_law_metadata=False, response_format="markdown"
    )
    assert "markdown" in r_md and "Menimbang" in r_md["markdown"]
    assert set(r_md["law"].keys()) == {"law_id", "citation"}

    # Rejects source archive selectors
    r_src = mirror.read_law(law="UU 27/2022", selector="source pages 1-5")
    assert r_src["error_code"] == "source_archive_unavailable"

    # Rejects > 6 comma items
    r_many = mirror.read_law(law=16, selector="pasal 1, pasal 2, pasal 3, pasal 4, pasal 5, pasal 6, pasal 7")
    assert r_many["error_code"] == "invalid_selector"

    # Hard 26 KiB wire cap & stateless cursor <= 24 chars pagination
    page1 = mirror.read_law(law="PP 35/2021", selector="pasal 40", max_chars=80_000)
    raw_bytes_1 = len(json.dumps(page1, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert raw_bytes_1 <= V2_MAX_JSON_BYTES
    assert page1["truncated"] is True
    assert page1["next_cursor"] is not None
    assert len(page1["next_cursor"]) <= MAX_CURSOR_LEN

    page2 = mirror.read_law(
        law="PP 35/2021", selector="pasal 40", max_chars=80_000, cursor=page1["next_cursor"]
    )
    raw_bytes_2 = len(json.dumps(page2, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert raw_bytes_2 <= V2_MAX_JSON_BYTES
    assert page2["sections"][0]["text"] != page1["sections"][0]["text"]


# ---------------------------------------------------------------------------
# Tool 5: search_court_decisions
# ---------------------------------------------------------------------------

def test_search_court_decisions_contract_and_joined_dockets(mirror: PasalFrozenMirror) -> None:
    # Verify NO `case_number` parameter in signature
    sig = inspect.signature(mirror.search_court_decisions)
    assert "case_number" not in sig.parameters

    # Rejects lane="mk" with error_code="invalid_lane"
    r_bad_lane = mirror.search_court_decisions(query="ketenagakerjaan", lane="mk")
    assert r_bad_lane["error_code"] == "invalid_lane"
    assert set(r_bad_lane["valid_values"]) == {"puu", "skln", "phpu", "phpkada"}

    # Joined docket lookup via component number
    r_joined = mirror.search_court_decisions(query="21/PUU-I/2003")
    assert r_joined["total"] == 1
    assert r_joined["results"][0]["perkara_number"] == "001-021-022/PUU-I/2003"
    assert r_joined["results"][0]["read_hint"].startswith("read_law(")

    # Filter by reviewed_law + lane + amar + has_dissent
    r_rev = mirror.search_court_decisions(
        reviewed_law="UU 6/2023",
        lane="puu",
        amar="dikabulkan_sebagian",
        has_dissent=True,
    )
    assert r_rev["reviewed_law"]["law_id"] == 60
    assert r_rev["total"] == 1
    hit = r_rev["results"][0]
    assert hit["perkara_number"] == "168/PUU-XXI/2023"
    assert hit["verdict_text"]
    assert hit["affected_pasals"][0]["effect_type"] == "conditionally_unconstitutional"

    # Missing perkara returns case_number_not_found
    r_miss = mirror.search_court_decisions(query="777/PUU-XXII/2024")
    assert r_miss["results"] == []
    assert r_miss["zero_result_reason"] == "case_number_not_found"


# ---------------------------------------------------------------------------
# FastMCP Wire Contract + GET /health
# ---------------------------------------------------------------------------

def test_fastmcp_wire_contract_and_health(mirror: PasalFrozenMirror) -> None:
    mcp = create_mcp_server(mirror=mirror)

    async def _run() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            names = [t.name for t in tools]
            assert names == [
                "resolve_law",
                "search_legal",
                "get_law_context",
                "read_law",
                "search_court_decisions",
                "verify_legal_citations",
            ]
            # Verify tools/list + instructions stays compact (<= 9,500 B)
            tools_payload = json.dumps(
                [t.model_dump() for t in tools], ensure_ascii=False, separators=(",", ":")
            )
            assert len((tools_payload + (mcp.instructions or "")).encode("utf-8")) <= 9500

            # Success envelope: structured_content is None, single JSON text, is_error=False
            ok_res = await client.call_tool("resolve_law", {"reference": "UU 27/2022"}, raise_on_error=False)
            assert ok_res.is_error is False
            assert ok_res.structured_content is None
            parsed_ok = json.loads(ok_res.content[0].text)
            assert parsed_ok["law"]["law_id"] == 16

            # Error envelope: is_error=True, structured_content is None
            err_res = await client.call_tool(
                "search_court_decisions", {"lane": "mk"}, raise_on_error=False
            )
            assert err_res.is_error is True
            assert err_res.structured_content is None
            parsed_err = json.loads(err_res.content[0].text)
            assert parsed_err["error_code"] == "invalid_lane"

        # GET /health endpoint on ASGI app
        app = mcp.http_app(transport="streamable-http", path="/mcp")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as http_client:
            hresp = await http_client.get("/health")
            assert hresp.status_code == 200
            hdata = hresp.json()
            assert hdata["status"] == "ok"
            assert hdata["works_count"] == 15

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Parity Evaluation Suite (N >= 30) & Dockerfiles
# ---------------------------------------------------------------------------

def test_national_parity_suite_builder_and_runner(mirror: PasalFrozenMirror) -> None:
    suite = build_national_parity_suite()
    assert len(suite) >= 30
    by_source: dict[str, int] = {}
    for c in suite:
        by_source[c.source] = by_source.get(c.source, 0) + 1
    assert by_source.get("retrieval_anchor", 0) == 2
    assert by_source.get("golden_hit", 0) == 23
    assert by_source.get("golden_empty", 0) == 6
    assert by_source.get("national_mk", 0) == 10

    # Run against synthetic snapshot and verify report structure + Markdown
    runner = ParityEvalRunner(mirror, cases=suite)
    report = runner.run()
    d = report.to_dict()
    assert d["suite_size"] == len(suite)
    assert 0.0 <= d["metrics"]["recall_at_10"] <= 1.0
    assert 0.0 <= d["metrics"]["hit_at_3"] <= 1.0
    assert 0.0 <= d["metrics"]["mrr_at_10"] <= 1.0
    assert 0.0 <= d["metrics"]["honest_empty_rate"] <= 1.0
    assert 0.0 <= d["metrics"]["junk_at_1"] <= 1.0
    md = report.to_markdown()
    assert "Recall@10" in md and "MRR@10" in md and "Honest-Empty" in md


def test_dockerfiles_have_zero_buildkit_syntax() -> None:
    docker_dir = BENCHMARK_ROOT / "docker"
    expected = [
        "Dockerfile.agent",
        "Dockerfile.verifier",
        "Dockerfile.pasal-mcp",
        "Dockerfile.web-search-mcp",
    ]
    forbidden_tokens = ("# syntax=", "--mount=", "--link", "<<EOF", "<<-EOF")
    for fname in expected:
        p = docker_dir / fname
        assert p.is_file(), f"Missing {p}"
        text = p.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden BuildKit token {tok!r} in {fname}"
    # Verify agent image copies zero sqlite files (ignoring comments) and runs as non-root agent
    agent_lines = [
        ln.strip()
        for ln in (docker_dir / "Dockerfile.agent").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert not any("sqlite" in ln.lower() for ln in agent_lines)
    assert "USER agent" in agent_lines


def test_exporter_exact_ddl_compatibility(tmp_path: Path) -> None:
    """Verify PasalFrozenMirror works natively against export_id_snapshot.py's exact DDL."""
    db_path = tmp_path / "exporter_retrieval_snapshot.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE works (
            work_id INTEGER PRIMARY KEY,
            frbr_uri TEXT NOT NULL UNIQUE,
            slug TEXT NOT NULL,
            regulation_type_code TEXT NOT NULL,
            number TEXT,
            year INTEGER,
            title_id TEXT,
            tentang TEXT,
            publication_state TEXT NOT NULL,
            derived_status TEXT NOT NULL,
            status_certain INTEGER NOT NULL,
            status_reason TEXT
        );
        CREATE VIRTUAL TABLE works_fts USING fts5(
            work_id UNINDEXED, title_id, tentang, frbr_uri, number, year, regulation_type_code, alias_text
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
        CREATE VIRTUAL TABLE nodes_fts USING fts5(
            node_id UNINDEXED, work_id UNINDEXED, node_type UNINDEXED, number, heading, content_text
        );
        CREATE TABLE consolidation_versions (
            id INTEGER PRIMARY KEY,
            work_id INTEGER NOT NULL,
            version_no INTEGER NOT NULL,
            through_amendment_work_id INTEGER NOT NULL,
            applied_amendment_work_ids_json TEXT NOT NULL,
            as_of_date TEXT,
            amender_refs_json TEXT NOT NULL,
            tree_json TEXT NOT NULL,
            completeness_json TEXT NOT NULL,
            is_partial INTEGER NOT NULL,
            pending_total INTEGER NOT NULL
        );
        CREATE TABLE work_relationships (
            id INTEGER PRIMARY KEY,
            source_work_id INTEGER NOT NULL,
            target_work_id INTEGER NOT NULL,
            relationship_code TEXT NOT NULL,
            scope TEXT NOT NULL,
            affected_pasal_json TEXT,
            notes TEXT
        );
        CREATE TABLE work_aliases (
            id INTEGER PRIMARY KEY,
            work_id INTEGER NOT NULL,
            alias TEXT NOT NULL,
            alias_normalized TEXT NOT NULL
        );
        CREATE TABLE court_decision_meta (
            work_id INTEGER PRIMARY KEY,
            perkara_number TEXT NOT NULL,
            perkara_key TEXT NOT NULL UNIQUE,
            joined_keys_json TEXT NOT NULL,
            jenis TEXT NOT NULL,
            jenis_pengujian TEXT,
            amar TEXT,
            decided_at TEXT,
            klasifikasi TEXT,
            lane TEXT NOT NULL,
            year INTEGER,
            has_dissent INTEGER,
            decision_kind TEXT,
            amar_text TEXT
        );
        CREATE TABLE court_decision_affected_pasal (
            id INTEGER PRIMARY KEY,
            decision_work_id INTEGER NOT NULL,
            law_work_id INTEGER NOT NULL,
            pasal_number TEXT NOT NULL,
            kind TEXT NOT NULL,
            effect_type TEXT,
            conditional_meaning TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO works VALUES (16, '/akn/id/act/uu/2022/27', 'uu-27-2022', 'UU', '27', 2022, "
        "'UU 27/2022 Pelindungan Data Pribadi', 'Pelindungan Data Pribadi', 'published', 'berlaku', 1, NULL)"
    )
    conn.execute(
        "INSERT INTO works VALUES (901, '/akn/id/judgment/mk/2023/168-puu-xxi-2023', 'mk-168', 'PUTUSAN_MK', '168/PUU-XXI/2023', 2023, "
        "'Putusan MK 168/PUU-XXI/2023', 'Pengujian UU', 'published', 'berlaku', 1, NULL)"
    )
    conn.execute(
        "INSERT INTO works_fts VALUES (16, 'UU 27/2022 Pelindungan Data Pribadi', 'Pelindungan Data Pribadi', '/akn/id/act/uu/2022/27', '27', '2022', 'UU', 'UU PDP')"
    )
    conn.execute(
        "INSERT INTO document_nodes VALUES (1, 16, 'pasal', '57', 'Pasal 57', NULL, 1, 'Denda administratif paling tinggi 2 persen.')"
    )
    conn.execute(
        "INSERT INTO nodes_fts VALUES (1, 16, 'pasal', '57', 'Pasal 57', 'Denda administratif paling tinggi 2 persen.')"
    )
    conn.execute(
        "INSERT INTO work_aliases VALUES (1, 16, 'UU PDP', 'uu pdp')"
    )
    conn.execute(
        "INSERT INTO consolidation_versions VALUES (1, 16, 1, 16, '[]', '2022-10-17', '{}', ?, '{}', 0, 0)",
        (json.dumps({"nodes": [{"id": 1, "node_type": "pasal", "number": "57", "content_text": "Terkini Pasal 57"}]}),),
    )
    conn.execute(
        "INSERT INTO work_relationships VALUES (1, 901, 16, 'menguji', 'partial', '[\"57\"]', NULL)"
    )
    conn.execute(
        "INSERT INTO court_decision_meta VALUES (901, '168/PUU-XXI/2023', '168-PUU-XXI-2023', '[]', 'PUU', 'materiil', 'dikabulkan_sebagian', '2024-10-31', 'Data Pribadi', 'puu', 2023, 1, 'putusan', 'Mengabulkan sebagian.')"
    )
    conn.execute(
        "INSERT INTO court_decision_affected_pasal VALUES (1, 901, 16, '57', 'pasal', 'conditionally_unconstitutional', 'Tafsir bersyarat')"
    )
    conn.commit()
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.close()

    m = PasalFrozenMirror(db_path)
    try:
        assert m.resolve_law("UU PDP")["law"]["law_id"] == 16
        assert m.search_legal("data pribadi")["results"][0]["law_id"] == 16
        ctx = m.get_law_context("UU 27/2022", detail="relationships")
        assert ctx["law"]["consolidation"]["available"] is True
        assert ctx["constitutional_court_rulings"][0]["perkara_number"] == "168/PUU-XXI/2023"
        ctx_sum = m.get_law_context("UU 27/2022", detail="summary")
        assert ctx_sum["consolidation"]["available"] is True
        rd = m.read_law("UU 27/2022", "pasal 57", versi="terkini")
        assert "Terkini Pasal 57" in rd["sections"][0]["text"]
        mk = m.search_court_decisions(reviewed_law="UU 27/2022")
        assert mk["results"][0]["affected_pasals"][0]["pasal"] == "57"
    finally:
        m.close()


# ---------------------------------------------------------------------------
# Phase 2B Parity & Hardening Tests
# ---------------------------------------------------------------------------


def _build_phase2b_snapshot(db_path: Path) -> Path:
    """Create a synthetic snapshot covering all four Phase 2B parity & hardening scenarios."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    works_rows = [
        # Base law: UU 11/2008 (ITE) — amended by genuine UU 1/2024, plus a spurious mislinked amender
        (11, "/akn/id/act/uu/2008/11", "uu-no-11-tahun-2008", "UU", "11", 2008,
         "Undang-Undang Nomor 11 Tahun 2008 tentang Informasi dan Transaksi Elektronik",
         "Informasi dan Transaksi Elektronik", "berlaku", "diubah", 1, None,
         "2008-04-21", "2008-04-21", "2008-04-21", "LN 2008/58", None, None, 0, None, "published", None),
        # Genuine amender: UU 1/2024 (cites UU 11/2008 after 'Perubahan')
        (124, "/akn/id/act/uu/2024/1", "uu-no-1-tahun-2024", "UU", "1", 2024,
         "Undang-Undang Nomor 1 Tahun 2024 tentang Perubahan Kedua Atas Undang-Undang Nomor 11 Tahun 2008",
         "Perubahan Kedua Informasi dan Transaksi Elektronik", "berlaku", "berlaku", 1, None,
         "2024-01-02", "2024-01-02", "2024-01-02", "LN 2024/1", None, None, 0, None, "published", None),
        # Spurious amender mislinked to UU 11/2008 (title explicitly amends UU 77/1999)
        (199, "/akn/id/act/uu/2024/99", "uu-no-99-tahun-2024", "UU", "99", 2024,
         "Undang-Undang Nomor 99 Tahun 2024 tentang Perubahan Atas Undang-Undang Nomor 77 Tahun 1999",
         "Perubahan UU 77/1999", "berlaku", "berlaku", 1, None,
         "2024-05-01", None, None, None, None, None, 0, None, "published", None),
        # PP 79/1998 (berlaku, with spurious diubah_oleh edge to an amender of PP 44/1997)
        (79, "/akn/id/act/pp/1998/79", "pp-no-79-tahun-1998", "PP", "79", 1998,
         "Peraturan Pemerintah Nomor 79 Tahun 1998 tentang Pengaturan Contoh",
         "Pengaturan Contoh", "berlaku", "berlaku", 1, None,
         "1998-10-12", None, None, None, None, None, 0, None, "published", None),
        (1505, "/akn/id/act/pp/2005/15", "pp-no-15-tahun-2005", "PP", "15", 2005,
         "Peraturan Pemerintah Nomor 15 Tahun 2005 tentang Perubahan Atas Peraturan Pemerintah Nomor 44 Tahun 1997",
         "Perubahan PP 44/1997", "berlaku", "berlaku", 1, None,
         "2005-03-21", None, None, None, None, None, 0, None, "published", None),
        # Amending statute with embedded inserted article Pasal 60B inside Pasal I angka 13
        (423, "/akn/id/act/uu/2023/4", "uu-no-4-tahun-2023", "UU", "4", 2023,
         "Undang-Undang Nomor 4 Tahun 2023 tentang Pengembangan dan Penguatan Sektor Keuangan",
         "Pengembangan dan Penguatan Sektor Keuangan", "berlaku", "berlaku", 1, None,
         "2023-01-12", None, None, None, None, None, 0, None, "published", None),
        # Upstream parent laws & implementing regulations for upstream_parent_warnings
        (201, "/akn/id/act/uu/1992/7", "uu-no-7-tahun-1992", "UU", "7", 1992,
         "Undang-Undang Nomor 7 Tahun 1992 tentang Perbankan Lama",
         "Perbankan Lama", "dicabut", "dicabut", 1, "Dicabut seluruhnya oleh UU 4/2023",
         "1992-03-25", None, None, None, None, None, 0, None, "published", None),
        (202, "/akn/id/act/pp/1999/29", "pp-no-29-tahun-1999", "PP", "29", 1999,
         "Peraturan Pemerintah Nomor 29 Tahun 1999 tentang Pembelian Saham Bank Umum",
         "Pembelian Saham Bank Umum", "berlaku", "berlaku", 1, None,
         "1999-05-07", None, None, None, None, None, 0, None, "published", None),
        (203, "/akn/id/act/uu/2004/24", "uu-no-24-tahun-2004", "UU", "24", 2004,
         "Undang-Undang Nomor 24 Tahun 2004 tentang Lembaga Penjamin Simpanan",
         "Lembaga Penjamin Simpanan", "berlaku", "diubah", 1, "Sebagian dicabut oleh UU 4/2023",
         "2004-09-22", None, None, None, None, None, 0, None, "published", None),
        (204, "/akn/id/act/perpres/2010/10", "perpres-no-10-tahun-2010", "PERPRES", "10", 2010,
         "Peraturan Presiden Nomor 10 Tahun 2010 tentang Pelaksanaan LPS",
         "Pelaksanaan LPS", "berlaku", "berlaku", 1, None,
         "2010-02-01", None, None, None, None, None, 0, None, "published", None),
        (205, "/akn/id/act/uu/2022/27", "uu-no-27-tahun-2022", "UU", "27", 2022,
         "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
         "Pelindungan Data Pribadi", "berlaku", "berlaku", 1, None,
         "2022-10-17", None, None, None, None, None, 0, None, "published", None),
        (206, "/akn/id/act/pp/2024/50", "pp-no-50-tahun-2024", "PP", "50", 2024,
         "Peraturan Pemerintah Nomor 50 Tahun 2024 tentang Pelaksanaan Pelindungan Data Pribadi",
         "Pelaksanaan Pelindungan Data Pribadi", "berlaku", "berlaku", 1, None,
         "2024-06-01", None, None, None, None, None, 0, None, "published", None),
        (207, "/akn/id/act/permen/2020/5", "permen-no-5-tahun-2020", "PERMEN", "5", 2020,
         "Peraturan Menteri Nomor 5 Tahun 2020 tentang Penyelenggara Sistem Elektronik",
         "Penyelenggara Sistem Elektronik", "berlaku", "berlaku", 1, None,
         "2020-11-24", None, None, None, None, None, 0, None, "published", None),
        (208, "/akn/id/act/uu/1999/10", "uu-no-10-tahun-1999", "UU", "10", 1999,
         "Undang-Undang Nomor 10 Tahun 1999 tentang Instrumen Tidak Berlaku",
         "Instrumen Tidak Berlaku", "tidak_berlaku", "tidak_berlaku", 1, None,
         "1999-01-01", None, None, None, None, None, 0, None, "published", None),
        # High-numbered MK work_ids (testing integer work_id coercion + MK propagation + ditolak upheld summary)
        (656760, "/akn/id/judgment/mk/2024/105-puu-xxii-2024", "putusan-mk-105-puu-xxii-2024",
         "PUTUSAN_MK", "105/PUU-XXII/2024", 2024,
         "Putusan Mahkamah Konstitusi Nomor 105/PUU-XXII/2024",
         "Pengujian UU 1/2024 Perubahan Kedua UU ITE", "berlaku", "berlaku", 1, None,
         "2025-04-29", None, None, None, None, None, 0, None, "published", None),
        # MK linked to BOTH UU 11/2008 (direct) and UU 1/2024 (amender) — direct must win dedup
        (656761, "/akn/id/judgment/mk/2024/110-puu-xxii-2024", "putusan-mk-110-puu-xxii-2024",
         "PUTUSAN_MK", "110/PUU-XXII/2024", 2024,
         "Putusan Mahkamah Konstitusi Nomor 110/PUU-XXII/2024",
         "Pengujian langsung UU 11/2008 dan UU 1/2024", "berlaku", "berlaku", 1, None,
         "2025-05-15", None, None, None, None, None, 0, None, "published", None),
        # MK linked ONLY to spurious amender 199 — must NOT propagate onto UU 11/2008
        (656762, "/akn/id/judgment/mk/2024/111-puu-xxii-2024", "putusan-mk-111-puu-xxii-2024",
         "PUTUSAN_MK", "111/PUU-XXII/2024", 2024,
         "Putusan Mahkamah Konstitusi Nomor 111/PUU-XXII/2024",
         "Pengujian UU 99/2024 (spurious)", "berlaku", "berlaku", 1, None,
         "2025-06-01", None, None, None, None, None, 0, None, "published", None),
        # 4 ditolak MK rulings + 1 tidak_diterima ruling on UU 27/2022 (work 205)
        (656771, "/akn/id/judgment/mk/2023/11-puu-xxi-2023", "putusan-mk-11-puu-xxi-2023",
         "PUTUSAN_MK", "11/PUU-XXI/2023", 2023, "Putusan MK 11/PUU-XXI/2023", "Uji UU PDP",
         "berlaku", "berlaku", 1, None, "2023-03-01", None, None, None, None, None, 0, None, "published", None),
        (656772, "/akn/id/judgment/mk/2023/22-puu-xxi-2023", "putusan-mk-22-puu-xxi-2023",
         "PUTUSAN_MK", "22/PUU-XXI/2023", 2023, "Putusan MK 22/PUU-XXI/2023", "Uji UU PDP",
         "berlaku", "berlaku", 1, None, "2023-06-01", None, None, None, None, None, 0, None, "published", None),
        (656773, "/akn/id/judgment/mk/2024/33-puu-xxii-2024", "putusan-mk-33-puu-xxii-2024",
         "PUTUSAN_MK", "33/PUU-XXII/2024", 2024, "Putusan MK 33/PUU-XXII/2024", "Uji UU PDP",
         "berlaku", "berlaku", 1, None, "2024-08-01", None, None, None, None, None, 0, None, "published", None),
        (656774, "/akn/id/judgment/mk/2025/44-puu-xxiii-2025", "putusan-mk-44-puu-xxiii-2025",
         "PUTUSAN_MK", "44/PUU-XXIII/2025", 2025, "Putusan MK 44/PUU-XXIII/2025", "Uji UU PDP",
         "berlaku", "berlaku", 1, None, "2025-09-01", None, None, None, None, None, 0, None, "published", None),
        (656775, "/akn/id/judgment/mk/2025/55-puu-xxiii-2025", "putusan-mk-55-puu-xxiii-2025",
         "PUTUSAN_MK", "55/PUU-XXIII/2025", 2025, "Putusan MK 55/PUU-XXIII/2025", "Uji UU PDP",
         "berlaku", "berlaku", 1, None, "2025-10-01", None, None, None, None, None, 0, None, "published", None),
    ]
    conn.executemany(
        "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        works_rows,
    )

    nodes_rows = [
        # UU 4/2023 (423): preamble + Pasal I + angka 13 defining embedded Pasal 60B + mere cross-ref Pasal 10
        (4001, 423, None, "menimbang", None, "Menimbang",
         "Menimbang bahwa sektor keuangan memerlukan pengawasan perbankan dan sanksi administratif terpadu.", 1, 0, "menimbang"),
        (4002, 423, None, "pasal", "I", "Pasal I",
         "Beberapa ketentuan dalam Undang-Undang Perbankan diubah sebagai berikut:", 2, 0, "pasal:I"),
        (4003, 423, 4002, "angka", "12", "Angka 12",
         "Ketentuan Pasal 60A diubah mengenai kewajiban pelaporan transaksi derivatif dan sanksi administratif.", 3, 0, "pasal:I/angka:12"),
        (4004, 423, 4002, "angka", "13", "Angka 13",
         "Di antara Pasal 60A dan Pasal 61 disisipkan 1 (satu) pasal, yakni Pasal 60B sehingga berbunyi sebagai berikut:\n"
         "Pasal 60B\n"
         "(1) Setiap penyelenggara inovasi teknologi sektor keuangan wajib melindungi konsumen.\n"
         "(2) Pelanggaran terhadap kewajiban sebagaimana dimaksud pada ayat (1) dikenai sanksi administratif.",
         4, 0, "pasal:I/angka:13"),
        (4005, 423, None, "pasal", "10", "Pasal 10",
         "Ketentuan pelaksanaan sanksi administratif sebagaimana dimaksud dalam Pasal 60B diatur lebih lanjut dengan Peraturan OJK.",
         5, 0, "pasal:10"),
        (4006, 423, 4005, "ayat", "1", "Ayat (1)",
         "Sanksi administratif bagi penyelenggara meliputi peringatan tertulis dan denda administratif.",
         6, 0, "pasal:10/ayat:1"),
        (4007, 423, 4005, "ayat", "2", "Ayat (2)",
         "Pengenaan sanksi administratif memperhatikan tingkat pelanggaran konsumen.",
         7, 0, "pasal:10/ayat:2"),

        # MK 105/PUU-XXII/2024 (656760) nodes
        (6001, 656760, None, "pertimbangan", None, "Pertimbangan Hukum",
         "Mahkamah menimbang frasa 'orang lain' dalam Pasal 27A UU 1/2024 tidak mencakup lembaga pemerintah.", 1, 0, "pertimbangan"),
        (6002, 656760, None, "amar", None, "Amar Putusan",
         "Mengadili: Mengabulkan permohonan Pemohon untuk sebagian terhadap frasa 'orang lain' dalam Pasal 27A UU 1/2024.", 2, 0, "amar"),
    ]
    conn.executemany(
        "INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
        nodes_rows,
    )

    conn.executemany(
        "INSERT INTO work_relationships (id, source_work_id, target_work_id, relationship_type, scope, affected_pasal, notes) VALUES (?,?,?,?,?,?,?)",
        [
            # UU 11/2008 amended by genuine UU 1/2024 and spurious UU 99/2024
            (1, 11, 124, "diubah_oleh", "partial", json.dumps(["27A"]), "Perubahan kedua"),
            (2, 11, 199, "diubah_oleh", "partial", None, "Spurious mislinked edge"),
            # PP 79/1998 spurious diubah_oleh to PP 15/2005 (which amends PP 44/1997!)
            (3, 79, 1505, "diubah_oleh", "partial", None, "Spurious amender"),
            # MK 656760 reviews ONLY UU 1/2024 (must propagate to UU 11/2008!)
            (4, 656760, 124, "menguji", "partial", json.dumps(["27A"]), "Uji Pasal 27A UU 1/2024"),
            # MK 656761 reviews BOTH UU 11/2008 (direct) and UU 1/2024 (indirect -> direct wins)
            (5, 656761, 11, "menguji", "partial", json.dumps(["27"]), "Direct"),
            (6, 656761, 124, "menguji", "partial", json.dumps(["27"]), "Indirect duplicate"),
            # MK 656762 reviews ONLY spurious amender 199 (must NOT propagate to UU 11/2008)
            (7, 656762, 199, "menguji", "partial", json.dumps(["1"]), "Spurious"),
            # 4 ditolak + 1 tidak_diterima on UU 27/2022 (205)
            (8, 656771, 205, "menguji", "unknown", None, None),
            (9, 656772, 205, "menguji", "unknown", None, None),
            (10, 656773, 205, "menguji", "unknown", None, None),
            (11, 656774, 205, "menguji", "unknown", None, None),
            (12, 656775, 205, "menguji", "unknown", None, None),
            # Implementing regulation -> parent relationships
            (13, 202, 201, "melaksanakan", "full", None, "PP 29/1999 executes revoked UU 7/1992"),
            (14, 201, 423, "dicabut_oleh", "full", None, "UU 7/1992 revoked by UU 4/2023"),
            (15, 204, 203, "melaksanakan", "full", None, "Perpres 10/2010 executes partially repealed UU 24/2004"),
            (16, 203, 423, "dicabut_oleh", "partial", json.dumps(["12"]), "Partial repeal of UU 24/2004"),
            (17, 206, 205, "melaksanakan", "full", None, "PP 50/2024 executes active UU 27/2022"),
            (18, 207, 208, "melaksanakan", "full", None, "Permen 5/2020 executes tidak_berlaku UU 10/1999"),
        ],
    )

    conn.executemany(
        "INSERT INTO court_decision_meta VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (656760, "105/PUU-XXII/2024", "105-PUU-XXII-2024", "puu", "putusan",
             "dikabulkan_sebagian", "Mengabulkan permohonan Pemohon untuk sebagian.",
             "materiil", 0, 2024, "2025-04-29", "Pengujian Pasal 27A UU 1/2024", None),
            (656761, "110/PUU-XXII/2024", "110-PUU-XXII-2024", "puu", "putusan",
             "dikabulkan_sebagian", "Mengabulkan sebagian atas UU 11/2008.",
             "materiil", 0, 2024, "2025-05-15", "Pengujian langsung UU 11/2008", None),
            (656762, "111/PUU-XXII/2024", "111-PUU-XXII-2024", "puu", "putusan",
             "dikabulkan_sebagian", "Mengabulkan sebagian atas UU 99/2024.",
             "materiil", 0, 2024, "2025-06-01", "Pengujian UU 99/2024", None),
            (656771, "11/PUU-XXI/2023", "11-PUU-XXI-2023", "puu", "putusan",
             "ditolak", "Menolak permohonan Pemohon untuk seluruhnya.",
             "materiil", 0, 2023, "2023-03-01", "Ditolak 1", None),
            (656772, "22/PUU-XXI/2023", "22-PUU-XXI-2023", "puu", "putusan",
             "ditolak", "Menolak permohonan Pemohon untuk seluruhnya.",
             "materiil", 0, 2023, "2023-06-01", "Ditolak 2", None),
            (656773, "33/PUU-XXII/2024", "33-PUU-XXII-2024", "puu", "putusan",
             "ditolak", "Menolak permohonan Pemohon untuk seluruhnya.",
             "materiil", 0, 2024, "2024-08-01", "Ditolak 3", None),
            (656774, "44/PUU-XXIII/2025", "44-PUU-XXIII-2025", "puu", "putusan",
             "ditolak", "Menolak permohonan Pemohon untuk seluruhnya.",
             "materiil", 0, 2025, "2025-09-01", "Ditolak 4", None),
            (656775, "55/PUU-XXIII/2025", "55-PUU-XXIII-2025", "puu", "putusan",
             "tidak_diterima", "Menyatakan permohonan Pemohon tidak dapat diterima.",
             "formil", 0, 2025, "2025-10-01", "Tidak diterima", None),
        ],
    )

    conn.executemany(
        "INSERT INTO court_decision_affected_pasal VALUES (?,?,?,?,?,?)",
        [
            (1, 656760, 124, "27A", "conditionally_unconstitutional", "Frasa 'orang lain' mengecualikan lembaga pemerintah"),
            (2, 656761, 11, "27", "conditionally_unconstitutional", "Direct on UU 11/2008"),
            (3, 656761, 124, "27", "conditionally_unconstitutional", "Indirect duplicate on UU 1/2024"),
            (4, 656762, 199, "1", "unconstitutional", "Spurious amender ruling"),
        ],
    )

    # Populate works_fts
    for w in works_rows:
        wid, reg, num, yr, title, about = w[0], w[3], w[4], w[5], w[6], w[7]
        cit = f"{reg} {num}/{yr}"
        conn.execute(
            "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?,?,?,?,?)",
            (wid, cit, title, about or "", ""),
        )

    # Populate document_nodes_fts EXCEPT deliberately omit node 4004 ("Pasal 60B") from FTS
    # so the test proves substring/regex fallback succeeds when FTS returns 0 hits for "60B"!
    for n in nodes_rows:
        if n[0] == 4004:
            continue
        conn.execute(
            "INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text) VALUES (?,?,?,?,?,?)",
            (n[0], n[1], n[3], n[4] or "", n[5] or "", n[6] or ""),
        )

    conn.commit()
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("VACUUM;")
    conn.close()
    return db_path


@pytest.fixture(scope="module")
def phase2b_mirror(tmp_path_factory: pytest.TempPathFactory) -> PasalFrozenMirror:
    db = tmp_path_factory.mktemp("p2b") / "phase2b_snapshot.sqlite"
    _build_phase2b_snapshot(db)
    m = PasalFrozenMirror(db)
    yield m
    m.close()


def test_multithreaded_concurrency_and_int_mk_work_id_coercion(
    phase2b_mirror: PasalFrozenMirror,
) -> None:
    """Fix 1: >= 8 concurrent read_law + get_law_context + search_legal calls with zero InterfaceErrors,
    plus int & numeric-string MK work_id coercion across all tools and FastMCP wire layer."""
    # Direct int & numeric-string MK work_id calls
    for ref in (656760, "656760"):
        rd = phase2b_mirror.read_law(law=ref, selector="amar")
        assert "error_code" not in rd
        assert rd["law"]["law_id"] == 656760
        assert any("Pasal 27A" in s["text"] for s in rd["sections"])

        ctx = phase2b_mirror.get_law_context(law=ref, detail="summary")
        assert "error_code" not in ctx
        assert ctx["law"]["law_id"] == 656760
        assert ctx["decision_meta"]["perkara_number"] == "105/PUU-XXII/2024"

        sr_law = phase2b_mirror.search_legal(query="Pasal 27A", law=ref)
        assert "error_code" not in sr_law
        assert sr_law["law"]["law_id"] == 656760
        assert sr_law["results"]

        sr_lid = phase2b_mirror.search_legal(query="Pasal 27A", law_id=ref)
        assert "error_code" not in sr_lid
        assert sr_lid["law"]["law_id"] == 656760
        assert sr_lid["results"]

    # Reject non-positive / boolean law_ids cleanly
    assert phase2b_mirror.read_law(law=0, selector="amar")["error_code"] == "invalid_law_id"
    assert phase2b_mirror.read_law(law="-5", selector="amar")["error_code"] == "invalid_law_id"
    assert phase2b_mirror.get_law_context(law=True)["error_code"] == "invalid_law_id"
    assert phase2b_mirror.search_legal(query="uji", law_id=-1)["error_code"] == "invalid_law_id"

    # Multi-threaded concurrency stress test: 16 worker threads synchronized at a barrier
    num_workers = 16
    barrier = threading.Barrier(num_workers)
    errors: list[BaseException] = []

    def _worker(idx: int) -> dict:
        barrier.wait(timeout=5.0)
        if idx % 4 == 0:
            res = phase2b_mirror.read_law(law=656760, selector="amar")
            assert res["law"]["law_id"] == 656760 and res["sections"]
            return res
        if idx % 4 == 1:
            res = phase2b_mirror.get_law_context(law=656760, detail="summary")
            assert res["law"]["law_id"] == 656760
            return res
        if idx % 4 == 2:
            res = phase2b_mirror.get_law_context(law="UU 11/2008", detail="relationships")
            assert res["law"]["law_id"] == 11
            return res
        res = phase2b_mirror.read_law(law=423, selector="pasal 60B")
        assert res["law"]["law_id"] == 423 and res["sections"]
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(_worker, i) for i in range(num_workers)]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
    assert errors == [], f"Concurrent SQLite failures: {errors!r}"

    # Verify FastMCP wire contract accepts integer & numeric-string MK work_id under concurrent gather
    mcp = create_mcp_server(mirror=phase2b_mirror)

    async def _run_concurrent_mcp() -> None:
        async with Client(mcp) as client:
            calls = [
                client.call_tool("read_law", {"law": 656760, "selector": "amar"}, raise_on_error=False),
                client.call_tool("read_law", {"law": "656760", "selector": "amar"}, raise_on_error=False),
                client.call_tool("get_law_context", {"law": 656760, "detail": "summary"}, raise_on_error=False),
                client.call_tool("search_legal", {"query": "Pasal 27A", "law": 656760}, raise_on_error=False),
                client.call_tool("search_legal", {"query": "Pasal 27A", "law_id": "656760"}, raise_on_error=False),
                client.call_tool("resolve_law", {"reference": 656760}, raise_on_error=False),
                client.call_tool("get_law_context", {"law": 11, "detail": "relationships"}, raise_on_error=False),
                client.call_tool("read_law", {"law": 423, "selector": "pasal 60B"}, raise_on_error=False),
            ]
            responses = await asyncio.gather(*calls)
            for resp in responses:
                assert resp.is_error is False, resp.content[0].text

    asyncio.run(_run_concurrent_mcp())


def test_is_genuine_amender_filters_spurious_relationships(
    phase2b_mirror: PasalFrozenMirror,
) -> None:
    """Fix 2: _is_genuine_amender filters spurious incoming amended_by rows so
    get_law_context(detail='relationships') never contradicts law.status."""
    # Direct unit checks on _is_genuine_amender
    spurious_title = (
        "Peraturan Pemerintah Nomor 15 Tahun 2005 tentang Perubahan Atas "
        "Peraturan Pemerintah Nomor 44 Tahun 1997"
    )
    genuine_title = (
        "Peraturan Pemerintah Nomor 20 Tahun 2001 tentang Perubahan Atas "
        "Peraturan Pemerintah Nomor 079 Tahun 1998"
    )
    assert _is_genuine_amender(spurious_title, "79", 1998) is False
    assert _is_genuine_amender(genuine_title, "79", 1998) is True
    assert _is_genuine_amender(genuine_title, "079", "1998") is True
    # Fail-safe True when unparseable or subject identity missing
    assert _is_genuine_amender("UU Cipta Kerja", "79", 1998) is True
    assert _is_genuine_amender(spurious_title, None, 1998) is True
    assert _is_genuine_amender(spurious_title, "79", None) is True

    # PP 79/1998 has status='berlaku' and only a spurious diubah_oleh edge -> must be empty!
    rel_pp = phase2b_mirror.get_law_context(law="PP 79/1998", detail="relationships")
    assert rel_pp["law"]["status"] == "berlaku"
    assert rel_pp["relationships"]["amended_by"] == []
    assert rel_pp["latest_amendment"] is None

    sum_pp = phase2b_mirror.get_law_context(law="PP 79/1998", detail="summary")
    assert sum_pp["status"] == "berlaku"
    assert sum_pp["amendments_total"] == 0
    assert sum_pp["latest_amendment"] is None

    # UU 11/2008 has BOTH genuine UU 1/2024 and spurious UU 99/2024 -> only UU 1/2024 survives!
    rel_ite = phase2b_mirror.get_law_context(law="UU 11/2008", detail="relationships")
    amender_ids = [a["law_id"] for a in rel_ite["relationships"]["amended_by"]]
    assert amender_ids == [124]
    assert rel_ite["latest_amendment"]["law_id"] == 124


def test_law_scoped_search_pasal_ranking_alnum_fallback_and_embedded_read_law(
    phase2b_mirror: PasalFrozenMirror,
) -> None:
    """Fix 3: Law-scoped search returns ranked pasal/ayat hits (not preamble),
    falls back to substring/regex scan on alphanumeric tokens like 60B when FTS misses,
    and read_law matches embedded inserted articles via embedded_amending_clause."""
    # 1. Law-scoped topic search returns ranked pasal/ayat/angka hits above preamble (menimbang)
    sr_topic = phase2b_mirror.search_legal(query="sanksi administratif", law="UU 4/2023")
    assert sr_topic["law"]["law_id"] == 423
    assert len(sr_topic["results"]) >= 3
    top_hit = sr_topic["results"][0]
    assert top_hit.get("node_type") in ("pasal", "ayat", "angka")
    assert top_hit.get("pasal") and top_hit["pasal"] != "Menimbang"
    assert any(r.get("pasal") == "Pasal 10 ayat (1)" for r in sr_topic["results"])

    # 2. Alphanumeric article token ("60B" and "Pasal 60B") succeeds on first call
    #    even though node 4004 was deliberately omitted from document_nodes_fts!
    for q in ("60B", "Pasal 60B"):
        sr_60b = phase2b_mirror.search_legal(query=q, law=423)
        assert sr_60b["results"], f"Expected fallback hit for {q!r}"
        first = sr_60b["results"][0]
        assert first["law_id"] == 423
        assert "Pasal I angka 13" in (first.get("pasal") or "")
        assert "60B" in first["snippet"]

    # 3. read_law selector="pasal 60B" and "pasal I > pasal 60B" resolve enclosing angka 13
    for sel in ("pasal 60B", "pasal I > pasal 60B"):
        rd = phase2b_mirror.read_law(law=423, selector=sel)
        assert "error_code" not in rd
        assert "missing" not in rd
        assert rd.get("matched_via") == "embedded_amending_clause"
        assert len(rd["sections"]) == 1
        sec = rd["sections"][0]
        assert sec["matched_via"] == "embedded_amending_clause"
        assert "Pasal 60B" in sec["text"]
        assert "inovasi teknologi sektor keuangan" in sec["text"]

    # 4. Non-existent article with no defining clause still reports missing cleanly
    rd_miss = phase2b_mirror.read_law(law=423, selector="pasal 99Z")
    assert rd_miss["sections"] == []
    assert rd_miss["missing"] == ["pasal 99Z"]
    assert "matched_via" not in rd_miss


def test_mk_amending_propagation_ditolak_upheld_summary_and_upstream_parent_warnings(
    phase2b_mirror: PasalFrozenMirror,
) -> None:
    """Fix 4: Amending-law MK propagation, ditolak merits-upheld summary, and upstream_parent_warnings."""
    # 4A. Amending-law MK propagation in get_law_context and search_court_decisions
    ctx_ite_sum = phase2b_mirror.get_law_context(law="UU 11/2008", detail="summary")
    by_perkara_sum = {r["perkara_number"]: r for r in ctx_ite_sum["constitutional_court_rulings"]}
    assert "105/PUU-XXII/2024" in by_perkara_sum
    assert by_perkara_sum["105/PUU-XXII/2024"]["via_amending_law_id"] == 124
    assert by_perkara_sum["105/PUU-XXII/2024"]["via_amending_law"] == "UU 1/2024"
    # Direct ruling wins dedup with NO via_amending_law*
    assert "110/PUU-XXII/2024" in by_perkara_sum
    assert "via_amending_law_id" not in by_perkara_sum["110/PUU-XXII/2024"]
    assert "via_amending_law" not in by_perkara_sum["110/PUU-XXII/2024"]
    # Ruling on spurious amender 199 must NOT propagate
    assert "111/PUU-XXII/2024" not in by_perkara_sum

    ctx_ite_rel = phase2b_mirror.get_law_context(law="UU 11/2008", detail="relationships")
    by_perkara_rel = {r["perkara_number"]: r for r in ctx_ite_rel["constitutional_court_rulings"]}
    assert by_perkara_rel["105/PUU-XXII/2024"]["via_amending_law"] == "UU 1/2024"
    assert "111/PUU-XXII/2024" not in by_perkara_rel

    # search_court_decisions(reviewed_law="UU 11/2008") propagates genuine amender rulings
    mk_res = phase2b_mirror.search_court_decisions(reviewed_law="UU 11/2008")
    mk_by_id = {r["law_id"]: r for r in mk_res["results"]}
    assert set(mk_by_id.keys()) == {656760, 656761}
    assert mk_by_id[656760]["via_amending_law_id"] == 124
    assert mk_by_id[656760]["via_amending_law"] == "UU 1/2024"
    assert "via_amending_law_id" not in mk_by_id[656761]
    assert "via_amending_law" not in mk_by_id[656761]

    # Exact perkara lookup combined with reviewed_law="UU 11/2008" finds propagated ruling with no conflict
    mk_exact = phase2b_mirror.search_court_decisions(
        query="105/PUU-XXII/2024", reviewed_law="UU 11/2008"
    )
    assert mk_exact["total"] == 1
    assert "notices" not in mk_exact
    assert mk_exact["results"][0]["via_amending_law_id"] == 124
    assert mk_exact["results"][0]["via_amending_law"] == "UU 1/2024"

    # 4B. ditolak merits-upheld summary in get_law_context(detail="summary")
    ctx_pdp = phase2b_mirror.get_law_context(law=205, detail="summary")
    assert ctx_pdp["constitutional_court_upheld_count"] == 4
    assert ctx_pdp["constitutional_court_upheld_perkara"] == [
        "44/PUU-XXIII/2025",
        "33/PUU-XXII/2024",
        "22/PUU-XXI/2023",
    ]
    # Law with zero ditolak reviews omits both keys cleanly
    assert "constitutional_court_upheld_count" not in ctx_ite_sum
    assert "constitutional_court_upheld_perkara" not in ctx_ite_sum

    # 4C. upstream_parent_warnings for implementing regulations (PP / PERPRES / PERMEN)
    # Revoked parent (UU 7/1992 dicabut) -> PP 29/1999 gets upstream repeal warning
    for det in ("summary", "relationships"):
        ctx_pp_rev = phase2b_mirror.get_law_context(law=202, detail=det)
        warns = ctx_pp_rev.get("upstream_parent_warnings")
        assert warns and len(warns) == 1
        assert warns[0]["parent_law_id"] == 201
        assert warns[0]["parent_law"] == "UU 7/1992"
        assert warns[0]["parent_status"] == "dicabut"
        assert "parent_status_reason" not in warns[0]
        assert "sepanjang tidak bertentangan" in warns[0]["note"].lower()
        assert "conflict" in warns[0]["note"].lower()
        assert {"law_id": 423, "citation": "UU 4/2023"} in (warns[0].get("repealed_by") or [])

    # Partially repealed parent (UU 24/2004) -> Perpres 10/2010 gets partial_repeal warning
    ctx_perpres = phase2b_mirror.get_law_context(law=204, detail="summary")
    warns_p = ctx_perpres.get("upstream_parent_warnings")
    assert warns_p and len(warns_p) == 1
    assert warns_p[0]["parent_law_id"] == 203
    assert warns_p[0]["parent_status_reason"] == "partial_repeal"
    assert "sepanjang tidak bertentangan" in warns_p[0]["note"].lower()

    # Tidak_berlaku parent (UU 10/1999) -> Permen 5/2020 gets upstream repeal warning
    ctx_permen = phase2b_mirror.get_law_context(law=207, detail="summary")
    warns_m = ctx_permen.get("upstream_parent_warnings")
    assert warns_m and len(warns_m) == 1
    assert warns_m[0]["parent_law_id"] == 208
    assert warns_m[0]["parent_status"] == "tidak_berlaku"
    assert "sepanjang tidak bertentangan" in warns_m[0]["note"].lower()

    # Healthy parent (UU 27/2022 berlaku) -> PP 50/2024 gets NO warning
    ctx_pp_ok = phase2b_mirror.get_law_context(law=206, detail="summary")
    assert "upstream_parent_warnings" not in ctx_pp_ok

    # Non-implementing statute (UU 11/2008) gets NO upstream_parent_warnings
    assert "upstream_parent_warnings" not in ctx_ite_sum


def test_partially_struck_and_perppu_ratification_edges(tmp_path: Path) -> None:
    """Phase 3D mirror parity: partially_struck effect_note & menetapkan/ditetapkan_menjadi_uu."""
    db_path = tmp_path / "phase3d_mirror.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE works (
            work_id INTEGER PRIMARY KEY,
            slug TEXT,
            regulation_type_code TEXT,
            number TEXT,
            year INTEGER,
            title_id TEXT,
            frbr_uri TEXT,
            status TEXT,
            derived_status TEXT,
            status_certain INTEGER,
            content_integrity TEXT
        );
        CREATE TABLE document_nodes (
            id INTEGER PRIMARY KEY,
            work_id INTEGER,
            parent_id INTEGER,
            node_type TEXT,
            number TEXT,
            heading TEXT,
            content_text TEXT,
            sort_order INTEGER,
            is_deleted INTEGER DEFAULT 0
        );
        CREATE TABLE work_relationships (
            id INTEGER PRIMARY KEY,
            source_work_id INTEGER,
            target_work_id INTEGER,
            relationship_code TEXT,
            scope TEXT,
            affected_pasal_json TEXT,
            notes TEXT
        );
        CREATE TABLE court_decision_meta (
            work_id INTEGER PRIMARY KEY,
            perkara_number TEXT,
            perkara_key TEXT,
            joined_keys_json TEXT,
            jenis TEXT,
            jenis_pengujian TEXT,
            amar TEXT,
            decided_at TEXT,
            klasifikasi TEXT,
            lane TEXT,
            year INTEGER,
            has_dissent INTEGER,
            decision_kind TEXT,
            amar_text TEXT
        );
        CREATE TABLE court_decision_affected_pasal (
            id INTEGER PRIMARY KEY,
            decision_work_id INTEGER,
            law_work_id INTEGER,
            base_law_work_id INTEGER,
            pasal_number TEXT,
            scope_text TEXT,
            kind TEXT,
            amar TEXT,
            effect_type TEXT,
            conditional_meaning TEXT
        );
        """
    )
    conn.executemany(
        "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            (105, "uu-no-6-tahun-2023", "UU", "6", 2023,
             "Undang-Undang Nomor 6 Tahun 2023 tentang Penetapan Perppu 2 Tahun 2022 Menjadi UU",
             "/akn/id/act/uu/2023/6", "berlaku", "berlaku", 1, None),
            (103, "perppu-no-2-tahun-2022", "PERPPU", "2", 2022,
             "Peraturan Pemerintah Pengganti Undang-Undang Nomor 2 Tahun 2022 tentang Cipta Kerja",
             "/akn/id/act/perppu/2022/2", "berlaku", "berlaku", 1, None),
            (300, "uu-no-17-tahun-2023", "UU", "17", 2023,
             "Undang-Undang Nomor 17 Tahun 2023 tentang Kesehatan",
             "/akn/id/act/uu/2023/17", "berlaku", "berlaku", 1, None),
            (900, "puu-mk-100-2024", "PUTUSAN_MK", "100", 2024,
             "Putusan MK Nomor 100/PUU-XXII/2024",
             "/akn/id/judgment/puu-mk/2024/100", "berlaku", "berlaku", 1, None),
        ],
    )
    conn.execute(
        "INSERT INTO document_nodes VALUES (1, 300, NULL, 'pasal', '308', NULL, 'Isi Pasal 308.', 1, 0)"
    )
    conn.executemany(
        "INSERT INTO work_relationships VALUES (?,?,?,?,?,?,?)",
        [
            (1, 105, 103, "menetapkan", "full", None, "Ratification"),
            (2, 103, 105, "ditetapkan_menjadi_uu", "full", None, "Ratified"),
            (3, 900, 300, "menguji", "partial", json.dumps(["308"]), "MK 100/PUU-XXII/2024"),
        ],
    )
    conn.execute(
        "INSERT INTO court_decision_meta VALUES (900, '100/PUU-XXII/2024', '100-PUU-XXII-2024', '[]', 'PUU', 'materiil', 'dikabulkan_sebagian', '2025-04-29', 'Kesehatan', 'puu', 2024, 0, 'putusan', 'Mengabulkan sebagian.')"
    )
    conn.executemany(
        "INSERT INTO court_decision_affected_pasal VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (1, 900, 300, None, "308", "frasa tertentu", "pasal", "dikabulkan_sebagian", "partially_struck", None),
            (2, 900, 300, None, "309", "seluruh pasal", "pasal", "dikabulkan_sebagian", "struck", None),
        ],
    )
    conn.commit()
    conn.close()

    m = PasalFrozenMirror(db_path)
    try:
        # 1. Ratification edges land in ratifies/ratified_by, deduplicated, never in amended_by/revoked_by
        ctx_uu = m.get_law_context(law=105, detail="relationships")
        assert [r["law_id"] for r in ctx_uu["relationships"]["ratifies"]] == [103]
        assert ctx_uu["relationships"]["ratified_by"] == []
        assert ctx_uu["relationships"]["amended_by"] == []
        assert ctx_uu["relationships"]["revoked_by"] == []
        assert ctx_uu["latest_amendment"] is None

        ctx_perppu = m.get_law_context(law=103, detail="relationships")
        assert [r["law_id"] for r in ctx_perppu["relationships"]["ratified_by"]] == [105]
        assert ctx_perppu["relationships"]["ratifies"] == []
        assert ctx_perppu["relationships"]["amended_by"] == []
        assert ctx_perppu["relationships"]["revoked_by"] == []

        # 2. partially_struck carries effect_note while struck does not
        ctx_health = m.get_law_context(law=300, detail="summary")
        aff = {a["pasal"]: a for a in ctx_health["constitutional_court_rulings"][0]["affected_pasals"]}
        assert aff["308"]["effect_type"] == "partially_struck"
        assert "partial word/phrase excision" in aff["308"]["effect_note"].lower()
        assert "effect_note" not in aff["309"]

        mk_res = m.search_court_decisions(reviewed_law=300)
        mk_aff = {a["pasal"]: a for a in mk_res["results"][0]["affected_pasals"]}
        assert mk_aff["308"]["effect_type"] == "partially_struck"
        assert "partial word/phrase excision" in mk_aff["308"]["effect_note"].lower()
    finally:
        m.close()
