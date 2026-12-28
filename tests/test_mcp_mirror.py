"""Comprehensive tests for Track 3 frozen Pasal.id v2 MCP mirror, search backend,
parity evaluation suite, FastMCP wire contract, and non-BuildKit Dockerfiles.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastmcp import Client

from mcp_mirror.parity_eval import ParityEvalRunner, build_national_parity_suite
from mcp_mirror.pasal_frozen_mcp import (
    MAX_CURSOR_LEN,
    V2_MAX_JSON_BYTES,
    PasalFrozenMirror,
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
