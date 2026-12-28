"""Unit tests for the Track 3-BM25 vanilla BM25 FastMCP server."""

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
from mcp_mirror.vanilla_bm25_mcp import (
    MAX_JSON_BYTES,
    VanillaBM25Mirror,
    create_vanilla_bm25_server,
)

FORBIDDEN_METADATA_KEYS = frozenset(
    {
        "status",
        "derived_status",
        "raw_status",
        "status_certain",
        "status_note",
        "status_reason",
        "relationships",
        "work_relationships",
        "amended_by",
        "revoked_by",
        "amends",
        "revokes",
        "consolidation",
        "mk_decisions",
        "court_decisions",
        "affected_pasal",
        "amar",
        "amar_text",
        "perkara_number",
        "perkara_key",
        "effect_type",
        "frbr_uri",
        "regulation_type",
    }
)


def _build_fixture_db(db_path: Path, *, production_schema: bool = False) -> Path:
    """Create a fixture DB rich with status/relationships/MK tables that MUST be ignored."""
    conn = sqlite3.connect(str(db_path))
    huge_body = " ".join(
        f"Ketentuan perhitungan uang pesangon pekerja butir ke-{i} sesuai masa kerja."
        for i in range(900)
    )
    if not production_schema:
        conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    16,
                    "/akn/id/act/uu/2022/27",
                    "uu-27-2022",
                    "UU",
                    "27",
                    2022,
                    "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi",
                    "Pelindungan Data Pribadi",
                    "dicabut",
                    "dicabut",
                    1,
                    "secret status note",
                    "2022-10-17",
                    "2022-10-17",
                    "2022-10-17",
                    "LN 2022/196",
                    None,
                    None,
                    0,
                    None,
                    "published",
                    None,
                ),
                (
                    35,
                    "/akn/id/act/pp/2021/35",
                    "pp-35-2021",
                    "PP",
                    "35",
                    2021,
                    "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT dan PHK",
                    "PKWT dan PHK",
                    "diubah",
                    "diubah",
                    1,
                    None,
                    "2021-02-02",
                    "2021-02-02",
                    "2021-02-02",
                    None,
                    None,
                    None,
                    0,
                    None,
                    "published",
                    None,
                ),
            ],
        )
        conn.execute(
            "INSERT INTO work_relationships (id, source_work_id, target_work_id, relationship_type) VALUES (1, 35, 16, 'amends')"
        )
        conn.execute(
            "INSERT INTO court_decision_meta (work_id, perkara_number, perkara_key, lane, amar) VALUES (16, '168/PUU-XXI/2023', '168-PUU-XXI-2023', 'puu', 'dikabulkan_sebagian')"
        )
        conn.execute(
            "INSERT INTO court_decision_affected_pasal (id, decision_work_id, target_work_id, pasal, effect_type) VALUES (1, 16, 35, '4', 'conditional')"
        )
        conn.executemany(
            "INSERT INTO document_nodes VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (101, 16, None, "pasal", "3", "Pasal 3", "Asas pelindungan data pribadi.", 1, 0, "pasal:3"),
                (
                    102,
                    16,
                    None,
                    "pasal",
                    "4",
                    "Pasal 4",
                    "Data Pribadi terdiri atas Data Pribadi spesifik dan Data Pribadi umum.",
                    2,
                    0,
                    "pasal:4",
                ),
                (103, 16, None, "pasal", "5", "Pasal 5", "Subjek Data Pribadi berhak atas informasi.", 3, 0, "pasal:5"),
                (201, 35, None, "pasal", "40", "Pasal 40", huge_body, 1, 0, "pasal:40"),
                (202, 35, None, "pasal", "41", "Pasal 41", huge_body, 2, 0, "pasal:41"),
            ],
        )
        conn.executemany(
            "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?,?,?,?,?)",
            [
                (16, "UU 27/2022", "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi", "Pelindungan Data Pribadi", "UU PDP"),
                (35, "PP 35/2021", "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT dan PHK", "PKWT dan PHK", ""),
            ],
        )
        conn.executemany(
            "INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text) VALUES (?,?,?,?,?,?)",
            [
                (101, 16, "pasal", "3", "Pasal 3", "Asas pelindungan data pribadi."),
                (102, 16, "pasal", "4", "Pasal 4", "Data Pribadi terdiri atas Data Pribadi spesifik dan Data Pribadi umum."),
                (103, 16, "pasal", "5", "Pasal 5", "Subjek Data Pribadi berhak atas informasi."),
                (201, 35, "pasal", "40", "Pasal 40", huge_body),
                (202, 35, "pasal", "41", "Pasal 41", huge_body),
            ],
        )
    else:
        conn.executescript(
            """
            CREATE TABLE works (
                work_id INTEGER PRIMARY KEY,
                title_id TEXT,
                derived_status TEXT NOT NULL DEFAULT 'dicabut'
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
            CREATE VIRTUAL TABLE works_fts USING fts5(
                work_id UNINDEXED, title_id, tentang, frbr_uri, number, year, regulation_type_code, alias_text
            );
            CREATE VIRTUAL TABLE nodes_fts USING fts5(
                number, heading, content_text, content='document_nodes', content_rowid='id'
            );
            """
        )
        conn.execute(
            "INSERT INTO works (work_id, title_id, derived_status) VALUES (16, 'Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi', 'dicabut')"
        )
        conn.execute(
            "INSERT INTO document_nodes VALUES (501, 16, 'pasal', '4', '', NULL, 1, 'Data Pribadi spesifik meliputi data kesehatan dan biometrik.')"
        )
        conn.execute(
            "INSERT INTO works_fts (work_id, title_id, tentang, frbr_uri, number, year, regulation_type_code, alias_text) VALUES (16, 'Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi', '', '', '27', '2022', 'UU', 'UU PDP')"
        )
        conn.execute("INSERT INTO nodes_fts (nodes_fts) VALUES ('rebuild')")

    conn.commit()
    conn.close()
    return db_path


def _assert_no_forbidden_keys(obj: object) -> None:
    if isinstance(obj, dict):
        overlap = FORBIDDEN_METADATA_KEYS.intersection(obj.keys())
        assert not overlap, f"Forbidden Pasal.id structured metadata leaked: {overlap}"
        for v in obj.values():
            _assert_no_forbidden_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def test_only_two_tools_exposed_and_zero_structured_metadata(tmp_path: Path) -> None:
    db = _build_fixture_db(tmp_path / "snapshot.sqlite")
    mcp = create_vanilla_bm25_server(db)

    async def _exercise() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            names = [t.name for t in tools]
            assert names == ["bm25_search", "get_chunk"]

            search_res = await client.call_tool(
                "bm25_search", {"query": "Data Pribadi spesifik", "top_k": 5}
            )
            assert search_res.structured_content is None
            search_data = json.loads(search_res.content[0].text)
            _assert_no_forbidden_keys(search_data)
            assert len(search_data["results"]) >= 1
            hit = search_data["results"][0]
            assert set(hit.keys()) == {"node_id", "work_id", "work_title", "snippet"}
            assert hit["node_id"] == 102
            assert hit["work_id"] == 16
            assert "dicabut" not in search_res.content[0].text.lower()

            chunk_res = await client.call_tool("get_chunk", {"node_id": 102})
            assert chunk_res.structured_content is None
            chunk_data = json.loads(chunk_res.content[0].text)
            _assert_no_forbidden_keys(chunk_data)
            assert chunk_data["node_id"] == 102
            assert chunk_data["work_id"] == 16
            assert "Data Pribadi spesifik" in chunk_data["text"]
            assert [nb["position"] for nb in chunk_data["neighbors"]] == ["prev", "next"]
            assert [nb["node_id"] for nb in chunk_data["neighbors"]] == [101, 103]
            assert "dicabut" not in chunk_res.content[0].text.lower()

            with pytest.raises(ToolError):
                await client.call_tool("get_chunk", {"node_id": 999999})

    asyncio.run(_exercise())


def test_production_snapshot_schema_compatibility(tmp_path: Path) -> None:
    db = _build_fixture_db(tmp_path / "prod_schema.sqlite", production_schema=True)
    mirror = VanillaBM25Mirror(db)
    try:
        res = mirror.bm25_search("biometrik", top_k=5)
        _assert_no_forbidden_keys(res)
        assert len(res["results"]) == 1
        assert res["results"][0]["node_id"] == 501

        # Querying by alias must NOT match via work_aliases / alias_text
        alias_res = mirror.bm25_search("UU PDP", top_k=5)
        assert alias_res["results"] == []

        chunk = mirror.get_chunk(501)
        _assert_no_forbidden_keys(chunk)
        assert "Pasal 4" in chunk["text"]
        assert "biometrik" in chunk["text"]
    finally:
        mirror.close()


def test_wire_cap_and_multithreaded_safety(tmp_path: Path) -> None:
    db = _build_fixture_db(tmp_path / "concurrent.sqlite")
    mirror = VanillaBM25Mirror(db)
    try:
        # Huge chunk + huge neighbor must strictly obey 26 KiB wire cap
        chunk = mirror.get_chunk(201)
        raw_bytes = len(json.dumps(chunk, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        assert raw_bytes <= MAX_JSON_BYTES
        assert "pesangon" in chunk["text"]

        # Punctuation / FTS5 operators in query must not raise
        punct_res = mirror.bm25_search('Pasal (4) / "UU" NOT OR AND: ---', top_k=5)
        assert isinstance(punct_res["results"], list)

        # 12 worker threads calling bm25_search & get_chunk concurrently
        def _worker(i: int) -> tuple[int, int]:
            s = mirror.bm25_search("pelindungan data pribadi" if i % 2 == 0 else "pesangon", top_k=3)
            c = mirror.get_chunk(102 if i % 2 == 0 else 201)
            c_bytes = len(json.dumps(c, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            assert c_bytes <= MAX_JSON_BYTES
            return len(s["results"]), int(c["node_id"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            outputs = list(pool.map(_worker, range(48)))
        assert len(outputs) == 48
        assert all(count >= 1 for count, _ in outputs)
    finally:
        mirror.close()
