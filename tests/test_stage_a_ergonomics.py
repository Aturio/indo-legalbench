"""Unit tests for Stage A MCP ergonomics ported to ``pasal_frozen_mcp``.

Uses 100% synthetic Indonesian legal fixtures (no private benchmark data or vault access).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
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
) -> None:
    slug = f"{reg_type.lower()}-{number.lower().replace('/', '-')}-{year}-{wid}"
    frbr = (
        f"/akn/id/judgment/mk/{year}/{number.lower().replace('/', '-')}"
        if reg_type == "PUTUSAN_MK"
        else f"/akn/id/act/{reg_type.lower()}/{year}/{number}"
    )
    conn.execute(
        "INSERT INTO works VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            wid,
            frbr,
            slug,
            reg_type,
            number,
            year,
            title,
            about,
            status,
            status,
            1,
            None,
            f"{year}-01-01",
            None,
            None,
            None,
            None,
            None,
            0,
            content_integrity,
            "published",
            None,
        ),
    )
    cit = f"Putusan MK {number}" if reg_type == "PUTUSAN_MK" else f"{reg_type} {number}/{year}"
    conn.execute(
        "INSERT INTO works_fts (work_id, citation, title, about, aliases) VALUES (?,?,?,?,?)",
        (wid, cit, title, about or "", ""),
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
        (
            nid,
            wid,
            parent_id,
            node_type,
            node_number,
            label,
            content_text,
            order_index,
            0,
            citation_path,
        ),
    )
    conn.execute(
        "INSERT INTO document_nodes_fts (node_id, work_id, node_type, node_number, label, content_text) VALUES (?,?,?,?,?,?)",
        (nid, wid, node_type, node_number or "", label or "", content_text),
    )


def _wire_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


@pytest.fixture(scope="module")
def stage_a_db(tmp_path_factory: pytest.TempPathFactory):
    db_path = tmp_path_factory.mktemp("stage_a") / "stage_a_synthetic.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(CREATE_RETRIEVAL_SCHEMA_SQL)

    # Core statutes for jo. chain + read_law tests
    _insert_work(
        conn,
        10,
        "UU",
        "13",
        2003,
        "Undang-Undang Nomor 13 Tahun 2003 tentang Ketenagakerjaan Sintetis",
        "Ketenagakerjaan Sintetis",
        status="diubah",
    )
    _insert_node(conn, 1001, 10, None, "pasal", "4", "Pasal 4", "Tujuan ketenagakerjaan.", 1, "pasal:4")
    _insert_node(conn, 1002, 10, None, "pasal", "5", "Pasal 5", "Kesempatan kerja yang sama.", 2, "pasal:5")
    _insert_node(conn, 1003, 10, None, "pasal", "6", "Pasal 6", "Perlakuan tanpa diskriminasi.", 3, "pasal:6")
    _insert_node(conn, 1004, 10, None, "pasal", "9", "Pasal 9", "Pelatihan kerja nasional.", 4, "pasal:9")
    _insert_node(conn, 1005, 10, None, "pasal", "56", "Pasal 56", "Perjanjian kerja jangka waktu tertentu.", 5, "pasal:56")
    _insert_node(
        conn,
        1006,
        10,
        None,
        "penjelasan_pasal",
        "4",
        "Penjelasan Pasal 4",
        "Uraian tujuan pembangunan ketenagakerjaan.",
        6,
        "penjelasan:pasal:4",
    )
    _insert_node(
        conn,
        1007,
        10,
        None,
        "penjelasan_pasal",
        "5",
        "Penjelasan Pasal 5",
        "Uraian kesempatan kerja tanpa hambatan.",
        7,
        "penjelasan:pasal:5",
    )
    _insert_node(
        conn,
        1008,
        10,
        None,
        "penjelasan_pasal",
        "6",
        "Penjelasan Pasal 6",
        "Uraian perlindungan non-diskriminasi.",
        8,
        "penjelasan:pasal:6",
    )
    _insert_node(
        conn,
        1009,
        10,
        None,
        "penjelasan_pasal",
        "6A",
        "Penjelasan Pasal 6A",
        "Uraian tambahan huruf A.",
        9,
        "penjelasan:pasal:6A",
    )
    _insert_node(
        conn,
        1010,
        10,
        None,
        "penjelasan_pasal",
        "9",
        "Penjelasan Pasal 9",
        "Uraian penyelenggaraan pelatihan kerja.",
        10,
        "penjelasan:pasal:9",
    )

    _insert_work(
        conn,
        20,
        "UU",
        "6",
        2023,
        "Undang-Undang Nomor 6 Tahun 2023 tentang Cipta Kerja Sintetis",
        "Cipta Kerja Sintetis",
        status="berlaku",
    )
    _insert_node(conn, 2001, 20, None, "pasal", "1", "Pasal 1", "Ketentuan cipta kerja.", 1, "pasal:1")

    _insert_work(
        conn,
        30,
        "PP",
        "35",
        2021,
        "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT Sintetis",
        "PKWT Sintetis",
        status="berlaku",
    )
    _insert_node(conn, 3001, 30, None, "pasal", "1", "Pasal 1", "Ketentuan umum PKWT.", 1, "pasal:1")

    # Statutes 1..6/2020 to test max-5 jo_split cap
    for n in range(1, 7):
        _insert_work(
            conn,
            100 + n,
            "UU",
            str(n),
            2020,
            f"Undang-Undang Nomor {n} Tahun 2020 tentang Uji Rantai {n}",
            f"Uji Rantai {n}",
            status="berlaku",
        )

    # Body-suppressed statute (for jo_split flag + non-MK source find fail-closed)
    _insert_work(
        conn,
        200,
        "UU",
        "77",
        2019,
        "Undang-Undang Nomor 77 Tahun 2019 tentang Integritas Terbatas",
        "Integritas Terbatas",
        status="berlaku",
        content_integrity="body_mismatch",
    )
    _insert_node(conn, 20001, 200, None, "pasal", "5", "Pasal 5", "Isi dirahasiakan.", 1, "pasal:5")

    # PERPPU-only statute for verifying perppu_hint is skipped in jo_split
    _insert_work(
        conn,
        210,
        "PERPPU",
        "88",
        2022,
        "Peraturan Pemerintah Pengganti Undang-Undang Nomor 88 Tahun 2022 tentang Darurat Sintetis",
        "Darurat Sintetis",
        status="berlaku",
    )

    # Non-suppressed MK decision
    _insert_work(
        conn,
        300,
        "PUTUSAN_MK",
        "168/PUU-XXI/2023",
        2023,
        "Putusan MK Nomor 168/PUU-XXI/2023",
        "Pengujian UU Cipta Kerja Sintetis",
        status="berlaku",
    )
    conn.execute(
        "INSERT INTO court_decision_meta VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            300,
            "168/PUU-XXI/2023",
            "168-PUU-XXI-2023",
            "puu",
            "putusan",
            "dikabulkan_sebagian",
            "Mengabulkan permohonan para Pemohon untuk sebagian.",
            "materiil",
            1,
            2023,
            "2024-10-31",
            "Putusan uji materiil ketenagakerjaan",
            "[]",
        ),
    )
    _insert_node(
        conn,
        30001,
        300,
        None,
        "amar",
        None,
        "Amar Putusan",
        "Mengabulkan sebagian; Pasal 5 jangka waktu perjanjian kerja wajib dimaknai secara konstitusional.",
        1,
        "amar",
    )
    _insert_node(
        conn,
        30002,
        300,
        None,
        "pertimbangan",
        None,
        "Pertimbangan Hukum",
        "Mahkamah menilai bahwa penjelasan pasal 5 perlindungan pekerja memerlukan kepastian hukum.",
        2,
        "pertimbangan",
    )

    # Body-suppressed MK decision (must remain fail-closed on source search)
    _insert_work(
        conn,
        301,
        "PUTUSAN_MK",
        "55/PUU-XXII/2024",
        2024,
        "Putusan MK Nomor 55/PUU-XXII/2024",
        "Putusan MK integritas terbatas",
        status="berlaku",
        content_integrity="body_mismatch",
    )
    conn.execute(
        "INSERT INTO court_decision_meta VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            301,
            "55/PUU-XXII/2024",
            "55-PUU-XXII-2024",
            "puu",
            "putusan",
            "ditolak",
            "Menolak permohonan.",
            "materiil",
            0,
            2024,
            "2024-06-01",
            "Integritas terbatas",
            "[]",
        ),
    )
    _insert_node(
        conn,
        30101,
        301,
        None,
        "pertimbangan",
        None,
        "Pertimbangan Hukum",
        "Menyebut frasa rahasia uji integritas.",
        1,
        "pertimbangan",
    )

    conn.commit()
    conn.close()
    return db_path


@pytest.fixture(scope="module")
def stage_a_mirror(stage_a_db):
    m = PasalFrozenMirror(stage_a_db)
    yield m
    m.close()


# ---------------------------------------------------------------------------
# 1. resolve_law: jo. / juncto chain splitting
# ---------------------------------------------------------------------------


def test_resolve_law_jo_and_juncto_chain_splitting(stage_a_mirror: PasalFrozenMirror) -> None:
    # Both components exist -> split into candidates (not silently resolving only the first)
    r_jo = stage_a_mirror.resolve_law(reference="UU 13/2003 jo. UU 6/2023")
    assert r_jo["resolved"] is False
    assert "error_code" not in r_jo
    assert r_jo["diagnostics"]["method"] == "jo_split"
    assert r_jo["diagnostics"]["reason"] == "composite_jo_reference"
    assert "Composite 'jo.'/'juncto' reference split" in r_jo["diagnostics"]["note"]
    assert "unresolved" not in r_jo["diagnostics"]["note"]
    assert [c["law_id"] for c in r_jo["candidates"]] == [10, 20]
    assert r_jo["next_steps"]
    assert _wire_bytes(r_jo) <= V2_MAX_JSON_BYTES

    # Alternate separators: juncto, bare jo, jo. without trailing space
    for ref in (
        "UU 13/2003 juncto PP 35/2021",
        "UU 13/2003 jo PP 35/2021",
        "UU 13/2003 jo.PP 35/2021",
    ):
        res = stage_a_mirror.resolve_law(reference=ref)
        assert res["diagnostics"]["method"] == "jo_split"
        assert [c["law_id"] for c in res["candidates"]] == [10, 30]

    # Partial miss (either position) still returns resolved candidates + unresolved note
    for ref in ("UU 13/2003 jo. UU 9999/2099", "UU 9999/2099 jo. UU 13/2003"):
        res = stage_a_mirror.resolve_law(reference=ref)
        assert res["resolved"] is False
        assert res["diagnostics"]["method"] == "jo_split"
        assert [c["law_id"] for c in res["candidates"]] == [10]
        assert "UU 9999/2099" in res["diagnostics"]["note"]

    # PERPPU cross-instrument low-confidence hint is not promoted as a jo_split match
    r_perppu = stage_a_mirror.resolve_law(reference="UU 13/2003 jo. UU 88/2022")
    assert r_perppu["diagnostics"]["method"] == "jo_split"
    assert [c["law_id"] for c in r_perppu["candidates"]] == [10]
    assert "UU 88/2022" in r_perppu["diagnostics"]["note"]

    # All miss -> normal law_not_found error
    r_miss = stage_a_mirror.resolve_law(reference="UU 9998/2099 jo. UU 9999/2099")
    assert r_miss["error_code"] == "law_not_found"

    # Canonical dedup
    r_dup = stage_a_mirror.resolve_law(reference="UU 13/2003 jo. UU 13/2003")
    assert r_dup["diagnostics"]["method"] == "jo_split"
    assert [c["law_id"] for c in r_dup["candidates"]] == [10]

    # Max 5 parts cap (6th part UU 6/2020 must not be resolved)
    chain_6 = " jo. ".join(f"UU {n}/2020" for n in range(1, 7))
    r_cap = stage_a_mirror.resolve_law(reference=chain_6)
    assert r_cap["diagnostics"]["method"] == "jo_split"
    assert [c["law_id"] for c in r_cap["candidates"]] == [101, 102, 103, 104, 105]

    # Body-suppressed candidate preserves body_suppressed=True
    r_supp = stage_a_mirror.resolve_law(reference="UU 13/2003 jo. UU 77/2019")
    assert r_supp["diagnostics"]["method"] == "jo_split"
    by_id = {c["law_id"]: c for c in r_supp["candidates"]}
    assert by_id[200]["body_suppressed"] is True
    assert "body_suppressed" not in by_id[10]

    # Batch resolve keeps jo_split item alongside regular resolved law
    r_batch = stage_a_mirror.resolve_law(references=["UU 13/2003 jo. UU 6/2023", "PP 35/2021"])
    assert r_batch["batch"] is True
    assert r_batch["total"] == 2
    assert r_batch["resolved_count"] == 1
    assert r_batch["results"][0]["diagnostics"]["method"] == "jo_split"
    assert r_batch["results"][1]["resolved"] is True


# ---------------------------------------------------------------------------
# 2. read_law: MK source search auto-route + source find guards
# ---------------------------------------------------------------------------


def test_read_law_mk_source_search_auto_routes_and_non_mk_fails_closed(
    stage_a_mirror: PasalFrozenMirror,
) -> None:
    # Non-suppressed MK source search / pdf search / sumber cari -> parsed find with disclosures
    for sel in (
        "source search jangka waktu",
        "pdf search perlindungan pekerja",
        "sumber cari jangka waktu pages 1-2000",
    ):
        res = stage_a_mirror.read_law(law="168/PUU-XXI/2023", selector=sel)
        assert "error_code" not in res
        assert res["sections"], f"Expected parsed match for {sel!r}"
        assert "Putusan MK tidak memiliki arsip PDF di Pasal.id" in res["note"]
        assert "document_nodes" in res["structure_note"]
        assert _wire_bytes(res) <= V2_MAX_JSON_BYTES

    # Zero-match MK source search still succeeds with missing + disclosure notes
    r_zero = stage_a_mirror.read_law(law=300, selector="source search katayangtidakada")
    assert "error_code" not in r_zero
    assert r_zero["sections"] == []
    assert r_zero["missing"] == ["source search katayangtidakada"]
    assert "Putusan MK tidak memiliki arsip PDF" in r_zero["note"]

    # Page range > 2000 fails closed even on MK
    r_oob = stage_a_mirror.read_law(law=300, selector="source search jangka waktu pages 1-2001")
    assert r_oob["error_code"] == "source_archive_unavailable"

    # Non-MK work stays strictly fail-closed on source search
    r_uu = stage_a_mirror.read_law(law="UU 13/2003", selector="source search jangka waktu")
    assert r_uu["error_code"] == "source_archive_unavailable"
    assert "note" not in r_uu
    assert "suggested_selector" not in r_uu

    # Body-suppressed MK work stays strictly fail-closed on source search
    r_mk_supp = stage_a_mirror.read_law(law=301, selector="source search rahasia")
    assert r_mk_supp["error_code"] == "source_archive_unavailable"

    # source pages & mixed comma lists & colon typos stay strictly fail-closed
    for bad_sel in (
        "source pages 1-5",
        "source search jangka waktu, pasal 1",
        "source search jangka waktu, source pages 1-2",
        "source search :jangka waktu",
        "source: search jangka waktu",
        "source search a",
    ):
        err = stage_a_mirror.read_law(law=300, selector=bad_sel)
        assert err["error_code"] == "source_archive_unavailable", f"{bad_sel!r} should fail closed"


def test_read_law_source_find_pasal_trailing_and_guards(
    stage_a_mirror: PasalFrozenMirror,
) -> None:
    # Non-suppressed MK: auto-routes 'source find Pasal N <trailing>' to parsed find
    r_mk = stage_a_mirror.read_law(law=300, selector="source find Pasal 5 jangka waktu")
    assert "error_code" not in r_mk
    assert len(r_mk["sections"]) == 1
    assert "jangka waktu" in r_mk["sections"][0]["text"].lower()
    assert "source search" in r_mk["note"]
    assert "document_nodes" in r_mk["structure_note"]

    r_mk_penj = stage_a_mirror.read_law(
        law=300, selector="source find penjelasan pasal 5 perlindungan"
    )
    assert "error_code" not in r_mk_penj
    assert len(r_mk_penj["sections"]) == 1
    assert "perlindungan" in r_mk_penj["sections"][0]["text"].lower()

    # Non-MK: fails closed with clean redirect to find / search_legal
    r_uu = stage_a_mirror.read_law(law=10, selector="source find Pasal 56 jangka waktu")
    assert r_uu["error_code"] == "source_archive_unavailable"
    assert r_uu["rerouted_from"] == "source find Pasal 56 jangka waktu"
    assert r_uu["suggested_selector"] == "find Pasal 56 jangka waktu"
    assert "find Pasal 56 jangka waktu" in r_uu["recovery"]["suggestion"]
    assert "search_legal" in r_uu["recovery"]["suggestion"]
    assert r_uu["recovery"]["example_call"] == "read_law(law=10, selector='find Pasal 56 jangka waktu')"

    # Body-suppressed non-MK: generic fail-closed without redirect
    r_uu_supp = stage_a_mirror.read_law(law=200, selector="source find Pasal 5 isi")
    assert r_uu_supp["error_code"] == "source_archive_unavailable"
    assert "suggested_selector" not in r_uu_supp

    # Strict guards remain generic fail-closed on BOTH MK and non-MK
    guarded_inputs = (
        "source find Pasal 5",
        "source find penjelasan pasal 5",
        "source find Pasal 5, pasal 1",
        "source find :jangka waktu",
        "source: find Pasal 5 jangka waktu",
        "source find: Pasal 5 jangka waktu",
        "source find https://example.com/file.pdf",
        "source find Pasal 5 https://example.com/file.pdf",
        "source find " + ("a" * 81),
    )
    for law_ref in (300, 10):
        for sel in guarded_inputs:
            res = stage_a_mirror.read_law(law=law_ref, selector=sel)
            assert res["error_code"] == "source_archive_unavailable", f"{law_ref} {sel!r}"
            assert "suggested_selector" not in res, f"{law_ref} {sel!r} should not reroute"


# ---------------------------------------------------------------------------
# 3. read_law: composite penjelasan pasal & outline_redirect
# ---------------------------------------------------------------------------


def test_read_law_penjelasan_pasal_explicit_and_inherited(
    stage_a_mirror: PasalFrozenMirror,
) -> None:
    r_exp = stage_a_mirror.read_law(law=10, selector="penjelasan pasal 4, penjelasan pasal 6")
    assert "error_code" not in r_exp
    assert [s["number"] for s in r_exp["sections"]] == ["4", "6"]

    r_inh2 = stage_a_mirror.read_law(law=10, selector="penjelasan pasal 5, 6")
    assert "error_code" not in r_inh2
    assert [s["number"] for s in r_inh2["sections"]] == ["5", "6"]

    r_inh3 = stage_a_mirror.read_law(law=10, selector="penjelasan pasal 4, 6, 9")
    assert "error_code" not in r_inh3
    assert [s["number"] for s in r_inh3["sections"]] == ["4", "6", "9"]

    r_alnum = stage_a_mirror.read_law(law=10, selector="penjelasan pasal 4, 6A")
    assert "error_code" not in r_alnum
    assert [s["number"] for s in r_alnum["sections"]] == ["4", "6A"]

    # Mixed list, range, and >6 items remain invalid_selector
    for bad in (
        "pasal 4, penjelasan pasal 4, 6",
        "penjelasan pasal 4, 6-8",
        "penjelasan pasal 1, 2, 3, 4, 5, 6, 7",
    ):
        err = stage_a_mirror.read_law(law=10, selector=bad)
        assert err["error_code"] == "invalid_selector", f"{bad!r} should stay rejected"


@pytest.mark.parametrize(
    "selector",
    ["outline", "Struktur", "TOC", "table of contents", "  Table   of   Contents  "],
)
def test_read_law_outline_redirect_hint(
    stage_a_mirror: PasalFrozenMirror, selector: str
) -> None:
    res = stage_a_mirror.read_law(law=10, selector=selector)
    assert res["error_code"] == "invalid_selector"
    assert "detail='outline'" in res["recovery"]["suggestion"]
    assert "cursor='ol:'" in res["recovery"]["suggestion"]
    assert res["recovery"]["example_call"] == "get_law_context(law=10, detail='outline')"


# ---------------------------------------------------------------------------
# 4. search_legal: MK & MA docket citation redirects
# ---------------------------------------------------------------------------


class _StubSearchBackend:
    def __init__(self, bundle: SearchResultBundle) -> None:
        self._bundle = bundle

    def search(self, query: str, **kwargs: Any) -> SearchResultBundle:
        return self._bundle

    def close(self) -> None:
        pass


def test_search_legal_docket_redirects_on_zero_and_low_confidence(stage_a_db) -> None:
    zero_bundle = SearchResultBundle(hits=[], total=0, match_mode="none")
    m_zero = PasalFrozenMirror(stage_a_db, search_backend=_StubSearchBackend(zero_bundle))
    try:
        # Concise mode still surfaces diagnostics.next_steps for MK docket citation
        r_mk = m_zero.search_legal(query="Putusan 999/PUU-XXII/2024 tentang pekerja")
        step_mk = r_mk["diagnostics"]["next_steps"][0]
        assert "999/PUU-XXII/2024" in step_mk
        assert 'search_court_decisions(query="999/PUU-XXII/2024")' in step_mk

        # Detailed mode keeps existing diagnostics fields alongside next_steps
        r_mk_det = m_zero.search_legal(query="999/PUU-XXII/2024", response_format="detailed")
        assert r_mk_det["diagnostics"]["match_mode"] == "none"
        assert 'search_court_decisions(query="999/PUU-XXII/2024")' in r_mk_det["diagnostics"]["next_steps"][0]

        # MA docket citations (K/PK across chamber codes)
        for ma_docket in ("1234 K/Pdt.Sus-PHI/2024", "56 PK/Pid.Sus/2023", "78 K/TUN/2022"):
            r_ma = m_zero.search_legal(query=f"Putusan {ma_docket}")
            step_ma = r_ma["diagnostics"]["next_steps"][0]
            assert ma_docket in step_ma
            assert f'search_court_decisions(query="{ma_docket}", lane=\'ma\')' in step_ma
    finally:
        m_zero.close()

    # Low-confidence non-empty hits still trigger redirect
    low_bundle = SearchResultBundle(hits=[], total=0, match_mode="low", low_confidence=True)
    m_low = PasalFrozenMirror(stage_a_db, search_backend=_StubSearchBackend(low_bundle))
    try:
        r_low = m_low.search_legal(query="999/PUU-XXII/2024")
        assert "diagnostics" in r_low
        assert 'search_court_decisions(query="999/PUU-XXII/2024")' in r_low["diagnostics"]["next_steps"][0]
    finally:
        m_low.close()

    # High-confidence result -> NO docket redirect
    hit = SearchHit(
        law_id=10,
        citation="UU 13/2003",
        title="UU Ketenagakerjaan Sintetis",
        regulation_type="UU",
        year=2003,
        number="13",
        status="diubah",
        status_certain=True,
        frbr_uri="/akn/id/act/uu/2003/13",
        snippet="Contoh cuplikan.",
        score=10.0,
        match_source="fts",
    )
    ok_bundle = SearchResultBundle(hits=[hit], total=1, match_mode="fts", low_confidence=False)
    m_ok = PasalFrozenMirror(stage_a_db, search_backend=_StubSearchBackend(ok_bundle))
    try:
        r_ok = m_ok.search_legal(query="999/PUU-XXII/2024")
        assert "diagnostics" not in r_ok
    finally:
        m_ok.close()

    # Offset past end (total > 0, results == []) -> NO docket redirect
    past_bundle = SearchResultBundle(hits=[], total=5, match_mode="fts", low_confidence=False)
    m_past = PasalFrozenMirror(stage_a_db, search_backend=_StubSearchBackend(past_bundle))
    try:
        r_past = m_past.search_legal(query="999/PUU-XXII/2024", offset=20)
        assert "diagnostics" not in r_past
    finally:
        m_past.close()


# ---------------------------------------------------------------------------
# 5. Wire contract & MK-only mirror verification
# ---------------------------------------------------------------------------


def test_stage_a_fastmcp_wire_contract_and_mk_only_scope(stage_a_mirror: PasalFrozenMirror) -> None:
    # Mirror remains MK-only for search_court_decisions (lane='ma' is not supported)
    r_ma_lane = stage_a_mirror.search_court_decisions(query="kontrak", lane="ma")
    assert r_ma_lane["error_code"] == "invalid_lane"
    assert set(r_ma_lane["valid_values"]) == {"puu", "skln", "phpu", "phpkada"}

    mcp = create_mcp_server(mirror=stage_a_mirror)

    async def _run() -> None:
        async with Client(mcp) as client:
            tools = await client.list_tools()
            tools_payload = json.dumps(
                [t.model_dump() for t in tools], ensure_ascii=False, separators=(",", ":")
            )
            assert len((tools_payload + (mcp.instructions or "")).encode("utf-8")) <= 9500

            # jo_split returns is_error=False with structured_content=None
            jo_res = await client.call_tool(
                "resolve_law", {"reference": "UU 13/2003 jo. UU 6/2023"}, raise_on_error=False
            )
            assert jo_res.is_error is False
            assert jo_res.structured_content is None
            jo_data = json.loads(jo_res.content[0].text)
            assert jo_data["diagnostics"]["method"] == "jo_split"

            # MK source search auto-route returns is_error=False
            mk_src = await client.call_tool(
                "read_law",
                {"law": "168/PUU-XXI/2023", "selector": "source search jangka waktu"},
                raise_on_error=False,
            )
            assert mk_src.is_error is False
            assert mk_src.structured_content is None
            assert "note" in json.loads(mk_src.content[0].text)

            # outline redirect returns is_error=True with cursor='ol:' hint
            ol_res = await client.call_tool(
                "read_law", {"law": 10, "selector": "outline"}, raise_on_error=False
            )
            assert ol_res.is_error is True
            assert ol_res.structured_content is None
            ol_data = json.loads(ol_res.content[0].text)
            assert "cursor='ol:'" in ol_data["recovery"]["suggestion"]

    asyncio.run(_run())
