"""Comprehensive tests for Track 2 web_search_mcp sidecar:
- Mocked Tavily & Exa search providers (ensuring API keys never leak)
- HTML extraction with in-document query search & offset pagination
- Real multi-page PDF text extraction via pypdfium2 with in-document search & pagination
- Immutable JSONL audit logging with pasal.id & contamination domain flagging
- FastMCP wire contract & GET /health
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import httpx
from fastmcp import Client

from web_search_mcp.server import (
    WebSearchSidecar,
    create_web_search_mcp_server,
    extract_pdf_pages,
    is_contaminated_url,
    is_pasal_id_url,
)


def _make_multipage_pdf(pages_text: list[str]) -> bytes:
    """Build a valid multi-page PDF with real extractable text (pure Python, zero extra deps)."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # 1: Catalog (placeholder updated below), 2: Pages (placeholder), 3: Helvetica font
    add_obj(b"")  # 1
    add_obj(b"")  # 2
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in pages_text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        lines = escaped.splitlines() or [escaped]
        ops = ["BT", "/F1 11 Tf", "50 750 Td"]
        for idx, line in enumerate(lines):
            if idx > 0:
                ops.append("0 -15 Td")
            ops.append(f"({line}) Tj")
        ops.append("ET")
        stream_bytes = "\n".join(ops).encode("latin-1", errors="replace")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


def _read_audit_lines(audit_path: Path) -> list[dict]:
    assert audit_path.is_file()
    return [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# URL classification unit checks
# ---------------------------------------------------------------------------

def test_pasal_id_and_contamination_classifiers() -> None:
    assert is_pasal_id_url("https://pasal.id/peraturan/uu-27-2022") is True
    assert is_pasal_id_url("https://search.pasal.id/q") is True
    assert is_pasal_id_url("https://peraturan.bpk.go.id/Details/229798") is False

    assert is_contaminated_url("https://pasal.id/benchmark") is True
    assert is_contaminated_url("https://github.com/Aturio/indo-legalbench") is True
    assert is_contaminated_url("https://www.kaggle.com/competitions/indo-legalbench") is True
    assert is_contaminated_url("https://example.org/indo-legalbench-leak") is True
    assert is_contaminated_url("https://peraturan.bpk.go.id/Details/229798") is False
    assert is_contaminated_url("https://pasal.id/peraturan/uu-27-2022") is False


# ---------------------------------------------------------------------------
# Mocked Tavily & Exa search tests
# ---------------------------------------------------------------------------

def test_web_search_tavily_and_exa_with_audit(tmp_path: Path) -> None:
    audit_log = tmp_path / "audit.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://api.tavily.com/search":
            body = json.loads(request.content.decode("utf-8"))
            assert body["api_key"] == "secret-tavily-key"
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "results": [
                        {
                            "title": "UU 27/2022 PDP - Pasal.id",
                            "url": "https://pasal.id/peraturan/uu-27-2022",
                            "content": "Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi.",
                        },
                        {
                            "title": "BPK JDIH UU 27/2022",
                            "url": "https://peraturan.bpk.go.id/Details/229798",
                            "content": "Peraturan BPK tentang Pelindungan Data Pribadi.",
                        },
                    ]
                },
            )
        if str(request.url) == "https://api.exa.ai/search":
            assert request.headers.get("x-api-key") == "secret-exa-key"
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "results": [
                        {
                            "title": "GitHub Aturio IndoLegalBench",
                            "url": "https://github.com/Aturio/indo-legalbench",
                            "text": "Benchmark repo.",
                            "publishedDate": "2026-12-25",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            svc_tavily = WebSearchSidecar(
                provider="tavily",
                tavily_api_key="secret-tavily-key",
                audit_log_path=audit_log,
                http_client=client,
            )
            res_t = await svc_tavily.web_search("UU 27/2022 data pribadi", max_results=5)
            assert res_t["provider"] == "tavily"
            assert res_t["total"] == 2
            assert "secret-tavily-key" not in json.dumps(res_t)

            svc_exa = WebSearchSidecar(
                provider="exa",
                exa_api_key="secret-exa-key",
                audit_log_path=audit_log,
                http_client=client,
            )
            res_e = await svc_exa.web_search("IndoLegalBench", max_results=3)
            assert res_e["provider"] == "exa"
            assert res_e["total"] == 1
            assert "secret-exa-key" not in json.dumps(res_e)

    asyncio.run(_run())

    records = _read_audit_lines(audit_log)
    assert len(records) == 2
    required_keys = {
        "timestamp", "tool", "query", "url", "domain", "http_status",
        "content_type", "bytes", "sha256", "is_pasal_id", "is_contaminated_domain",
    }
    for rec in records:
        assert required_keys.issubset(rec.keys())
    # Tavily hit pasal.id (allowed, not contaminated)
    assert records[0]["is_pasal_id"] is True
    assert records[0]["is_contaminated_domain"] is False
    # Exa hit github.com/Aturio -> contaminated flagged!
    assert records[1]["is_contaminated_domain"] is True


# ---------------------------------------------------------------------------
# HTML + PDF fetch_url in-document search & pagination tests
# ---------------------------------------------------------------------------

def test_fetch_url_html_and_pdf_search_pagination_and_audit(tmp_path: Path) -> None:
    audit_log = tmp_path / "fetch-audit.jsonl"
    pdf_bytes = _make_multipage_pdf([
        "UNDANG-UNDANG REPUBLIK INDONESIA NOMOR 6 TAHUN 2023\nMenimbang bahwa untuk mewujudkan masyarakat adil dan makmur.",
        "BAB IV KETENAGAKERJAAN\nPasal 56 ayat (1) Perjanjian kerja dibuat untuk waktu tertentu atau waktu tidak tertentu.",
        "LAMPIRAN KETENAGAKERJAAN\nPasal 81 angka 12 mengubah ketentuan Pasal 56 UU 13/2003 dengan denda administratif Rp500 juta.",
    ])
    # Sanity check pypdfium2 extracts all 3 pages directly
    pages = extract_pdf_pages(pdf_bytes)
    assert len(pages) == 3
    assert "Pasal 81 angka 12" in pages[2]

    html_bytes = (
        "<html><head><title>UU 27/2022 - Pasal.id</title>"
        "<script>var secret = 1;</script><style>body{color:black}</style></head>"
        "<body><h1>UU Nomor 27 Tahun 2022</h1>"
        "<p>Pasal 1 Ketentuan Umum Pelindungan Data Pribadi.</p>"
        + "<p>Paragraf pengisi mengenai tata kelola pemrosesan data pribadi nasional.</p>" * 40
        + "<p>Pasal 57 Denda administratif paling tinggi 2 persen dari pendapatan tahunan.</p>"
        "</body></html>"
    ).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/uu-6-2023.pdf"):
            return httpx.Response(200, headers={"content-type": "application/pdf"}, content=pdf_bytes)
        if u.startswith("https://pasal.id/peraturan/uu-27-2022"):
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=html_bytes)
        if u.startswith("https://www.kaggle.com/benchmarks/indo-legalbench"):
            return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"kaggle benchmark page")
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            svc = WebSearchSidecar(audit_log_path=audit_log, http_client=client)

            # 1. HTML fetch with pagination
            h1 = await svc.fetch_url("https://pasal.id/peraturan/uu-27-2022", offset=0, max_chars=600)
            assert h1["content_kind"] == "html"
            assert h1["title"] == "UU 27/2022 - Pasal.id"
            assert "var secret" not in h1["content"]
            assert h1["truncated"] is True
            assert h1["next_offset"] is not None

            # 2. HTML in-document query search
            h_q = await svc.fetch_url("https://pasal.id/peraturan/uu-27-2022", query="denda administratif 2 persen")
            assert h_q["match_count"] >= 1
            assert "Pasal 57" in h_q["content"]

            # 3. PDF in-document query search finds Page 3 directly!
            p_q = await svc.fetch_url(
                "https://peraturan.bpk.go.id/Download/uu-6-2023.pdf",
                query="Pasal 81 angka 12",
            )
            assert p_q["content_kind"] == "pdf"
            assert p_q["total_pages"] == 3
            assert p_q["matching_pages_count"] >= 1
            assert p_q["matching_pages"][0]["page"] == 3
            assert 3 in p_q["pages_returned"]
            assert "Pasal 81 angka 12" in p_q["content"]

            # 4. PDF sequential page_start pagination
            p_seq = await svc.fetch_url(
                "https://peraturan.bpk.go.id/Download/uu-6-2023.pdf",
                page_start=2,
                max_chars=2000,
            )
            assert p_seq["pages_returned"] == [2, 3]
            assert "Pasal 56" in p_seq["content"]
            assert "NOMOR 6 TAHUN 2023" not in p_seq["content"]

            # 5. Contaminated domain fetch is logged with is_contaminated_domain=True
            await svc.fetch_url("https://www.kaggle.com/benchmarks/indo-legalbench")

    asyncio.run(_run())

    records = _read_audit_lines(audit_log)
    assert len(records) == 5
    # Verify sha256 & flags on PDF fetch
    pdf_rec = records[2]
    assert pdf_rec["tool"] == "fetch_url"
    assert pdf_rec["domain"] == "peraturan.bpk.go.id"
    assert pdf_rec["content_type"] == "application/pdf"
    assert pdf_rec["bytes"] == len(pdf_bytes)
    assert pdf_rec["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert pdf_rec["is_pasal_id"] is False
    assert pdf_rec["is_contaminated_domain"] is False

    # Verify pasal.id hit logged
    assert records[0]["is_pasal_id"] is True
    assert records[0]["is_contaminated_domain"] is False

    # Verify kaggle contamination logged
    assert records[4]["domain"] == "www.kaggle.com"
    assert records[4]["is_contaminated_domain"] is True


# ---------------------------------------------------------------------------
# FastMCP Wire Contract + GET /health
# ---------------------------------------------------------------------------

def test_web_search_mcp_fastmcp_and_health(tmp_path: Path) -> None:
    audit_log = tmp_path / "mcp-audit.jsonl"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"hello legal world")

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
            svc = WebSearchSidecar(audit_log_path=audit_log, http_client=mock_http)
            mcp = create_web_search_mcp_server(sidecar=svc)

            async with Client(mcp) as client:
                tools = await client.list_tools()
                assert [t.name for t in tools] == ["web_search", "fetch_url"]

                res = await client.call_tool(
                    "fetch_url", {"url": "https://mkri.id/test.txt"}, raise_on_error=False
                )
                assert res.is_error is False
                assert res.structured_content is None
                data = json.loads(res.content[0].text)
                assert data["content"] == "hello legal world"

                err = await client.call_tool(
                    "fetch_url", {"url": "ftp://invalid.example/doc"}, raise_on_error=False
                )
                assert err.is_error is True
                assert json.loads(err.content[0].text)["error_code"] == "invalid_url"

            app = mcp.http_app(transport="streamable-http", path="/mcp")
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as http_client:
                h = await http_client.get("/health")
                assert h.status_code == 200
                assert h.json()["status"] == "ok"
                assert h.json()["pdf_engine"] == "pypdfium2"

    asyncio.run(_run())
