"""Multimodal: tables from CSV/XLSX/DOCX/HTML/Markdown, image captions in the background, assets."""
import json
import shutil
import struct
import tempfile
import time
import zlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_pipeline import OverlapReranker, ScriptLLM

from rag.config import Config
from rag.index import Indexer
from rag.media import markdown_tables, normalise, table_sections
from rag.server import create_app


def png(w=64, h=48, seed=0) -> bytes:
    raw = b"".join(b"\x00" + bytes(((x * 7 + y * 3 + seed) % 256) for x in range(w * 3)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class VisionLLM(ScriptLLM):
    def __init__(self):
        super().__init__()
        self.described = []

    def describe_image(self, model, data, prompt):
        self.described.append(model)
        return "A bar chart of quarterly revenue by region; EMEA is highest at 4.2 million."


@pytest.fixture()
def media_env():
    tmp = Path(tempfile.mkdtemp()).resolve()
    docs = tmp / "docs"
    docs.mkdir()
    (docs / "revenue.csv").write_text("Region,Quarter,Revenue\nEMEA,Q3,4.2M\nAPAC,Q3,3.1M\nAmericas,Q3,5.0M\n")
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Headcount"
    for row in [("Team", "People"), ("Platform", 12), ("Payments", 7)]:
        ws.append(row)
    wb.save(docs / "staff.xlsx")
    import docx
    d = docx.Document()
    d.add_heading("Pricing", 1)
    d.add_paragraph("Our plans are listed below.")
    t = d.add_table(rows=3, cols=2)
    for i, (a, b) in enumerate([("Plan", "Price"), ("Starter", "$9"), ("Scale", "$99")]):
        t.cell(i, 0).text, t.cell(i, 1).text = a, b
    import io
    d.add_picture(io.BytesIO(png(seed=1)))
    d.save(docs / "pricing.docx")
    (docs / "limits.html").write_text("<html><body><p>Rate limits</p><table><caption>API limits</caption>"
                                      "<tr><th>Tier</th><th>Requests per minute</th></tr><tr><td>Free</td><td>60</td></tr>"
                                      "<tr><td>Pro</td><td>600</td></tr></table></body></html>")
    (docs / "slo.md").write_text("# SLOs\n\nService objectives:\n\n| Service | Availability |\n|---|---|\n"
                                 "| checkout | 99.95% |\n| search | 99.9% |\n")
    (docs / "chart.png").write_bytes(png(seed=2))
    cfg = Config(paths=[docs], extensions={".csv", ".xlsx", ".docx", ".html", ".md", ".png"}, ignore=set(),
                 data_dir=tmp / "data", rerank="off", ocr="off", rescan_minutes=0, top_k=4,
                 vision_model="granite3.2-vision:2b", min_image_kb=0)
    yield {"tmp": tmp, "docs": docs, "cfg": cfg}
    shutil.rmtree(tmp, ignore_errors=True)


def test_table_helpers():
    header, rows = normalise([["Region", "Region", ""], ["EMEA", "x", "4.2"], ["", "", ""]])
    assert header == ["Region", "Region_2", "col3"] and rows == [["EMEA", "x", "4.2"]]
    secs = table_sections(1, "Revenue", ["Region", "Revenue"], [["EMEA", "4.2M"], ["APAC", "3.1M"],
                                                                ["LATAM", "1M"], ["NA", "5M"]], 3)
    heads = [h for h, _ in secs]
    assert heads == ["table 1 · page 3", "table 1 rows 1-4 · page 3"]
    assert "| Region | Revenue |" in secs[0][1] and "Region=EMEA | Revenue=4.2M" in secs[1][1]
    md = markdown_tables("## Limits\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\ntext")
    assert md == [{"rows": [["a", "b"], ["1", "2"]], "caption": "Limits"}]


def wait(pred, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_tables_and_images_end_to_end(media_env):
    cfg, llm = media_env["cfg"], VisionLLM()
    app = create_app(cfg, llm, watch=False)
    ix = app.state.indexer
    ix.reranker = app.state.pipeline.reranker = OverlapReranker()
    ix.sync()
    names = lambda q: [(h["name"], h["heading"]) for h in ix.search(q, k=6)["hits"]]  # noqa: E731
    assert ("revenue.csv", "table 1") in names("EMEA revenue Q3")
    assert any(n == "staff.xlsx" for n, _ in names("how many people in Payments team"))
    assert any(n == "pricing.docx" and h.startswith("table") for n, h in names("price of the Scale plan"))
    assert any(n == "limits.html" for n, _ in names("Pro tier requests per minute"))
    assert any(n == "slo.md" and h.startswith("table") for n, h in names("checkout availability"))
    tables = {t["path"].split("/")[-1]: t for t in ix.media.store.tables()}
    assert tables["revenue.csv"]["header"] == ["Region", "Quarter", "Revenue"] and len(tables["revenue.csv"]["rows"]) == 3
    assert tables["staff.xlsx"]["caption"] == "Headcount"

    # images: placeholder first, then the background captioner re-indexes with the description
    assert wait(lambda: any("bar chart" in h["text"] for h in ix.search("quarterly revenue bar chart", k=8)["hits"]))
    assert set(llm.described) == {"granite3.2-vision:2b"} and len(llm.described) == 2  # chart.png + docx image
    hit = next(h for h in ix.search("quarterly revenue bar chart", k=8)["hits"] if "bar chart" in h["text"])
    assert "AI-generated description" in hit["text"] and "[asset " in hit["heading"]

    c = TestClient(app, base_url="http://localhost")
    sid = hit["heading"].split("[asset ")[1].rstrip("]")
    r = c.get("/api/asset", params={"path": hit["source"], "id": sid})
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG")
    other = str(media_env["docs"] / "revenue.csv")
    assert c.get("/api/asset", params={"path": other, "id": sid}).status_code == 404  # wrong document
    assert c.get("/api/asset", params={"path": "/etc/passwd", "id": sid}).status_code == 404
    assert c.get("/api/asset", params={"path": hit["source"], "id": "../../x"}).status_code == 404

    # the cached description is reused: re-indexing does not call the vision model again
    before = len(llm.described)
    ix.index_file(media_env["docs"] / "chart.png", force=True)
    assert len(llm.described) == before
    st = c.get("/api/status").json()["media"]
    assert st["vision_model"] == "granite3.2-vision:2b" and st["captioned"] == 2


def test_every_entry_point_agrees_on_the_index(media_env):
    cfg, llm = media_env["cfg"], VisionLLM()
    a = Indexer(cfg, llm)
    a.sync()
    sig = a.store.meta("signature")
    b = Indexer(cfg, llm)  # e.g. python -m rag.eval: must not rebuild
    assert b.store.meta("signature") == sig and b.store.totals()[0] == a.store.totals()[0]


def test_without_vision_model_images_are_skipped_but_tables_work(media_env):
    cfg = media_env["cfg"]
    cfg.vision_model = ""
    llm = VisionLLM()
    ix = Indexer(cfg, llm)
    ix.sync()
    assert not llm.described
    chart = [h for h in ix.search("chart png", k=8)["hits"] if h["name"] == "chart.png"]
    assert chart and "Not described yet" in chart[0]["text"]  # still findable by name


def test_pdf_tables_and_images(media_env, tmp_path):
    pytest.importorskip("pdfplumber")
    rl = pytest.importorskip("reportlab")  # test-only: builds a PDF with a ruled table and an image
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    img = tmp_path / "fig.png"
    img.write_bytes(png(200, 150, seed=3))
    pdf = media_env["docs"] / "report.pdf"
    t = Table([["Quarter", "Churn"], ["Q1", "2.1%"], ["Q2", "1.8%"]])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)]))
    SimpleDocTemplate(str(pdf), pagesize=A4).build([Paragraph("Quarterly churn report", getSampleStyleSheet()["Title"]),
                                                    t, Image(str(img), width=200, height=150)])
    cfg, llm = media_env["cfg"], VisionLLM()
    cfg.extensions = cfg.extensions | {".pdf"}
    ix = Indexer(cfg, llm)
    ix.sync()
    tables = [x for x in ix.media.store.tables() if x["path"].endswith("report.pdf")]
    assert tables and tables[0]["header"] == ["Quarter", "Churn"] and tables[0]["page"] == 1
    assert any(h["name"] == "report.pdf" and h["heading"].startswith("table 1")
               for h in ix.search("Q2 churn", k=6)["hits"])
    assert wait(lambda: any(h["name"] == "report.pdf" and "bar chart" in h["text"]
                            for h in ix.search("bar chart quarterly revenue", k=8)["hits"]))
