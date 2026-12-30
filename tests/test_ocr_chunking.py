import io

from PIL import Image, ImageDraw

from app.chunking import chunk_document
from app.ocr import extract_text_from_bytes, is_ocr_available
from app.schemas import DocumentRecord


def test_metadata_context_chunking_links_neighbors():
    doc = DocumentRecord(
        document_id="DOC-1",
        company_id="COMP-001",
        company_name="AeroVeda",
        source_type="sebi",
        title="BRSR Report",
        date="2026-09-20",
        source_name="SEBI",
        text="# Section One\nRenewable capacity is 19%.\n\n# Section Two\nScope 3 is not disclosed.",
    )
    chunks = chunk_document(doc, strategy="metadata_context")
    assert len(chunks) == 2
    assert "[SEBI | AeroVeda | 2026-09-20 | Section One]" in chunks[0].text
    assert chunks[0].neighbor_chunk_ids == [chunks[1].chunk_id]
    assert chunks[1].neighbor_chunk_ids == [chunks[0].chunk_id]


def test_html_extraction():
    html = b"<html><body><script>bad()</script><h1>ESG Report</h1><p>Carbon neutral claim.</p></body></html>"
    res = extract_text_from_bytes(html, "page.html", enable_ocr=False)
    assert "ESG Report" in res.text
    assert "bad()" not in res.text


def test_tesseract_image_ocr_runs_when_available():
    if not is_ocr_available():
        return
    img = Image.new("RGB", (400, 100), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 35), "ESG CARBON 2026", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    res = extract_text_from_bytes(buf.getvalue(), "claim.png", enable_ocr=True)
    assert res.ocr_used is True
    assert "ESG" in res.text.upper() or "CARBON" in res.text.upper()
