"""OCR & multi-format document text extraction pipeline powered by LlamaIndex + fallbacks.

Priority order:
1. LlamaParse (when `llama-parse` & `LLAMA_CLOUD_API_KEY` are configured) for scanned ESG PDFs/tables/images
2. LlamaIndex readers (`PDFReader`, `ImageReader` from `llama-index-readers-file`) when installed
3. Local fallbacks: `pytesseract` + Pillow (images), `pypdf` (PDFs), BeautifulSoup4 (HTML), UTF-8 text
"""

from __future__ import annotations

import io
import os
import shutil
from dataclasses import dataclass

from app.exceptions import OCRError
from app.llamaindex_pipeline import parse_file_with_llamaindex


@dataclass(frozen=True)
class ExtractionResult:
    text: str
    ocr_used: bool
    pages: int
    method: str
    warnings: list[str]


def is_ocr_available() -> bool:
    if os.getenv("LLAMA_CLOUD_API_KEY", "").strip():
        try:
            import llama_parse  # noqa: F401
            return True
        except ImportError:
            pass
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


def extract_text_from_bytes(
    data: bytes,
    filename: str,
    *,
    enable_ocr: bool = True,
) -> ExtractionResult:
    """Extract clean text from uploaded PDF, image, HTML, or plain-text bytes."""
    if enable_ocr:
        li_result = parse_file_with_llamaindex(
            data,
            filename,
            llama_cloud_api_key=os.getenv("LLAMA_CLOUD_API_KEY", "").strip(),
        )
        if li_result is not None:
            text, method, pages, ocr_used, warnings = li_result
            return ExtractionResult(text=text, ocr_used=ocr_used, pages=pages, method=method, warnings=warnings)

    lower = filename.casefold()
    if lower.endswith(".pdf"):
        return _extract_pdf(data)
    if lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp")):
        return _extract_image(data, enable_ocr=enable_ocr)
    if lower.endswith((".html", ".htm")):
        return _extract_html(data.decode("utf-8", errors="ignore"))
    # Default: UTF-8 text / markdown / csv
    text = data.decode("utf-8", errors="replace").strip()
    return ExtractionResult(text=text, ocr_used=False, pages=1, method="plain_text", warnings=[])


def _extract_pdf(data: bytes) -> ExtractionResult:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise OCRError("pypdf is not installed for PDF extraction.") from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                parts.append(f"## Page {idx}\n{page_text}")
        warnings: list[str] = []
        if not parts:
            warnings.append(
                "PDF contained no embedded text layer; upload scanned pages as PNG/JPG for Tesseract OCR."
            )
        return ExtractionResult(
            text="\n\n".join(parts),
            ocr_used=False,
            pages=len(reader.pages),
            method="pypdf",
            warnings=warnings,
        )
    except Exception as exc:
        raise OCRError(f"Failed to parse PDF: {exc}") from exc


def _extract_image(data: bytes, *, enable_ocr: bool) -> ExtractionResult:
    if not enable_ocr:
        raise OCRError("OCR is disabled via ENABLE_OCR=false.")
    if not is_ocr_available():
        raise OCRError("Tesseract OCR binary or pytesseract/Pillow is not available in this environment.")

    try:
        import pytesseract
        from PIL import Image

        image = Image.open(io.BytesIO(data))
        if image.mode not in ("RGB", "L"):
            image = image.convert("L")
        extracted = pytesseract.image_to_string(image).strip()
        warnings = [] if extracted else ["OCR completed but detected no readable text."]
        return ExtractionResult(
            text=extracted,
            ocr_used=True,
            pages=1,
            method="tesseract_ocr",
            warnings=warnings,
        )
    except Exception as exc:
        raise OCRError(f"OCR image extraction failed: {exc}") from exc


def _extract_html(html: str) -> ExtractionResult:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return ExtractionResult(
            text="\n".join(lines),
            ocr_used=False,
            pages=1,
            method="beautifulsoup_html",
            warnings=[],
        )
    except ImportError:
        import re

        stripped = re.sub(r"<[^>]+>", " ", html)
        return ExtractionResult(
            text=" ".join(stripped.split()),
            ocr_used=False,
            pages=1,
            method="regex_html_fallback",
            warnings=["BeautifulSoup not installed; used regex HTML stripping."],
        )
