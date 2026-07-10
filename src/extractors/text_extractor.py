"""Raw text extraction from source documents (.docx / scanned .png).

This module only gets plain text onto the page - it does not look for or
parse any of the target metadata fields. That job belongs entirely to the
LLM extraction step in `src.llm`, per the assignment's "no rule-based
extraction" constraint.
"""
from __future__ import annotations

from pathlib import Path

import docx
import pytesseract
from PIL import Image


def _extract_docx_text(path: Path) -> str:
    document = docx.Document(str(path))

    parts: list[str] = []
    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))

    return "\n".join(parts)


def _extract_image_text(path: Path) -> str:
    image = Image.open(path)
    # Upscale small scans a bit - improves tesseract accuracy on dense legal text.
    if image.width < 1600:
        scale = 1600 / image.width
        image = image.resize((int(image.width * scale), int(image.height * scale)))
    return pytesseract.image_to_string(image)


def extract_text(path: str | Path) -> str:
    """Return the raw text content of a .docx or .png document."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".docx":
        return _extract_docx_text(path)
    if suffix in (".png", ".jpg", ".jpeg"):
        return _extract_image_text(path)

    raise ValueError(f"Unsupported document type: {path.name}")
