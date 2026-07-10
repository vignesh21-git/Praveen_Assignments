"""Run the full extract-a-folder-of-documents pipeline."""
from __future__ import annotations

from pathlib import Path

from .extractors import extract_text
from .llm import FIELDS, extract_fields

_KNOWN_EXTENSIONS = (".docx", ".png", ".jpg", ".jpeg", ".pdf")


def _clean_stem(path: Path) -> str:
    """Strip all known extensions, handling doubled ones like `*.pdf.docx`.

    `Path.stem` only strips a single suffix, so `foo.pdf.docx` would become
    `foo.pdf` - which then fails to match the `File Name` key used in the
    ground-truth CSVs (`foo`).
    """
    name = path.name
    changed = True
    while changed:
        changed = False
        for ext in _KNOWN_EXTENSIONS:
            if name.lower().endswith(ext):
                name = name[: -len(ext)]
                changed = True
    return name


def run_on_folder(folder: str | Path, model: str) -> dict[str, dict]:
    """Extract fields for every supported document in `folder`.

    Returns {file_stem: {field: value, ...}, ...}
    """
    folder = Path(folder)
    results: dict[str, dict] = {}

    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in (".docx", ".png", ".jpg", ".jpeg"):
            continue
        stem = _clean_stem(path)
        text = extract_text(path)
        try:
            fields = extract_fields(text, model=model)
        except Exception as exc:  # noqa: BLE001 - keep going across the batch
            fields = {f: "" for f in FIELDS}
            fields["_error"] = str(exc)
        results[stem] = fields

    return results
