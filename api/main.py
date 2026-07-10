"""FastAPI wrapper exposing the metadata extractor as a REST endpoint.

Run with:
    uvicorn api.main:app --reload --port 8000

Then:
    curl -F "file=@data/test/24158401-Rental-Agreement.png" \
         -F "model=mistral" \
         http://localhost:8000/extract
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.extractors import extract_text
from src.llm import DEFAULT_MODEL, extract_fields

app = FastAPI(title="Rental Agreement Metadata Extractor")

SUPPORTED_SUFFIXES = {".docx", ".png", ".jpg", ".jpeg"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/extract")
async def extract(file: UploadFile = File(...), model: str = Form(DEFAULT_MODEL)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix or 'unknown'}")

    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        text = extract_text(tmp.name)
        fields = extract_fields(text, model=model)

    return {"file_name": file.filename, "model": model, "fields": fields}
