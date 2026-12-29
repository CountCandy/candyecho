"""Text import and textbook cleaning."""
import asyncio
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..schemas import MAX_TEXT_CHARS, CleanTextRequest
from ..text_cleaner import PRESETS as CLEANING_PRESETS, RULES as CLEANING_RULES, clean_text
from ..text_extractor import extract_text_from_upload

logger = logging.getLogger(__name__)
router = APIRouter()

# Document import (.txt / .epub) for the "load from file" button.
MAX_TEXT_IMPORT_MB = 25
MAX_TEXT_IMPORT_BYTES = MAX_TEXT_IMPORT_MB * 1024 * 1024


async def read_upload(file: UploadFile) -> bytes:
    """The bytes of an uploaded .txt or .epub, refusing anything else."""
    if not (file.filename or "").lower().endswith((".txt", ".epub")):
        raise HTTPException(status_code=400, detail="Only .txt and .epub files are supported")
    data = await file.read(MAX_TEXT_IMPORT_BYTES + 1)
    if len(data) > MAX_TEXT_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_TEXT_IMPORT_MB} MB limit")
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    return data


@router.post("/extract-text")
async def extract_text(file: UploadFile = File(...)):
    """Extract plain text from an uploaded .txt or .epub for the text box."""
    data = await read_upload(file)
    try:
        text = await asyncio.to_thread(extract_text_from_upload, file.filename or "", data)
    except Exception as e:
        logger.error(f"Failed to extract text from '{file.filename}': {e}")
        raise HTTPException(status_code=400, detail=f"Could not read file: {e}")

    text = text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="No readable text found in the file")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"This file has {len(text):,} characters; the limit is {MAX_TEXT_CHARS:,}. "
                   "Split it into parts.",
        )
    return {"text": text, "chars": len(text)}


@router.get("/cleaning-rules")
async def cleaning_rules():
    """Describe the available cleaning rules and presets for the UI panel."""
    return {
        "rules": [
            {"name": r.name, "label": r.label, "description": r.description}
            for r in CLEANING_RULES
        ],
        "presets": {name: sorted(rules) for name, rules in CLEANING_PRESETS.items()},
    }


@router.post("/clean-text")
async def clean_text_endpoint(body: CleanTextRequest):
    """Preview cleaning: returns the cleaned text plus what each rule removed."""
    result = await asyncio.to_thread(
        clean_text,
        body.text,
        body.preset,
        body.rules,
        body.substitutions,
    )
    return result.as_dict()
