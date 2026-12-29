"""Voice library: list, upload, preview, rename, delete, change events."""
import asyncio
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from ..dependencies import get_voice_broadcaster, get_voice_manager
from ..engine_setup import transcribe_voice_clip
from ..remote_engines import EngineError
from ..schemas import RenameVoiceRequest, TranscriptBody
from ..sse import encode_event, event_stream
from ..voice_event_broadcaster import VoiceEventBroadcaster
from ..voice_manager import VoiceManager
from ..voice_transcripts import reference_seconds

logger = logging.getLogger(__name__)
router = APIRouter()

# Voice upload configuration
MAX_VOICE_UPLOAD_MB = 50
MAX_VOICE_UPLOAD_BYTES = MAX_VOICE_UPLOAD_MB * 1024 * 1024
_UPLOAD_CHUNK_BYTES = 1024 * 1024
# Voice names are used to build a path inside voice_library/, so restrict them
# to a conservative character set (no path separators, no leading dots).
_SAFE_VOICE_NAME_RE = re.compile(r"[^A-Za-z0-9 _-]")


def sanitize_voice_name(filename: str) -> str:
    """Derive a safe voice name from an uploaded filename.

    Strips directory components (path traversal), drops the extension, and
    limits the result to a safe character set so it cannot escape
    voice_library/ or create hidden/dot files.
    """
    stem = Path(filename).name  # drop any directory components
    if stem.lower().endswith(".wav"):
        stem = stem[:-4]  # drop only a trailing .wav, so plain rename names survive
    stem = _SAFE_VOICE_NAME_RE.sub("_", stem).strip(" ._-")
    return stem


@router.get("/voices")
async def get_voices(voice_manager: VoiceManager = Depends(get_voice_manager)):
    """List available voices with reference-audio durations."""
    return {
        "voices": voice_manager.get_voice_info()
    }


@router.post("/voices")
async def upload_voice(
    file: UploadFile = File(...),
    voice_manager: VoiceManager = Depends(get_voice_manager),
):
    """
    Upload a .wav voice sample via the web interface.

    The file is saved into voice_library/ and preprocessed immediately (Fish
    AE + PCA), after which it is selectable for generation - no need to place
    files in the folder before startup.

    The upload is written to a temp file and atomically moved into place, which
    the directory watcher sees as a "moved" event (ignored), so the voice is
    processed exactly once - here.
    """
    filename = file.filename or ""
    if not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")

    voice_name = sanitize_voice_name(filename)
    if not voice_name:
        raise HTTPException(status_code=400, detail="Invalid or empty voice name")

    if voice_name in voice_manager.get_voice_names():
        raise HTTPException(status_code=409, detail=f"Voice '{voice_name}' already exists")

    voice_dir = voice_manager.voice_dir
    voice_dir.mkdir(parents=True, exist_ok=True)
    dest = voice_dir / f"{voice_name}.wav"
    if dest.exists():
        raise HTTPException(status_code=409, detail=f"Voice '{voice_name}' already exists")

    # Stream to a temp file in the same directory (hidden, non-.wav so the
    # watcher ignores it), enforcing a size cap, then atomically move into place.
    fd, tmp_path = tempfile.mkstemp(dir=str(voice_dir), prefix=f".{voice_name}.", suffix=".upload")
    tmp = Path(tmp_path)
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_VOICE_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_VOICE_UPLOAD_MB} MB limit",
                    )
                out.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        os.replace(tmp, dest)
    except HTTPException:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as e:
        tmp.unlink(missing_ok=True)
        logger.error(f"Failed to save uploaded voice '{voice_name}': {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file")

    # Preprocess off the event loop. Remove the .wav if it can't be processed so
    # a broken sample isn't left in the library.
    try:
        await asyncio.to_thread(voice_manager.add_voice, dest)
    except Exception as e:
        dest.unlink(missing_ok=True)
        logger.error(f"Failed to process uploaded voice '{voice_name}': {e}")
        raise HTTPException(status_code=400, detail=f"Could not process audio: {e}")

    logger.info(f"Voice '{voice_name}' uploaded and ready")
    return {"status": "ready", "voice": voice_name}


@router.get("/voices/{voice_name}/audio")
async def voice_audio(
    voice_name: str,
    voice_manager: VoiceManager = Depends(get_voice_manager),
):
    """Serve a loaded voice's reference .wav so it can be previewed in the UI."""
    path = voice_manager.get_voice_path(voice_name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Voice '{voice_name}' not found")
    return FileResponse(str(path), media_type="audio/wav", filename=f"{voice_name}.wav")


@router.post("/voices/{voice_name}/rename")
async def rename_voice_endpoint(
    voice_name: str,
    body: RenameVoiceRequest,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
    voice_broadcaster: VoiceEventBroadcaster = Depends(get_voice_broadcaster),
):
    """Rename a voice (its .wav + cache) and notify connected clients."""
    new_name = sanitize_voice_name(body.new_name)
    if not new_name:
        raise HTTPException(status_code=400, detail="Invalid or empty voice name")
    if voice_name not in voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{voice_name}' not found")
    if new_name == voice_name:
        return {"status": "ok", "old": voice_name, "new": new_name}

    try:
        await asyncio.to_thread(voice_manager.rename_voice, voice_name, new_name)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    request.app.state.transcripts.rename(voice_name, new_name)
    await asyncio.to_thread(request.app.state.books.rename_voice, voice_name, new_name)
    request.app.state.chapter_queue.rename_voice(voice_name, new_name)
    voice_broadcaster.broadcast({"type": "renamed", "old": voice_name, "new": new_name})
    logger.info(f"Voice '{voice_name}' renamed to '{new_name}'")
    return {"status": "ok", "old": voice_name, "new": new_name}


@router.delete("/voices/{voice_name}")
async def delete_voice_endpoint(
    voice_name: str,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
    voice_broadcaster: VoiceEventBroadcaster = Depends(get_voice_broadcaster),
):
    """Delete a voice (its .wav + cache) and notify connected clients."""
    if voice_name not in voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{voice_name}' not found")
    await asyncio.to_thread(voice_manager.delete_voice, voice_name)
    request.app.state.transcripts.delete(voice_name)
    voice_broadcaster.broadcast({"type": "removed", "voice": voice_name})
    logger.info(f"Voice '{voice_name}' deleted")
    return {"status": "deleted", "voice": voice_name}


def _loaded_voice_or_404(voice_manager: VoiceManager, voice_name: str) -> None:
    if voice_name not in voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{voice_name}' not found")


@router.get("/voices/{voice_name}/transcript")
async def get_voice_transcript(
    voice_name: str, request: Request, voice_manager: VoiceManager = Depends(get_voice_manager)
):
    """The saved transcript of a voice's reference clip (null if none yet)."""
    _loaded_voice_or_404(voice_manager, voice_name)
    return {
        "voice": voice_name,
        "transcript": request.app.state.transcripts.get(voice_name),
        "reference_seconds": reference_seconds(),
    }


@router.put("/voices/{voice_name}/transcript")
async def set_voice_transcript(
    voice_name: str,
    body: TranscriptBody,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
):
    """Save a hand-written or corrected transcript (empty text clears it)."""
    _loaded_voice_or_404(voice_manager, voice_name)
    saved = request.app.state.transcripts.set(voice_name, body.text)
    return {"voice": voice_name, "transcript": saved or None}


@router.post("/voices/{voice_name}/transcribe")
async def transcribe_voice(
    voice_name: str, request: Request, voice_manager: VoiceManager = Depends(get_voice_manager)
):
    """Transcribe a voice's reference clip with speech recognition and save it."""
    _loaded_voice_or_404(voice_manager, voice_name)
    wav_path = voice_manager.get_voice_path(voice_name)
    if wav_path is None:
        raise HTTPException(status_code=404, detail="Reference audio is missing")
    try:
        text = await asyncio.to_thread(transcribe_voice_clip, request.app.state, wav_path)
    except EngineError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Transcription of '{voice_name}' failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Speech recognition failed: {e}")
    saved = request.app.state.transcripts.set(voice_name, text)
    return {"voice": voice_name, "transcript": saved}


@router.get("/voice-events")
async def voice_events(
    voice_broadcaster: VoiceEventBroadcaster = Depends(get_voice_broadcaster),
):
    """
    SSE endpoint for voice library events.

    Streams events:
    - processing: New voice file detected, processing started
    - ready: Voice processed and available
    - error: Voice processing failed
    - removed: Voice file deleted and unloaded
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        queue = voice_broadcaster.subscribe()
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    yield encode_event(event)
                except asyncio.TimeoutError:
                    # Send heartbeat to detect dead connections
                    yield ": heartbeat\n\n"
        finally:
            voice_broadcaster.unsubscribe(queue)

    return event_stream(event_generator())
