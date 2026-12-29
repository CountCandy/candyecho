"""Streaming generation: start, resume, stop."""
import base64
import logging
from contextlib import aclosing
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Request

from ..audio_generator import AudioGenerator
from ..dependencies import get_audio_generator, get_job_manager, get_voice_manager
from ..engine_setup import find_engine
from ..engines import ECHO_KEY
from ..generation import continue_job, generate_text
from ..job_manager import JobManager
from ..remote_engines import EngineError
from ..schemas import GenerateRequest
from ..sse import encode_event, event_stream
from ..take_verification import describe_models
from ..voice_manager import VoiceManager
from .jobs import load_job_or_404

logger = logging.getLogger(__name__)
router = APIRouter()


async def _frames(events: AsyncGenerator[dict, None]) -> AsyncGenerator[str, None]:
    """Encode generation events for the browser, reporting failures as events."""
    # aclosing: a disconnect then marks the job stopped straight
    # away, rather than whenever the inner generator is garbage collected.
    async with aclosing(events):
        try:
            async for event in events:
                if event["type"] == "chunk":
                    data = base64.b64encode(event["wav"]).decode("ascii")
                    event = {"type": "chunk", "data": data, "index": event["index"]}
                yield encode_event(event)
        except Exception as e:
            # An EngineError explains itself; anything else needs its traceback.
            logger.error(f"Generation error: {e}", exc_info=not isinstance(e, EngineError))
            yield encode_event({"type": "error", "message": str(e)})


@router.get("/verification-models")
async def verification_models(request: Request):
    """Report which ASR models best-of-N is configured to use, and which loaded.

    Loading is lazy, so before the first verified generation only the configured
    ids are known; afterwards this also reports what actually came up, which is
    how a model that failed to load becomes visible in the UI instead of only in
    the console.
    """
    return describe_models(request.app.state)


@router.post("/generate")
async def generate(body: GenerateRequest, request: Request):
    """
    Generate audio for long-form text with SSE streaming.

    Streams events:
    - status: Waiting on something first (an engine starting, a transcription)
    - start: Generation accepted, with its job id, seed and chunk count
    - verification: Which take of a chunk won, when best-of-N is on
    - progress: Generation progress updates
    - chunk: Base64-encoded audio chunks
    - complete: Generation finished
    - error: Error occurred
    """
    return event_stream(_frames(generate_text(request.app.state, body.text, body)))


@router.post("/jobs/{job_id}/resume")
async def resume_job(
    job_id: str,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
    job_manager: JobManager = Depends(get_job_manager),
):
    """Continue an interrupted job from its first unfinished chunk."""
    job = load_job_or_404(job_manager, job_id)
    if job.complete:
        raise HTTPException(status_code=409, detail="This job is already finished")
    if job.voice not in voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{job.voice}' is no longer available")

    try:
        find_engine(request.app.state, job.settings.get("engine", ECHO_KEY))
    except EngineError as e:
        raise HTTPException(status_code=409, detail=str(e))

    if job_manager.is_active(job.id):
        raise HTTPException(status_code=409, detail="This batch is being generated right now")
    return event_stream(_frames(continue_job(request.app.state, job)))


@router.post("/stop")
async def stop_generation(
    request: Request,
    generation_id: int | None = None,
    audio_generator: AudioGenerator = Depends(get_audio_generator)
):
    """Stop a specific audio generation or all generations if no ID provided."""
    remote = [e.generator for e in request.app.state.engines.values()]
    if generation_id is None:
        audio_generator.request_stop()
        for generator in remote:
            generator.request_stop()
    else:
        owner = next((g for g in remote if g.owns(generation_id)), None)
        (owner or audio_generator).request_stop(generation_id)
    return {"status": "stop requested", "generation_id": generation_id}
