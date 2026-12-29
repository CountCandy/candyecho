"""Streaming generation: start, resume, stop."""
import asyncio
import base64
import logging
import random
from contextlib import aclosing
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Request

from ..audio_generator import AudioGenerator
from ..dependencies import get_audio_generator, get_job_manager, get_voice_manager
from ..generation import prepare_chunks, run_job
from ..job_manager import JobManager
from ..schemas import GenerateRequest
from ..sse import encode_event, event_stream
from ..take_verification import DEFAULT_VERIFY_THRESHOLD, describe_models, load_verifier
from ..voice_manager import VoiceManager
from .jobs import load_job_or_404

logger = logging.getLogger(__name__)
router = APIRouter()


async def _frames(events: AsyncGenerator[dict, None]) -> AsyncGenerator[str, None]:
    """Encode generation events for the browser, reporting failures as events."""
    # aclosing here and below: a disconnect then marks the job stopped straight
    # away, rather than whenever the inner generator is garbage collected.
    async with aclosing(events):
        try:
            async for event in events:
                if event["type"] == "chunk":
                    data = base64.b64encode(event["wav"]).decode("ascii")
                    event = {"type": "chunk", "data": data, "index": event["index"]}
                yield encode_event(event)
        except Exception as e:
            logger.error(f"Generation error: {e}", exc_info=True)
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
async def generate(
    body: GenerateRequest,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
    audio_generator: AudioGenerator = Depends(get_audio_generator),
    job_manager: JobManager = Depends(get_job_manager),
):
    """
    Generate audio for long-form text with SSE streaming.

    Streams events:
    - start: Generation accepted, with its job id, seed and chunk count
    - verification: Which take of a chunk won, when best-of-N is on
    - progress: Generation progress updates
    - chunk: Base64-encoded audio chunks
    - complete: Generation finished
    - error: Error occurred
    """
    async def events() -> AsyncGenerator[dict, None]:
        if body.voice not in voice_manager.get_voice_names():
            yield {"type": "error", "message": f"Voice {body.voice} not found"}
            return

        # Off the event loop: a whole book takes seconds, which would
        # otherwise freeze every other request.
        text_chunks = await asyncio.to_thread(
            prepare_chunks, body.text, body.cleaning, body.normalization_level
        )
        if not text_chunks:
            yield {"type": "error", "message": "There is nothing left to speak after cleaning the text."}
            return

        # Best-of-N verification. Models load on first use, off the event loop.
        selector = None
        speaker_audio = None
        if body.verify:
            try:
                # First use downloads several GB of ASR weights inside this
                # request, so say so rather than letting the UI look hung.
                if getattr(request.app.state, "selector", None) is None:
                    yield {
                        "type": "progress",
                        "message": "Loading take-verification models (first run downloads several GB)...",
                    }
                selector, speaker_audio = await asyncio.to_thread(
                    load_verifier, request.app.state, voice_manager, body.voice, body.verify_threshold
                )
            except Exception as e:
                logger.error(f"Could not start take verification: {e}")
                yield {"type": "error", "message": f"Take verification unavailable: {e}"}
                return

        job = job_manager.create(
            text_chunks,
            voice=body.voice,
            settings={
                # An explicit seed reproduces a run; a blank one varies each time
                # and is reported back so it can be reused.
                "seed": body.seed if body.seed is not None else random.randint(0, 2_147_483_647),
                "verify": bool(selector),
                "candidates": body.candidates if selector else 1,
                "max_rounds": body.max_rounds if selector else 1,
                "verify_threshold": body.verify_threshold,
                "normalize_volume": body.normalize_volume,
                "clean_audio": body.clean_audio,
                "gen_params": body.sampler_overrides(),
            },
        )
        async with aclosing(run_job(
            job,
            job_manager=job_manager,
            audio_generator=audio_generator,
            voice_manager=voice_manager,
            selector=selector,
            speaker_audio=speaker_audio,
        )) as run:
            async for event in run:
                yield event

    return event_stream(_frames(events()))


@router.post("/jobs/{job_id}/resume")
async def resume_job(
    job_id: str,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
    audio_generator: AudioGenerator = Depends(get_audio_generator),
    job_manager: JobManager = Depends(get_job_manager),
):
    """Continue an interrupted job from its first unfinished chunk."""
    job = load_job_or_404(job_manager, job_id)
    if job.complete:
        raise HTTPException(status_code=409, detail="This job is already finished")
    if job.voice not in voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{job.voice}' is no longer available")

    async def events() -> AsyncGenerator[dict, None]:
        selector = None
        speaker_audio = None
        if job.settings.get("verify"):
            # Jobs saved before the threshold was recorded used the default.
            threshold = float(job.settings.get("verify_threshold", DEFAULT_VERIFY_THRESHOLD))
            selector, speaker_audio = await asyncio.to_thread(
                load_verifier, request.app.state, voice_manager, job.voice, threshold
            )
        async with aclosing(run_job(
            job,
            job_manager=job_manager,
            audio_generator=audio_generator,
            voice_manager=voice_manager,
            selector=selector,
            speaker_audio=speaker_audio,
        )) as run:
            async for event in run:
                yield event

    return event_stream(_frames(events()))


@router.post("/stop")
async def stop_generation(
    generation_id: int | None = None,
    audio_generator: AudioGenerator = Depends(get_audio_generator)
):
    """Stop a specific audio generation or all generations if no ID provided."""
    audio_generator.request_stop(generation_id)
    return {"status": "stop requested", "generation_id": generation_id}
