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
from ..engine_setup import find_engine, setup_run
from ..engines import ECHO_KEY
from ..generation import prepare_chunks, run_job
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
    job_manager: JobManager = Depends(get_job_manager),
):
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
    app_state = request.app.state

    async def events() -> AsyncGenerator[dict, None]:
        if body.voice not in voice_manager.get_voice_names():
            yield {"type": "error", "message": f"Voice {body.voice} not found"}
            return
        engine = find_engine(app_state, body.engine)

        # Off the event loop: a whole book takes seconds, which would
        # otherwise freeze every other request.
        text_chunks = await asyncio.to_thread(
            prepare_chunks, body.text, body.cleaning, body.normalization_level, engine, body.verify
        )
        if not text_chunks:
            yield {"type": "error", "message": "There is nothing left to speak after cleaning the text."}
            return

        settings = {
            # An explicit seed reproduces a run; a blank one varies each time
            # and is reported back so it can be reused.
            "seed": body.seed if body.seed is not None else random.randint(0, 2_147_483_647),
            "verify": body.verify,
            "verify_voice": body.verify and body.verify_voice,
            "candidates": body.candidates if body.verify else 1,
            "max_rounds": body.max_rounds if body.verify else 1,
            "verify_threshold": body.verify_threshold,
            "normalize_volume": body.normalize_volume,
            "clean_audio": body.clean_audio,
            "gen_params": body.sampler_overrides(engine),
            "engine": body.engine,
            "extra_voices": body.extra_voices,
        }
        prepared: dict = {}
        async for event in setup_run(app_state, body.voice, settings, prepared):
            yield event
        setup = prepared["run"]
        settings.update(
            verify=bool(setup.selector),
            sample_rate=setup.sample_rate,
            extra_voices=setup.extra_voices,
        )

        job = job_manager.create(
            text_chunks, voice=body.voice, settings=settings, source_text=body.text
        )
        async with aclosing(run_job(job, setup, job_manager)) as run:
            async for event in run:
                yield event

    return event_stream(_frames(events()))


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

    async def events() -> AsyncGenerator[dict, None]:
        prepared: dict = {}
        async for event in setup_run(request.app.state, job.voice, job.settings, prepared):
            yield event
        async with aclosing(run_job(job, prepared["run"], job_manager)) as run:
            async for event in run:
                yield event

    return event_stream(_frames(events()))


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
