"""Saved batches: listing, download, subtitles, redoing a chunk, delete."""
import asyncio
import logging
import random
import time

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

from ..audio_output import AUDIO_MEDIA_TYPES, assemble_audio, chunk_to_wav_bytes
from ..dependencies import get_job_manager, get_voice_manager
from ..engine_setup import find_engine, setup_run
from ..engines import ECHO_KEY
from ..generation import continuation_for
from ..job_manager import JobBusy, JobManager
from ..remote_engines import EngineError
from ..schemas import RedoRequest
from ..subtitles import build_cues, to_srt, to_vtt
from ..voice_manager import VoiceManager

logger = logging.getLogger(__name__)
router = APIRouter()


def load_job_or_404(job_manager: JobManager, job_id: str):
    try:
        job = job_manager.load(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job id")
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return job


@router.get("/jobs")
async def list_jobs(job_manager: JobManager = Depends(get_job_manager)):
    """List saved generations, newest first."""
    # All of them: a book's chapters alone can outnumber any short limit.
    jobs = await asyncio.to_thread(job_manager.list_jobs, None)
    return {"jobs": [{**j.summary(), "active": job_manager.is_active(j.id)} for j in jobs]}


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, job_manager: JobManager = Depends(get_job_manager)):
    return load_job_or_404(job_manager, job_id).as_dict()


@router.get("/jobs/{job_id}/text")
async def job_text(job_id: str, job_manager: JobManager = Depends(get_job_manager)):
    """The prompt a batch was made from, for copying back into the editor."""
    text, exact = load_job_or_404(job_manager, job_id).prompt_text()
    return {"job_id": job_id, "text": text, "exact": exact}


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str, job_manager: JobManager = Depends(get_job_manager)):
    load_job_or_404(job_manager, job_id)
    if job_manager.is_active(job_id):
        raise HTTPException(status_code=409, detail="This batch is being generated right now; stop it first")
    await asyncio.to_thread(job_manager.delete, job_id)
    return {"status": "deleted", "job": job_id}


@router.get("/jobs/{job_id}/audio")
async def job_audio(
    job_id: str,
    format: str = "wav",
    job_manager: JobManager = Depends(get_job_manager),
):
    """Assemble a job's chunks server-side.

    Doing this on the server is what lets a full book be downloaded at all: the
    browser cannot hold hours of decoded audio in memory.
    """
    job = load_job_or_404(job_manager, job_id)
    paths = job_manager.done_chunk_paths(job)
    if not paths:
        raise HTTPException(status_code=404, detail="This job has no audio yet")

    fmt = format.lower() if format.lower() in AUDIO_MEDIA_TYPES else "wav"
    out = await asyncio.to_thread(assemble_audio, paths, fmt)
    return FileResponse(
        out,
        media_type=AUDIO_MEDIA_TYPES[fmt],
        filename=f"candyecho-{job_id}.{fmt}",
        background=BackgroundTask(out.unlink, missing_ok=True),
    )


@router.get("/jobs/{job_id}/subtitles")
async def job_subtitles(
    job_id: str,
    request: Request,
    format: str = "srt",
    job_manager: JobManager = Depends(get_job_manager),
):
    """Subtitles timed from the measured duration of each generated chunk."""
    job = load_job_or_404(job_manager, job_id)
    engine = request.app.state.engines.get((job.settings or {}).get("engine", ECHO_KEY))
    spoken = engine.spoken_text if engine else (lambda text: text)
    pairs = [(spoken(c.text), c.duration or 0.0) for c in job.chunks if c.done]
    if not pairs:
        raise HTTPException(status_code=404, detail="This job has no audio yet")

    cues = build_cues(pairs)
    if format.lower() == "vtt":
        return Response(
            content=to_vtt(cues),
            media_type="text/vtt",
            headers={"Content-Disposition": f'attachment; filename="candyecho-{job_id}.vtt"'},
        )
    return Response(
        content=to_srt(cues),
        media_type="application/x-subrip",
        headers={"Content-Disposition": f'attachment; filename="candyecho-{job_id}.srt"'},
    )


@router.get("/jobs/{job_id}/chunks/{index}/audio")
async def job_chunk_audio(
    job_id: str, index: int, job_manager: JobManager = Depends(get_job_manager)
):
    """One finished chunk of a saved batch, for listening before a redo."""
    job = load_job_or_404(job_manager, job_id)
    if not 0 <= index < job.total or not job.chunks[index].done:
        raise HTTPException(status_code=404, detail="That chunk has no audio yet")
    path = job_manager.chunk_path(job.id, index)
    if not path.exists():
        raise HTTPException(status_code=404, detail="That chunk's audio file is missing")
    return Response(
        content=await asyncio.to_thread(path.read_bytes),
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/jobs/{job_id}/chunks/{index}/redo")
async def redo_job_chunk(
    job_id: str,
    index: int,
    request: Request,
    body: RedoRequest | None = None,
    job_manager: JobManager = Depends(get_job_manager),
    voice_manager: VoiceManager = Depends(get_voice_manager),
):
    """Generate one chunk of a saved batch again and put it in place.

    The same engine, voice and settings as the original run are used, with a
    new seed, so the result is another take of the same words. Only that
    chunk's file changes; downloads of the batch pick it up automatically.

    With Echo the new take continues from the chunk before it, as the original
    did. The chunk after it was generated to follow the *old* take, so that one
    join can be slightly less smooth than the rest.
    """
    try:
        with job_manager.claim(job_id):
            return await _redo_chunk(request.app.state, job_id, index, body, job_manager, voice_manager)
    except JobBusy as e:
        raise HTTPException(status_code=409, detail=str(e))


async def _redo_chunk(
    app_state, job_id: str, index: int, body: RedoRequest | None,
    job_manager: JobManager, voice_manager: VoiceManager,
) -> dict:
    job = load_job_or_404(job_manager, job_id)
    if not 0 <= index < job.total:
        raise HTTPException(status_code=404, detail="No such chunk")
    if not job.chunks[index].done:
        raise HTTPException(status_code=409, detail="That chunk has not been generated yet; resume the batch instead")
    try:
        find_engine(app_state, (job.settings or {}).get("engine", ECHO_KEY))
    except EngineError as e:
        raise HTTPException(status_code=409, detail=str(e))
    if job.voice not in voice_manager.get_voice_names():
        raise HTTPException(status_code=409, detail=f"Voice '{job.voice}' is no longer available")

    settings = job.settings or {}
    seed = body.seed if body and body.seed is not None else random.randint(0, 2_147_483_647)
    started = time.time()

    try:
        prepared: dict = {}
        async for _event in setup_run(
            app_state, job.voice, {**settings, "verify": False}, prepared
        ):
            pass
        setup = prepared["run"]
        continuation_audio, previous_text = None, ""
        if setup.continues_audio:
            continuation_audio, previous_text = await continuation_for(job_manager, job, index)
        _gen_id, generator = setup.generator.generate_long_audio(
            [c.text for c in job.chunks], *setup.voice_args,
            rng_seed=seed,
            gen_params=settings.get("gen_params") or None,
            start_index=index,
            initial_continuation_audio=continuation_audio,
            initial_previous_text=previous_text,
        )
        try:
            audio = await asyncio.to_thread(next, generator, None)
        finally:
            generator.close()
    except EngineError as e:
        raise HTTPException(status_code=502, detail=str(e))
    if audio is None:
        raise HTTPException(status_code=500, detail="The engine returned no audio for that chunk")

    wav_bytes = await asyncio.to_thread(
        chunk_to_wav_bytes, audio,
        bool(settings.get("normalize_volume")), bool(settings.get("clean_audio")), setup.sample_rate,
    )
    duration = audio.shape[-1] / float(setup.sample_rate)
    voice_match = None
    if setup.voice_scorer is not None and setup.speaker_audio is not None:
        try:
            voice_match = round(await asyncio.to_thread(
                setup.voice_scorer.compare, setup.speaker_audio, audio, setup.sample_rate
            ), 4)
        except Exception as e:
            logger.warning(f"Voice match failed: {e}")
    await asyncio.to_thread(
        job_manager.record_chunk, job, index, wav_bytes, duration,
        round(time.time() - started, 2), seed, voice_match=voice_match,
    )
    logger.info(
        f"Job {job.id}: chunk {index + 1} redone (seed {seed})"
        + (f" · voice match {voice_match * 100:.1f}%" if voice_match is not None else "")
    )
    return {
        "job_id": job.id,
        "index": index,
        "seed": seed,
        "voice_match": voice_match,
        "duration": round(duration, 2),
        "audio_duration": round(job.audio_duration, 2),
    }
