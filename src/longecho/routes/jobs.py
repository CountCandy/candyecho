"""Saved batches: listing, download, subtitles, delete."""
import asyncio

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

from ..audio_output import AUDIO_MEDIA_TYPES, assemble_audio
from ..dependencies import get_job_manager
from ..job_manager import JobManager
from ..subtitles import build_cues, to_srt, to_vtt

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
    return {"jobs": [j.summary() for j in job_manager.list_jobs()]}


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, job_manager: JobManager = Depends(get_job_manager)):
    return load_job_or_404(job_manager, job_id).as_dict()


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str, job_manager: JobManager = Depends(get_job_manager)):
    load_job_or_404(job_manager, job_id)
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
    format: str = "srt",
    job_manager: JobManager = Depends(get_job_manager),
):
    """Subtitles timed from the measured duration of each generated chunk."""
    job = load_job_or_404(job_manager, job_id)
    pairs = [(c.text, c.duration or 0.0) for c in job.chunks if c.done]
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
