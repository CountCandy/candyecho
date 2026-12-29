"""On-disk generation jobs: persistence, resume, and time estimates.

A long read is hours of GPU time. Before this, all of it lived in the browser
tab's memory: closing the tab, a refresh, or a crash lost the lot, and the client
held every decoded chunk in RAM at once. Chunks are now written to disk as they
are produced, with a manifest recording what was generated and how, so a job can
be listened to, downloaded, or picked up again later.

Deliberately torch-free. Audio arrives already encoded as bytes, which keeps the
manifest and scheduling logic testable without the CUDA stack.
"""
from __future__ import annotations

import json
import logging
import re
import secrets
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .drama_markup import strip_drama_markup
from .files import read_text, write_atomic

PREVIEW_WORDS = 10

logger = logging.getLogger(__name__)

__all__ = ["JobChunk", "Job", "JobBusy", "JobManager", "EtaTracker", "estimate_remaining"]

# Job ids are used to build paths, so they are restricted to a shape that cannot
# escape the jobs directory.
_JOB_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")

STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_STOPPED = "stopped"
STATUS_FAILED = "failed"


@dataclass
class JobChunk:
    index: int
    text: str
    status: str = "pending"          # pending | done
    duration: float | None = None    # seconds of audio
    seconds: float | None = None     # wall time spent generating it
    seed: int | None = None
    score: float | None = None
    wer: float | None = None
    takes: int | None = None
    voice_match: float | None = None  # 0-1 similarity to the reference clip
    # What the quality pass made of it (quality_pass._review); None until then,
    # and again after the chunk is redone.
    review: dict | None = None

    @property
    def done(self) -> bool:
        return self.status == "done"


@dataclass
class Job:
    id: str
    created_at: float
    voice: str
    status: str = STATUS_RUNNING
    settings: dict = field(default_factory=dict)
    chunks: list[JobChunk] = field(default_factory=list)
    # The prompt exactly as it was submitted, before cleaning, normalisation
    # and chunking. Empty for batches saved before this was recorded.
    source_text: str = ""
    # When the quality pass finished, and what it did. None if it has not.
    review: dict | None = None

    # --- derived ---------------------------------------------------------

    @property
    def done_count(self) -> int:
        return sum(1 for c in self.chunks if c.done)

    @property
    def total(self) -> int:
        return len(self.chunks)

    @property
    def audio_duration(self) -> float:
        return sum(c.duration or 0.0 for c in self.chunks if c.done)

    @property
    def resume_index(self) -> int:
        """First chunk not yet generated.

        Chunks are produced strictly in order because each seeds the next, so
        the first pending index is where a resumed run must restart.
        """
        for chunk in self.chunks:
            if not chunk.done:
                return chunk.index
        return len(self.chunks)

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.done_count == self.total

    @property
    def flagged(self) -> list[int]:
        """Chunks the quality pass could not settle and nobody has approved."""
        return [
            c.index for c in self.chunks
            if c.review and c.review["problems"] and not c.review["ok"]
        ]

    @property
    def preview(self) -> str:
        """The first few words of the batch, to tell saved batches apart."""
        words: list[str] = []
        for chunk in self.chunks:
            words.extend(strip_drama_markup(chunk.text).split())
            if len(words) >= PREVIEW_WORDS:
                break
        text = " ".join(words[:PREVIEW_WORDS])
        return text + ("…" if len(words) > PREVIEW_WORDS or len(self.chunks) > 1 else "")

    def summary(self) -> dict:
        return {
            "id": self.id,
            "preview": self.preview,
            "created_at": self.created_at,
            "voice": self.voice,
            "status": self.status,
            "total": self.total,
            "done": self.done_count,
            "audio_duration": round(self.audio_duration, 2),
            "resume_index": self.resume_index,
            "complete": self.complete,
            "settings": self.settings,
            "review": self.review and {**self.review, "flagged": len(self.flagged)},
        }

    def as_dict(self) -> dict:
        payload = self.summary()
        payload["chunks"] = [asdict(c) for c in self.chunks]
        payload["source_text"] = self.source_text
        payload["review"] = self.review
        return payload

    def prompt_text(self) -> tuple[str, bool]:
        """(text, exact): the prompt to hand back to the user.

        Exact when the submitted text was recorded. Older batches only have
        their chunks, which is the text after it was prepared for speech.
        """
        if self.source_text:
            return self.source_text, True
        return "\n\n".join(c.text for c in self.chunks), False


class JobBusy(RuntimeError):
    """Something is already generating into this job."""


class JobManager:
    """Stores jobs under ``jobs/<id>/`` as a manifest plus one file per chunk."""

    def __init__(self, root: Path | str = "jobs", audio_ext: str = "wav"):
        self.root = Path(root)
        self.audio_ext = audio_ext
        # A disconnect can finish a job while a worker thread is still
        # recording its last chunk; both write the same temp file.
        self._save_lock = threading.Lock()
        self._active: set[str] = set()

    @contextmanager
    def claim(self, job_id: str):
        """Hold a job while writing to it.

        Each writer keeps its own copy of the manifest, so two at once would
        overwrite each other's chunks. Raises ``JobBusy`` for the second.
        """
        if job_id in self._active:
            raise JobBusy("This batch is being generated right now")
        self._active.add(job_id)
        try:
            yield
        finally:
            self._active.discard(job_id)

    def is_active(self, job_id: str) -> bool:
        return job_id in self._active

    # --- paths -----------------------------------------------------------

    def _validate(self, job_id: str) -> str:
        if not _JOB_ID_RE.match(job_id or ""):
            raise ValueError(f"Invalid job id: {job_id!r}")
        return job_id

    def job_dir(self, job_id: str) -> Path:
        return self.root / self._validate(job_id)

    def chunk_path(self, job_id: str, index: int) -> Path:
        return self.job_dir(job_id) / f"chunk_{index:05d}.{self.audio_ext}"

    def manifest_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "manifest.json"

    # --- lifecycle -------------------------------------------------------

    def create(
        self,
        text_chunks: Iterable[str],
        voice: str,
        settings: dict | None = None,
        source_text: str = "",
    ) -> Job:
        job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
        job = Job(
            id=job_id,
            created_at=time.time(),
            voice=voice,
            settings=dict(settings or {}),
            chunks=[JobChunk(index=i, text=t) for i, t in enumerate(text_chunks)],
            source_text=source_text,
        )
        self.job_dir(job_id).mkdir(parents=True, exist_ok=True)
        self.save(job)
        logger.info(f"Job {job_id} created ({job.total} chunks, voice '{voice}')")
        return job

    def save(self, job: Job) -> None:
        """Write the manifest atomically, so a crash mid-write cannot corrupt it."""
        with self._save_lock:
            write_atomic(self.manifest_path(job.id), json.dumps(job.as_dict(), indent=2))

    def record_chunk(
        self,
        job: Job,
        index: int,
        audio_bytes: bytes,
        duration: float,
        seconds: float | None = None,
        seed: int | None = None,
        score: float | None = None,
        wer: float | None = None,
        takes: int | None = None,
        voice_match: float | None = None,
    ) -> None:
        """Persist one finished chunk and update the manifest."""
        write_atomic(self.chunk_path(job.id, index), audio_bytes)

        chunk = job.chunks[index]
        chunk.status = "done"
        chunk.duration = duration
        chunk.seconds = seconds
        chunk.seed = seed
        chunk.score = score
        chunk.wer = wer
        chunk.takes = takes
        chunk.voice_match = voice_match
        chunk.review = None
        self.save(job)

    def finish(self, job: Job, status: str = STATUS_COMPLETE) -> None:
        job.status = status
        self.save(job)
        logger.info(f"Job {job.id} {status} ({job.done_count}/{job.total} chunks)")

    # --- reading ---------------------------------------------------------

    def load(self, job_id: str) -> Job | None:
        path = self.manifest_path(job_id)
        if not path.exists():
            return None
        try:
            data = json.loads(read_text(path))
        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"Could not read manifest for job {job_id}: {e}")
            return None
        chunks = [JobChunk(**c) for c in data.get("chunks", [])]
        return Job(
            id=data["id"],
            created_at=data.get("created_at", 0.0),
            voice=data.get("voice", ""),
            status=data.get("status", STATUS_RUNNING),
            settings=data.get("settings", {}),
            chunks=chunks,
            source_text=data.get("source_text", ""),
            review=data.get("review"),
        )

    def list_jobs(self, limit: int | None = 50) -> list[Job]:
        if not self.root.exists():
            return []
        jobs = []
        for entry in self.root.iterdir():
            if not entry.is_dir() or not _JOB_ID_RE.match(entry.name):
                continue
            job = self.load(entry.name)
            if job is not None:
                jobs.append(job)
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]

    def done_chunk_paths(self, job: Job) -> list[Path]:
        """Paths of the finished chunks, in order, skipping any gone missing."""
        paths = []
        for chunk in job.chunks:
            if not chunk.done:
                continue
            path = self.chunk_path(job.id, chunk.index)
            if path.exists():
                paths.append(path)
            else:
                logger.warning(f"Job {job.id}: chunk {chunk.index} missing from disk")
        return paths

    def delete(self, job_id: str) -> bool:
        directory = self.job_dir(job_id)
        if not directory.exists():
            return False
        shutil.rmtree(directory, ignore_errors=True)
        logger.info(f"Job {job_id} deleted")
        return True


# ---------------------------------------------------------------------------
# Time estimates
# ---------------------------------------------------------------------------

def estimate_remaining(
    per_chunk_seconds: list[float],
    remaining_chunks: int,
    window: int = 5,
) -> float | None:
    """Seconds of work left, from the pace of the chunks generated so far.

    Averages a trailing window rather than the whole run: best-of-N escalation
    makes individual chunks lumpy (a chunk that retries costs roughly double),
    and a long book's early chunks stop being representative once settings or
    text density change. Returns None until there is something to go on.
    """
    if not per_chunk_seconds or remaining_chunks <= 0:
        return None
    sample = per_chunk_seconds[-window:]
    return (sum(sample) / len(sample)) * remaining_chunks


class EtaTracker:
    """Tracks chunk pace and reports a remaining-time estimate."""

    def __init__(self, total_chunks: int, already_done: int = 0, window: int = 5):
        self.total = max(0, total_chunks)
        self.done = max(0, already_done)
        self.window = window
        self.per_chunk: list[float] = []
        self.started = time.monotonic()

    def record(self, seconds: float) -> None:
        self.per_chunk.append(max(0.0, seconds))
        self.done += 1

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.done)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def eta(self) -> float | None:
        return estimate_remaining(self.per_chunk, self.remaining, self.window)

    def as_dict(self) -> dict:
        eta = self.eta()
        return {
            "done": self.done,
            "total": self.total,
            "elapsed_seconds": round(self.elapsed, 1),
            "eta_seconds": round(eta, 1) if eta is not None else None,
            "seconds_per_chunk": (
                round(sum(self.per_chunk[-self.window:]) / len(self.per_chunk[-self.window:]), 2)
                if self.per_chunk else None
            ),
        }
