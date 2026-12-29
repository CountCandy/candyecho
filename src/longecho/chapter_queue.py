"""The queue that narrates chapters one after another, with no browser attached.

One background task takes the chapter at the front, runs it with the same code as
a normal generation, and moves on. The list is saved, so it survives a restart,
but it comes back paused: opening CandyEcho should not start the GPU by itself.

Other generations go first. Echo stops whatever was running when a new request
arrives, so a chapter interrupted that way is picked up again from its last
finished chunk once Echo is free. Remote engines take turns by themselves.

Everything here runs on the event loop, so its state needs no locks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import aclosing, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .book_store import Book, BookStore, Chapter, Speaker, chapter_state, speaks_as
from .engine_setup import find_engine
from .engines import ECHO_KEY
from .files import read_text, write_atomic
from .generation import continue_job, generate_text
from .job_manager import Job, JobBusy
from .quality_pass import polish_job
from .remote_engines import EngineError, SetupError
from .schemas import GenerationSettings
from .voice_sets import renamed

logger = logging.getLogger(__name__)

# A failure is often a hiccup: the engine ran out of memory, or its server died.
# A chapter carries on from its last finished chunk, so trying again is cheap.
RETRY_DELAYS = (15, 60, 300)
# One bad chapter is skipped; several in a row mean something is broken, such as
# an engine that will not start, and going on would only fail the whole book.
MAX_FAILURES_IN_A_ROW = 2
IDLE_POLL_SECONDS = 0.5


@dataclass
class RunReport:
    """What the queue got done since it last had nothing to do."""

    started_at: float
    finished_at: float | None = None
    chapters: int = 0
    audio_seconds: float = 0.0
    improved: int = 0               # parts the quality pass made better
    flagged: int = 0                # parts it left for the listener
    retries: int = 0
    failed: list[list[str]] = field(default_factory=list)       # [title, reason]

    def describe(self) -> str:
        parts = []
        if self.chapters:
            minutes = round(self.audio_seconds / 60)
            length = f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{max(minutes, 1)} min"
            parts.append(f"{self.chapters} chapter{'s' if self.chapters != 1 else ''} done, {length} of audio")
        if self.flagged:
            parts.append(f"{self.flagged} part{'s' if self.flagged != 1 else ''} to check by ear")
        if self.failed:
            parts.append(f"{len(self.failed)} failed: {', '.join(title for title, _ in self.failed[:3])}")
        return ". ".join(parts) + "."


@dataclass
class QueueItem:
    book_id: str
    chapter_id: str
    title: str                      # "Book · Chapter", for display
    settings: dict = field(default_factory=dict)
    # Make new audio even if some or all of the chapter is already narrated.
    restart: bool = False
    # Run the quality pass on audio that is already there, and nothing else.
    polish_only: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.book_id, self.chapter_id


def can_continue(job: Job | None, chapter: Chapter, settings: GenerationSettings) -> bool:
    """Whether a chapter's unfinished batch still matches what is being asked for."""
    return (
        job is not None
        and not job.complete
        and job.source_text == chapter.text
        and (job.settings or {}).get("engine", ECHO_KEY) == settings.engine
        and job.voice == settings.voice
        # Nor may a chapter go on in the same voice made from other clips.
        and speaks_as(chapter, job, (settings.voice, settings.extra_voices))
    )


def _is_narrated(
    item: QueueItem, chapter: Chapter | None, job: Job | None, speaker: Speaker | None
) -> bool:
    """Whether the audio the chapter needs is there, so that only checking it is left."""
    if chapter is None or job is None or not job.complete or item.restart:
        return False
    # An edited chapter still has the audio of its old text.
    return item.polish_only or chapter_state(chapter, job, speaker) == "done"


class ChapterQueue:
    def __init__(self, app_state: Any, books: BookStore, path: Path | str):
        self._app_state = app_state
        self._books = books
        self._path = Path(path)
        self.items: list[QueueItem] = []
        self.paused = False
        self.message = ""
        self.current: QueueItem | None = None
        self._progress: dict = {}
        self._generation: tuple[Any, int] | None = None     # (generator, id) to stop
        self._stop_wanted = False
        self._failures = 0
        self.report: RunReport | None = None    # of the run going on, or the last one
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._load()

    # --- persistence -----------------------------------------------------

    def _load(self) -> None:
        try:
            data = json.loads(read_text(self._path))
            self.items = [QueueItem(**item) for item in data["items"]]
            if data.get("report"):
                self.report = RunReport(**data["report"])
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.error(f"Could not read the chapter queue: {e}")
            return
        if self.items:
            self.paused = True
            self.message = "CandyEcho was restarted. Press Continue to carry on."

    def _save(self) -> None:
        write_atomic(self._path, json.dumps({
            "items": [asdict(i) for i in self.items],
            "report": self.report and asdict(self.report),
        }))

    # --- control ---------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    @property
    def busy(self) -> bool:
        """A chapter is in progress and nobody has asked it to stop."""
        return self.current is not None and not self._stop_wanted

    def is_running(self, book_id: str, chapter_id: str | None = None) -> bool:
        item = self.current
        return item is not None and item.book_id == book_id and chapter_id in (None, item.chapter_id)

    def add(self, new: list[QueueItem]) -> int:
        """Queue chapters. Returns how many were not already waiting.

        One that is waiting keeps its place but takes the new settings.
        """
        if not self.items:
            self.resume()       # nothing was left to be paused about
        waiting = {item.key: item for item in self.items}
        added = 0
        for item in new:
            already = waiting.get(item.key)
            if already is None:
                self.items.append(item)
                added += 1
            elif already is not self.current:
                already.settings, already.restart = item.settings, item.restart
                already.polish_only = item.polish_only
        self._save()
        self._wake.set()
        return added

    def remove(self, book_id: str, chapter_id: str | None = None) -> None:
        """Take a chapter, or a whole book, off the queue. Finished chunks are kept."""
        self.items = [
            i for i in self.items
            if i.book_id != book_id or chapter_id not in (None, i.chapter_id)
        ]
        self._save()
        if self.is_running(book_id, chapter_id):
            self._stop_current()

    def rename_voice(self, old: str, new: str) -> None:
        """Follow a renamed voice in what is still waiting."""
        for item in self.items:
            settings = item.settings
            if settings.get("voice") == old:
                settings["voice"] = new
            settings["extra_voices"] = renamed(settings.get("extra_voices") or [], old, new)
        self._save()

    def pause(self) -> None:
        """Stop after the chunk being generated; the chapter keeps its place."""
        self.paused = True
        self.message = ""
        self._stop_current()

    def resume(self) -> None:
        self.paused = False
        self.message = ""
        self._failures = 0
        self._wake.set()

    def _stop_current(self) -> None:
        if self.current is None:
            return
        self._stop_wanted = True
        if self._generation is not None:
            generator, generation_id = self._generation
            generator.request_stop(generation_id)

    def snapshot(self) -> dict:
        return {
            "paused": self.paused,
            "message": self.message,
            "stopping": self.current is not None and self._stop_wanted,
            "current": None if self.current is None else {
                "book_id": self.current.book_id,
                "chapter_id": self.current.chapter_id,
                "title": self.current.title,
                **self._progress,
            },
            "items": [
                {"book_id": i.book_id, "chapter_id": i.chapter_id, "title": i.title}
                for i in self.items
            ],
            "report": self.report and {**asdict(self.report), "text": self.report.describe()},
        }

    def dismiss_report(self) -> None:
        """Forget the last run's report, once it has been read."""
        if self.report is not None and self.report.finished_at is not None:
            self.report = None
            self._save()

    # --- the worker ------------------------------------------------------

    async def _run(self) -> None:
        while True:
            if self.paused or not self.items:
                self._wake.clear()
                await self._wake.wait()
                continue
            # Held across the gaps between chapters: a PC nobody has touched for
            # hours may fall asleep the moment nothing asks it not to.
            with self._app_state.awake.because("chapter queue"):
                while self.items and not self.paused:
                    await self._next(self.items[0])
            await self._wrap_up()

    async def _next(self, item: QueueItem) -> None:
        if self.report is None or self.report.finished_at is not None:
            self.report = RunReport(started_at=time.time())
        self.current, self._stop_wanted, self._progress = item, False, {}
        try:
            finished = await self._narrate_patiently(item)
            self._failures = 0
        except Exception as e:
            finished = True
            self._fail(item, e)
        else:
            if finished and any(i is item for i in self.items):
                await asyncio.to_thread(self._count, item)
        finally:
            self.current, self._generation = None, None
        if finished:
            self.items = [i for i in self.items if i is not item]
            self._save()

    def _count(self, item: QueueItem) -> None:
        """Add a finished chapter to the report."""
        _chapter, job = self._look_up(item)
        if job is not None:
            self.report.failed = [f for f in self.report.failed if f[0] != item.title]
            self.report.chapters += 1
            self.report.audio_seconds += job.audio_duration
            self.report.improved += (job.review or {}).get("improved", 0)
            self.report.flagged += len(job.flagged)

    async def _wrap_up(self) -> None:
        """Say how it went, if it is over or has stopped by itself."""
        report = self.report
        if self.items and not self.message:
            return              # paused by the user, who knows
        if self.items:
            title, text = "The chapter queue has paused", self.message
        else:
            if report is None or not (report.chapters or report.failed):
                self.report = None
                return
            report.finished_at = time.time()
            self._save()
            title = "Your chapters are ready" if not report.failed else "The chapter queue is done, with problems"
            text = report.describe()
        logger.info(f"{title}: {text}")
        await asyncio.to_thread(self._app_state.notifier.send, title, text)

    # --- failures --------------------------------------------------------

    async def _narrate_patiently(self, item: QueueItem) -> bool:
        """``_narrate``, trying again after a failure that may pass."""
        attempt, reached = 0, -1
        while True:
            try:
                return await self._narrate(item)
            except Exception as e:
                chapter, job = await asyncio.to_thread(self._look_up, item)
                speaker = self._books.speaker_for(chapter) if chapter else None
                narrated = _is_narrated(item, chapter, job, speaker)
                done = job.done_count if job is not None else 0
                if done > reached:
                    attempt = 0         # it got further: a new hiccup, not the old one
                reached = done
                if isinstance(e, SetupError) or attempt >= len(RETRY_DELAYS):
                    if item.polish_only or not narrated:
                        raise
                    # Only the quality pass failed. The chapter itself is fine.
                    logger.error(f"No quality pass for '{item.title}': {e}")
                    self._books.update_chapter(
                        item.book_id, item.chapter_id, error=f"The quality pass could not run: {e}"
                    )
                    return True
                delay = RETRY_DELAYS[attempt]
                attempt += 1
                self.report.retries += 1
                logger.warning(
                    f"Chapter '{item.title}' failed ({e}); trying again in {delay} s "
                    f"({attempt} of {len(RETRY_DELAYS)})"
                )
                if not await self._wait_before_retry(e, delay):
                    return not any(i is item for i in self.items)
                # The quality pass uses the engine the audio was made with.
                made_with = (job.settings or {}) if narrated else item.settings
                await self._revive_engine(made_with.get("engine", ECHO_KEY), firmly=attempt > 1)

    def _look_up(self, item: QueueItem) -> tuple[Chapter | None, Job | None]:
        try:
            chapter = self._books.load(item.book_id).chapter(item.chapter_id)
        except KeyError:
            return None, None       # deleted or merged away
        return chapter, self._books.job_for(chapter)

    async def _wait_before_retry(self, error: Exception, delay: float) -> bool:
        """False if the user paused or removed the chapter meanwhile."""
        until = time.monotonic() + delay
        while (left := until - time.monotonic()) > 0 and not self._stop_wanted:
            self._progress = {"status": f"{str(error).rstrip('.')}. Trying again in {round(left)} s"}
            await asyncio.sleep(min(left, IDLE_POLL_SECONDS))
        return not self._stop_wanted

    async def _revive_engine(self, key: str, firmly: bool) -> None:
        """Clear away a stuck engine server, so that the retry starts a fresh one.

        A server that hangs still has the port and the VRAM: launching another
        beside it would fail. One that still answers gets the benefit of the
        doubt once. A server the user started is left alone.
        """
        engine = self._app_state.engines.get(key)
        if engine is None or not engine.server.is_running():
            return
        if firmly or not await asyncio.to_thread(engine.server.is_healthy):
            logger.warning(f"Restarting the {engine.label} server")
            self._progress = {"status": f"Restarting the {engine.label} server"}
            await asyncio.to_thread(engine.server.stop)

    def _fail(self, item: QueueItem, error: Exception) -> None:
        if isinstance(error, (EngineError, JobBusy)):
            logger.error(f"Chapter '{item.title}' failed: {error}")
        else:
            logger.error(f"Chapter '{item.title}' failed: {error}", exc_info=error)
        with suppress(KeyError, OSError):
            self._books.update_chapter(item.book_id, item.chapter_id, error=str(error) or "Failed")
        self.report.failed.append([item.title, str(error) or "Failed"])
        self._failures += 1
        if self._failures >= MAX_FAILURES_IN_A_ROW and len(self.items) > 1:
            self.paused = True
            self.message = f"Paused after {self._failures} chapters in a row failed: {error}"

    async def _narrate(self, item: QueueItem) -> bool:
        """Generate a chapter and go over it. False if stopped but still wanted."""
        settings = GenerationSettings(**item.settings)
        # The chapter's own voice, as chosen by now rather than when it was queued. Looked
        # up once: a set edited meanwhile must not have the chapter narrated all over.
        chapter, _job = await asyncio.to_thread(self._look_up, item)
        speaker = self._books.speaker_for(chapter) if chapter else None
        if speaker:
            settings = settings.model_copy(update={"voice": speaker[0], "extra_voices": speaker[1]})
        while True:
            try:
                book = await asyncio.to_thread(self._books.load, item.book_id)
                chapter = book.chapter(item.chapter_id)
            except KeyError:
                return True         # deleted or merged away while it waited
            job = await asyncio.to_thread(self._books.job_for, chapter)
            narrated = _is_narrated(item, chapter, job, speaker)
            if item.polish_only and not narrated:
                raise SetupError("This chapter has no finished audio to go over")
            if narrated and (job.review is not None or not (settings.polish or item.polish_only)):
                logger.info(f"Chapter '{item.title}' finished")
                return True

            # What the audio was made with, not what the page is set to now.
            engine_key = (job.settings or {}).get("engine", ECHO_KEY) if narrated else settings.engine
            await self._wait_for_echo(engine_key)
            if narrated and not self._stop_wanted:
                await self._polish(job)
            elif not self._stop_wanted:
                await self._generate(item, book, chapter, job, settings)
            if self._stop_wanted:
                return not any(i is item for i in self.items)
            # Round again: it is done, was interrupted, or is ready to be gone over.

    async def _polish(self, job: Job) -> None:
        self._progress = {}
        async with aclosing(polish_job(self._app_state, job, lambda: self._stop_wanted)) as events:
            async for event in events:
                if event["type"] == "complete":
                    break
                self._progress = {
                    "status": event["message"], "polishing": True,
                    "done": event.get("done", 0), "total": event.get("total", 0),
                }

    async def _wait_for_echo(self, engine_key: str) -> None:
        """Let another Echo generation finish; starting ours would stop it."""
        if engine_key != ECHO_KEY:
            return
        while self._app_state.audio_generator.is_generating and not self._stop_wanted:
            self._progress = {"status": "Waiting for another generation to finish"}
            await asyncio.sleep(IDLE_POLL_SECONDS)

    async def _generate(
        self, item: QueueItem, book: Book, chapter: Chapter, job: Job | None,
        settings: GenerationSettings,
    ) -> None:
        if job is not None and not item.restart and can_continue(job, chapter, settings):
            events = continue_job(self._app_state, job)
        else:
            events = generate_text(
                self._app_state, chapter.text, settings,
                label=f"{book.title} · {chapter.title}", title=chapter.title,
            )
        engine = find_engine(self._app_state, settings.engine)
        generator = engine.generator if engine else self._app_state.audio_generator

        async with aclosing(events):
            async for event in events:
                kind = event["type"]
                if kind == "start":
                    self._generation = (generator, event["generation_id"])
                    self._books.update_chapter(
                        item.book_id, item.chapter_id, job_id=event["job_id"], error=None,
                        made_with=[settings.voice, settings.extra_voices],
                    )
                    if item.restart:
                        # From here on an interruption continues this batch.
                        item.restart = False
                        self._save()
                    self._progress = {
                        "done": event["start_index"], "total": event["chunks"],
                    }
                    if self._stop_wanted:
                        generator.request_stop(event["generation_id"])
                elif kind == "status" or (kind == "progress" and "done" not in event):
                    self._progress["status"] = event["message"]
                elif kind == "progress":
                    self._progress = {
                        "done": event["done"], "total": event["total"],
                        "eta_seconds": event["eta_seconds"],
                    }
        self._generation = None
