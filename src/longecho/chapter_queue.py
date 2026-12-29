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
import os
from contextlib import aclosing, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .book_store import Book, BookStore, Chapter, chapter_state
from .engine_setup import find_engine
from .engines import ECHO_KEY
from .generation import continue_job, generate_text
from .job_manager import Job, JobBusy
from .remote_engines import EngineError
from .schemas import GenerationSettings

logger = logging.getLogger(__name__)

# One bad chapter is skipped; several in a row mean something is broken, such as
# an engine that will not start, and going on would only fail the whole book.
MAX_FAILURES_IN_A_ROW = 2
IDLE_POLL_SECONDS = 0.5


@dataclass
class QueueItem:
    book_id: str
    chapter_id: str
    title: str                      # "Book · Chapter", for display
    settings: dict = field(default_factory=dict)
    # Make new audio even if some or all of the chapter is already narrated.
    restart: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.book_id, self.chapter_id


def can_continue(job: Job | None, chapter: Chapter, settings: GenerationSettings) -> bool:
    """Whether a chapter's unfinished batch still matches what is being asked for."""
    return (
        job is not None
        and not job.complete
        and job.source_text == chapter.text
        and job.voice == settings.voice
        and (job.settings or {}).get("engine", ECHO_KEY) == settings.engine
    )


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
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._load()

    # --- persistence -----------------------------------------------------

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self.items = [QueueItem(**item) for item in data["items"]]
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.error(f"Could not read the chapter queue: {e}")
            return
        if self.items:
            self.paused = True
            self.message = "CandyEcho was restarted. Press Continue to carry on."

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"items": [asdict(i) for i in self.items]}), encoding="utf-8")
        os.replace(tmp, self._path)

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
        }

    # --- the worker ------------------------------------------------------

    async def _run(self) -> None:
        while True:
            if self.paused or not self.items:
                self._wake.clear()
                await self._wake.wait()
                continue
            item = self.items[0]
            self.current, self._stop_wanted, self._progress = item, False, {}
            try:
                finished = await self._narrate(item)
                self._failures = 0
            except Exception as e:
                finished = True
                self._fail(item, e)
            finally:
                self.current, self._generation = None, None
            if finished:
                self.items = [i for i in self.items if i is not item]
                self._save()

    def _fail(self, item: QueueItem, error: Exception) -> None:
        if isinstance(error, (EngineError, JobBusy)):
            logger.error(f"Chapter '{item.title}' failed: {error}")
        else:
            logger.error(f"Chapter '{item.title}' failed: {error}", exc_info=error)
        with suppress(KeyError, OSError):
            self._books.update_chapter(item.book_id, item.chapter_id, error=str(error) or "Failed")
        self._failures += 1
        if self._failures >= MAX_FAILURES_IN_A_ROW and len(self.items) > 1:
            self.paused = True
            self.message = f"Paused after {self._failures} chapters in a row failed: {error}"

    async def _narrate(self, item: QueueItem) -> bool:
        """Generate one chapter. False if it was stopped but is still wanted."""
        settings = GenerationSettings(**item.settings)
        while True:
            try:
                book = await asyncio.to_thread(self._books.load, item.book_id)
                chapter = book.chapter(item.chapter_id)
            except KeyError:
                return True         # deleted or merged away while it waited
            job = await asyncio.to_thread(self._books.job_for, chapter)
            if not item.restart and chapter_state(chapter, job) == "done":
                return True

            await self._wait_for_echo(settings)
            if not self._stop_wanted:
                await self._generate(item, book, chapter, job, settings)
                job = await asyncio.to_thread(
                    self._books.job_for, self._books.load(item.book_id).chapter(item.chapter_id)
                )
                if job is not None and job.complete:
                    logger.info(f"Chapter '{item.title}' finished")
                    return True
            if self._stop_wanted:
                return not any(i is item for i in self.items)
            logger.info(f"Chapter '{item.title}' was interrupted; carrying on")

    async def _wait_for_echo(self, settings: GenerationSettings) -> None:
        """Let another Echo generation finish; starting ours would stop it."""
        if settings.engine != ECHO_KEY:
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
                        item.book_id, item.chapter_id, job_id=event["job_id"], error=None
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
