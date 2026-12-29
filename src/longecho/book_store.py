"""Books on disk: chapters of text, each linked to the batch that narrates it.

``books/<id>/book.json`` holds the title, the chapters and their scripts. Audio
is not stored here. Each chapter points at a saved batch (``job_manager``), which
is what makes resuming, redoing a chunk and downloading work the same for a
chapter as for anything else.

Standard library only.
"""
from __future__ import annotations

import json
import logging
import re
import secrets
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .chapters import ChapterText
from .files import read_text, write_atomic
from .job_manager import STATUS_FAILED, Job, JobManager
from .voice_sets import VoiceSets, renamed

logger = logging.getLogger(__name__)

__all__ = ["Book", "BookStore", "Chapter", "chapter_state"]

_BOOK_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


@dataclass
class Chapter:
    id: str
    title: str
    # The script, including any Drama 3 directions.
    text: str
    # False for pages that belong to the book but should not be read aloud.
    narrate: bool = True
    # The batch holding this chapter's audio, once there is one.
    job_id: str | None = None
    error: str | None = None
    # Who reads it: see voice_sets. Empty for the voice chosen on the page.
    voice: str = ""
    # [voice, extra clips] its audio was started with. Kept here and not only in the
    # batch, so that renaming a voice does not look like choosing another.
    made_with: list | None = None


@dataclass
class Book:
    id: str
    title: str
    author: str = ""
    created_at: float = 0.0
    language: str = "en"
    cover: str | None = None        # file name in the book's folder
    chapters: list[Chapter] = field(default_factory=list)

    def index_of(self, chapter_id: str) -> int:
        for i, chapter in enumerate(self.chapters):
            if chapter.id == chapter_id:
                return i
        raise KeyError(chapter_id)

    def chapter(self, chapter_id: str) -> Chapter:
        return self.chapters[self.index_of(chapter_id)]


# A voice and the extra clips that go with it.
Speaker = tuple[str, list[str]]


def speaks_as(chapter: Chapter, job: Job, speaker: Speaker) -> bool:
    """Whether a chapter's audio is in this voice."""
    settings = job.settings or {}
    voice, extras = chapter.made_with or (job.voice, settings.get("extra_voices") or [])
    # Echo clones from one clip, so there the others make no difference.
    return voice == speaker[0] and (settings.get("engine", "echo") == "echo" or extras == speaker[1])


def chapter_state(chapter: Chapter, job: Job | None, speaker: Speaker | None = None) -> str:
    """Where a chapter stands: new, partial, failed, done or changed.

    ``changed`` means that its finished audio is of an older script, or in another
    voice than ``speaker``, the one chosen for this chapter if there is one.
    """
    if job is None:
        return "failed" if chapter.error else "new"
    if job.complete:
        current = job.source_text == chapter.text and (speaker is None or speaks_as(chapter, job, speaker))
        return "done" if current else "changed"
    if chapter.error or job.status == STATUS_FAILED:
        return "failed"
    return "partial"


def _new_chapter(part: ChapterText) -> Chapter:
    return Chapter(secrets.token_hex(4), part.title, part.text, part.narrate)


class BookStore:
    """Every change goes through ``edit``, which holds the lock across the write."""

    def __init__(self, root: Path | str, job_manager: JobManager):
        self.root = Path(root)
        self.job_manager = job_manager
        self.voice_sets = VoiceSets(self.root / "voice-sets.json")
        self._lock = threading.RLock()

    def _path(self, book_id: str) -> Path:
        if not _BOOK_ID_RE.match(book_id or ""):
            raise ValueError(f"Invalid book id: {book_id!r}")
        return self.root / book_id / "book.json"

    def folder(self, book_id: str) -> Path:
        return self._path(book_id).parent

    def cover_path(self, book: Book) -> Path | None:
        path = self.folder(book.id) / book.cover if book.cover else None
        return path if path is not None and path.exists() else None

    def create(
        self,
        title: str,
        author: str,
        parts: Iterable[ChapterText],
        language: str = "en",
        cover: tuple[str, bytes] | None = None,     # (".jpg" or ".png", data)
    ) -> Book:
        book = Book(
            id=f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}",
            title=title,
            author=author,
            created_at=time.time(),
            language=language,
            cover=f"cover{cover[0]}" if cover else None,
            chapters=[_new_chapter(p) for p in parts],
        )
        self._save(book)
        if cover:
            (self.folder(book.id) / book.cover).write_bytes(cover[1])
        logger.info(f"Book '{title}' created with {len(book.chapters)} chapter(s)")
        return book

    def _save(self, book: Book) -> None:
        with self._lock:
            write_atomic(self._path(book.id), json.dumps(asdict(book), indent=1))

    def load(self, book_id: str) -> Book:
        """Raises KeyError if there is no such book, ValueError for a bad id."""
        path = self._path(book_id)
        try:
            data = json.loads(read_text(path))
        except FileNotFoundError:
            raise KeyError(book_id) from None
        data["chapters"] = [Chapter(**c) for c in data["chapters"]]
        return Book(**data)

    def list(self) -> list[Book]:
        books = []
        for path in self.root.glob("*/book.json"):
            try:
                books.append(self.load(path.parent.name))
            except (KeyError, ValueError, TypeError, OSError) as e:
                logger.error(f"Could not read book {path}: {e}")
        return sorted(books, key=lambda b: b.created_at, reverse=True)

    def delete(self, book_id: str) -> None:
        """Remove a book. Its audio stays in the saved batches."""
        with self._lock:
            path = self._path(book_id)
            if not path.exists():
                raise KeyError(book_id)
            shutil.rmtree(path.parent)

    # --- edits -----------------------------------------------------------

    def update_book(self, book_id: str, **changes) -> Book:
        with self._lock:
            book = self.load(book_id)
            for name, value in changes.items():
                setattr(book, name, value)
            self._save(book)
            return book

    def update_chapter(self, book_id: str, chapter_id: str, **changes) -> Book:
        with self._lock:
            book = self.load(book_id)
            chapter = book.chapter(chapter_id)
            for name, value in changes.items():
                setattr(chapter, name, value)
            self._save(book)
            return book

    def split_chapter(
        self, book_id: str, chapter_id: str, before: str, after: str, title: str
    ) -> Book:
        """Keep ``before`` in the chapter and start a new one with ``after``."""
        with self._lock:
            book = self.load(book_id)
            i = book.index_of(chapter_id)
            book.chapters[i].text = before
            second = _new_chapter(ChapterText(title, after, book.chapters[i].narrate))
            second.voice = book.chapters[i].voice
            book.chapters.insert(i + 1, second)
            self._save(book)
            return book

    def add_chapters(self, book_id: str, parts: Iterable[ChapterText]) -> Book:
        """Append chapters to the end of a book."""
        with self._lock:
            book = self.load(book_id)
            book.chapters.extend(_new_chapter(p) for p in parts)
            self._save(book)
            return book

    def move_chapter(self, book_id: str, chapter_id: str, by: int) -> Book:
        """Move a chapter ``by`` places, stopping at either end of the book."""
        with self._lock:
            book = self.load(book_id)
            i = book.index_of(chapter_id)
            chapter = book.chapters.pop(i)
            book.chapters.insert(max(0, i + by), chapter)
            self._save(book)
            return book

    def delete_chapter(self, book_id: str, chapter_id: str) -> Book:
        """Take a chapter out. Its audio stays in the saved batches."""
        with self._lock:
            book = self.load(book_id)
            book.chapters.pop(book.index_of(chapter_id))
            self._save(book)
            return book

    def merge_into_previous(self, book_id: str, chapter_id: str) -> Book:
        """Append a chapter to the one before it. Raises ValueError for the first."""
        with self._lock:
            book = self.load(book_id)
            i = book.index_of(chapter_id)
            if i == 0:
                raise ValueError("The first chapter has nothing before it to merge into")
            previous, chapter = book.chapters[i - 1], book.chapters.pop(i)
            previous.text = f"{previous.text}\n\n{chapter.text}"
            previous.narrate = previous.narrate or chapter.narrate
            self._save(book)
            return book

    # --- who reads what --------------------------------------------------

    def speaker_for(self, chapter: Chapter) -> Speaker | None:
        """The voice chosen for a chapter, or None for the one on the page."""
        if not chapter.voice:
            return None
        if found := self.voice_sets.get(chapter.voice):
            return found.voice, list(found.extra_voices)
        return None if chapter.voice.startswith("set:") else (chapter.voice, [])

    def set_voice(self, book_id: str, chapter_ids: Iterable[str], choice: str) -> Book:
        with self._lock:
            book = self.load(book_id)
            for chapter_id in chapter_ids:
                book.chapter(chapter_id).voice = choice
            self._save(book)
            return book

    def _edit_all(self, change: Callable[[Chapter], bool]) -> None:
        """Apply a change to every chapter of every book; ``change`` says if it did."""
        with self._lock:
            for book in self.list():
                if any([change(chapter) for chapter in book.chapters]):
                    self._save(book)

    def delete_voice_set(self, choice: str) -> None:
        """Delete a set. Chapters that use it go back to the voice on the page."""
        def forget(chapter: Chapter) -> bool:
            used = chapter.voice == choice
            chapter.voice = "" if used else chapter.voice
            return used

        self._edit_all(forget)
        self.voice_sets.delete(choice)

    def rename_voice(self, old: str, new: str) -> None:
        """Follow a renamed voice, in every book and set that uses it."""
        def follow(chapter: Chapter) -> bool:
            before = chapter.voice, chapter.made_with
            if chapter.voice == old:
                chapter.voice = new
            if chapter.made_with:
                voice, extras = chapter.made_with
                chapter.made_with = [new if voice == old else voice, renamed(extras, old, new)]
            return before != (chapter.voice, chapter.made_with)

        self.voice_sets.rename_voice(old, new)
        self._edit_all(follow)

    # --- progress --------------------------------------------------------

    def state_of(self, chapter: Chapter, job: Job | None) -> str:
        return chapter_state(chapter, job, self.speaker_for(chapter))

    def job_for(self, chapter: Chapter) -> Job | None:
        """The chapter's batch, or None if it has none or it was deleted."""
        if not chapter.job_id:
            return None
        try:
            return self.job_manager.load(chapter.job_id)
        except ValueError:
            return None
