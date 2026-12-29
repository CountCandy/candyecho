"""Books: importing, editing, narrating through the queue, and exporting."""
import asyncio
import logging
import re
from pathlib import PurePath
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from ..book_store import Book, BookStore, Chapter
from ..chapter_queue import ChapterQueue, QueueItem
from ..chapters import (
    ChapterText,
    chapter_from_file,
    file_order,
    narrated_by_default,
    split_chapters,
)
from ..dependencies import get_books, get_exporter, get_queue
from ..engine_setup import find_engine
from ..remote_engines import EngineError
from ..schemas import (
    MAX_TEXT_CHARS,
    ChapterVoiceRequest,
    ExportRequest,
    MoveChapterRequest,
    NewBookRequest,
    QueueRequest,
    SplitChapterRequest,
    UpdateBookRequest,
    UpdateChapterRequest,
    VoiceSetRequest,
)
from ..storyteller_export import Exporter, collect
from ..text_extractor import extract_text_from_upload, read_epub
from .text import read_upload

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# What the page sees
# ---------------------------------------------------------------------------

def _describe_chapter(chapter: Chapter, books: BookStore, queue: ChapterQueue, book_id: str) -> dict:
    job = books.job_for(chapter)
    state = books.state_of(chapter, job)
    changed = None
    if state == "changed":
        changed = "voice" if job.source_text == chapter.text else "text"
    if queue.is_running(book_id, chapter.id):
        state = "running"
    elif any(item.key == (book_id, chapter.id) for item in queue.items):
        state = "queued"
    made = [c for c in job.chunks if c.done and c.seconds] if job else []
    return {
        "id": chapter.id,
        "title": chapter.title,
        "chars": len(chapter.text),
        "narrate": chapter.narrate,
        "state": state,
        # What about it is newer than its audio: "text", "voice", or null.
        "changed": changed,
        "error": chapter.error,
        # The choice made for this chapter; "voice" is what its audio has.
        "voice_choice": chapter.voice,
        "job_id": job.id if job else None,
        "voice": job.voice if job else None,
        "done": job.done_count if job else 0,
        "total": job.total if job else 0,
        "audio_duration": round(job.audio_duration, 1) if job else 0,
        # How much text took how long to narrate, for an estimate of the rest.
        "made_chars": sum(len(c.text) for c in made),
        "made_seconds": round(sum(c.seconds for c in made), 1),
        # Null until the quality pass has gone over the chapter.
        "review": job.summary()["review"] if job else None,
    }


def _file_name(title: str) -> str:
    """A title as a file name that Windows accepts too."""
    return " ".join(re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title).split()).strip(" .")[:120] or "Untitled"


def _describe(book: Book, books: BookStore, queue: ChapterQueue) -> dict:
    return {
        "id": book.id,
        "title": book.title,
        "author": book.author,
        "created_at": book.created_at,
        "chapters": [_describe_chapter(c, books, queue, book.id) for c in book.chapters],
    }


async def _reply(book: Book, books: BookStore, queue: ChapterQueue) -> dict:
    return await asyncio.to_thread(_describe, book, books, queue)


async def _load(books: BookStore, book_id: str) -> Book:
    try:
        return await asyncio.to_thread(books.load, book_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid book id")
    except KeyError:
        raise HTTPException(status_code=404, detail="Book not found")


async def _load_chapter(books: BookStore, book_id: str, chapter_id: str) -> tuple[Book, Chapter]:
    book = await _load(books, book_id)
    try:
        return book, book.chapter(chapter_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Chapter not found")


def _refuse_while_running(queue: ChapterQueue, book_id: str, *chapter_ids: str | None) -> None:
    if any(queue.is_running(book_id, chapter_id) for chapter_id in chapter_ids):
        raise HTTPException(
            status_code=409, detail="That chapter is being narrated right now. Pause the queue first."
        )


# ---------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------

def _parse_book(filename: str, data: bytes) -> dict:
    """What ``BookStore.create`` needs to know about an uploaded file."""
    name = PurePath(filename).stem or "Untitled"
    if filename.lower().endswith(".epub"):
        epub = read_epub(data)
        return {
            "title": epub.title or name,
            "author": epub.author,
            "parts": [
                ChapterText(title, text, narrated_by_default(title, text))
                for title, text in epub.chapters
            ],
            "language": epub.language,
            "cover": epub.cover,
        }
    return {
        "title": name, "author": "", "parts": split_chapters(extract_text_from_upload(filename, data)),
    }


@router.get("/books")
async def list_books(books: BookStore = Depends(get_books)):
    """Every book, newest first, without its chapters."""
    return {
        "books": [
            {"id": b.id, "title": b.title, "author": b.author, "chapters": len(b.chapters)}
            for b in await asyncio.to_thread(books.list)
        ]
    }


@router.post("/books")
async def create_book(
    body: NewBookRequest,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Make a book from pasted text, split at its chapter headings."""
    parts = await asyncio.to_thread(split_chapters, body.text)
    if not parts:
        raise HTTPException(status_code=422, detail="There is no text to make a book from")
    book = await asyncio.to_thread(
        books.create, body.title.strip() or "Untitled", body.author.strip(), parts
    )
    return await _reply(book, books, queue)


@router.post("/books/import")
async def import_book(
    file: UploadFile = File(...),
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Make a book from an .epub (by its table of contents) or a .txt (by its headings)."""
    data = await read_upload(file)
    try:
        parsed = await asyncio.to_thread(_parse_book, file.filename or "", data)
    except Exception as e:
        logger.error(f"Failed to import '{file.filename}': {e}")
        raise HTTPException(status_code=400, detail=f"Could not read file: {e}")
    if not parsed["parts"]:
        raise HTTPException(status_code=422, detail="No readable text found in the file")
    longest = max(len(p.text) for p in parsed["parts"])
    if longest > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"One chapter has {longest:,} characters; the limit is {MAX_TEXT_CHARS:,}.",
        )
    book = await asyncio.to_thread(lambda: books.create(**parsed))
    return await _reply(book, books, queue)


# More than any book has; a slip of the hand in the file picker might.
MAX_CHAPTER_FILES = 500


async def _read_chapter_files(files: list[UploadFile]) -> list[ChapterText]:
    """One chapter per .txt, in reading order whatever order they were picked in."""
    if len(files) > MAX_CHAPTER_FILES:
        raise HTTPException(status_code=413, detail=f"That is more than {MAX_CHAPTER_FILES} files")
    parts = []
    for file in sorted(files, key=lambda f: file_order(f.filename or "")):
        name = PurePath(file.filename or "").name
        if not name.lower().endswith(".txt"):
            raise HTTPException(
                status_code=400, detail=f"'{name}' is not a .txt file. An .epub is imported as a whole book."
            )
        try:
            text = await asyncio.to_thread(extract_text_from_upload, name, await read_upload(file))
        except HTTPException as e:
            raise HTTPException(status_code=e.status_code, detail=f"{name}: {e.detail}")
        if not text.strip():
            raise HTTPException(status_code=422, detail=f"'{name}' has no text in it")
        if len(text) > MAX_TEXT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"'{name}' has {len(text):,} characters; the limit is {MAX_TEXT_CHARS:,}.",
            )
        parts.append(chapter_from_file(name, text))
    return parts


@router.post("/books/import-chapters")
async def import_chapters(
    files: list[UploadFile] = File(...),
    title: str = Form("", max_length=300),
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Make a book from .txt files that each hold one chapter."""
    parts = await _read_chapter_files(files)
    book = await asyncio.to_thread(books.create, title.strip() or "Untitled", "", parts)
    return await _reply(book, books, queue)


@router.get("/books/{book_id}")
async def get_book(
    book_id: str, books: BookStore = Depends(get_books), queue: ChapterQueue = Depends(get_queue)
):
    """A book and where each of its chapters stands."""
    return await _reply(await _load(books, book_id), books, queue)


@router.patch("/books/{book_id}")
async def update_book(
    book_id: str,
    body: UpdateBookRequest,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    await _load(books, book_id)
    book = await asyncio.to_thread(books.update_book, book_id, **body.model_dump(exclude_none=True))
    return await _reply(book, books, queue)


@router.delete("/books/{book_id}")
async def delete_book(
    book_id: str,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
    exporter: Exporter = Depends(get_exporter),
):
    """Delete a book and its scripts. Finished audio stays in the saved batches."""
    await _load(books, book_id)
    _refuse_while_running(queue, book_id, None)
    if exporter.is_building(book_id):
        raise HTTPException(status_code=409, detail="This book is being exported right now")
    queue.remove(book_id)
    await asyncio.to_thread(books.delete, book_id)
    return {"status": "deleted", "book": book_id}


# ---------------------------------------------------------------------------
# Chapters
# ---------------------------------------------------------------------------

@router.post("/books/{book_id}/chapters")
async def add_chapters(
    book_id: str,
    files: list[UploadFile] = File(...),
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Add .txt files to the end of a book, each as a chapter."""
    await _load(books, book_id)
    parts = await _read_chapter_files(files)
    book = await asyncio.to_thread(books.add_chapters, book_id, parts)
    return await _reply(book, books, queue)


@router.get("/books/{book_id}/chapters/{chapter_id}")
async def get_chapter(book_id: str, chapter_id: str, books: BookStore = Depends(get_books)):
    """One chapter's script."""
    _, chapter = await _load_chapter(books, book_id, chapter_id)
    return {"id": chapter.id, "title": chapter.title, "text": chapter.text}


@router.patch("/books/{book_id}/chapters/{chapter_id}")
async def update_chapter(
    book_id: str,
    chapter_id: str,
    body: UpdateChapterRequest,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Rename a chapter, edit its script, or choose whether it is narrated."""
    await _load_chapter(books, book_id, chapter_id)
    changes = body.model_dump(exclude_none=True)
    if "text" in changes:
        _refuse_while_running(queue, book_id, chapter_id)
    book = await asyncio.to_thread(books.update_chapter, book_id, chapter_id, **changes)
    return await _reply(book, books, queue)


@router.get("/books/{book_id}/chapters/{chapter_id}/text")
async def download_chapter_text(book_id: str, chapter_id: str, books: BookStore = Depends(get_books)):
    """A chapter's script as a .txt file, numbered by its place in the book."""
    book, chapter = await _load_chapter(books, book_id, chapter_id)
    digits = max(2, len(str(len(book.chapters))))
    name = f"{book.index_of(chapter_id) + 1:0{digits}} - {_file_name(chapter.title)}.txt"
    return Response(
        chapter.text,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename*=utf-8''{quote(name)}", "Cache-Control": "no-store",
        },
    )


@router.post("/books/{book_id}/chapters/{chapter_id}/move")
async def move_chapter(
    book_id: str,
    chapter_id: str,
    body: MoveChapterRequest,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Move a chapter earlier or later. The queue keeps the order it was given."""
    await _load_chapter(books, book_id, chapter_id)
    book = await asyncio.to_thread(books.move_chapter, book_id, chapter_id, body.by)
    return await _reply(book, books, queue)


@router.delete("/books/{book_id}/chapters/{chapter_id}")
async def delete_chapter(
    book_id: str,
    chapter_id: str,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Take a chapter out of a book. Finished audio stays in the saved batches."""
    book, _ = await _load_chapter(books, book_id, chapter_id)
    _refuse_while_running(queue, book_id, chapter_id)
    if len(book.chapters) == 1:
        raise HTTPException(status_code=409, detail="A book needs a chapter. Delete the book instead.")
    queue.remove(book_id, chapter_id)
    book = await asyncio.to_thread(books.delete_chapter, book_id, chapter_id)
    return await _reply(book, books, queue)


@router.post("/books/{book_id}/chapters/{chapter_id}/split")
async def split_chapter(
    book_id: str,
    chapter_id: str,
    body: SplitChapterRequest,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Start a new chapter partway through this one."""
    await _load_chapter(books, book_id, chapter_id)
    _refuse_while_running(queue, book_id, chapter_id)
    book = await asyncio.to_thread(
        books.split_chapter, book_id, chapter_id, body.before.strip(), body.after.strip(), body.title
    )
    return await _reply(book, books, queue)


@router.post("/books/{book_id}/chapters/{chapter_id}/merge")
async def merge_chapter(
    book_id: str,
    chapter_id: str,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Join a chapter onto the end of the one before it."""
    book, _ = await _load_chapter(books, book_id, chapter_id)
    i = book.index_of(chapter_id)
    if i == 0:
        raise HTTPException(status_code=409, detail="There is no chapter before this one")
    _refuse_while_running(queue, book_id, chapter_id, book.chapters[i - 1].id)
    book = await asyncio.to_thread(books.merge_into_previous, book_id, chapter_id)
    queue.remove(book_id, chapter_id)
    return await _reply(book, books, queue)


# ---------------------------------------------------------------------------
# Who reads what
# ---------------------------------------------------------------------------

def _describe_sets(books: BookStore) -> dict:
    return {
        "voice_sets": [
            {"choice": s.choice, "name": s.name, "voice": s.voice, "extra_voices": s.extra_voices}
            for s in books.voice_sets.list()
        ]
    }


@router.post("/books/{book_id}/voices")
async def set_chapter_voices(
    book_id: str,
    body: ChapterVoiceRequest,
    request: Request,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Choose who reads some chapters. Queued ones are read by whoever is chosen by then."""
    for chapter_id in body.chapter_ids:
        await _load_chapter(books, book_id, chapter_id)
    known = body.voice in request.app.state.voice_manager.get_voice_names()
    if body.voice and not known and books.voice_sets.get(body.voice) is None:
        raise HTTPException(status_code=404, detail="That voice or voice set does not exist")
    _refuse_while_running(queue, book_id, *body.chapter_ids)
    book = await asyncio.to_thread(books.set_voice, book_id, body.chapter_ids, body.voice)
    return await _reply(book, books, queue)


@router.get("/voice-sets")
async def list_voice_sets(books: BookStore = Depends(get_books)):
    return _describe_sets(books)


@router.put("/voice-sets")
async def save_voice_set(
    body: VoiceSetRequest, request: Request, books: BookStore = Depends(get_books)
):
    """Save a voice and its extra clips under a name, replacing a set of that name."""
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Give the voice set a name")
    known = request.app.state.voice_manager.get_voice_names()
    for voice in (body.voice, *body.extra_voices):
        if voice not in known:
            raise HTTPException(status_code=404, detail=f"Voice '{voice}' not found")
    saved = await asyncio.to_thread(books.voice_sets.put, name, body.voice, body.extra_voices)
    return {"choice": saved.choice, **_describe_sets(books)}


@router.delete("/voice-sets/{choice}")
async def delete_voice_set(choice: str, books: BookStore = Depends(get_books)):
    """Delete a set, not its clips. Its chapters go back to the voice on the page."""
    await asyncio.to_thread(books.delete_voice_set, choice)
    return _describe_sets(books)


# ---------------------------------------------------------------------------
# Export for Storyteller
# ---------------------------------------------------------------------------

@router.post("/books/{book_id}/export")
async def start_export(
    book_id: str,
    body: ExportRequest,
    request: Request,
    books: BookStore = Depends(get_books),
    exporter: Exporter = Depends(get_exporter),
):
    """Start building an EPUB and an M4B to import into Storyteller together."""
    book = await _load(books, book_id)
    if exporter.is_building(book_id):
        raise HTTPException(status_code=409, detail="This book is already being exported")
    items, missing = await asyncio.to_thread(
        collect, book, books, request.app.state.job_manager, body.include_unnarrated
    )
    if missing and not body.partial:
        raise HTTPException(
            status_code=409,
            detail=f"{len(missing)} chapter(s) are not narrated yet, starting with '{missing[0].title}'",
        )
    if not any(item.job for item in items):
        raise HTTPException(status_code=409, detail="No chapter of this book is narrated yet")
    exporter.start(book, items, body.include_unnarrated)
    return await asyncio.to_thread(exporter.status, book)


@router.get("/books/{book_id}/export")
async def export_status(
    book_id: str, books: BookStore = Depends(get_books), exporter: Exporter = Depends(get_exporter)
):
    """How the export is going, and whether the last one still matches the book."""
    return await asyncio.to_thread(exporter.status, await _load(books, book_id))


@router.get("/books/{book_id}/export/{kind}")
async def download_export(
    book_id: str,
    kind: str,
    books: BookStore = Depends(get_books),
    exporter: Exporter = Depends(get_exporter),
):
    """The finished ``ebook`` or ``audiobook`` file."""
    book = await _load(books, book_id)
    path = exporter.file(book_id, kind) if kind in exporter.FILES else None
    if path is None:
        raise HTTPException(status_code=404, detail="Export this book first")
    # Both files share a name, which is how they stay together in a folder.
    name = _file_name(book.title)
    return FileResponse(
        path,
        media_type="application/epub+zip" if kind == "ebook" else "audio/mp4",
        filename=f"{name}{path.suffix}",
    )


# ---------------------------------------------------------------------------
# The queue
# ---------------------------------------------------------------------------

@router.get("/queue")
async def get_queue_state(queue: ChapterQueue = Depends(get_queue)):
    return queue.snapshot()


def _check_voices(chapters: list[Chapter], books: BookStore, request: Request) -> None:
    """Refuse chapters whose own voice is missing now, not hours into the night."""
    known = set(request.app.state.voice_manager.get_voice_names())
    for chapter in chapters:
        voice, extras = books.speaker_for(chapter) or ("", [])
        gone = [name for name in (voice, *extras) if name and name not in known]
        if gone:
            raise HTTPException(
                status_code=409,
                detail=f"'{chapter.title}' is to be read by '{gone[0]}', which is no longer in the voice library",
            )


def _to_polish(book: Book, books: BookStore, chapter_ids: list[str] | None) -> list[Chapter]:
    """Finished chapters to run the quality pass on.

    Asked for by name, a chapter that was gone over before is gone over again:
    everything still flagged gets new takes.
    """
    chosen = []
    for chapter in book.chapters:
        job = books.job_for(chapter)
        if job is None or not job.complete or books.job_manager.is_active(job.id):
            continue
        if chapter_ids is None:
            if job.review is None:
                chosen.append(chapter)
        elif chapter.id in chapter_ids:
            if job.review is not None:
                for index in job.flagged:
                    job.chunks[index].review = None
                job.review = None
                books.job_manager.save(job)
            chosen.append(chapter)
    return chosen


@router.post("/queue")
async def queue_chapters(
    body: QueueRequest,
    request: Request,
    books: BookStore = Depends(get_books),
    queue: ChapterQueue = Depends(get_queue),
):
    """Line chapters up to be narrated in order with the given voice and settings.

    Without ``chapter_ids``, every chapter marked for narration that has no
    finished, up-to-date audio. They run whether or not the page stays open.
    """
    book = await _load(books, body.book_id)
    settings = body.settings
    if settings.voice not in request.app.state.voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{settings.voice}' not found")
    try:
        find_engine(request.app.state, settings.engine)
    except EngineError as e:
        raise HTTPException(status_code=409, detail=str(e))

    if body.polish_only:
        chapters = await asyncio.to_thread(_to_polish, book, books, body.chapter_ids)
    elif body.chapter_ids is None:
        def needs_audio(chapter: Chapter) -> bool:
            return chapter.narrate and books.state_of(chapter, books.job_for(chapter)) != "done"

        chapters = await asyncio.to_thread(lambda: [c for c in book.chapters if needs_audio(c)])
    else:
        wanted = set(body.chapter_ids)
        chapters = [c for c in book.chapters if c.id in wanted]
    if not chapters:
        raise HTTPException(
            status_code=409,
            detail="No finished chapters to go over" if body.polish_only else "No chapters need narrating",
        )

    if not body.polish_only:
        _check_voices(chapters, books, request)
    items = [
        QueueItem(
            book.id, c.id, f"{book.title} · {c.title}", settings.model_dump(),
            restart=body.restart and not body.polish_only, polish_only=body.polish_only,
        )
        for c in chapters
    ]
    added = queue.add(items)
    return {"added": added, "queue": queue.snapshot()}


@router.post("/queue/pause")
async def pause_queue(queue: ChapterQueue = Depends(get_queue)):
    """Stop after the current chunk. The chapter continues from there later."""
    queue.pause()
    return queue.snapshot()


@router.post("/queue/resume")
async def resume_queue(queue: ChapterQueue = Depends(get_queue)):
    queue.resume()
    return queue.snapshot()


@router.delete("/queue/report")
async def dismiss_report(queue: ChapterQueue = Depends(get_queue)):
    """Clear the report of the last finished run."""
    queue.dismiss_report()
    return queue.snapshot()


@router.delete("/queue/{book_id}/{chapter_id}")
async def unqueue_chapter(book_id: str, chapter_id: str, queue: ChapterQueue = Depends(get_queue)):
    """Take one chapter off the queue, stopping it if it is running."""
    queue.remove(book_id, chapter_id)
    return queue.snapshot()
