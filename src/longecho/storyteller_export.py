"""Export a narrated book for Storyteller: a clean EPUB and a chaptered M4B.

Storyteller (storyteller-platform.gitlab.io) does not read transcripts. It takes
an ebook and an audiobook, listens to the audio, and matches it to the ebook's
sentences itself. So the text half of the export is an EPUB holding what was
narrated, without the performance directions and without the rewriting that is
only meant for the voice ("$5M" stays "$5M").

The audio is encoded by the ``ffmpeg`` command, which streams the chunks from
disk, so a book of any length uses little memory.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Callable

from .audio_output import concat_list
from .book_store import Book, BookStore, Chapter
from .chapters import split_heading
from .drama_markup import strip_directions
from .engines import ECHO_KEY
from .files import read_text, replace
from .job_manager import Job, JobManager
from .stay_awake import StayAwake
from .text_cleaner import clean_text, resolve_rules
from .text_normalizer import SOUND_TAGS

logger = logging.getLogger(__name__)

# Spoken-word mono needs no more than this.
AUDIO_BITRATE = "96k"
# A breath between chapters, so the next heading does not run into the last line.
CHAPTER_GAP_SECONDS = 1.0

# Cleaning that removes what was never part of the book. The other rules respell
# text for the voice, which a reader should not see.
_BOOK_RULES = frozenset({
    "typesetter_stamps", "proof_notices", "running_headers", "page_numbers", "reflow",
    "footnote_markers", "citations", "figures_tables", "formula_lines", "broken_compounds",
})
# A line at least this long was broken by its page width, not by its author.
_WRAPPED_LINE_CHARS = 45

_ECHO_EVENTS = re.compile(
    r"\((?:" + "|".join(sorted(map(re.escape, SOUND_TAGS))) + r")\)|\[S\d+\]", re.IGNORECASE
)
_XML_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


class ExportError(RuntimeError):
    """The export cannot be made, with a message for the user."""


@dataclass
class ExportChapter:
    chapter: Chapter
    job: Job | None = None                          # None: in the ebook only
    chunks: list[tuple[Path, float]] = field(default_factory=list)   # (file, seconds)

    @property
    def seconds(self) -> float:
        return sum(seconds for _, seconds in self.chunks)


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def reading_text(
    text: str, title: str, engine: str = ECHO_KEY, cleaning: dict | None = None
) -> tuple[list[str], list[str]]:
    """(heading lines, paragraphs) of a chapter as a reader should see them.

    A paragraph may contain line breaks its author meant, as in verse.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = strip_directions(text, brackets=engine != ECHO_KEY)
    if engine == ECHO_KEY:
        text = _ECHO_EVENTS.sub(" ", text)
    text = re.sub(r"[^\S\n]+", " ", _XML_ILLEGAL.sub("", text))
    text = re.sub(r" ([.,!?;:])", r"\1", re.sub(r" ?\n ?", "\n", text))
    heading, body = split_heading(text, title)

    if cleaning and cleaning.get("enabled", True):
        wanted = resolve_rules(cleaning.get("preset"), cleaning.get("rules")) & _BOOK_RULES
        body = clean_text(body, "off", dict.fromkeys(wanted, True)).text

    paragraphs = []
    for block in re.split(r"\n\s*\n", body):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not any(re.search(r"\w|[*#~-]", ln) for ln in lines):
            continue        # only punctuation left behind by a removed direction
        joined = lines[0]
        for previous, line in zip(lines, lines[1:]):
            joined += (" " if len(previous) >= _WRAPPED_LINE_CHARS else "\n") + line
        paragraphs.append(joined)
    return heading, paragraphs


# ---------------------------------------------------------------------------
# EPUB
# ---------------------------------------------------------------------------

_PAGE = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" \
xml:lang="{language}" lang="{language}">
<head>
<title>{title}</title>
<link rel="stylesheet" type="text/css" href="{css}"/>
</head>
<body{type}>
{body}
</body>
</html>
"""
_CSS = """body { margin: 1em; line-height: 1.5; }
h1 { font-size: 1.5em; margin: 2em 0 1em; text-align: center; }
h1 .sub { display: block; font-size: 0.8em; font-weight: normal; }
p { margin: 0; text-indent: 1.5em; }
h1 + p { text-indent: 0; }
"""


def _semantic_type(item: ExportChapter, before_story: bool) -> str:
    """The epub:type Storyteller goes by to decide what to look for in the audio."""
    if item.job is None:
        return "frontmatter" if before_story else "backmatter"
    match = re.match(r"part|volume|prologue|epilogue|conclusion", item.chapter.title, re.IGNORECASE)
    return f"bodymatter {match.group(0).lower() if match else 'chapter'}"


def write_epub(path: Path, book: Book, items: list[ExportChapter], cover: Path | None = None) -> None:
    cleaning = next((i.job.settings.get("cleaning") for i in items if i.job), None)
    language = escape(book.language, quote=True)
    pages: list[tuple[str, str, str]] = []      # (file name, title, xhtml)
    before_story = True
    for n, item in enumerate(items, 1):
        chapter, settings = item.chapter, item.job.settings if item.job else {}
        before_story = before_story and item.job is None
        heading, paragraphs = reading_text(
            chapter.text, chapter.title,
            settings.get("engine", ECHO_KEY),
            settings.get("cleaning") if item.job else cleaning,
        )
        first, *rest = heading or [chapter.title]
        body = [f"<h1>{escape(first)}" + "".join(
            f' <span class="sub">{escape(line)}</span>' for line in rest) + "</h1>"]
        body += [f"<p>{escape(p).replace(chr(10), '<br/>')}</p>" for p in paragraphs]
        pages.append((
            f"chapter-{n:03d}.xhtml", chapter.title,
            _PAGE.format(
                language=language, title=escape(chapter.title), css="style.css",
                type=f' epub:type="{_semantic_type(item, before_story)}"', body="\n".join(body),
            ),
        ))

    toc = "\n".join(f'<li><a href="{name}">{escape(title)}</a></li>' for name, title, _ in pages)
    nav = _PAGE.format(
        language=language, title="Contents", css="style.css", type="",
        body=f'<nav epub:type="toc" id="toc"><h1>Contents</h1><ol>\n{toc}\n</ol></nav>',
    )
    manifest = [
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '<item id="css" href="style.css" media-type="text/css"/>',
    ]
    if cover:
        kind = "image/png" if cover.suffix == ".png" else "image/jpeg"
        manifest.append(
            f'<item id="cover" href="{cover.name}" media-type="{kind}" properties="cover-image"/>'
        )
    manifest += [
        f'<item id="c{i}" href="{name}" media-type="application/xhtml+xml"/>'
        for i, (name, _, _) in enumerate(pages)
    ]
    creator = f"<dc:creator>{escape(book.author)}</dc:creator>" if book.author else ""
    package = f"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id" xml:lang="{language}">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="id">urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, "candyecho:" + book.id)}</dc:identifier>
<dc:title>{escape(book.title)}</dc:title>
{creator}
<dc:language>{language}</dc:language>
<meta property="dcterms:modified">{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}</meta>
</metadata>
<manifest>
{chr(10).join(manifest)}
</manifest>
<spine>
{chr(10).join(f'<itemref idref="c{i}"/>' for i in range(len(pages)))}
</spine>
</package>
"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        # First and uncompressed, as the EPUB format requires.
        z.writestr("mimetype", "application/epub+zip", zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", """<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>
""")
        z.writestr("OEBPS/content.opf", package)
        z.writestr("OEBPS/nav.xhtml", nav)
        z.writestr("OEBPS/style.css", _CSS)
        for name, _, page in pages:
            z.writestr(f"OEBPS/{name}", page)
        if cover:
            z.write(cover, f"OEBPS/{cover.name}", zipfile.ZIP_STORED)


# ---------------------------------------------------------------------------
# M4B
# ---------------------------------------------------------------------------

def _write_silence(path: Path, like: Path, seconds: float) -> None:
    with wave.open(str(like), "rb") as source:
        params = source.getparams()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(params.nchannels)
        out.setsampwidth(params.sampwidth)
        out.setframerate(params.framerate)
        out.writeframes(bytes(int(params.framerate * seconds) * params.nchannels * params.sampwidth))


def _chapter_metadata(book: Book, items: list[ExportChapter]) -> str:
    def value(text: str) -> str:
        return re.sub(r"([=;#\\\n])", r"\\\1", text)

    lines = [
        ";FFMETADATA1",
        f"title={value(book.title)}",
        f"album={value(book.title)}",
        "genre=Audiobook",
        "media_type=2",         # what players file under audiobooks
    ]
    if book.author:
        lines += [f"artist={value(book.author)}", f"album_artist={value(book.author)}"]
    clock = 0.0
    for item in items:
        end = clock + item.seconds + CHAPTER_GAP_SECONDS
        lines += [
            "[CHAPTER]", "TIMEBASE=1/1000",
            f"START={round(clock * 1000)}", f"END={round(end * 1000)}",
            f"title={value(item.chapter.title)}",
        ]
        clock = end
    return "\n".join(lines) + "\n"


def write_m4b(
    path: Path,
    book: Book,
    items: list[ExportChapter],
    cover: Path | None = None,
    on_progress: Callable[[float], None] = lambda fraction: None,
    on_start: Callable[[subprocess.Popen], None] = lambda process: None,
) -> None:
    """Join the narrated chapters into one audiobook with a marker per chapter."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ExportError("Making an audiobook needs the ffmpeg command on your PATH. See the README.")
    total = sum(item.seconds + CHAPTER_GAP_SECONDS for item in items)

    with tempfile.TemporaryDirectory() as tmp:
        silence = Path(tmp) / "gap.wav"
        _write_silence(silence, items[0].chunks[0][0], CHAPTER_GAP_SECONDS)
        files = [f for item in items for f in (*(p for p, _ in item.chunks), silence)]
        listing, metadata = Path(tmp) / "files.txt", Path(tmp) / "chapters.txt"
        listing.write_text(concat_list(files), encoding="utf-8")
        metadata.write_text(_chapter_metadata(book, items), encoding="utf-8")

        command = [
            ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-progress", "pipe:1",
            "-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(metadata),
        ]
        if cover:
            command += ["-i", str(cover), "-map", "2:v", "-c:v", "copy", "-disposition:v", "attached_pic"]
        command += [
            "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1",
            "-c:a", "aac", "-aac_coder", "fast", "-b:a", AUDIO_BITRATE, "-ac", "1",
            "-movflags", "+faststart", "-f", "ipod", str(path),
        ]
        # Errors go to a file: an unread pipe could fill up and stall FFmpeg.
        with open(Path(tmp) / "errors.txt", "w+", encoding="utf-8", errors="replace") as errors:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=errors, text=True, errors="replace"
            )
            on_start(process)
            for line in process.stdout:
                key, _, reached = line.strip().partition("=")
                if key == "out_time_us" and reached.isdigit():
                    on_progress(min(1.0, int(reached) / 1e6 / total))
            if process.wait() != 0:
                errors.seek(0)
                detail = errors.read().strip()[-400:]
                raise ExportError(f"FFmpeg could not make the audiobook: {detail or 'it was stopped'}")


# ---------------------------------------------------------------------------
# Collecting and running
# ---------------------------------------------------------------------------

def collect(
    book: Book, books: BookStore, job_manager: JobManager, include_unnarrated: bool
) -> tuple[list[ExportChapter], list[Chapter]]:
    """(what goes into the export, narrated chapters whose audio is not finished)."""
    items, missing = [], []
    for chapter in book.chapters:
        if not chapter.narrate:
            if include_unnarrated:
                items.append(ExportChapter(chapter))
            continue
        job = books.job_for(chapter)
        chunks = [] if job is None else [
            (job_manager.chunk_path(job.id, c.index), c.duration or 0.0) for c in job.chunks
        ]
        if job is None or not job.complete or not all(p.exists() for p, _ in chunks):
            missing.append(chapter)
        else:
            items.append(ExportChapter(chapter, job, chunks))
    return items, missing


def fingerprint(book: Book, items: list[ExportChapter]) -> str:
    """Changes whenever a new export would differ from the last one."""
    state = [book.title, book.author, book.language, book.cover, [
        [i.chapter.title, i.chapter.text, i.job and [i.job.id, [(c.seed, c.duration) for c in i.job.chunks]]]
        for i in items
    ]]
    return hashlib.sha256(json.dumps(state).encode("utf-8")).hexdigest()


@dataclass
class _Build:
    task: asyncio.Task | None = None
    progress: float = 0.0
    process: subprocess.Popen | None = None
    error: str | None = None

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()


class Exporter:
    """Builds exports in the background and remembers the last one of each book."""

    FILES = {"ebook": "book.epub", "audiobook": "book.m4b"}

    def __init__(self, books: BookStore, job_manager: JobManager, awake: StayAwake):
        self._books = books
        self._awake = awake
        self._job_manager = job_manager
        self._builds: dict[str, _Build] = {}
        self._closing = threading.Event()

    def is_building(self, book_id: str) -> bool:
        build = self._builds.get(book_id)
        return build is not None and build.running

    def file(self, book_id: str, kind: str) -> Path | None:
        path = self._books.folder(book_id) / "export" / self.FILES[kind]
        return path if path.exists() else None

    def start(self, book: Book, items: list[ExportChapter], include_unnarrated: bool) -> None:
        build = self._builds[book.id] = _Build()
        build.task = asyncio.create_task(self._run(build, book, items, include_unnarrated))

    async def _run(
        self, build: _Build, book: Book, items: list[ExportChapter], include_unnarrated: bool
    ) -> None:
        try:
            with self._awake.because(f"export {book.id}"):
                await asyncio.to_thread(self._make, build, book, items, include_unnarrated)
            logger.info(f"Exported '{book.title}' ({len(items)} chapters)")
        except Exception as e:
            logger.error(f"Export of '{book.title}' failed: {e}", exc_info=not isinstance(e, ExportError))
            build.error = str(e) or "The export failed"

    def _make(
        self, build: _Build, book: Book, items: list[ExportChapter], include_unnarrated: bool
    ) -> None:
        folder = self._books.folder(book.id) / "export"
        work = self._books.folder(book.id) / "export.new"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        try:
            cover = self._books.cover_path(book)
            narrated = [i for i in items if i.job]
            write_epub(work / self.FILES["ebook"], book, items, cover)

            def started(process: subprocess.Popen) -> None:
                build.process = process
                if self._closing.is_set():
                    process.kill()

            def progressed(fraction: float) -> None:
                build.progress = fraction

            write_m4b(work / self.FILES["audiobook"], book, narrated, cover, progressed, started)
            (work / "info.json").write_text(json.dumps({
                "created_at": time.time(),
                "chapters": len(narrated),
                "seconds": round(sum(i.seconds + CHAPTER_GAP_SECONDS for i in narrated), 1),
                "include_unnarrated": include_unnarrated,
                "fingerprint": fingerprint(book, items),
            }), encoding="utf-8")
            # Only a finished export replaces the one before it.
            shutil.rmtree(folder, ignore_errors=True)
            replace(work, folder)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def status(self, book: Book) -> dict:
        """none, building, ready or failed, with details of the last finished export."""
        build = self._builds.get(book.id)
        info = None
        with suppress(OSError, ValueError):
            info = json.loads(read_text(self._books.folder(book.id) / "export" / "info.json"))
        result = {"state": "ready" if info else "none", "progress": 0.0, "error": None, "export": None}
        if info:
            items, _ = collect(book, self._books, self._job_manager, info["include_unnarrated"])
            result["export"] = {
                "created_at": info["created_at"],
                "chapters": info["chapters"],
                "seconds": info["seconds"],
                "outdated": info["fingerprint"] != fingerprint(book, items),
            }
        if build is not None and build.running:
            result.update(state="building", progress=round(build.progress, 3))
        elif build is not None and build.error:
            result.update(state="failed", error=build.error)
        return result

    async def close(self) -> None:
        self._closing.set()
        for build in self._builds.values():
            if build.running and build.process is not None:
                build.process.kill()
        await asyncio.gather(*(b.task for b in self._builds.values() if b.task), return_exceptions=True)
