"""The Storyteller export: a clean EPUB and a chaptered M4B."""
import io
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import pytest

from longecho.storyteller_export import reading_text
from longecho.text_extractor import read_epub
from .test_books import enqueue, idle, new_book, states, wait_until
from .test_books import echo, http  # noqa: F401  (fixtures)
from .test_chapters import make_epub

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg command not installed")
TEXTBOOK = {"enabled": True, "preset": "textbook", "rules": {}, "substitutions": {}}


@pytest.mark.parametrize("script,paragraphs", [
    ("[warm, tired] He said <soft>nothing</soft>. [sigh]", ["He said nothing."]),
    ("[calm]\n\nHello [pause], you.\n\n[sigh].\n\nBye.", ["Hello, you.", "Bye."]),
    ("<|speaker:0|>Hi. <|speaker:12|> Yes.", ["Hi. Yes."]),
    # The author's own writing, not the voice's.
    ("It cost $5M on Main St. — “really”, J.R.R.?", ["It cost $5M on Main St. — “really”, J.R.R.?"]),
    ("First\r\n\r\nSecond", ["First", "Second"]),
])
def test_directions_are_removed_and_writing_is_kept(script, paragraphs):
    assert reading_text(script, "Chapter 1", "drama3", TEXTBOOK) == ([], paragraphs)


def test_echo_reads_brackets_but_not_events():
    script = "He [John] left. (sighs) [S2] It rained (see page four)."
    assert reading_text(script, "X", "echo")[1] == ["He [John] left. It rained (see page four)."]


def test_heading_is_separate_and_survives_cleaning():
    heading, body = reading_text("Chapter 2\n\n[quiet] Night 2\n\nRain.\n\n37\n\nMore.", "Chapter 2: Night 2", "drama3", TEXTBOOK)
    assert heading == ["Chapter 2", "Night 2"]
    assert body == ["Rain.", "More."]           # the page number is gone


def test_verse_keeps_its_lines_and_wrapped_prose_does_not():
    verse = "Roses are red,\nViolets are blue"
    prose = "The committee met on the third of March in the\nGreat Hall, as it always had."
    assert reading_text(f"{verse}\n\n{prose}", "X")[1] == [verse, prose.replace("\n", " ")]


def test_epub_import_keeps_language_and_cover():
    data = make_epub({"a.xhtml": "<p>Text.</p>"})
    buffer = io.BytesIO(data)
    with zipfile.ZipFile(buffer) as z:
        files = {n: z.read(n) for n in z.namelist()}
    opf = files["OEBPS/book.opf"].decode()
    opf = opf.replace("<dc:creator>", '<dc:language>fr-CA</dc:language><meta name="cover" content="img"/><dc:creator>')
    opf = opf.replace("<manifest>", '<manifest><item id="img" href="c.jpg" media-type="image/jpeg"/>')
    files.update({"OEBPS/book.opf": opf.encode(), "OEBPS/c.jpg": b"\xff\xd8jpeg"})
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    book = read_epub(out.getvalue())
    assert (book.language, book.cover) == ("fr-CA", (".jpg", b"\xff\xd8jpeg"))


# --- through the API -------------------------------------------------------

def export(http, book, **options):
    return http.post(f"/books/{book['id']}/export", json=options)


def exported(http, book):
    url = f"/books/{book['id']}/export"
    wait_until(lambda: http.get(url).json()["state"] != "building", timeout=20)
    return http.get(url).json()


@needs_ffmpeg
def test_export_makes_a_matching_pair(http, tmp_path):  # noqa: F811
    text = "Chapter 1\n\n[calm] Cats & <soft>dogs</soft> < birds.\n\nChapter 2: A \"B\"; C=D\n\nThe end."
    book = new_book(http, text)
    skipped = http.post(f"/books/{book['id']}/chapters/{book['chapters'][1]['id']}/split",
                        json={"before": "Chapter 2: A \"B\"; C=D\n\nThe end.", "after": "Notes.", "title": "Notes"}).json()
    http.patch(f"/books/{book['id']}/chapters/{skipped['chapters'][2]['id']}", json={"narrate": False})
    http.patch(f"/books/{book['id']}", json={"title": "Tale: 1/2", "author": "Ö. & Co"})

    assert export(http, book).status_code == 409           # nothing narrated yet
    enqueue(http, book)
    wait_until(lambda: idle(http))
    assert export(http, book, include_unnarrated=True).status_code == 200
    status = exported(http, book)
    assert status["state"] == "ready", status
    assert status["export"]["chapters"] == 2 and not status["export"]["outdated"]

    ebook = http.get(f"/books/{book['id']}/export/ebook")
    assert "Tale%201%202.epub" in ebook.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(ebook.content)) as z:
        first = z.infolist()[0]
        assert (first.filename, first.compress_type) == ("mimetype", zipfile.ZIP_STORED)
        for name in z.namelist():
            if name.endswith((".xhtml", ".opf", ".xml")):
                ET.fromstring(z.read(name))                 # well-formed
        assert "Cats &amp; dogs &lt; birds." in z.read("OEBPS/chapter-001.xhtml").decode()
        # What Storyteller goes by: look for this one in the audio, not that one.
        assert 'epub:type="bodymatter chapter"' in z.read("OEBPS/chapter-002.xhtml").decode()
        assert 'epub:type="backmatter"' in z.read("OEBPS/chapter-003.xhtml").decode()
    back = read_epub(ebook.content)
    assert (back.title, back.author) == ("Tale: 1/2", "Ö. & Co")
    assert [t for t, _ in back.chapters] == ["Chapter 1", 'Chapter 2: A "B"; C=D', "Notes"]

    m4b = tmp_path / "book.m4b"
    m4b.write_bytes(http.get(f"/books/{book['id']}/export/audiobook").content)
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", str(m4b)],
        capture_output=True, check=True,
    ).stdout)
    assert [c["tags"]["title"] for c in info["chapters"]] == ["Chapter 1", 'Chapter 2: A "B"; C=D']
    # Two chunks of 0.1 s and a second's breath per chapter.
    assert float(info["chapters"][1]["start_time"]) == pytest.approx(1.2, abs=0.01)
    assert float(info["format"]["duration"]) == pytest.approx(2.4, abs=0.1)
    assert info["format"]["tags"]["artist"] == "Ö. & Co"


@needs_ffmpeg
def test_unfinished_and_edited_chapters(http, echo):  # noqa: F811
    book = new_book(http)
    ids = [c["id"] for c in book["chapters"]]
    enqueue(http, book, chapter_ids=ids[:2])
    wait_until(lambda: idle(http))
    refused = export(http, book)
    assert refused.status_code == 409 and "Chapter 3" in refused.json()["detail"]
    assert export(http, book, partial=True).status_code == 200
    assert exported(http, book)["export"]["chapters"] == 2

    # An edit after narrating reaches the ebook and keeps the audio.
    http.patch(f"/books/{book['id']}/chapters/{ids[0]}", json={"text": "Chapter 1\n\nBetter words."})
    assert states(http, book)[0] == "changed"
    assert exported(http, book)["export"]["outdated"]
    export(http, book, partial=True)
    assert not exported(http, book)["export"]["outdated"]
    data = http.get(f"/books/{book['id']}/export/ebook").content
    assert read_epub(data).chapters[0][1] == "Chapter 1\n\nBetter words."


@needs_ffmpeg
def test_a_failed_export_keeps_the_last_good_one(http, monkeypatch):  # noqa: F811
    book = new_book(http)
    enqueue(http, book)
    wait_until(lambda: idle(http))
    export(http, book)
    assert exported(http, book)["state"] == "ready"
    monkeypatch.setattr("longecho.storyteller_export.shutil.which", lambda _name: None)
    export(http, book)
    status = exported(http, book)
    assert status["state"] == "failed" and "ffmpeg" in status["error"]
    assert http.get(f"/books/{book['id']}/export/audiobook").status_code == 200


def test_downloads_before_an_export(http):  # noqa: F811
    book = new_book(http)
    assert http.get(f"/books/{book['id']}/export").json()["state"] == "none"
    assert http.get(f"/books/{book['id']}/export/ebook").status_code == 404
    assert http.get(f"/books/{book['id']}/export/passwords").status_code == 404
