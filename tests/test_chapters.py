"""Splitting plain text and EPUBs into chapters."""
import io
import zipfile

import pytest

from longecho.chapters import narrated_by_default, split_chapters
from longecho.text_extractor import extract_epub_text, read_epub

PROSE = "It was a long and quiet evening and nothing much happened for a while. " * 5


def titles(text):
    return [c.title for c in split_chapters(text)]


@pytest.mark.parametrize("heading,title", [
    ("Chapter 1", "Chapter 1"),
    ("CHAPTER FORTY-TWO", "CHAPTER FORTY-TWO"),
    ("Chapter IV: The Storm", "Chapter IV: The Storm"),
    ("Chapter 7 The Storm", "Chapter 7: The Storm"),
    ("Part Two - Return", "Part Two: Return"),
    ("Epilogue", "Epilogue"),
    ("[calm, slow] Chapter 3", "Chapter 3"),
])
def test_recognized_headings(heading, title):
    assert titles(f"{heading}\n\n{PROSE}") == [title]


@pytest.mark.parametrize("line", [
    "Chapter 4 describes the sea.",
    "Part of the problem was money",
    "Book him, he said",
    "Introduction to the family came later",
])
def test_sentences_are_not_headings(line):
    assert titles(f"{line}\n\n{PROSE}") == ["Chapter 1"]     # the fallback title
    assert split_chapters(f"{line}\n\n{PROSE}")[0].text.startswith(line)


def test_title_on_the_line_below():
    text = f"Chapter 1\n\nThe Storm\n\n{PROSE}\n\nChapter 2\n\nRain fell.\n\n{PROSE}"
    assert titles(text) == ["Chapter 1: The Storm", "Chapter 2"]
    # The heading stays in the script, so it is read out.
    assert split_chapters(text)[0].text.startswith("Chapter 1\n\nThe Storm\n\nIt was")


def test_contents_list_and_restarting_numbers():
    text = (
        "My Book\n\nContents\n\nPart One\nChapter 1\nChapter 2\nPart Two\nChapter 1\n\n"
        f"Part One\n\nChapter 1\n\n{PROSE}\n\nCHAPTER TWO\n\n{PROSE}\n\nPart Two\n\nChapter 1\n\n{PROSE}"
    )
    parts = split_chapters(text)
    assert [c.title for c in parts if c.narrate] == [
        "Part One", "Chapter 1", "CHAPTER TWO", "Part Two", "Chapter 1",
    ]
    assert [c.title for c in parts if not c.narrate] == ["Front matter", "Contents"]


def test_running_headers_do_not_start_chapters():
    text = f"Chapter 1\n\n{PROSE}\n\nChapter 1\n\n{PROSE}\n\nChapter 2\n\n{PROSE}"
    parts = split_chapters(text)
    assert [c.title for c in parts] == ["Chapter 1", "Chapter 2"]
    assert parts[0].text.count("Chapter 1") == 1


def test_short_chapters_are_kept():
    assert titles("Chapter 1\nHello.\n\nChapter 2\nBye.") == ["Chapter 1", "Chapter 2"]


def test_markdown_headings_lose_their_marks():
    parts = split_chapters(f"# Alpha\n\n{PROSE}\n\n# Beta\n\n{PROSE}")
    assert [c.title for c in parts] == ["Alpha", "Beta"]
    assert parts[0].text.startswith("Alpha\n")


def test_no_text_is_lost():
    text = f"Opening line.\n\nChapter 1\n\n{PROSE}\n\nChapter 2\n\nThe end."
    assert "".join("".join(c.text for c in split_chapters(text)).split()) == "".join(text.split())


def test_what_is_narrated_by_default():
    assert narrated_by_default("Chapter 1", PROSE)
    assert not narrated_by_default("Table of Contents", "One")
    assert not narrated_by_default("Imprint", "Copyright 2020 Someone. All rights reserved.")


# --- EPUB ------------------------------------------------------------------

def make_epub(docs, nav=None, ncx=None):
    """docs: {name: body html}, in reading order."""
    items = "".join(f'<item id="d{i}" href="{n}" media-type="application/xhtml+xml"/>' for i, n in enumerate(docs))
    spine = "".join(f'<itemref idref="d{i}"/>' for i in range(len(docs)))
    if nav:
        items += '<item id="nav" href="nav.xhtml" properties="nav" media-type="application/xhtml+xml"/>'
    if ncx:
        items += '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                   '<rootfile full-path="OEBPS/book.opf"/></rootfiles></container>')
        z.writestr("OEBPS/book.opf",
                   '<package xmlns="http://www.idpf.org/2007/opf" xmlns:dc="http://purl.org/dc/elements/1.1/">'
                   '<metadata><dc:title>Quiet Evenings</dc:title><dc:creator>A. Writer</dc:creator></metadata>'
                   f'<manifest>{items}</manifest><spine>{spine}</spine></package>')
        for name, body in docs.items():
            z.writestr(f"OEBPS/{name.replace('%20', ' ')}", f"<html><head><title>x</title></head><body>{body}</body></html>")
        if nav:
            z.writestr("OEBPS/nav.xhtml",
                       '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
                       f'<body><nav epub:type="toc"><ol>{nav}</ol></nav></body></html>')
        if ncx:
            z.writestr("OEBPS/toc.ncx",
                       f'<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/"><navMap>{ncx}</navMap></ncx>')
    return buffer.getvalue()


def test_epub_chapters_follow_the_table_of_contents():
    book = read_epub(make_epub(
        {
            "cover.xhtml": "<p>Quiet Evenings</p>",
            "one.xhtml": "<h1>One</h1><p>First.</p>",
            "one%20b.xhtml": "<p>Still the first.</p>",
            "two.xhtml": '<h1 id="two">Two</h1><p>Second.</p><h1 id="three">Three</h1><p>Third.</p>',
        },
        nav='<li><a href="one.xhtml">One&nbsp;&amp; Only</a></li>'
            '<li><span>Part Two</span><ol><li><a href="two.xhtml#two">Two</a></li>'
            '<li><a href="two.xhtml#three">Three</a><ol><li><a href="two.xhtml#x">A section</a></li></ol></li></ol></li>',
    ))
    assert (book.title, book.author) == ("Quiet Evenings", "A. Writer")
    assert book.chapters == [
        ("Front matter", "Quiet Evenings"),
        ("One & Only", "One\n\nFirst.\n\nStill the first."),
        ("Two", "Two\n\nSecond."),
        ("Three", "Three\n\nThird."),
    ]


def test_epub2_ncx():
    point = '<navPoint><navLabel><text>{}</text></navLabel><content src="{}"/></navPoint>'
    book = read_epub(make_epub(
        {"a.xhtml": "<p>Alpha text.</p>", "b.xhtml": "<p>Beta text.</p>"},
        ncx=point.format("Alpha", "a.xhtml") + point.format("Beta", "b.xhtml"),
    ))
    assert book.chapters == [("Alpha", "Alpha text."), ("Beta", "Beta text.")]


def test_epub_without_contents_uses_its_documents():
    book = read_epub(make_epub({"a.xhtml": "<h1>Alpha</h1><p>Text.</p>", "b.xhtml": "<h1>Beta</h1>"}))
    assert [title for title, _ in book.chapters] == ["Alpha", "Beta"]


def test_line_breaks_in_html_source_are_not_pauses():
    text = extract_epub_text(make_epub({"a.xhtml": "<p>He had met\n  John Smith<br/>there.</p>\n<p>Next.</p>"}))
    assert text == "He had met John Smith\nthere.\n\nNext."
