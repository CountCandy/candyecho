"""Split a book's plain text into chapters by its headings.

EPUBs carry their own table of contents (``text_extractor.read_epub``); this is
for everything else. It is a heuristic, so the user can rename, split and merge
the result.

Standard library only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .drama_markup import HIDDEN_MARKUP, strip_drama_markup

__all__ = ["ChapterText", "chapter_from_file", "file_order", "split_chapters", "split_heading", "narrated_by_default"]

_UNITS = (
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
    " sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBER_WORD = (
    rf"(?:(?:{'|'.join(_TENS)})(?:[- ](?:{'|'.join(_UNITS[:9])})\b)?|(?:{'|'.join(reversed(_UNITS))})\b)"
)
# "Chapter 4", "CHAPTER FOUR: The Storm", "Part II - Return". After a number with
# no separator the title must start with a capital, so that the sentence
# "Chapter 4 describes the storm" is not a heading.
_NUMBERED = re.compile(
    rf"^(?P<label>(?i:chapter|part|book|volume|act)\s+(?:\d{{1,3}}|(?i:{_NUMBER_WORD})|[IVXLCivxlc]{{1,7}}))"
    r"(?:\s*[:.\u2013\u2014-]\s*(?P<a>.*)|\s+(?P<b>[A-Z\"\u201c'].*))?$"
)
_NAMED = re.compile(
    r"^(prologue|epilogue|introduction|preface|foreword|afterword|interlude|conclusion"
    r"|acknowledge?ments|dedication|about the author|contents|table of contents)\s*[:.]?$",
    re.IGNORECASE,
)
_MARKDOWN = re.compile(r"^(#{1,3})\s+(.+?)\s*#*$")
_NOT_NARRATED = re.compile(
    r"^(?:front matter|cover|(?:half[- ])?title(?: page)?|copyright.*|(?:table of )?contents"
    r"|also by.*|other books.*|books by.*|index|bibliography|references|(?:end|foot)?notes"
    r"|about the publisher|newsletter)$",
    re.IGNORECASE,
)
_LEGAL = re.compile(r"all rights reserved|\bISBN\b|\u00a9|copyright \d{4}", re.IGNORECASE)

MAX_HEADING_CHARS = 100
# A contents entry has next to nothing under it; a chapter has more.
CONTENTS_ENTRY_CHARS = 200


@dataclass
class ChapterText:
    title: str
    text: str
    narrate: bool = True


def narrated_by_default(title: str, text: str) -> bool:
    """False for the pages nobody wants read aloud: copyright, contents, index."""
    if _NOT_NARRATED.match(title.strip()):
        return False
    return not (len(text) < 5000 and _LEGAL.search(text))


def _number(token: str) -> int | None:
    """Value of "4", "IV" or "forty-two", so that they name the same chapter."""
    token = token.lower()
    if token.isdigit():
        return int(token)
    words = re.split(r"[- ]", token)
    if all(w in _UNITS or w in _TENS for w in words):
        return sum(
            _UNITS.index(w) + 1 if w in _UNITS else (_TENS.index(w) + 2) * 10 for w in words
        )
    values = [{"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}.get(ch, 0) for ch in token]
    return sum(-v if v < nxt else v for v, nxt in zip(values, values[1:] + [0])) or None


@dataclass
class _Heading:
    line: int
    title: str
    signature: str          # the same for every way of writing one chapter
    bare: bool = False      # "Chapter 4" with no title of its own


def _find_headings(lines: list[str]) -> list[_Heading]:
    found: list[_Heading] = []
    for i, raw in enumerate(lines):
        line = strip_drama_markup(raw)
        if not line or len(line) > MAX_HEADING_CHARS:
            continue
        numbered = _NUMBERED.match(_MARKDOWN.sub(r"\2", line))
        if numbered:
            rest = (numbered["a"] or numbered["b"] or "").strip()
            label = numbered["label"]
            kind, number = label.split(None, 1)
            title = f"{label}: {rest}" if rest else label
            found.append(_Heading(i, title, f"{kind.lower()} {_number(number)}", bare=not rest))
        elif _NAMED.match(_MARKDOWN.sub(r"\2", line)):
            title = _MARKDOWN.sub(r"\2", line).rstrip(" :.")
            found.append(_Heading(i, title, title.lower()))
    if found:
        return found

    # No chapter headings: use Markdown ones, at the highest level that repeats.
    marked = [(i, m) for i, raw in enumerate(lines) if (m := _MARKDOWN.match(raw.strip()))]
    for level in (1, 2, 3):
        at_level = [(i, m[2]) for i, m in marked if len(m[1]) == level]
        if len(at_level) >= 2:
            return [_Heading(i, title, title.lower()) for i, title in at_level]
    return []


def _body_chars(lines: list[str], start: int, end: int) -> int:
    return sum(len(line.strip()) for line in lines[start:end])


def _subtitle(lines: list[str], heading: _Heading) -> str:
    """A title on its own line under a bare "Chapter 4"."""
    i = heading.line + 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines) or (i + 1 < len(lines) and lines[i + 1].strip()):
        return ""       # a title stands alone, with a blank line after it
    line = strip_drama_markup(lines[i])
    if not line or len(line) > 60 or line[-1] in ".!?,;:\"\u201d" or not line[0].isupper():
        return ""
    return line


def split_chapters(text: str, fallback_title: str = "Chapter 1") -> list[ChapterText]:
    """Split text at its chapter headings; one chapter if it has none.

    Two kinds of false heading are common in extracted books. A contents list
    names every chapter in a row with nothing between, and a running header
    reprints the current chapter's name on every page.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    headings = _find_headings(lines)

    kept: list[_Heading] = []
    drop_lines: set[int] = set()
    for n, heading in enumerate(headings):
        end = headings[n + 1].line if n + 1 < len(headings) else len(lines)
        listed = _body_chars(lines, heading.line + 1, end) < CONTENTS_ENTRY_CHARS and any(
            h.signature == heading.signature for h in headings[n + 1:]
        )
        in_contents = listed and (n + 1 < len(headings)) and headings[n + 1].signature != heading.signature
        if in_contents:
            continue
        if kept and kept[-1].signature == heading.signature:
            drop_lines.add(heading.line)        # running header
            continue
        kept.append(heading)

    def body(start: int, end: int) -> str:
        picked = [
            _MARKDOWN.sub(r"\2", line.strip()) if _MARKDOWN.match(line.strip()) else line
            for i, line in enumerate(lines[start:end], start) if i not in drop_lines
        ]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(picked)).strip()

    if not kept:
        whole = body(0, len(lines))
        return [ChapterText(fallback_title, whole)] if whole else []

    chapters: list[ChapterText] = []
    opening = body(0, kept[0].line)
    if opening:
        # A title and author need no reading; a real opening does.
        real = len(opening) > 1000 and narrated_by_default("Opening", opening)
        chapters.append(ChapterText("Opening" if real else "Front matter", opening, narrate=real))
    for n, heading in enumerate(kept):
        end = kept[n + 1].line if n + 1 < len(kept) else len(lines)
        content = body(heading.line, end)
        title = heading.title
        if heading.bare and (extra := _subtitle(lines[:end], heading)):
            title = f"{title}: {extra}"
        chapters.append(ChapterText(title, content, narrated_by_default(title, content)))
    return chapters


# ---------------------------------------------------------------------------
# One file per chapter
# ---------------------------------------------------------------------------

_LEADING_NUMBER = re.compile(r"^\d+(?:\s*[-.):]\s*|\s+)(?=\S)")
_BEFORE_THE_REST = re.compile(
    r"^(cover|title|copyright|dedication|contents|foreword|preface|introduction|prologue)\b", re.IGNORECASE
)
_AFTER_THE_REST = re.compile(
    r"^(epilogue|afterword|conclusion|acknowledge?ments|about|notes|index|bibliography)\b", re.IGNORECASE
)


def _readable(name: str) -> str:
    """A file name, less its extension, as a title would be written."""
    return " ".join(re.sub(r"_+", " ", re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name)).split())


def file_order(name: str) -> tuple:
    """Sort key that puts chapter files in reading order.

    Numbers count as numbers, also when written out ("Chapter Two" before "Chapter
    Ten"). Without numbers, a prologue comes first and an epilogue last.
    """
    name = _readable(name)
    if named := _NUMBERED.match(name):
        kind, number = named["label"].split(None, 1)
        name = f"{kind} {_number(number)} {named['a'] or named['b'] or ''}"
    place = 0 if _BEFORE_THE_REST.match(name) else 2 if _AFTER_THE_REST.match(name) else 1
    parts = re.split(r"(\d+)", name.lower())
    return place, [int(p) if i % 2 else p.strip() for i, p in enumerate(parts)]


def chapter_from_file(name: str, text: str) -> ChapterText:
    """A whole file as one chapter, named by its own heading or else by the file."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = text.split("\n")
    marked = _MARKDOWN.match(lines[0].strip())
    if marked:
        lines[0] = marked[2]
        text = "\n".join(lines)
    headings = _find_headings(lines[:1])
    if headings:
        title = headings[0].title
        if headings[0].bare and (extra := _subtitle(lines, headings[0])):
            title = f"{title}: {extra}"
    elif marked:
        title = marked[2]
    else:
        title = _LEADING_NUMBER.sub("", _readable(name)) or "Chapter"
        if title.isdigit():
            title = f"Chapter {int(title)}"
        title = title[0].upper() + title[1:]
    return ChapterText(title[:300], text, narrated_by_default(title, text))


def split_heading(text: str, title: str) -> tuple[list[str], str]:
    """(heading lines, rest): the opening lines of a chapter that make up its title."""
    def words(s: str) -> str:
        return " " + " ".join(re.findall(r"\w+", HIDDEN_MARKUP.sub(" ", s).lower())) + " "

    lines = text.split("\n")
    wanted, taken = words(title), 0
    for i, line in enumerate(lines):
        if not words(line).strip():
            continue
        if words(line) not in wanted:
            break
        taken = i + 1
    return [ln.strip() for ln in lines[:taken] if ln.strip()], "\n".join(lines[taken:])
