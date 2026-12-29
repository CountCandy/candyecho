"""Extract plain text, and an EPUB's chapters, from uploaded documents.

Uses only the Python standard library (zipfile + html.parser + ElementTree),
so it adds no dependencies — important because the pinned cu130 torch index
makes regenerating the lockfile awkward in some environments.
"""
import html
import io
import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import unquote
from xml.etree import ElementTree as ET

_CONTAINER_NS = {"c": "urn:oasis:names:tc:opendocument:xmlns:container"}


def _decode_text(data: bytes) -> str:
    """Decode bytes to str, trying the most common text encodings in turn."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


class _HTMLTextParser(HTMLParser):
    """Collapse HTML into readable text, inserting breaks at block elements."""

    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "blockquote"}
    _DROP = {"script", "style", "head", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0
        # Where each element with an id starts, as an index into _parts, so a
        # chapter that begins partway through a file can be cut out.
        self.anchors: dict[str, int] = {}

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ("id", "name") and value:
                self.anchors.setdefault(value, len(self._parts))
        if tag in self._DROP:
            self._skip += 1
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._DROP and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK and tag != "br":
            self._parts.append("\n")

    def handle_data(self, data):
        if self._skip == 0:
            # A line break in HTML source is only a space. Left in, it would be
            # read as a pause in the middle of a sentence.
            self._parts.append(re.sub(r"\s+", " ", data))

    def get_text(self, start: int = 0, end: int | None = None) -> str:
        return "".join(self._parts[start:end])

    @property
    def length(self) -> int:
        return len(self._parts)


def _parse_html(source: str) -> _HTMLTextParser:
    parser = _HTMLTextParser()
    try:
        parser.feed(source)
        parser.close()
    except Exception:
        return _HTMLTextParser()
    return parser


def _strip_html(source: str) -> str:
    return _parse_html(source).get_text()


def _tidy(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _localname(tag: str) -> str:
    """Return an XML tag's local name, dropping any {namespace} prefix."""
    return tag.rsplit("}", 1)[-1]


def _parse_xml(data: bytes) -> ET.Element:
    """Parse XML that may use HTML's named entities, which XML does not define."""
    try:
        return ET.fromstring(data)
    except ET.ParseError:
        text = _decode_text(data)
        text = re.sub(r"<\?xml[^>]*\?>|<!DOCTYPE[^>]*>", "", text)
        text = re.sub(
            r"&(?!(?:amp|lt|gt|quot|apos);)[A-Za-z]\w*;", lambda m: html.unescape(m.group(0)), text
        )
        return ET.fromstring(text)


def _resolve(base: str, href: str) -> tuple[str, str]:
    """(path inside the archive, fragment) for a link found in the file ``base``."""
    path, _, fragment = href.partition("#")
    if not path:
        return base, unquote(fragment)
    joined = posixpath.join(posixpath.dirname(base), unquote(path))
    return posixpath.normpath(joined), unquote(fragment)


@dataclass
class _Package:
    """The parts of an EPUB's package file that matter here."""

    title: str = ""
    author: str = ""
    language: str = ""
    cover: str | None = None                         # a JPEG or PNG
    spine: list[str] = field(default_factory=list)   # documents in reading order
    nav: str | None = None                           # EPUB 3 table of contents
    ncx: str | None = None                           # EPUB 2 table of contents


def _read_package(z: zipfile.ZipFile) -> _Package:
    """Read the package file; an empty result if the EPUB is too broken for it."""
    names = set(z.namelist())
    try:
        container = _parse_xml(z.read("META-INF/container.xml"))
        opf_path = container.find(".//c:rootfile", _CONTAINER_NS).get("full-path")
        root = _parse_xml(z.read(opf_path))
    except Exception:
        return _Package()

    package = _Package()
    manifest: dict[str, str] = {}
    authors: list[str] = []
    images: dict[str, str] = {}
    cover_id = ""
    for el in root.iter():
        tag, text = _localname(el.tag), (el.text or "").strip()
        if tag == "title" and text and not package.title:
            package.title = " ".join(text.split())
        elif tag == "creator" and text:
            authors.append(" ".join(text.split()))
        elif tag == "language" and re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{1,8})*", text):
            package.language = package.language or text
        elif tag == "meta" and el.get("name") == "cover":       # EPUB 2
            cover_id = el.get("content") or ""
        elif tag == "item" and el.get("id") and el.get("href"):
            path, _ = _resolve(opf_path, el.get("href"))
            if path not in names:
                continue
            manifest[el.get("id")] = path
            if el.get("media-type") in ("image/jpeg", "image/png"):
                images[el.get("id")] = path
                if "cover-image" in (el.get("properties") or "").split():
                    package.cover = path
            if "nav" in (el.get("properties") or "").split():
                package.nav = path
            elif el.get("media-type") == "application/x-dtbncx+xml":
                package.ncx = path
    package.author = ", ".join(authors)
    package.cover = package.cover or images.get(cover_id)
    for el in root.iter():
        if _localname(el.tag) == "itemref" and el.get("idref") in manifest:
            package.spine.append(manifest[el.get("idref")])
    return package


def extract_epub_text(data: bytes) -> str:
    """Extract reading-order text from an .epub (a ZIP of XHTML documents)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        docs = _read_package(z).spine
        if not docs:
            # Fallback: every (x)html document, in archive order.
            docs = [n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))]

        chunks: list[str] = []
        for doc in docs:
            try:
                text = _strip_html(_decode_text(z.read(doc))).strip()
            except Exception:
                continue
            if text:
                chunks.append(text)

    return _tidy("\n\n".join(chunks))


# ---------------------------------------------------------------------------
# Chapters of an EPUB
# ---------------------------------------------------------------------------

@dataclass
class EpubBook:
    title: str
    author: str
    chapters: list[tuple[str, str]]     # (title, text), in reading order
    language: str = "en"
    cover: tuple[str, bytes] | None = None      # (".jpg" or ".png", data)


@dataclass
class _TocEntry:
    title: str
    path: str | None
    fragment: str
    children: list["_TocEntry"]


# A part or volume groups chapters, so its children are the chapters. Children of
# anything else are sections inside a chapter.
_GROUP_TITLE = re.compile(r"^(?:part|book|volume|act|section)\b", re.IGNORECASE)


def _child(el: ET.Element, *tags: str) -> ET.Element | None:
    return next((c for c in el if _localname(c.tag) in tags), None)


def _nav_entries(ol: ET.Element | None, base: str) -> list[_TocEntry]:
    entries = []
    for li in ol if ol is not None else ():
        label = _child(li, "a", "span")
        if label is None:
            continue
        href = label.get("href")
        path, fragment = _resolve(base, href) if href else (None, "")
        title = " ".join("".join(label.itertext()).split())
        entries.append(_TocEntry(title, path, fragment, _nav_entries(_child(li, "ol"), base)))
    return entries


def _ncx_entries(parent: ET.Element, base: str) -> list[_TocEntry]:
    entries = []
    for point in parent:
        if _localname(point.tag) != "navPoint":
            continue
        label, content = _child(point, "navLabel"), _child(point, "content")
        src = content.get("src") if content is not None else None
        path, fragment = _resolve(base, src) if src else (None, "")
        title = " ".join("".join(label.itertext()).split()) if label is not None else ""
        entries.append(_TocEntry(title, path, fragment, _ncx_entries(point, base)))
    return entries


def _read_toc(z: zipfile.ZipFile, package: _Package) -> list[_TocEntry]:
    """The table of contents, from the EPUB 3 nav document or the EPUB 2 NCX."""
    if package.nav:
        try:
            for nav in _parse_xml(z.read(package.nav)).iter():
                kinds = [v for k, v in nav.attrib.items() if _localname(k) == "type"]
                if _localname(nav.tag) == "nav" and (not kinds or "toc" in kinds[0].split()):
                    entries = _nav_entries(_child(nav, "ol"), package.nav)
                    if entries:
                        return entries
        except Exception:
            pass
    if package.ncx:
        try:
            for el in _parse_xml(z.read(package.ncx)).iter():
                if _localname(el.tag) == "navMap":
                    return _ncx_entries(el, package.ncx)
        except Exception:
            pass
    return []


def _chapter_entries(entries: list[_TocEntry]) -> list[_TocEntry]:
    flat = []
    for entry in entries:
        if entry.path:
            flat.append(entry)
        if entry.children and (not entry.path or _GROUP_TITLE.match(entry.title)):
            flat.extend(_chapter_entries(entry.children))
    return flat


def read_epub(data: bytes) -> EpubBook:
    """Split an EPUB into chapters by its own table of contents.

    Files the table of contents does not mention belong to the chapter before
    them. Without one, every document is a chapter, named by its first line.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        package = _read_package(z)
        paths = package.spine or [
            n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
        ]
        toc = _chapter_entries(_read_toc(z, package))
        # The table of contents itself is not part of the text.
        paths = [p for p in dict.fromkeys(paths) if p != package.nav]
        docs = [_parse_html(_decode_text(z.read(p))) for p in paths]
        cover = None
        if package.cover:
            data = z.read(package.cover)
            cover = (".png" if data.startswith(b"\x89PNG") else ".jpg", data)

    order = {path: i for i, path in enumerate(paths)}
    cuts: dict[tuple[int, int], str] = {}       # (document, position) -> title
    for entry in toc:
        if entry.path in order:
            doc = order[entry.path]
            cuts.setdefault((doc, docs[doc].anchors.get(entry.fragment, 0)), entry.title)
    if not cuts:
        cuts = {(i, 0): "" for i in range(len(docs))}
    elif min(cuts) != (0, 0):
        cuts[(0, 0)] = "Front matter"

    chapters = []
    starts = sorted(cuts)
    for here, nxt in zip(starts, starts[1:] + [(len(docs), 0)]):
        pieces = []
        for d in range(here[0], min(nxt[0] + 1, len(docs))):
            start = here[1] if d == here[0] else 0
            end = nxt[1] if d == nxt[0] else docs[d].length
            pieces.append(docs[d].get_text(start, end).strip())
        text = _tidy("\n\n".join(p for p in pieces if p))
        if text:
            title = cuts[here] or text.split("\n", 1)[0][:80].strip()
            chapters.append((title, text))
    return EpubBook(package.title, package.author, chapters, package.language or "en", cover)


def extract_text_from_upload(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded .txt or .epub file's bytes."""
    if (filename or "").lower().endswith(".epub"):
        return extract_epub_text(data)
    return _decode_text(data).strip()
