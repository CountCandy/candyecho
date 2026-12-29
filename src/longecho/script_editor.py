"""Having a language model edit a chapter's script on request.

The model is whatever the user connects: LM Studio, Ollama, llama.cpp, or any other
server that speaks the OpenAI chat API. Nothing here saves anything. The edited text
goes back to the page together with what changed, and the user decides.

A chapter is sent in parts, because a local model that is given more than its context
holds tends to drop the beginning without saying so.

Standard library only.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from .tag_enhancer import split_pieces, strip_reasoning

logger = logging.getLogger(__name__)

__all__ = ["LLMError", "Connection", "compare", "edit_script", "list_models", "normalize_url"]

# About 1,500 tokens in and as many out, which fits the 4,096 that some servers default to.
DEFAULT_PART_CHARS = 6000
CONTEXT_CHARS = 600
# Seconds without a word from the server. Loading a large model comes before the first.
TIMEOUT = 600.0
NO_CHANGE = "NO_CHANGE"

SYSTEM_PROMPT = f"""You edit the script of an audiobook. You are given a request and a passage from a chapter. Carry out the request and return the complete edited passage.

- Return only the passage: no introduction, no explanation, no notes, no code fences.
- Change only what the request calls for. Copy everything else exactly as it is, including the paragraph breaks.
- Never summarise, shorten or leave out anything unless the request asks for it.
- Words in [square brackets] and tags such as <whisper></whisper> are directions for the narrator. Keep them where they are unless the request is about them.
- If the request needs no change to this passage, reply with only {NO_CHANGE}"""


class LLMError(RuntimeError):
    """The model could not do it (message is user-facing)."""


@dataclass
class Connection:
    url: str                        # up to and including /v1
    model: str = ""
    api_key: str = ""
    part_chars: int = DEFAULT_PART_CHARS

    @property
    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "User-Agent": "CandyEcho"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers


def normalize_url(address: str) -> str:
    """``localhost:1234`` and ``http://localhost:1234/v1/chat/completions`` alike
    become ``http://localhost:1234/v1``. Raises ValueError with a user-facing message."""
    address = address.strip()
    if "://" not in address:
        address = f"http://{address}"
    parts = urlsplit(address)
    try:
        valid = parts.scheme in ("http", "https") and parts.hostname and parts.port != 0
    except ValueError:              # a port that is not a number
        valid = False
    if not valid or parts.username or parts.query or parts.fragment:
        raise ValueError("Enter the server's address, such as http://localhost:1234/v1")
    path = re.sub(r"/(?:chat/completions|completions|models)$", "", parts.path.rstrip("/"))
    return f"{parts.scheme}://{parts.netloc}{path or '/v1'}"


# ---------------------------------------------------------------------------
# Talking to the server
# ---------------------------------------------------------------------------

def _explain(error: urllib.error.HTTPError) -> str:
    """What an error response says, in whichever of the usual shapes."""
    try:
        data = json.loads(error.read(20_000).decode("utf-8", "replace"))
        detail = data.get("error", data.get("detail", data.get("message", "")))
        if isinstance(detail, dict):
            detail = detail.get("message", "")
        detail = str(detail).strip()[:300]
    except (ValueError, AttributeError, OSError):
        detail = ""
    if error.code in (401, 403):
        return "The LLM server refused the API key." + (f" It says: {detail}" if detail else "")
    return f"The LLM server answered {error.code}: {detail or error.reason}"


def _open(request: urllib.request.Request, timeout: float):
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", None) or e
        raise LLMError(
            f"Could not reach the LLM server at {request.full_url.rsplit('/v1', 1)[0]} ({reason}). "
            "Is it running, with its server switched on?"
        ) from e


def list_models(connection: Connection) -> list[str]:
    """The models the server offers. Doubles as a test of the connection."""
    request = urllib.request.Request(f"{connection.url}/models", headers=connection.headers)
    try:
        with _open(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMError(_explain(e)) from e
    except (ValueError, OSError) as e:
        raise LLMError("That address answered, but not like an OpenAI-compatible server.") from e
    entries = data.get("data") if isinstance(data, dict) else None
    return [str(m["id"]) for m in entries or [] if isinstance(m, dict) and m.get("id")]


def _request_reply(connection: Connection, messages: list[dict], max_tokens: int):
    body: dict[str, Any] = {
        "model": connection.model, "messages": messages, "stream": True,
        "max_tokens": max_tokens, "temperature": 0.4,
    }
    while True:
        request = urllib.request.Request(
            f"{connection.url}/chat/completions", data=json.dumps(body).encode("utf-8"),
            headers=connection.headers, method="POST",
        )
        try:
            return _open(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            # Some models take neither setting. Both are only there for servers whose
            # own defaults are poor, so do without rather than fail.
            if e.code != 400 or "max_tokens" not in body:
                raise LLMError(_explain(e)) from e
            del body["max_tokens"], body["temperature"]


def stream_reply(connection: Connection, messages: list[dict], max_tokens: int) -> Iterator[str]:
    """The reply, a few characters at a time. Closing the iterator hangs up, which is
    what makes a server stop generating. A model's thinking is passed on as ``""``."""
    finish = None
    with _request_reply(connection, messages, max_tokens) as response:
        try:
            if "text/event-stream" not in (response.headers.get("Content-Type") or ""):
                choice = json.loads(response.read().decode("utf-8"))["choices"][0]
                finish = choice.get("finish_reason")
                yield choice["message"]["content"] or ""
            else:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    if line[5:].strip() == "[DONE]":
                        break
                    data = json.loads(line[5:])
                    if data.get("error"):
                        error = data["error"]
                        raise LLMError(
                            f"The LLM server failed: {error.get('message') if isinstance(error, dict) else error}"
                        )
                    for choice in data.get("choices") or []:
                        finish = choice.get("finish_reason") or finish
                        yield (choice.get("delta") or {}).get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError("The LLM server sent something that could not be understood.") from e
        except OSError as e:
            raise LLMError(f"The connection to the LLM server broke off ({e}).") from e
    if finish == "length":
        raise LLMError(
            "The model ran out of room before it finished. Give it a larger context in its own "
            "settings, or choose smaller parts under Connection."
        )


# ---------------------------------------------------------------------------
# Editing
# ---------------------------------------------------------------------------

def split_parts(text: str, limit: int) -> list[tuple[str, str]]:
    """(part, separator after it) pairs of whole paragraphs, each up to ``limit`` long."""
    parts: list[tuple[str, str]] = []
    for piece, separator in split_pieces(text, limit):
        if parts and len(parts[-1][0]) + len(parts[-1][1]) + len(piece) <= limit:
            before, between = parts.pop()
            piece = before + between + piece
        parts.append((piece, separator))
    return parts


def build_messages(
    part: str, instruction: str, title: str = "", before: str = "", position: str = ""
) -> list[dict[str, str]]:
    lines = [f"Request: {instruction.strip()}"]
    if title:
        lines.append(f"Chapter: {title}")
    if position:
        lines.append(
            f"This is passage {position} of the chapter. The others are handled separately, so carry "
            "out the request only as far as it concerns this passage."
        )
    if before:
        lines.append(f"For context only, the text just before it. Do not repeat it:\n<before>\n{before}\n</before>")
    lines.append(f"<passage>\n{part}\n</passage>")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def clean_reply(reply: str) -> str:
    """The passage in a reply, without the wrapping some models add around it."""
    out = strip_reasoning(reply).strip()
    if wrapped := re.search(r"<passage>\n?(.*?)\n?</passage>", out, re.DOTALL):
        out = wrapped[1]
    if fenced := re.fullmatch(r"```[a-zA-Z]*\n(.*?)\n?```", out, re.DOTALL):
        out = fenced[1]
    return out.strip()


def edit_script(
    connection: Connection, text: str, instruction: str, title: str = "",
    reply: Callable[..., Iterator[str]] = stream_reply,
) -> Iterator[dict]:
    """Carry out a request on a script, part by part.

    Yields ``progress`` events (``part``, ``parts``, ``progress`` from 0 to 1, and
    ``thinking`` until the model starts to write), then one ``complete`` with the
    edited ``text``, the ``changes`` and any ``warning``.
    """
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    parts = split_parts(text.strip(), connection.part_chars)
    total = sum(len(p) for p, _ in parts) or 1
    out, behind = lead, 0
    for n, (part, separator) in enumerate(parts, 1):
        if not part.strip():
            out += part + separator
            continue

        def event(share: float, thinking: bool = False) -> dict:
            return {
                "type": "progress", "part": n, "parts": len(parts), "thinking": thinking,
                "progress": round((behind + share * len(part)) / total, 4),
            }

        yield event(0, thinking=True)
        messages = build_messages(
            part, instruction, title, out[-CONTEXT_CHARS:].strip() if n > 1 else "",
            f"{n} of {len(parts)}" if len(parts) > 1 else "",
        )
        got, shown = "", 0
        # Room for a passage that doubles, and for some thinking before it.
        for piece in reply(connection, messages, 2048 + len(part)):
            got += piece
            if len(got) - shown >= 80 or not piece:
                shown = len(got)
                written = strip_reasoning(got).strip()
                yield event(min(0.98, len(written) / len(part)), thinking=not written)
        edited = clean_reply(got)
        if not edited:
            raise LLMError("The model sent back nothing. Try again, or try another model.")
        if edited.strip(" .`*\"'") == NO_CHANGE:
            edited = part
        out += edited + separator
        behind += len(part)
    out += trail

    warning = None
    if len(out.strip()) < 0.6 * len(text.strip()):
        warning = (
            "The result is much shorter than what you had. If you did not ask for that, the model "
            "may have left things out."
        )
    yield {"type": "complete", "text": out, "changes": compare(text, out), "warning": warning}


# ---------------------------------------------------------------------------
# What changed
# ---------------------------------------------------------------------------

_MAX_WORD_PAIRS = 6_000_000     # beyond this a word-by-word comparison takes seconds


def _add(changes: list[list[str]], kind: str, text: str) -> None:
    if not text:
        return
    if changes and changes[-1][0] == kind:
        changes[-1][1] += text
    else:
        changes.append([kind, text])


def _compare_words(changes: list[list[str]], old: str, new: str) -> None:
    a, b = re.findall(r"\s+|\S+", old), re.findall(r"\s+|\S+", new)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    # Two passages with little in common read better whole than as confetti.
    if not a or not b or len(a) * len(b) > _MAX_WORD_PAIRS or matcher.ratio() < 0.5:
        _add(changes, "gone", old)
        _add(changes, "new", new)
        return
    for kind, i, j, k, m in matcher.get_opcodes():
        if kind == "equal":
            _add(changes, "same", "".join(a[i:j]))
        else:
            _add(changes, "gone", "".join(a[i:j]))
            _add(changes, "new", "".join(b[k:m]))


def compare(old: str, new: str) -> list[list[str]]:
    """[kind, text] runs from ``old`` to ``new``; kind is same, gone or new.

    "same" and "gone" together spell the old text, "same" and "new" the new one.
    """
    a, b = re.findall(r"[^\n]+|\n+", old), re.findall(r"[^\n]+|\n+", new)
    changes: list[list[str]] = []
    for kind, i, j, k, m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if kind == "equal":
            _add(changes, "same", "".join(a[i:j]))
        elif j - i == m - k:            # paragraph for paragraph
            for x, y in zip(a[i:j], b[k:m]):
                _compare_words(changes, x, y)
        else:
            _compare_words(changes, "".join(a[i:j]), "".join(b[k:m]))
    return changes
