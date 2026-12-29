"""The language model that edits chapter scripts on request."""
import asyncio
import logging
import threading
from typing import AsyncGenerator
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request

from ..schemas import EditScriptRequest, LLMSettings
from ..script_editor import DEFAULT_PART_CHARS, Connection, LLMError, edit_script, list_models, normalize_url
from ..sse import encode_event, event_stream

logger = logging.getLogger(__name__)
router = APIRouter()


def _connection(request: Request) -> Connection:
    saved = request.app.state.settings.llm
    if not saved["url"]:
        raise HTTPException(status_code=409, detail="Connect a language model first")
    return Connection(**{**saved, "part_chars": saved["part_chars"] or DEFAULT_PART_CHARS})


def _describe(request: Request) -> dict:
    """The connection, except for the key: that never goes back to a page."""
    saved = request.app.state.settings.llm
    return {
        "url": saved["url"],
        "model": saved["model"],
        "part_chars": saved["part_chars"] or DEFAULT_PART_CHARS,
        "has_key": bool(saved["api_key"]),
    }


@router.get("/llm")
async def get_llm(request: Request):
    return _describe(request)


@router.put("/llm")
async def set_llm(body: LLMSettings, request: Request):
    """Connect to an OpenAI-compatible server. An empty address disconnects.

    Without ``api_key`` the saved one is kept, but only for the server it was entered for.
    """
    settings = request.app.state.settings
    saved = settings.llm
    try:
        url = normalize_url(body.url) if body.url.strip() else ""
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    key = body.api_key
    if key is None:
        key = saved["api_key"] if urlsplit(url)[:2] == urlsplit(saved["url"])[:2] else ""
    try:
        await asyncio.to_thread(
            settings.set_llm, url=url, model=body.model.strip(), api_key=key.strip(), part_chars=body.part_chars
        )
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Could not save the setting: {e}")
    return _describe(request)


@router.get("/llm/models")
async def get_models(request: Request):
    """What the connected server offers, which also shows whether it answers."""
    try:
        return {"models": await asyncio.to_thread(list_models, _connection(request))}
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))


async def _run(connection: Connection, body: EditScriptRequest) -> AsyncGenerator[str, None]:
    """``edit_script`` on a worker thread, as events for the page.

    When the page hangs up (Stop, or a closed tab) so does the thread, at the next word.
    """
    loop, events = asyncio.get_running_loop(), asyncio.Queue()
    stopped = threading.Event()

    def work() -> None:
        def send(event: dict | None) -> None:
            if not stopped.is_set():
                loop.call_soon_threadsafe(events.put_nowait, event)

        steps = edit_script(connection, body.text, body.instruction, body.title)
        try:
            for event in steps:
                if stopped.is_set():
                    break
                send(event)
        except Exception as e:
            logger.error(f"The LLM edit failed: {e}", exc_info=not isinstance(e, LLMError))
            send({"type": "error", "message": str(e) or "The edit failed"})
        finally:
            steps.close()
        send(None)

    threading.Thread(target=work, name="llm-edit", daemon=True).start()
    try:
        while (event := await events.get()) is not None:
            yield encode_event(event)
    finally:
        stopped.set()


@router.post("/llm/edit")
async def edit(body: EditScriptRequest, request: Request):
    """Have the model carry out a request on a script.

    Streams ``progress`` events, then ``complete`` with the new text and what changed,
    or ``error``. Nothing is saved.
    """
    connection = _connection(request)
    if not connection.model:
        raise HTTPException(status_code=409, detail="Choose a model first")
    return event_stream(_run(connection, body))
