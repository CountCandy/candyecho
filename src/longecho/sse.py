"""Server-sent event formatting."""
import json
import logging
from typing import AsyncIterator

from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)


def encode_event(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def event_stream(frames: AsyncIterator[str]) -> StreamingResponse:
    """Serve already-encoded frames as an SSE response."""
    return StreamingResponse(
        frames,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
