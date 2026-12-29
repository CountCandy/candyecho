"""How to tell the user that a long job is over."""
import asyncio

from fastapi import APIRouter, HTTPException, Request

from ..notifications import desktop_supported, split_ntfy_address
from ..schemas import NotificationSettings

router = APIRouter()


def _describe(request: Request) -> dict:
    return {**request.app.state.settings.notifications, "desktop_supported": desktop_supported()}


@router.get("/notifications")
async def get_notifications(request: Request):
    return _describe(request)


@router.put("/notifications")
async def set_notifications(body: NotificationSettings, request: Request):
    """Choose a notification on this PC, a phone address, both or neither."""
    phone = body.phone.strip()
    if phone:
        try:
            split_ntfy_address(phone)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    try:
        await asyncio.to_thread(request.app.state.settings.set_notifications, body.desktop, phone)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Could not save the setting: {e}")
    return _describe(request)


@router.post("/notifications/test")
async def test_notifications(request: Request):
    """Send one now, and say what went wrong if it did not work."""
    problems = await asyncio.to_thread(
        request.app.state.notifier.send, "CandyEcho", "This is how you will hear that a book is done."
    )
    if problems:
        raise HTTPException(status_code=502, detail="; ".join(problems))
    return {"status": "sent"}
