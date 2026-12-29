"""Sorting the voice library by character."""
import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query

from ..characters import Characters
from ..dependencies import get_characters, get_voice_broadcaster, get_voice_manager
from ..schemas import MoveClipsRequest, NewCharacterRequest, RenameCharacterRequest
from ..voice_event_broadcaster import VoiceEventBroadcaster
from ..voice_manager import VoiceManager

router = APIRouter()


def describe(characters: Characters, voice_manager: VoiceManager) -> dict:
    """Every character, and the one each clip belongs to."""
    clips = {name: characters.of(name) for name in voice_manager.get_voice_names()}
    return {"characters": characters.names, "clips": {c: n for c, n in clips.items() if n}}


async def _change(
    action, *args, characters: Characters, voice_manager: VoiceManager, broadcaster: VoiceEventBroadcaster
) -> dict:
    try:
        await asyncio.to_thread(action, *args)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"There is no character called '{e.args[0]}'")
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    broadcaster.broadcast({"type": "characters"})       # other open pages follow
    return describe(characters, voice_manager)


def _shared(
    characters: Characters = Depends(get_characters),
    voice_manager: VoiceManager = Depends(get_voice_manager),
    broadcaster: VoiceEventBroadcaster = Depends(get_voice_broadcaster),
) -> dict:
    return {"characters": characters, "voice_manager": voice_manager, "broadcaster": broadcaster}


@router.get("/characters")
async def list_characters(shared: dict = Depends(_shared)):
    return describe(shared["characters"], shared["voice_manager"])


@router.post("/characters")
async def create_character(body: NewCharacterRequest, shared: dict = Depends(_shared)):
    if found := shared["characters"].find(body.name):
        raise HTTPException(status_code=409, detail=f"There is already a character called '{found}'")
    return await _change(shared["characters"].create, body.name, **shared)


@router.patch("/characters")
async def rename_character(body: RenameCharacterRequest, shared: dict = Depends(_shared)):
    return await _change(shared["characters"].rename, body.name, body.new_name, **shared)


@router.delete("/characters")
async def delete_character(name: str = Query(..., max_length=80), shared: dict = Depends(_shared)):
    """Delete a character but none of its clips, which become unsorted."""
    return await _change(shared["characters"].delete, name, **shared)


@router.post("/characters/move")
async def move_clips(body: MoveClipsRequest, shared: dict = Depends(_shared)):
    """Put clips under a character, or under none if ``character`` is empty."""
    known = set(shared["voice_manager"].get_voice_names())
    if gone := [v for v in body.voices if v not in known]:
        raise HTTPException(status_code=404, detail=f"Voice '{gone[0]}' not found")
    return await _change(shared["characters"].move, body.voices, body.character, **shared)
