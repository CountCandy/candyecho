"""The clip finder: which parts of a recording make the best cloned voice."""
import asyncio
import logging
import random
import re
import shutil
import time
from pathlib import PurePath

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from ..clip_finder import (
    AUDIO_SUFFIXES,
    DEFAULT_LINES,
    DONE,
    MAX_LINES,
    RUNNING,
    TAKES,
    Clip,
    ClipFinder,
    Search,
    describe,
)
from ..dependencies import get_clip_finder, get_voice_broadcaster, get_voice_manager
from ..schemas import ChooseClipsRequest, SaveClipsRequest
from ..voice_event_broadcaster import VoiceEventBroadcaster
from ..voice_manager import VoiceManager
from .voices import sanitize_voice_name

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_FILES = 50
MAX_LIBRARY_CLIPS = 200
MAX_LINE_CHARS = 400
_COPY_BYTES = 4 * 1024 * 1024


async def _load(finder: ClipFinder, search_id: str) -> Search:
    try:
        return await asyncio.to_thread(finder.store.load, search_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid search id")
    except KeyError:
        raise HTTPException(status_code=404, detail="Search not found")


def _refuse_while_running(finder: ClipFinder) -> None:
    if finder.current is not None:
        raise HTTPException(status_code=409, detail="Another search is still running. Stop it or let it finish first.")


@router.get("/clip-finder")
async def list_searches(finder: ClipFinder = Depends(get_clip_finder)):
    """Every search, newest first."""
    searches = await asyncio.to_thread(finder.store.list)
    return {
        "running": finder.current,
        "default_lines": DEFAULT_LINES,
        "searches": [{"id": s.id, "name": s.name, "state": s.state} for s in searches],
    }


@router.post("/clip-finder")
async def start_search(
    request: Request,
    files: list[UploadFile] = File([]),
    voices: list[str] = Form([]),
    name: str = Form(..., min_length=1, max_length=80),
    engine: str = Form("drama3"),
    depth: str = Form("quick"),
    lines: str = Form(""),
    finder: ClipFinder = Depends(get_clip_finder),
    voice_manager: VoiceManager = Depends(get_voice_manager),
):
    """Start looking for the best clips of one speaker.

    From ``files``, which are recordings to upload, and ``voices``, which are clips
    that are in the voice library already. Library clips are copied, not changed.

    ``lines`` are the sentences to audition with, one per line. It runs in the
    background; the page can be closed.
    """
    _refuse_while_running(finder)
    if engine not in request.app.state.engines:
        raise HTTPException(status_code=400, detail="The clip finder needs an engine that clones from clips, such as Drama 3")
    if depth not in TAKES:
        raise HTTPException(status_code=400, detail=f"Unknown depth '{depth}'")
    if not sanitize_voice_name(name):
        raise HTTPException(status_code=400, detail="Invalid or empty voice name")
    voices = list(dict.fromkeys(voices))
    if not files and not voices:
        raise HTTPException(status_code=400, detail="Choose recordings or clips to search through")
    if len(voices) > MAX_LIBRARY_CLIPS:
        raise HTTPException(status_code=400, detail=f"At most {MAX_LIBRARY_CLIPS} library clips at a time")
    paths = [voice_manager.get_voice_path(voice) for voice in voices]
    if None in paths:
        raise HTTPException(status_code=404, detail=f"Voice '{voices[paths.index(None)]}' not found")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"At most {MAX_FILES} files at a time")
    for file in files:
        if PurePath(file.filename or "").suffix.lower() not in AUDIO_SUFFIXES:
            raise HTTPException(status_code=400, detail=f"'{file.filename}' is not an audio or video file CandyEcho can read")
    wanted = [line.strip()[:MAX_LINE_CHARS] for line in lines.splitlines() if line.strip()]

    search = Search(
        id=finder.store.new_id(),
        name=name.strip(),
        created_at=time.time(),
        engine=engine,
        depth=depth,
        lines=wanted[:MAX_LINES] or list(DEFAULT_LINES),
        seed=random.randint(0, 1_000_000_000),
        sources=[{"name": PurePath(f.filename).name, "seconds": None} for f in files] + [
            {
                "name": voice, "seconds": None, "voice": voice,
                "transcript": request.app.state.transcripts.get(voice),
            }
            for voice in voices
        ],
    )

    def store_uploads() -> None:
        folder = finder.store.folder(search.id)
        folder.mkdir(parents=True)
        try:
            for i, file in enumerate(files):
                path = finder.store.upload_path(search.id, i, PurePath(file.filename).suffix.lower())
                with open(path, "wb") as out:
                    shutil.copyfileobj(file.file, out, _COPY_BYTES)
            for i, path in enumerate(paths, len(files)):
                shutil.copyfile(path, finder.store.upload_path(search.id, i, ".wav"))
        except OSError:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    try:
        await asyncio.to_thread(store_uploads)
    except OSError as e:
        raise HTTPException(status_code=507, detail=f"Could not store the recordings: {e}")
    _refuse_while_running(finder)       # one may have started during the upload
    finder.start(search)
    return describe(search, finder)


@router.get("/clip-finder/{search_id}")
async def get_search(search_id: str, finder: ClipFinder = Depends(get_clip_finder)):
    """How a search is going, and what it found."""
    return describe(await _load(finder, search_id), finder)


@router.post("/clip-finder/{search_id}/stop")
async def stop_search(search_id: str, finder: ClipFinder = Depends(get_clip_finder)):
    """Stop after the current clip or take. It can be continued later."""
    if finder.current == search_id:
        finder.stop()
    return describe(await _load(finder, search_id), finder)


@router.post("/clip-finder/{search_id}/resume")
async def resume_search(search_id: str, finder: ClipFinder = Depends(get_clip_finder)):
    """Continue a stopped or failed search from the last thing it finished."""
    search = await _load(finder, search_id)
    _refuse_while_running(finder)
    if search.state == DONE:
        raise HTTPException(status_code=409, detail="This search is already finished")
    finder.start(search)
    return describe(search, finder)


@router.delete("/clip-finder/{search_id}")
async def delete_search(search_id: str, finder: ClipFinder = Depends(get_clip_finder)):
    """Delete a search and its copy of the recordings. Saved voices are kept."""
    await _load(finder, search_id)
    if finder.current == search_id:
        raise HTTPException(status_code=409, detail="This search is still running. Stop it first.")
    await asyncio.to_thread(shutil.rmtree, finder.store.folder(search_id), True)
    return {"status": "deleted", "id": search_id}


@router.get("/clip-finder/{search_id}/clips/{clip_id}/audio")
async def clip_audio(search_id: str, clip_id: str, finder: ClipFinder = Depends(get_clip_finder)):
    """One of the clips, cut from the recording."""
    search = await _load(finder, search_id)
    try:
        wav = await asyncio.to_thread(finder.store.clip_wav, search_id, search.clip(clip_id))
    except (StopIteration, OSError):
        raise HTTPException(status_code=404, detail="Clip not found")
    return Response(content=wav, media_type="audio/wav")


@router.get("/clip-finder/{search_id}/takes/{file}")
async def take_audio(search_id: str, file: str, finder: ClipFinder = Depends(get_clip_finder)):
    """Something the engine said during the auditions."""
    await _load(finder, search_id)
    path = finder.store.folder(search_id) / file
    if not re.fullmatch(r"take-[a-z0-9-]+\.wav", file) or not path.exists():
        raise HTTPException(status_code=404, detail="Take not found")
    return FileResponse(path, media_type="audio/wav")


@router.post("/clip-finder/{search_id}/choice")
async def choose(
    search_id: str, body: ChooseClipsRequest, finder: ClipFinder = Depends(get_clip_finder)
):
    """Record which finalist sounded best in the blind test."""
    search = await _load(finder, search_id)
    if search.state == RUNNING or body.key not in search.finalists:
        raise HTTPException(status_code=409, detail="That is not one of the finalists")
    search.choice = body.key
    await asyncio.to_thread(finder.store.save, search)
    return describe(search, finder)


async def _save_as_set(request: Request, name: str, clips: list[Clip], names: list[str]) -> dict:
    sets, transcripts = request.app.state.books.voice_sets, request.app.state.transcripts
    if any(s.name.casefold() == name.casefold() for s in sets.list()):
        raise HTTPException(
            status_code=409, detail=f"There is already a voice set called '{name}'. Choose another name."
        )

    def save() -> str:
        for voice, clip in zip(names, clips):
            if not transcripts.get(voice):
                transcripts.set(voice, clip.transcript or "")
        return sets.put(name, names[0], names[1:]).choice

    return {"voices": names, "voice_set": await asyncio.to_thread(save)}


@router.post("/clip-finder/{search_id}/save")
async def save_clips(
    search_id: str,
    body: SaveClipsRequest,
    request: Request,
    finder: ClipFinder = Depends(get_clip_finder),
    voice_manager: VoiceManager = Depends(get_voice_manager),
    voice_broadcaster: VoiceEventBroadcaster = Depends(get_voice_broadcaster),
):
    """Save clips as a voice.

    Clips that are in the library already become a voice set of that name. Others are
    added to the library with their transcripts. The first clip becomes the voice ``name``; further ones become ``name 2``,
    ``name 3`` and are meant to be used as its extra reference clips.
    """
    search = await _load(finder, search_id)
    base = sanitize_voice_name(body.name)
    if not base:
        raise HTTPException(status_code=400, detail="Invalid or empty voice name")
    try:
        clips = [search.clip(clip_id) for clip_id in dict.fromkeys(body.clips)]
    except StopIteration:
        raise HTTPException(status_code=404, detail="Clip not found")
    in_library = [search.library_voice(clip) for clip in clips]
    if set(in_library) <= set(voice_manager.get_voice_names()):
        return await _save_as_set(request, body.name.strip(), clips, in_library)
    names = [base if n == 1 else f"{base} {n}" for n in range(1, len(clips) + 1)]
    taken = set(voice_manager.get_voice_names())
    clash = next((n for n in names if n in taken), None)
    if clash:
        raise HTTPException(status_code=409, detail=f"Voice '{clash}' already exists. Choose another name.")

    def install() -> None:
        for name, clip in zip(names, clips):
            voice_manager.install_voice(name, finder.store.clip_wav(search_id, clip))
            request.app.state.transcripts.set(name, clip.transcript or "")

    try:
        await asyncio.to_thread(install)
    except Exception as e:
        logger.error(f"Could not save the clips as '{base}': {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not save the voice: {e}")
    # Filed together, under the name of whoever is speaking.
    characters = request.app.state.characters
    await asyncio.to_thread(lambda: characters.move(names, characters.create(body.name.strip()[:80])))
    voice_broadcaster.broadcast({"type": "characters"})
    for name in names:
        voice_broadcaster.broadcast({"type": "ready", "voice": name})
    return {"voices": names}
