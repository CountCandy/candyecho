"""Optional engines: status, weights, servers, and the tag enhancer."""
import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from ..audio_generator import AudioGenerator
from ..dependencies import get_audio_generator
from ..engine_setup import set_echo_loaded
from ..engines import Engine, echo_status, engine_status
from ..enhancer_service import EnhancerUnavailable, enhance, enhancer_status, unload_enhancer
from ..model_store import ModelStore, enhancer_backend
from ..schemas import AutostartBody, EngineServerBody, EnhanceRequest
from ..voice_transcripts import reference_seconds

logger = logging.getLogger(__name__)
router = APIRouter()


def _engine_or_404(request: Request, key: str) -> Engine:
    engine = request.app.state.engines.get(key)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Unknown engine '{key}'")
    return engine


@router.get("/engines")
async def list_engines(request: Request):
    """Every engine with the state of its weights and its server."""
    store: ModelStore = request.app.state.model_store

    # Probed concurrently: a refused localhost connection takes a couple of
    # seconds on Windows, and that should not add up per engine.
    autostart = set(request.app.state.settings.autostart)
    statuses = await asyncio.gather(
        *(
            asyncio.to_thread(engine_status, e, store, e.key in autostart)
            for e in request.app.state.engines.values()
        )
    )

    def collect() -> dict:
        return {
            "engines": [echo_status(getattr(request.app.state, "echo_loaded", True)), *statuses],
            "enhancer": enhancer_status(request.app.state),
            "reference_seconds": reference_seconds(),
        }

    return await asyncio.to_thread(collect)


@router.post("/models/{key}/download")
async def download_model(key: str, request: Request):
    """Start (or resume) downloading a model's weights in the background."""
    store: ModelStore = request.app.state.model_store
    if key not in store.specs:
        raise HTTPException(status_code=404, detail=f"Unknown model '{key}'")
    started = await asyncio.to_thread(store.start_download, key)
    return {"started": started, "model": await asyncio.to_thread(store.status, key)}


@router.post("/engines/echo/unload")
async def unload_echo(
    request: Request, audio_generator: AudioGenerator = Depends(get_audio_generator)
):
    """Park Echo off the GPU to free its VRAM. It reloads on demand."""
    if audio_generator.is_generating:
        raise HTTPException(status_code=409, detail="Echo is generating; stop that first")
    try:
        await asyncio.to_thread(set_echo_loaded, request.app.state, False)
    except Exception as e:
        logger.error(f"Could not unload Echo: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not unload Echo: {e}")
    return echo_status(request.app.state.echo_loaded)


@router.post("/engines/echo/load")
async def load_echo(request: Request):
    """Move Echo back onto the GPU."""
    try:
        await asyncio.to_thread(set_echo_loaded, request.app.state, True)
    except Exception as e:
        logger.error(f"Could not load Echo: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Could not load Echo: {e}")
    return echo_status(request.app.state.echo_loaded)


@router.post("/engines/{key}/start")
async def start_engine(key: str, request: Request):
    """Launch an engine's server. Returns at once; poll /engines for readiness."""
    engine = _engine_or_404(request, key)
    store: ModelStore = request.app.state.model_store
    if not store.is_ready(engine.model_key) and not await asyncio.to_thread(engine.server.is_healthy):
        raise HTTPException(status_code=409, detail=f"{engine.label} is not downloaded yet")
    await asyncio.to_thread(engine.server.start)
    return await asyncio.to_thread(engine_status, engine, store)


@router.post("/engines/{key}/stop")
async def stop_engine(key: str, request: Request):
    """Stop an engine server this session started, freeing its VRAM."""
    engine = _engine_or_404(request, key)
    if engine.generator.is_generating:
        raise HTTPException(status_code=409, detail=f"{engine.label} is generating; stop that first")
    await asyncio.to_thread(engine.server.stop)
    return await asyncio.to_thread(engine_status, engine, request.app.state.model_store)


@router.put("/engines/{key}/server")
async def choose_engine_server(key: str, body: EngineServerBody, request: Request):
    """Choose which server runs an engine. If the old one was up, the new one is started."""
    engine = _engine_or_404(request, key)
    state = request.app.state
    if body.server not in engine.choices:
        raise HTTPException(status_code=400, detail=f"{engine.label} has no server '{body.server}'")
    if body.server != engine.choice:
        if engine.generator.is_generating or state.chapter_queue.busy or state.clip_finder.current:
            raise HTTPException(
                status_code=409,
                detail="Pause the queue and stop whatever is being generated first, then switch",
            )
        old = engine.server
        was_running = old.is_running()
        if was_running:
            # Both in the GPU's memory at once would not fit.
            await asyncio.to_thread(old.stop)
        elif old.config.start_cmd is not None and await asyncio.to_thread(old.is_healthy):
            raise HTTPException(
                status_code=409,
                detail="The server in use was not started by this CandyEcho, so it cannot be "
                       "stopped from here. Close it first: both do not fit on the GPU at once.",
            )
        engine.use_server(body.server)
        try:
            await asyncio.to_thread(state.settings.set_engine_server, engine.key, body.server)
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"Could not save the setting: {e}")
        if was_running and state.model_store.is_ready(engine.model_key):
            await asyncio.to_thread(engine.server.start)
    return await asyncio.to_thread(
        engine_status, engine, state.model_store, engine.key in state.settings.autostart
    )


@router.put("/engines/{key}/autostart")
async def set_engine_autostart(key: str, body: AutostartBody, request: Request):
    """Choose whether an engine's server starts as soon as CandyEcho launches."""
    engine = _engine_or_404(request, key)
    try:
        current = await asyncio.to_thread(request.app.state.settings.set_autostart, engine.key, body.enabled)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Could not save the setting: {e}")
    return {"engine": engine.key, "autostart": engine.key in current}


@router.post("/enhance-text")
async def enhance_text(body: EnhanceRequest, request: Request):
    """Add Drama 3 directions and tags to a script without changing its words."""
    try:
        return await asyncio.to_thread(enhance, request.app.state, body.text, body.guidance)
    except EnhancerUnavailable as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(f"Tag enhancement failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Tag enhancement failed: {e}")


@router.post("/enhancer/unload")
async def unload_enhancer_model(request: Request):
    """Take the tag-enhancer model out of VRAM. It reloads on next use."""
    if enhancer_backend() == "endpoint":
        raise HTTPException(
            status_code=409,
            detail="The tag enhancer runs on a server CandyEcho does not manage.",
        )
    await asyncio.to_thread(unload_enhancer, request.app.state)
    return {"status": "unloaded"}
