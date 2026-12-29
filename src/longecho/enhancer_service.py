"""Building, running and unloading the Drama 3 tag enhancer.

The enhancer itself is ``tag_enhancer``; this decides which backend runs it.
"""
import logging
import os
import threading

from .engine_servers import EngineServer
from .llama_runtime import find_gguf, find_llama_server, llama_server_config
from .model_store import ModelStore, enhancer_backend
from .tag_enhancer import MAX_GUIDANCE_CHARS

logger = logging.getLogger(__name__)

_ENHANCER_URL = os.environ.get("CANDYECHO_ENHANCER_URL", "").strip()
_enhancer_lock = threading.Lock()


class EnhancerUnavailable(RuntimeError):
    """The enhancer cannot run yet, with a message for the user."""


def enhancer_status(app_state) -> dict:
    """The enhancer block of GET /engines."""
    backend = enhancer_backend()
    enhancer = getattr(app_state, "enhancer", None)
    llm = getattr(enhancer, "llm", None)
    if backend == "llama":
        # "Loaded" here means "ours to unload": a process this session started.
        # Checking that first also avoids probing a closed port on every poll,
        # which takes seconds on Windows.
        server = getattr(app_state, "enhancer_server", None)
        loaded = bool(server and server.is_running() and server.is_healthy())
    else:
        loaded = bool(getattr(llm, "loaded", False)) if llm is not None else False
    idle = _enhancer_idle_seconds()
    return {
        "backend": backend,
        "model": None if backend == "endpoint" else app_state.model_store.status("enhancer"),
        "loaded": loaded,
        "can_unload": backend != "endpoint",
        "idle_minutes": round(idle / 60, 1) if (backend == "llama" and idle > 0) else None,
        "max_guidance": MAX_GUIDANCE_CHARS,
    }


def _enhancer_idle_seconds() -> float:
    """How long the enhancer's server may sit unused before it is stopped."""
    try:
        return max(0.0, float(os.environ.get("CANDYECHO_ENHANCER_IDLE_MINUTES", "10")) * 60)
    except ValueError:
        return 600.0


def _enhancer_llama_server(app_state) -> EngineServer:
    """The llama.cpp server for the GGUF enhancer, built once the files exist."""
    server = getattr(app_state, "enhancer_server", None)
    if server is not None:
        return server
    store: ModelStore = app_state.model_store
    spec = store.spec("enhancer")
    model = find_gguf(store.repo_dir("enhancer", 0), (spec.repos[0].allow_patterns or (None,))[0])
    runtime_dir = store.repo_dir("enhancer", 1) if len(spec.repos) > 1 else None
    binary = find_llama_server(runtime_dir)
    if model is None:
        raise EnhancerUnavailable(
            "The tag-enhancer model is not downloaded yet. Press its Download button first.",
        )
    if binary is None:
        raise EnhancerUnavailable(
            (
                "llama.cpp's server was not found. Install llama.cpp so that `llama-server` "
                "is on PATH, or set CANDYECHO_LLAMA_SERVER to its full path."
            ),
        )
    server = EngineServer(llama_server_config(binary, model), log_dir="logs")
    app_state.enhancer_server = server
    return server


def get_enhancer(app_state):
    """Build the tag enhancer on first use (the LLM itself loads on first call)."""
    enhancer = getattr(app_state, "enhancer", None)
    if enhancer is not None:
        return enhancer
    from .tag_enhancer import ManagedLlamaLLM, OpenAICompatLLM, TagEnhancer, TransformersLLM

    backend = enhancer_backend()
    store: ModelStore = app_state.model_store
    if backend == "endpoint":
        llm = OpenAICompatLLM(
            _ENHANCER_URL,
            model=os.environ.get("CANDYECHO_ENHANCER_ENDPOINT_MODEL", "local-model"),
            api_key=os.environ.get("CANDYECHO_ENHANCER_API_KEY") or None,
        )
    else:
        if not store.is_ready("enhancer"):
            raise EnhancerUnavailable(
                "The tag-enhancer model is not downloaded yet. Press its Download button first.",
            )
        if backend == "transformers":
            llm = TransformersLLM(
                str(store.repo_dir("enhancer")),
                device=os.environ.get("CANDYECHO_ENHANCER_DEVICE", "cuda"),
            )
        else:
            llm = ManagedLlamaLLM(
                _enhancer_llama_server(app_state), idle_seconds=_enhancer_idle_seconds()
            )
    enhancer = TagEnhancer(llm)
    app_state.enhancer = enhancer
    return enhancer


def enhance(app_state, text: str, guidance: str) -> dict:
    """Tag a script, one run at a time."""
    enhancer = get_enhancer(app_state)
    with _enhancer_lock:
        return enhancer.enhance(text, guidance).as_dict()


def unload_enhancer(app_state) -> None:
    """Take the tag-enhancer model out of VRAM. It reloads on next use."""
    enhancer = getattr(app_state, "enhancer", None)
    llm = getattr(enhancer, "llm", None)
    with _enhancer_lock:        # never under a tagging run
        if llm is not None and hasattr(llm, "unload"):
            llm.unload()
        else:
            server = getattr(app_state, "enhancer_server", None)
            if server is not None:
                server.stop()
