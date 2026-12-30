"""The optional engines (currently Drama 3) as CandyEcho sees them.

Each ``Engine`` bundles the three things the rest of the app needs to treat a
remote model like the built-in one: where its weights live (``ModelStore``),
the server that runs it (``EngineServer``) and a generator that speaks to that
server (``RemoteAudioGenerator``).

Drama 3 can be run by either of two servers. They load the same weights and are
one engine to everything else, saved batches included; ``Engine.use_server`` swaps
which of them is behind it.

Echo is not in this registry. It is loaded in-process at startup and is always
available, so it only appears in the status listing as a fixed entry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .drama_markup import prepare_drama_chunks, strip_drama_markup
from .engine_servers import DRAMA3_FAST, STATE_READY, EngineServer, load_engine_configs
from .model_store import STATE_READY as MODEL_READY
from .model_store import ModelStore
from .remote_engines import (
    REMOTE_ID_BASE,
    DramaClient,
    FastDramaClient,
    RemoteAudioGenerator,
)

logger = logging.getLogger(__name__)

ECHO_KEY = "echo"
ECHO_SAMPLE_RATE = 44_100


@dataclass
class ServerChoice:
    """One of the servers that can run an engine."""

    label: str
    server: EngineServer
    client: Any


@dataclass
class Engine:
    key: str
    label: str
    blurb: str
    sample_rate: int
    model_key: str
    server: EngineServer
    generator: RemoteAudioGenerator
    # Names of the request fields this engine understands.
    params: tuple[str, ...]
    supports_tags: bool = False
    # (min, max) characters per chunk. Larger than Echo's because these engines
    # have no 30-second cap, and fewer chunks means fewer audible joins.
    chunk_chars: tuple[int, int] = (300, 450)
    # With best-of-N on, chunks must fit the verifier's 30-second window.
    verify_chunk_chars: tuple[int, int] = (220, 330)
    # How many further recordings of the speaker can be sent with the main one.
    max_extra_references: int = 0
    # The servers there are to choose from, and which is in use. ``server``,
    # ``params`` and the generator's client are always those of the one in use.
    choices: dict[str, ServerChoice] = field(default_factory=dict)
    choice: str = ""

    def use_server(self, name: str) -> None:
        picked = self.choices[name]
        self.choice = name
        self.server = picked.server
        self.params = picked.client.PARAMS
        self.generator.use(picked.client, picked.server.config.parallel)

    def chunk_limits(self, verify: bool) -> tuple[int, int]:
        return self.verify_chunk_chars if verify else self.chunk_chars

    def spoken_text(self, text: str) -> str:
        """Chunk text with engine markup removed (for subtitles)."""
        return strip_drama_markup(text) if self.supports_tags else text


def build_engines(
    store: ModelStore,
    log_dir: Path | str = "logs",
    overrides_path: Path | str = "engines.json",
    chosen_servers: dict[str, str] | None = None,
) -> dict[str, Engine]:
    model_dirs = {"drama3": store.model_dir("drama3")}
    configs = load_engine_configs(model_dirs, overrides_path=overrides_path)

    def choice(label: str, client_class: type[DramaClient], key: str) -> ServerChoice:
        config = configs[key]
        return ServerChoice(label, EngineServer(config, log_dir=log_dir), client_class(config.url))

    drama_servers = {
        "standard": choice("Standard: one line at a time", DramaClient, "drama3"),
        "fast": choice("Fast: many lines at once", FastDramaClient, DRAMA3_FAST),
    }
    standard = drama_servers["standard"]

    engines = {
        "drama3": Engine(
            key="drama3",
            label="Fish Audio Drama 3",
            blurb="Directable performances: bracketed directions, sounds and word tags.",
            sample_rate=DramaClient.sample_rate,
            model_key="drama3",
            server=standard.server,
            generator=RemoteAudioGenerator(
                standard.client,
                id_base=REMOTE_ID_BASE,
                prepare_chunks=prepare_drama_chunks,
                spoken_text=strip_drama_markup,
            ),
            params=standard.client.PARAMS,
            supports_tags=True,
            # The server splits a long request itself and carries context
            # between its pieces, so a big chunk here keeps delivery continuous.
            chunk_chars=(450, 700),
            max_extra_references=8,
            choices=drama_servers,
        ),
    }
    for engine in engines.values():
        wanted = (chosen_servers or {}).get(engine.key)
        engine.use_server(wanted if wanted in engine.choices else next(iter(engine.choices)))
    return engines


def echo_status(loaded: bool = True) -> dict[str, Any]:
    return {
        # False while Echo is parked off the GPU to free VRAM.
        "loaded": loaded,
        "max_extra_references": 0,
        "key": ECHO_KEY,
        "label": "Echo-TTS",
        "blurb": "Built in. Clones from audio alone and keeps long reads seamless.",
        "sample_rate": ECHO_SAMPLE_RATE,
        "needs_transcript": False,
        "supports_tags": False,
        "params": ["steps", "cfg_text", "cfg_speaker", "truncation", "speaker_force"],
        "ready": True,
        "model": None,
        "server": None,
    }


def engine_status(engine: Engine, store: ModelStore, autostart: bool = False) -> dict[str, Any]:
    """Everything the UI needs to draw one engine's card (does a health probe)."""
    model = store.status(engine.model_key)
    server = engine.server.state()
    return {
        "key": engine.key,
        "label": engine.label,
        "blurb": engine.blurb,
        "sample_rate": engine.sample_rate,
        "needs_transcript": True,
        "supports_tags": engine.supports_tags,
        "max_extra_references": engine.max_extra_references,
        # Started as soon as CandyEcho launches, if its weights are present.
        "autostart": autostart,
        "params": list(engine.params),
        # An externally started server is usable even if CandyEcho did not
        # download the weights itself.
        "ready": server["state"] == STATE_READY,
        "can_generate": server["state"] == STATE_READY or model["state"] == MODEL_READY,
        "model": model,
        "server": server,
        "servers": [
            {"key": name, "label": choice.label, "setup": choice.server.config.setup_hint}
            for name, choice in engine.choices.items()
        ],
        "server_choice": engine.choice,
        # How many lines it speaks at a time.
        "parallel": engine.generator.parallel,
    }
