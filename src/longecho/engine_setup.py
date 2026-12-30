"""Getting an engine ready to speak in a voice.

Echo may have been parked off the GPU. A remote engine needs its server running,
and the voice's reference clip with a transcript. ``setup_run`` covers both and
reports what it is waiting on as plain ``status`` events.
"""
import asyncio
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator

import torch

from .engines import ECHO_KEY, ECHO_SAMPLE_RATE, Engine
from .remote_engines import EngineError, SetupError, wav_to_tensor
from .schemas import DEFAULT_VERIFY_THRESHOLD
from .take_verification import VERIFY_DEVICE, get_selector, reference_audio_for
from .voice_manager import VoiceManager
from .voice_match import voice_scoring
from .voice_transcripts import ReferenceClip, VoiceReference, reference_clip

logger = logging.getLogger(__name__)

# Plain Whisper, not the WhisperD used for take verification: a reference
# transcript should be the words alone, without speaker tags or event marks.
TRANSCRIBE_MODEL = os.environ.get("CANDYECHOTRANSCRIBE_MODEL", "openai/whisper-large-v3-turbo")
_transcriber_lock = threading.Lock()
_TRANSCRIPT_NOISE_RE = re.compile(r"\[S\d+\]|\((?:laughs|coughs|sighs)\)", re.IGNORECASE)


def get_reference_transcriber(app_state):
    """Load the ASR model used to transcribe reference clips, on first use."""
    transcriber = getattr(app_state, "reference_transcriber", None)
    if transcriber is not None:
        return transcriber
    with _transcriber_lock:
        transcriber = getattr(app_state, "reference_transcriber", None)
        if transcriber is None:
            from .transcript_verifier import WhisperTranscriber

            transcriber = WhisperTranscriber(model_id=TRANSCRIBE_MODEL, device=VERIFY_DEVICE)
            app_state.reference_transcriber = transcriber
    return transcriber


def transcribe_voice_clip(app_state, wav_path: Path) -> str:
    """Transcribe exactly the clip that will be sent to the engine."""
    audio, rate = wav_to_tensor(reference_clip(wav_path))
    text = get_reference_transcriber(app_state).transcribe(audio[0], rate)
    text = " ".join(_TRANSCRIPT_NOISE_RE.sub(" ", text or "").split())
    if not text:
        raise SetupError(
            "No speech was recognised in the reference clip. Type its transcript "
            "in by hand under the voice list."
        )
    return text


_echo_lock = threading.Lock()


def set_echo_loaded(app_state, loaded: bool) -> None:
    """Move the Echo model onto the GPU, or park it in system RAM.

    Parking frees Echo's VRAM for the other engines without a restart. The
    small autoencoder stays on the GPU so voices can still be added, and
    moving the model back takes seconds rather than a reload from disk.
    """
    with _echo_lock:
        if getattr(app_state, "echo_loaded", True) == loaded:
            return
        model = app_state.echo_model
        if loaded:
            model.to(app_state.echo_device)
        else:
            model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        app_state.echo_loaded = loaded
        logger.info("Echo moved onto the GPU" if loaded else "Echo parked off the GPU")


async def ensure_echo_loaded(app_state) -> AsyncGenerator[dict, None]:
    """Bring Echo back onto the GPU if it was parked, telling the user."""
    if getattr(app_state, "echo_loaded", True):
        return
    yield {"type": "status", "message": "Loading Echo back onto the GPU..."}
    await asyncio.to_thread(set_echo_loaded, app_state, True)


async def _clip_for(app_state, voice_manager: VoiceManager, voice_name: str) -> AsyncGenerator:
    """Reference clip and transcript for one voice, transcribing on first use.

    Yields ``status`` events while it works and finally a ``ReferenceClip``.
    """
    wav_path = voice_manager.get_voice_path(voice_name)
    if wav_path is None:
        raise SetupError(f"The reference audio for '{voice_name}' is missing.")
    transcript = app_state.transcripts.get(voice_name)
    if not transcript:
        yield {
            "type": "status",
            "message": f"Transcribing the reference clip for '{voice_name}' "
                       "(first use; the speech-recognition model may need to download)...",
        }
        transcript = await asyncio.to_thread(transcribe_voice_clip, app_state, wav_path)
        app_state.transcripts.set(voice_name, transcript)
    clip = await asyncio.to_thread(reference_clip, wav_path)
    yield ReferenceClip(wav_bytes=clip, transcript=transcript, name=voice_name)


async def ensure_server(app_state, engine: Engine) -> AsyncGenerator[dict, None]:
    """Get a remote engine's server running, reporting the wait.

    Raises ``EngineError`` with a user-facing message if it cannot run.
    """
    if await asyncio.to_thread(engine.server.is_healthy):
        return
    _require_download(app_state, engine)
    yield {
        "type": "status",
        "message": f"Starting the {engine.label} server. Loading the model can "
                   "take a few minutes...",
    }
    try:
        await asyncio.to_thread(engine.server.wait_ready)
    except RuntimeError as e:
        raise EngineError(str(e)) from e


def _require_download(app_state, engine: Engine) -> None:
    if not app_state.model_store.is_ready(engine.model_key):
        raise SetupError(
            f"{engine.label} is not downloaded yet. Pick it in the Engine section "
            "and press Download."
        )


async def prepare_remote_engine(
    app_state,
    engine: Engine,
    voice_manager: VoiceManager,
    voice_name: str,
    out: dict,
    extra_voices: list[str] | tuple[str, ...] = (),
) -> AsyncGenerator[dict, None]:
    """Get a remote engine ready for a voice, reporting what it is waiting on.

    Yields ``status`` events (transcribing the reference, starting the server)
    and leaves the ``VoiceReference`` in ``out["reference"]``. Raises
    ``EngineError`` with a user-facing message if the engine cannot be used.
    """
    # Before transcribing anything: a missing download is the first thing to say.
    if not await asyncio.to_thread(engine.server.is_healthy):
        _require_download(app_state, engine)

    main: ReferenceClip | None = None
    async for item in _clip_for(app_state, voice_manager, voice_name):
        if isinstance(item, ReferenceClip):
            main = item
        else:
            yield item

    # Further recordings of the same speaker, for engines that take several.
    extras: list[ReferenceClip] = []
    known = set(voice_manager.get_voice_names())
    for name in dict.fromkeys(extra_voices):  # de-duplicated, order kept
        if len(extras) >= engine.max_extra_references:
            break
        if name == voice_name or name not in known:
            continue
        async for item in _clip_for(app_state, voice_manager, name):
            if isinstance(item, ReferenceClip):
                extras.append(item)
            else:
                yield item

    async for event in ensure_server(app_state, engine):
        yield event

    out["reference"] = VoiceReference(
        name=voice_name,
        wav_bytes=main.wav_bytes,
        transcript=main.transcript,
        extras=tuple(extras),
    )


@dataclass
class RunSetup:
    """Everything ``run_job`` needs besides the job itself."""

    engine: Engine | None                  # None is Echo
    generator: Any                         # AudioGenerator or RemoteAudioGenerator
    voice_args: tuple                      # what that generator clones from
    sample_rate: int = ECHO_SAMPLE_RATE
    extra_voices: list[str] = field(default_factory=list)  # those actually used
    selector: Any = None
    speaker_audio: Any = None
    voice_scorer: Any = None

    @property
    def continues_audio(self) -> bool:
        """Only Echo carries on from the previous chunk's audio."""
        return self.engine is None

    @property
    def parallel(self) -> int:
        """How many takes can be asked for at once. With Echo, a second stops the first."""
        return self.generator.parallel if self.engine else 1


def find_engine(app_state, key: str) -> Engine | None:
    """The remote engine for a key, None for Echo. Raises if there is no such engine."""
    if key == ECHO_KEY:
        return None
    engine = app_state.engines.get(key)
    if engine is None:
        raise SetupError(f"Engine '{key}' is not available")
    return engine


async def setup_run(
    app_state, voice: str, settings: dict, out: dict
) -> AsyncGenerator[dict, None]:
    """Prepare the engine, voice and checks described by a job's settings.

    Yields ``status`` and ``progress`` events, then leaves a ``RunSetup`` in
    ``out["run"]``. Raises ``EngineError`` with a user-facing message.
    """
    voice_manager: VoiceManager = app_state.voice_manager
    engine = find_engine(app_state, settings.get("engine", ECHO_KEY))

    if engine is None:
        voice_args = voice_manager.get_voice(voice)
        async for event in ensure_echo_loaded(app_state):
            yield event
        run = RunSetup(None, app_state.audio_generator, tuple(voice_args))
    else:
        prepared: dict = {}
        async for event in prepare_remote_engine(
            app_state, engine, voice_manager, voice, prepared, settings.get("extra_voices") or []
        ):
            yield event
        reference: VoiceReference = prepared["reference"]
        run = RunSetup(
            engine, engine.generator, (reference,), engine.sample_rate,
            [clip.name for clip in reference.extras],
        )

    if settings.get("verify"):
        try:
            # First use downloads several GB of ASR weights, so say so rather
            # than letting the UI look hung.
            if getattr(app_state, "selector", None) is None:
                yield {
                    "type": "progress",
                    "message": "Loading take-verification models (first run downloads several GB)...",
                }
            run.selector = await asyncio.to_thread(
                get_selector, app_state,
                # Jobs saved before the threshold was recorded used the default.
                float(settings.get("verify_threshold", DEFAULT_VERIFY_THRESHOLD)),
                bool(settings.get("verify_voice")),
            )
            run.speaker_audio = await asyncio.to_thread(
                reference_audio_for, engine, voice_manager, voice
            )
        except Exception as e:
            raise SetupError(f"Take verification unavailable: {e}") from e

    run.voice_scorer, run.speaker_audio = await asyncio.to_thread(
        voice_scoring, app_state, engine, voice_manager, voice, run.selector, run.speaker_audio
    )
    out["run"] = run
