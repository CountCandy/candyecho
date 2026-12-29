"""Loading and describing the models that judge best-of-N takes.

The scoring itself lives in ``transcript_verifier``.
"""
import logging
import os
import threading

import torchaudio

from .engines import ECHO_SAMPLE_RATE, Engine
from .remote_engines import EngineError
from .voice_manager import VoiceManager

logger = logging.getLogger(__name__)

# Model choices are env-configurable so they can be swapped without editing code.
# Set any of these to an empty string (or "none") to drop that component.
_VERIFY_WHISPER = os.environ.get("CANDYECHO_VERIFY_WHISPER", "jordand/whisper-d-v1a")
_VERIFY_CTC = os.environ.get("CANDYECHO_VERIFY_CTC", "facebook/wav2vec2-large-960h-lv60-self")
_VERIFY_SPEAKER = os.environ.get("CANDYECHO_VERIFY_SPEAKER", "microsoft/wavlm-base-plus-sv")
VERIFY_DEVICE = os.environ.get("CANDYECHOVERIFY_DEVICE", "cuda")

_verifier_lock = threading.Lock()


def _model_or_none(value: str) -> str | None:
    value = (value or "").strip()
    return None if value.lower() in ("", "none", "off", "false") else value


def get_selector(app_state, accept_threshold: float, prefer_voice: bool = False):
    """Build the candidate selector once, on first use.

    Loading WhisperD plus a CTC model plus a speaker-similarity model costs
    several GB and a noticeable startup delay, so nobody pays for it unless they
    actually switch verification on.
    """
    selector = getattr(app_state, "selector", None)
    if selector is not None:
        selector.accept_threshold = accept_threshold
        selector.prefer_voice = prefer_voice
        return selector

    with _verifier_lock:
        selector = getattr(app_state, "selector", None)
        if selector is None:
            from .transcript_verifier import build_selector

            logger.info("Loading take-verification models (first use)...")
            selector = build_selector(
                whisper_model=_model_or_none(_VERIFY_WHISPER),
                ctc_model=_model_or_none(_VERIFY_CTC),
                speaker_model=_model_or_none(_VERIFY_SPEAKER),
                device=VERIFY_DEVICE,
                accept_threshold=accept_threshold,
            )
            app_state.selector = selector
            logger.info(
                "Take verification ready: "
                + ", ".join(t.name for t in selector.transcribers)
            )
    selector.accept_threshold = accept_threshold
    selector.prefer_voice = prefer_voice
    return selector


def load_reference_audio(voice_manager: VoiceManager, voice_name: str):
    """Load a voice's reference waveform for the speaker-similarity check."""
    path = voice_manager.get_voice_path(voice_name)
    if path is None:
        return None
    try:
        from longecho._vendor.echo_tts import load_audio

        return load_audio(str(path))
    except Exception as e:
        logger.warning(f"Could not load reference audio for '{voice_name}': {e}")
        return None


def reference_audio_for(engine: Engine | None, voice_manager: VoiceManager, voice_name: str):
    """Reference waveform for the speaker-similarity check, at the engine's rate."""
    audio = load_reference_audio(voice_manager, voice_name)
    if audio is not None and engine is not None and engine.sample_rate != ECHO_SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, ECHO_SAMPLE_RATE, engine.sample_rate)
    return audio


def get_speaker_similarity(app_state):
    """The speaker-embedding model, shared with best-of-N when that is loaded."""
    selector = getattr(app_state, "selector", None)
    if selector is not None and selector.speaker_similarity is not None:
        return selector.speaker_similarity
    similarity = getattr(app_state, "speaker_similarity", None)
    if similarity is not None:
        return similarity
    model_id = _model_or_none(_VERIFY_SPEAKER)
    if model_id is None:
        raise EngineError(
            "The speaker-similarity model is switched off (CANDYECHO_VERIFY_SPEAKER), "
            "so clips cannot be scored."
        )
    with _verifier_lock:
        similarity = getattr(app_state, "speaker_similarity", None)
        if similarity is None:
            from .transcript_verifier import SpeakerSimilarity

            similarity = SpeakerSimilarity(model_id=model_id, device=VERIFY_DEVICE)
            app_state.speaker_similarity = similarity
    return similarity


def get_cross_checker(app_state):
    """The CTC transcriber on its own, shared with best-of-N when that is loaded.

    None when it is switched off or cannot be loaded: a second opinion is worth
    having, not worth failing for.
    """
    model_id = _model_or_none(_VERIFY_CTC)
    if model_id is None:
        return None
    selector = getattr(app_state, "selector", None)
    for transcriber in selector.transcribers if selector is not None else ():
        if transcriber.name == model_id.rsplit("/", 1)[-1]:
            return transcriber
    checker = getattr(app_state, "cross_checker", None)
    if checker is not None:
        return checker
    with _verifier_lock:
        try:
            from .transcript_verifier import CTCTranscriber

            app_state.cross_checker = CTCTranscriber(model_id, device=VERIFY_DEVICE)
        except Exception as e:
            logger.warning(f"Transcripts will not be cross-checked: {e}")
            return None
    return app_state.cross_checker


def describe_models(app_state) -> dict:
    """Which models are configured, and which of them actually loaded."""
    selector = getattr(app_state, "selector", None)
    return {
        "configured": {
            "whisper": _model_or_none(_VERIFY_WHISPER),
            "ctc": _model_or_none(_VERIFY_CTC),
            "speaker": _model_or_none(_VERIFY_SPEAKER),
            "device": VERIFY_DEVICE,
        },
        "ready": selector is not None,
        "loaded": [t.name for t in selector.transcribers] if selector else [],
        "speaker_loaded": bool(selector and selector.speaker_similarity),
    }
