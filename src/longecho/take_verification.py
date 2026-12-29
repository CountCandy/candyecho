"""Loading and describing the models that judge best-of-N takes.

The scoring itself lives in ``transcript_verifier``.
"""
import logging
import os
import threading

from .voice_manager import VoiceManager

logger = logging.getLogger(__name__)

DEFAULT_VERIFY_THRESHOLD = 0.10

# Model choices are env-configurable so they can be swapped without editing code.
# Set any of these to an empty string (or "none") to drop that component.
_VERIFY_WHISPER = os.environ.get("CANDYECHO_VERIFY_WHISPER", "jordand/whisper-d-v1a")
_VERIFY_CTC = os.environ.get("CANDYECHO_VERIFY_CTC", "facebook/wav2vec2-large-960h-lv60-self")
_VERIFY_SPEAKER = os.environ.get("CANDYECHO_VERIFY_SPEAKER", "microsoft/wavlm-base-plus-sv")
_VERIFY_DEVICE = os.environ.get("CANDYECHO_VERIFY_DEVICE", "cuda")

_verifier_lock = threading.Lock()


def _model_or_none(value: str) -> str | None:
    value = (value or "").strip()
    return None if value.lower() in ("", "none", "off", "false") else value


def get_selector(app_state, accept_threshold: float):
    """Build the candidate selector once, on first use.

    Loading WhisperD plus a CTC model plus a speaker-similarity model costs
    several GB and a noticeable startup delay, so nobody pays for it unless they
    actually switch verification on.
    """
    selector = getattr(app_state, "selector", None)
    if selector is not None:
        selector.accept_threshold = accept_threshold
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
                device=_VERIFY_DEVICE,
                accept_threshold=accept_threshold,
            )
            app_state.selector = selector
            logger.info(
                "Take verification ready: "
                + ", ".join(t.name for t in selector.transcribers)
            )
    selector.accept_threshold = accept_threshold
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


def load_verifier(app_state, voice_manager: VoiceManager, voice: str, threshold: float):
    """Everything a verified generation needs: (selector, reference audio)."""
    return get_selector(app_state, threshold), load_reference_audio(voice_manager, voice)


def describe_models(app_state) -> dict:
    """Which models are configured, and which of them actually loaded."""
    selector = getattr(app_state, "selector", None)
    return {
        "configured": {
            "whisper": _model_or_none(_VERIFY_WHISPER),
            "ctc": _model_or_none(_VERIFY_CTC),
            "speaker": _model_or_none(_VERIFY_SPEAKER),
            "device": _VERIFY_DEVICE,
        },
        "ready": selector is not None,
        "loaded": [t.name for t in selector.transcribers] if selector else [],
        "speaker_loaded": bool(selector and selector.speaker_similarity),
    }
