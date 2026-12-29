"""Request bodies accepted by the HTTP API."""
import logging

from pydantic import BaseModel, Field

from .take_verification import DEFAULT_VERIFY_THRESHOLD
from .text_cleaner import clean_text
from .text_normalizer import NormalizationLevel

logger = logging.getLogger(__name__)

# Longest text accepted for import, cleaning preview and generation alike, so a
# book that loads is a book that generates. Roughly 100 hours of audio.
MAX_TEXT_CHARS = 5_000_000


class CleaningOptions(BaseModel):
    """Textbook cleaning settings sent by the UI panel.

    Applied before text normalization, so page furniture and footnote markers
    are gone before the segmenter turns line breaks into pauses.
    """

    enabled: bool = Field(True)
    preset: str = Field("textbook")
    rules: dict[str, bool] = Field(default_factory=dict)
    substitutions: dict[str, str] = Field(default_factory=dict)

    def apply(self, text: str) -> str:
        if not self.enabled:
            return text
        result = clean_text(
            text,
            preset=self.preset,
            overrides=self.rules,
            substitutions=self.substitutions,
        )
        removed = sum(r.count for r in result.report)
        if removed:
            logger.info(
                f"Cleaning removed {removed} items "
                f"({result.chars_before} -> {result.chars_after} chars)"
            )
        return result.text


class CleanTextRequest(BaseModel):
    text: str = Field("", max_length=MAX_TEXT_CHARS)
    preset: str = Field("textbook")
    rules: dict[str, bool] = Field(default_factory=dict)
    substitutions: dict[str, str] = Field(default_factory=dict)


class GenerateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    voice: str = Field(..., min_length=1)
    normalization_level: NormalizationLevel = Field("moderate")
    normalize_volume: bool = Field(False)
    clean_audio: bool = Field(False)
    # Textbook cleaning (page furniture, footnote markers, split sentences).
    # Omitted entirely by older clients, in which case no cleaning is applied.
    cleaning: CleaningOptions | None = Field(None)
    # Optional advanced generation controls (Echo-TTS sampler knobs). Ranges are
    # validated here so a stray client value can't reach the model; omit any of
    # them to use the tuned defaults.
    seed: int | None = Field(None, ge=0, le=2_147_483_647)
    steps: int | None = Field(None, ge=8, le=64)
    cfg_text: float | None = Field(None, ge=1.0, le=8.0)
    cfg_speaker: float | None = Field(None, ge=1.0, le=15.0)
    # Echo has no sampler temperature (it is a deterministic Euler ODE solver);
    # truncation scales the initial noise, which is the nearest analogue. Lower
    # is safer and flatter, higher is more varied and more error-prone.
    truncation: float | None = Field(None, ge=0.5, le=1.5)
    # "Force Speaker" KV scaling. Upstream: "aim for the lowest scale that
    # produces the correct speaker", 1.0 being baseline and 1.5 usually enough.
    speaker_force: float | None = Field(None, ge=1.0, le=3.0)
    # Best-of-N: generate several takes per chunk and keep the one an ASR
    # ensemble says matches the text. Off by default so existing clients are
    # unaffected and nobody loads the verifier models by accident.
    verify: bool = Field(False)
    candidates: int = Field(3, ge=1, le=8)
    max_rounds: int = Field(2, ge=1, le=5)
    verify_threshold: float = Field(DEFAULT_VERIFY_THRESHOLD, ge=0.0, le=1.0)

    def sampler_overrides(self) -> dict:
        """The Echo sampler settings this request changes from the defaults."""
        params = {
            "num_steps": self.steps,
            "cfg_scale_text": self.cfg_text,
            "cfg_scale_speaker": self.cfg_speaker,
            "truncation_factor": self.truncation,
            # 1.0 is the unforced baseline.
            "speaker_kv_scale": self.speaker_force if (self.speaker_force or 0) > 1.0 else None,
        }
        return {name: value for name, value in params.items() if value is not None}


class RenameVoiceRequest(BaseModel):
    new_name: str = Field(..., min_length=1)


class SpeechRequest(BaseModel):
    """OpenAI /v1/audio/speech-compatible request body.

    `model` and `speed` are accepted for compatibility but unused (Echo-TTS has
    no speed control). `voice` must be one of the loaded voices.
    """
    input: str = Field(..., min_length=1, max_length=100000)
    voice: str = Field(..., min_length=1)
    model: str = Field("candyecho")
    response_format: str = Field("wav")
    speed: float = Field(1.0)
    normalization_level: NormalizationLevel = Field("moderate")
    normalize_volume: bool = Field(True)
    clean_audio: bool = Field(False)
    # Off by default here: this endpoint serves chat text, not book pages, and
    # textbook rules should not fire on it unless a client explicitly asks.
    cleaning: CleaningOptions | None = Field(None)
