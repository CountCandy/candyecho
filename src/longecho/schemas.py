"""Request bodies accepted by the HTTP API."""
import logging
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from .engines import ECHO_KEY, Engine
from .tag_enhancer import MAX_GUIDANCE_CHARS
from .text_cleaner import clean_text
from .text_normalizer import NormalizationLevel

logger = logging.getLogger(__name__)

DEFAULT_VERIFY_THRESHOLD = 0.10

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


class GenerationSettings(BaseModel):
    """How to speak a text: everything about a generation except the text."""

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
    # Best-of-N: among takes that say the text correctly, keep the one that
    # sounds most like the reference voice rather than the most accurate.
    verify_voice: bool = Field(False)
    # Which model speaks. "echo" is the built-in default; "drama3" runs in its
    # own server. The Echo sampler knobs above are ignored by other engines,
    # and the fields below are ignored by Echo.
    engine: str = Field(ECHO_KEY, max_length=32)
    # Drama 3 sampling. Unset uses the server defaults (0.7 / 0.7).
    temperature: float | None = Field(None, ge=0.1, le=1.0)
    top_p: float | None = Field(None, ge=0.1, le=1.0)
    # Drama 3: how many of the likeliest tokens to sample from (server default
    # 30). 0, "no cap", is refused by the server unless it was started with
    # --reference-sampling, so it is not offered.
    # The fast server does not use it (see FastDramaClient).
    top_k: int | None = Field(None, ge=1, le=200)
    # Further voices from the library, recordings of the same speaker, sent as
    # additional references. Only engines that accept several use them.
    extra_voices: list[str] = Field(default_factory=list, max_length=16)
    # Chapters only: when all chunks exist, go over them and improve the weak ones.
    polish: bool = Field(False)

    def sampler_overrides(self, engine: Engine | None) -> dict:
        """The sampler settings this request changes from the engine's defaults."""
        if engine is not None:
            params = {name: getattr(self, name, None) for name in engine.params}
            return {name: value for name, value in params.items() if value not in (None, "")}
        params = {
            "num_steps": self.steps,
            "cfg_scale_text": self.cfg_text,
            "cfg_scale_speaker": self.cfg_speaker,
            "truncation_factor": self.truncation,
            # 1.0 is the unforced baseline.
            "speaker_kv_scale": self.speaker_force if (self.speaker_force or 0) > 1.0 else None,
        }
        return {name: value for name, value in params.items() if value is not None}


class GenerateRequest(GenerationSettings):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)


class RenameVoiceRequest(BaseModel):
    new_name: str = Field(..., min_length=1)


class SpeechRequest(BaseModel):
    """OpenAI /v1/audio/speech-compatible request body.

    `model` selects the engine: "drama3" uses Drama 3 (which must be downloaded,
    and is started on demand); anything else, including the default
    "candyecho", uses Echo. `speed` is accepted for compatibility but
    unused. `voice` must be one of the loaded voices.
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


class AutostartBody(BaseModel):
    enabled: bool


class EngineServerBody(BaseModel):
    server: str = Field(..., max_length=32)


class TranscriptBody(BaseModel):
    text: str = Field("", max_length=4000)


class EnhanceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=100000)
    # The user's own notes on how to tag: who is speaking, how heavy a hand.
    guidance: str = Field("", max_length=MAX_GUIDANCE_CHARS)


class RedoRequest(BaseModel):
    # Leave unset for a fresh random take; set it to reproduce one.
    seed: int | None = Field(None, ge=0, le=2_147_483_647)


# Two sentences with a spread of vowels, stops and a question, short enough to
# generate quickly and long enough for a stable speaker embedding.
AUDITION_LINE = (
    "I looked everywhere for the grey fox, but nobody had seen a thing. "
    "Strange, isn't it, how quickly the whole town forgot?"
)
AUDITION_MAX_VOICES = 6


class AuditionRequest(BaseModel):
    engine: str = Field("drama3", max_length=32)
    # Recordings of one speaker to compare, alone and in combination.
    voices: list[str] = Field(..., min_length=1, max_length=AUDITION_MAX_VOICES)
    text: str | None = Field(None, max_length=400)
    takes: int = Field(2, ge=1, le=4)
    seed: int | None = Field(None, ge=0, le=2_147_483_647)


class NewBookRequest(BaseModel):
    title: str = Field("", max_length=300)
    author: str = Field("", max_length=300)
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)


class UpdateBookRequest(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=300)
    author: str | None = Field(None, max_length=300)


class UpdateChapterRequest(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=300)
    text: str | None = Field(None, max_length=MAX_TEXT_CHARS)
    narrate: bool | None = None


class SplitChapterRequest(BaseModel):
    # Both halves rather than a position: the editor may hold unsaved changes,
    # and a browser does not count characters the way Python does.
    before: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    after: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    title: str = Field(..., min_length=1, max_length=300)


class ExportRequest(BaseModel):
    # Put unticked pages in the ebook too, though nothing is read out for them.
    include_unnarrated: bool = False
    # Leave out chapters that are not finished instead of refusing.
    partial: bool = False


class QueueRequest(BaseModel):
    book_id: str
    # Leave out for every chapter that still needs narrating.
    chapter_ids: list[str] | None = None
    settings: GenerationSettings
    restart: bool = False
    # Only run the quality pass, on chapters that are already narrated.
    polish_only: bool = False


class ChooseClipsRequest(BaseModel):
    key: str = Field(..., max_length=100)


class SaveClipsRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    # Clip ids, the main one first.
    clips: list[str] = Field(..., min_length=1, max_length=8)


class NotificationSettings(BaseModel):
    desktop: bool = True
    # An ntfy address such as https://ntfy.sh/your-topic. Empty for none.
    phone: str = Field("", max_length=300)


class ChapterVoiceRequest(BaseModel):
    chapter_ids: list[str] = Field(..., min_length=1, max_length=10_000)
    # A voice, "set:<id>", or empty for the one chosen on the page.
    voice: str = Field("", max_length=300)


class VoiceSetRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    voice: str = Field(..., min_length=1, max_length=300)
    # More clips of the same speaker, for engines that take several.
    extra_voices: list[str] = Field(default_factory=list, max_length=16)


class MoveChapterRequest(BaseModel):
    by: int = Field(..., ge=-10_000, le=10_000)     # places later in the book; negative: earlier


class LLMSettings(BaseModel):
    url: str = Field("", max_length=500)            # empty: not connected
    model: str = Field("", max_length=300)
    # Leave out to keep the saved one.
    api_key: str | None = Field(None, max_length=1000)
    # How much of a chapter the model gets at a time.
    part_chars: int = Field(6000, ge=1000, le=MAX_TEXT_CHARS)


class EditScriptRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    instruction: str = Field(..., min_length=1, max_length=4000)
    title: str = Field("", max_length=300)


# Shown on the page only, so anything printable goes; spaces around it do not count.
CharacterName = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80, pattern=r"^[^\x00-\x1f]+$")
]


class NewCharacterRequest(BaseModel):
    name: CharacterName


class RenameCharacterRequest(BaseModel):
    name: str = Field(..., max_length=80)
    new_name: CharacterName


class MoveClipsRequest(BaseModel):
    voices: list[str] = Field(..., min_length=1, max_length=10_000)
    character: str = Field("", max_length=80)       # empty: unsorted
