"""How closely generated audio matches the voice sample, and saying so."""
import logging

from .engines import Engine
from .take_verification import get_speaker_similarity, reference_audio_for
from .voice_manager import VoiceManager

logger = logging.getLogger(__name__)


def voice_scoring(app_state, engine: Engine | None, voice_manager: VoiceManager,
                  voice_name: str, selector, speaker_audio):
    """(scorer, reference audio) for rating finished chunks against the sample.

    Reuses best-of-N's model and reference when that is on; otherwise loads the
    small speaker model by itself. Never fatal: a generation without a score is
    still a generation.
    """
    try:
        if selector is not None and selector.speaker_similarity is not None:
            scorer = selector.speaker_similarity
        elif selector is not None:
            return None, speaker_audio      # speaker check switched off
        elif getattr(app_state, "voice_scoring_failed", False):
            return None, speaker_audio      # do not retry a failed load every run
        else:
            scorer = get_speaker_similarity(app_state)
        if speaker_audio is None:
            speaker_audio = reference_audio_for(engine, voice_manager, voice_name)
        return scorer, speaker_audio
    except Exception as e:
        app_state.voice_scoring_failed = True
        logger.warning(f"Voice match will not be reported until restart: {e}")
        return None, speaker_audio


def describe_selection(index: int, total: int, verification: dict | None,
                        voice_match: float | None) -> str:
    """One terminal line per finished chunk: which take was kept and why."""
    parts = [f"Chunk {index + 1}/{total}"]
    if verification:
        candidates = verification.get("candidates") or []
        best = next((c for c in candidates if c["index"] == verification["winner"]), None)
        kept = f"kept take {verification['winner'] + 1} of {len(candidates)}"
        if verification.get("chosen_for_voice"):
            kept += " (picked for voice)"
        parts.append(kept)
        if best is not None and best.get("wer") is not None:
            parts.append(f"word error {best['wer'] * 100:.1f}%")
        sims = [c["speaker_similarity"] for c in candidates
                if c.get("speaker_similarity") is not None]
        if voice_match is not None and len(sims) > 1:
            parts.append(
                f"voice match {voice_match * 100:.1f}% "
                f"(takes {min(sims) * 100:.1f}-{max(sims) * 100:.1f}%)"
            )
            return " · ".join(parts)
        if not verification.get("acceptable", True):
            parts.append("below the accept threshold")
    if voice_match is not None:
        parts.append(f"voice match {voice_match * 100:.1f}%")
    return " · ".join(parts)


def voice_match_summary(scores: list[tuple[int, float, float]]) -> dict | None:
    """Whole-output voice match from (chunk, score, seconds), weighted by length."""
    if not scores:
        return None
    seconds = sum(d for _, _, d in scores)
    if seconds > 0:
        mean = sum(s * d for _, s, d in scores) / seconds
    else:
        mean = sum(s for _, s, _ in scores) / len(scores)
    low_chunk, low, _ = min(scores, key=lambda item: item[1])
    return {
        "mean": round(mean, 4),
        "lowest": round(low, 4),
        "lowest_chunk": low_chunk,
        "chunks": len(scores),
    }
