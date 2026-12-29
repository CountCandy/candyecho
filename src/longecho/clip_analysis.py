"""Cutting a long recording into candidate voice clips, and measuring them.

A good reference clip starts and ends at a pause, lasts 10 to 28 seconds, and is
clean: little background noise, no clipping, no muffled telephone sound. All of
that can be measured from the waveform. Who is speaking and what they say is
judged later, by models (``clip_finder``).

Audio comes in as a flat array of 16-bit mono samples, which may be a memory map
of many hours. It is read a minute at a time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 44_100

# Fish Audio asks for 10-30 second samples and recommends 15-20.
MIN_SECONDS, IDEAL_SECONDS, MAX_SECONDS = 10.0, 18.0, 28.0
# A file no longer than one clip was cut by hand, and is taken as it is.
MIN_WHOLE_SECONDS = 4.0

FRAME_SECONDS = 0.02
_FRAME = int(SAMPLE_RATE * FRAME_SECONDS)
_BLOCK_FRAMES = int(60 / FRAME_SECONDS)

# A gap this long is a pause; sentences are usually followed by a longer one.
_PAUSE_SECONDS = 0.25
_SENTENCE_PAUSE_SECONDS = 0.45
# The model copies pauses, so a clip should not contain a dead stretch.
_LONGEST_PAUSE_SECONDS = 1.3
# Kept around the speech, so that no word is cut into.
_PADDING_SECONDS = 0.15

# Below these a clip is not worth trying, however good the rest of it is.
MIN_SNR_DB = 15.0
MAX_CLIPPED = 0.0005


@dataclass
class Measures:
    """What the waveform says about a clip."""

    snr_db: float           # speech level above the background between words
    clipped: float          # share of samples at full scale
    treble_db: float        # 5-8 kHz against 1-4 kHz: low means muffled
    unevenness_db: float    # how much the speaking level wanders
    speech: float           # share of the clip that is speech

    @property
    def problem(self) -> str | None:
        """Why the clip should not be used at all, or None."""
        if self.snr_db < MIN_SNR_DB:
            return "background noise"
        if self.clipped > MAX_CLIPPED:
            return "distorted (too loud when recorded)"
        if self.speech < 0.5:
            return "mostly silence"
        return None


@dataclass
class Span:
    start: float            # seconds
    end: float
    measures: Measures

    @property
    def seconds(self) -> float:
        return self.end - self.start


def frame_levels(pcm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(level in dB, number of full-scale samples) of every 20 ms frame."""
    count = len(pcm) // _FRAME
    levels = np.empty(count, dtype=np.float32)
    clipped = np.empty(count, dtype=np.int32)
    for first in range(0, count, _BLOCK_FRAMES):
        last = min(count, first + _BLOCK_FRAMES)
        block = np.asarray(pcm[first * _FRAME:last * _FRAME], dtype=np.float32).reshape(-1, _FRAME)
        power = np.mean(np.square(block / 32768.0), axis=1)
        levels[first:last] = 10 * np.log10(power + 1e-10)
        clipped[first:last] = np.count_nonzero(np.abs(block) >= 32700, axis=1)
    return levels, clipped


def find_speech(levels: np.ndarray) -> np.ndarray:
    """Which frames are speech, judged against the level of the minute around them.

    A fixed threshold would fail on the first quiet recording. This one sits a
    third of the way up from the background to the speech.
    """
    speech = np.zeros(len(levels), dtype=bool)
    for first in range(0, len(levels), _BLOCK_FRAMES):
        block = levels[first:first + _BLOCK_FRAMES]
        around = levels[max(0, first - _BLOCK_FRAMES // 2):first + _BLOCK_FRAMES * 3 // 2]
        loud, quiet = np.percentile(around, 90), np.percentile(around, 5)
        # Digital silence would drag the threshold below breaths and room tone.
        spread = min(45.0, loud - quiet)
        if spread < 6.0:
            continue        # steady noise or silence: nobody is talking
        speech[first:first + _BLOCK_FRAMES] = block > loud - 0.65 * spread
    return speech


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """(first, one past last) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False])).astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _phrases(speech: np.ndarray) -> list[tuple[int, int]]:
    """Stretches of speech, joined across gaps too short to be pauses."""
    phrases: list[tuple[int, int]] = []
    for start, end in _runs(speech):
        if phrases and (start - phrases[-1][1]) * FRAME_SECONDS < _PAUSE_SECONDS:
            phrases[-1] = (phrases[-1][0], end)
        else:
            phrases.append((start, end))
    # A click or a cough on its own is not a phrase.
    return [(s, e) for s, e in phrases if (e - s) * FRAME_SECONDS >= 0.15]


def find_clips(pcm: np.ndarray) -> list[Span]:
    """Every stretch worth considering as a reference clip, in order, not overlapping.

    A recording that is already clip-sized is one candidate, trimmed to its speech.
    """
    levels, clipped = frame_levels(pcm)
    speech = find_speech(levels)
    phrases = _phrases(speech)

    padding = int(_PADDING_SECONDS / FRAME_SECONDS)

    def span(first: int, last: int) -> Span:
        start, end = max(0, phrases[first][0] - padding), min(len(levels), phrases[last][1] + padding)
        return Span(
            start * FRAME_SECONDS, end * FRAME_SECONDS,
            _measure(pcm, levels, clipped, speech, start, end),
        )

    if phrases and len(levels) * FRAME_SECONDS <= MAX_SECONDS:
        whole = span(0, len(phrases) - 1)
        return [whole] if whole.seconds >= MIN_WHOLE_SECONDS else []

    def gap(i: int) -> float:
        """Seconds of pause after phrase ``i``."""
        if i + 1 >= len(phrases):
            return 1.0
        return (phrases[i + 1][0] - phrases[i][1]) * FRAME_SECONDS

    spans: list[Span] = []
    first = 0
    while first < len(phrases):
        if first > 0 and gap(first - 1) < _SENTENCE_PAUSE_SECONDS:
            first += 1              # mid-sentence: not a place to start
            continue
        best, best_value = None, 0.0
        for last in range(first, len(phrases)):
            seconds = (phrases[last][1] - phrases[first][0]) * FRAME_SECONDS + 2 * _PADDING_SECONDS
            if seconds > MAX_SECONDS:
                break
            if seconds >= MIN_SECONDS:
                # A longer pause is likelier to be the end of a sentence. A short
                # one will do only when a fast talker leaves nothing better.
                value = min(gap(last), 1.0) + 1.0 - abs(seconds - IDEAL_SECONDS) / IDEAL_SECONDS
                if gap(last) >= _SENTENCE_PAUSE_SECONDS:
                    value += 1.0
                if value > best_value:
                    best, best_value = last, value
            if gap(last) > _LONGEST_PAUSE_SECONDS:
                break
        if best is None:
            first += 1
            continue
        spans.append(span(first, best))
        first = best + 1
    return spans


def _measure(
    pcm: np.ndarray, levels: np.ndarray, clipped: np.ndarray, speech: np.ndarray, start: int, end: int
) -> Measures:
    inside, talking = levels[start:end], speech[start:end]
    loud = inside[talking]
    # The background is what remains between words. The few seconds around the
    # clip give a fluent speaker, who leaves few gaps, some more to go by.
    margin = int(3 / FRAME_SECONDS)
    near, near_talking = levels[max(0, start - margin):end + margin], speech[max(0, start - margin):end + margin]
    pauses = near[~near_talking]
    background = float(np.median(pauses)) if len(pauses) >= 5 else float(np.min(near))
    # Level of each second or so of speech, to hear the speaker drifting from the mic.
    parts = [np.mean(loud[i:i + 50]) for i in range(0, len(loud) - 25, 50)]
    return Measures(
        snr_db=round(float(np.percentile(loud, 75)) - max(background, -75.0), 1),
        clipped=float(clipped[start:end].sum()) / ((end - start) * _FRAME),
        treble_db=round(_treble(np.asarray(pcm[start * _FRAME:end * _FRAME], dtype=np.float32)), 1),
        unevenness_db=round(float(np.std(parts)), 1) if len(parts) > 1 else 0.0,
        speech=round(float(np.mean(talking)), 2),
    )


def _treble(samples: np.ndarray, size: int = 2048) -> float:
    """Energy at 5-8 kHz relative to 1-4 kHz, in dB. Telephone audio has almost none."""
    blocks = samples[:len(samples) // size * size].reshape(-1, size) * np.hanning(size)
    power = np.mean(np.abs(np.fft.rfft(blocks, axis=1)) ** 2, axis=0)
    hertz = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)

    def band(low: float, high: float) -> float:
        return float(power[(hertz >= low) & (hertz < high)].mean()) + 1e-9

    return 10 * float(np.log10(band(5000, 8000) / band(1000, 4000)))


def _scale(value: float, worst: float, best: float) -> float:
    return min(1.0, max(0.0, (value - worst) / (best - worst)))


def recording_score(measures: Measures, seconds: float) -> float:
    """How good a recording this is, 0 to 1, before anyone listens to it."""
    return round(
        0.50 * _scale(measures.snr_db, MIN_SNR_DB, 45.0)
        + 0.20 * _scale(measures.treble_db, -45.0, -20.0)
        + 0.15 * _scale(abs(seconds - IDEAL_SECONDS), MAX_SECONDS - IDEAL_SECONDS, 2.0)
        + 0.15 * _scale(measures.unevenness_db, 6.0, 1.5),
        4,
    )
