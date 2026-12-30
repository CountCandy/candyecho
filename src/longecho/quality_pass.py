"""Going over a finished chapter: find the weak chunks and try to do better.

Once every chunk exists, each can be judged against the rest of its chapter,
which nothing could do while it was being generated. A chunk is weak if words are
missing or wrong, or if its voice or pace stands out from its neighbours. Weak
ones get new takes, and a new take is only used if it is better than what is there.

What cannot be settled is left for the user to hear. A whisper scores low on
voice match because it is a whisper, and a name the speech recogniser cannot spell
looks like a misread word in every take; no number of retries fixes either.
"""
from __future__ import annotations

import asyncio
import difflib
import logging
import random
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import AsyncGenerator, Callable

from .audio_output import chunk_to_wav_bytes
from .engine_setup import RunSetup, setup_run
from .generation import take_of_chunk
from .job_manager import Job, JobManager
from .remote_engines import wav_to_tensor
from .transcript_verifier import Candidate, CandidateSelector, normalize_for_scoring

logger = logging.getLogger(__name__)

TAKES_PER_ROUND = 3
MAX_ROUNDS = 3
# New takes for a chapter, per chunk in it. Keeps one bad hour from becoming ten.
TAKES_BUDGET = 1.5
# A new take has to be better by more than the checkers' own noise.
MARGIN = 0.01

# Fewer words in a row than this going missing is usually the recogniser's slip.
MISSING_RUN = 3
# How far a chunk may stand out from its chapter before it is suspect. The first
# number is the least that counts at all, in a chapter that is very even.
WORDS_APART = 0.04
VOICE_APART = 0.03
PACE_APART = 0.30
# Wrong words beyond this are a problem however common they are in the chapter.
WORDS_LIMIT = 0.25

# Delivery that is meant to sound unlike the rest of the chapter.
_EXTREME_DELIVERY = re.compile(
    r"[<\[][^>\]]*(?:whisper|shout|scream|yell|cry|sob|laugh|gasp|slow|fast)", re.IGNORECASE
)


@dataclass
class Heard:
    """One take, as the checking models heard it."""

    score: float                    # best-of-N's overall score; lower is better
    words: float                    # the part of it that is about wrong words
    wer: float
    voice_match: float | None
    pace: float                     # characters per second
    left_out: int = 0               # longest run of words that every model missed
    added: int = 0                  # longest run of words that should not be there
    repeats: bool = False
    cut_short: bool = False
    slips: list[list[str]] = field(default_factory=list)    # [expected, heard]


@dataclass
class Normal:
    """What is usual in this chapter."""

    words: float
    words_apart: float
    voice: float | None
    voice_apart: float
    pace: float

    @classmethod
    def of(cls, chunks: list[Heard]) -> Normal:
        def middle(values: list[float], least: float) -> tuple[float, float]:
            median = statistics.median(values)
            # 1.48 x the median deviation estimates a standard deviation without
            # letting the odd ones out define what odd means.
            spread = 1.48 * statistics.median(abs(v - median) for v in values)
            return median, max(least, 3 * spread)

        words, words_apart = middle([h.words for h in chunks], WORDS_APART)
        matches = [h.voice_match for h in chunks if h.voice_match is not None]
        voice, voice_apart = middle(matches, VOICE_APART) if matches else (None, 0.0)
        return cls(words, words_apart, voice, voice_apart, statistics.median(h.pace for h in chunks))


def find_problems(heard: Heard, normal: Normal, script: str = "") -> list[str]:
    """What is wrong with a take, in words a listener would use."""
    leeway = 2.0 if _EXTREME_DELIVERY.search(script) else 1.0
    problems = []
    if heard.left_out >= MISSING_RUN:
        problems.append("words left out")
    if heard.added >= MISSING_RUN:
        problems.append("extra words")
    if heard.repeats:
        problems.append("repeats itself")
    if heard.cut_short and "words left out" not in problems:
        problems.append("ends too early")
    if not problems and heard.words > min(WORDS_LIMIT, normal.words + normal.words_apart):
        problems.append("words misread")
    if heard.voice_match is not None and normal.voice is not None \
            and heard.voice_match < normal.voice - normal.voice_apart * leeway:
        problems.append("voice drifts")
    if heard.pace > normal.pace * (1 + PACE_APART * leeway):
        problems.append("rushed")
    elif heard.pace < normal.pace * (1 - PACE_APART * leeway):
        problems.append("dragging")
    return problems


def find_slips(expected: list[str], heard: list[str]) -> list[tuple[str, str]]:
    """Where two word lists part, as (expected words, heard words)."""
    matcher = difflib.SequenceMatcher(None, expected, heard, autojunk=False)
    return [
        (" ".join(expected[a:b]), " ".join(heard[c:d]))
        for kind, a, b, c, d in matcher.get_opcodes() if kind != "equal"
    ]


def listen(selector: CandidateSelector, wav: bytes, text: str, speaker_audio) -> Heard:
    """Judge one take with the best-of-N models."""
    audio, rate = wav_to_tensor(wav)
    take = selector.select([Candidate(0, 0, audio, rate)], text, speaker_audio).best
    expected = normalize_for_scoring(text)
    # Both numbers count only what every model agrees on: they rarely make the
    # same mistake, so what is left is what the voice did.
    left_out, added, slips = None, None, []
    for transcript in take.transcripts.values():
        found = find_slips(expected, normalize_for_scoring(transcript))
        gaps = [len(e.split()) - len(h.split()) for e, h in found]
        missing, extra = max(gaps, default=0), max((-g for g in gaps), default=0)
        left_out = missing if left_out is None else min(left_out, missing)
        added = extra if added is None else min(added, extra)
        slips = slips or [[e, h] for e, h in found]
    penalties = take.penalties
    return Heard(
        score=take.score,
        words=take.score - penalties.get("speaker", 0.0) - penalties.get("duration", 0.0),
        wer=take.wer,
        voice_match=take.speaker_similarity,
        pace=len(text) / max(audio.shape[-1] / rate, 0.1),
        left_out=max(0, left_out or 0),
        added=max(0, added or 0),
        repeats=penalties.get("repetition", 0.0) > 0,
        cut_short=penalties.get("truncation", 0.0) >= 0.15,     # half of the last words
        slips=slips[:6],
    )


def _review(heard: Heard, problems: list[str], tries: int, improved: bool) -> dict:
    return {
        "problems": problems,
        "tries": tries,
        "improved": improved,
        "slips": heard.slips if problems else [],
        "ok": False,                # set when the user says it sounds fine
    }


async def polish_job(
    app_state, job: Job, should_stop: Callable[[], bool] = lambda: False
) -> AsyncGenerator[dict, None]:
    """Review a finished job and improve its weak chunks in place.

    Yields ``status`` and ``progress`` events and a final ``complete``. It ends
    early, with ``stopped`` set, when told to or when another generation takes the
    engine; running it again skips what was already settled. Holds the job
    throughout, so raises ``JobBusy`` if something else is writing to it.
    """
    job_manager: JobManager = app_state.job_manager
    with job_manager.claim(job.id):
        # The checks are needed whatever the job itself was generated with.
        prepared: dict = {}
        async for event in setup_run(app_state, job.voice, {**job.settings, "verify": True}, prepared):
            yield event
        setup: RunSetup = prepared["run"]

        def stored(index: int) -> Heard:
            wav = job_manager.chunk_path(job.id, index).read_bytes()
            return listen(setup.selector, wav, spoken[index], setup.speaker_audio)

        # What was said, which for an engine with script tags is not the script.
        spoken = [setup.engine.spoken_text(c.text) if setup.engine else c.text for c in job.chunks]
        heard: list[Heard] = []
        for i in range(job.total):
            if should_stop():
                yield {"type": "complete", "stopped": True}
                return
            yield _progress("Listening", i, job.total)
            heard.append(await asyncio.to_thread(stored, i))
        normal = Normal.of(heard)

        weak = []
        for i, chunk in enumerate(job.chunks):
            if chunk.review is not None:
                continue            # settled before an earlier stop
            problems = find_problems(heard[i], normal, chunk.text)
            if problems:
                weak.append((i, problems))
            else:
                chunk.review = _review(heard[i], [], 0, False)
        job_manager.save(job)
        # Worst first, in case the budget runs out.
        weak.sort(key=lambda w: -heard[w[0]].score)
        budget = max(2 * TAKES_PER_ROUND, round(TAKES_BUDGET * job.total))
        # A round's takes are made side by side where the engine's server can.
        at_once = min(TAKES_PER_ROUND, setup.parallel)

        for n, (i, problems) in enumerate(weak):
            tries, best, best_wav, best_seed = 0, heard[i], None, None
            started = time.monotonic()
            for _round in range(MAX_ROUNDS):
                before = best
                left = min(TAKES_PER_ROUND, budget)
                budget -= left
                while left > 0:
                    if should_stop():
                        yield {"type": "complete", "stopped": True}
                        return
                    yield _progress(f"Improving chunk {i + 1} ({', '.join(problems)})", n, len(weak))
                    seeds = [random.randint(0, 2_147_483_647) for _ in range(min(at_once, left))]
                    left -= len(seeds)
                    made = await asyncio.gather(
                        *(take_of_chunk(job, setup, job_manager, i, seed) for seed in seeds),
                        return_exceptions=True,
                    )
                    for error in made:
                        if isinstance(error, BaseException):
                            raise error
                    for seed, audio in zip(seeds, made):
                        if audio is None:       # another generation took the engine
                            yield {"type": "complete", "stopped": True}
                            return
                        wav = await asyncio.to_thread(
                            chunk_to_wav_bytes, audio, bool(job.settings.get("normalize_volume")),
                            bool(job.settings.get("clean_audio")), setup.sample_rate,
                        )
                        take = await asyncio.to_thread(
                            listen, setup.selector, wav, spoken[i], setup.speaker_audio
                        )
                        tries += 1
                        if _better(take, best, normal, job.chunks[i].text):
                            best, best_wav, best_seed = take, wav, seed
                problems = find_problems(best, normal, job.chunks[i].text)
                # Every take failing the same way says it is the text or the
                # checkers, not bad luck.
                if not problems or budget <= 0 or best is before:
                    break

            if best_wav is not None:
                audio, rate = wav_to_tensor(best_wav)
                await asyncio.to_thread(
                    job_manager.record_chunk, job, i, best_wav, audio.shape[-1] / float(rate),
                    round(time.monotonic() - started, 2), best_seed, round(best.score, 4),
                    round(best.wer, 4), tries,
                    None if best.voice_match is None else round(best.voice_match, 4),
                )
                heard[i] = best
            job.chunks[i].review = _review(best, problems, tries, best_wav is not None)
            job_manager.save(job)
            logger.info(
                f"Job {job.id}: chunk {i + 1} "
                + ("improved" if best_wav is not None else "kept as it was")
                + f" after {tries} new take(s)" + (f", still: {', '.join(problems)}" if problems else "")
            )

        job.review = {
            "at": time.time(),
            "checked": job.total,
            "improved": sum(1 for c in job.chunks if c.review and c.review["improved"]),
        }
        job_manager.save(job)
        logger.info(
            f"Job {job.id}: quality pass done, {job.review['improved']} improved, "
            f"{len(job.flagged)} worth hearing"
        )
        yield {"type": "complete", "stopped": False}


def _progress(message: str, done: int, total: int) -> dict:
    return {"type": "progress", "message": message, "done": done, "total": total, "eta_seconds": None}


def _better(take: Heard, best: Heard, normal: Normal, script: str) -> bool:
    """Fewer problems first, then a clearly better score."""
    fewer = len(find_problems(best, normal, script)) - len(find_problems(take, normal, script))
    if fewer != 0:
        return fewer > 0 and take.score <= best.score + MARGIN
    return take.score < best.score - MARGIN
