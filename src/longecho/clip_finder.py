"""Finds which parts of a recording make the best cloned voice.

Give it recordings of one speaker. In the background it cuts them into clips at
pauses, drops the noisy ones and any other speaker's, transcribes the best, and
then does the part that matters: it has the engine speak from each clip, alone
and in combination, and scores the *output*. The last word is the user's, in a
blind listening test between the top few.

Work is saved after every step, so a stopped search carries on where it was.

The steps run on a worker thread; everything else here on the event loop.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import random
import re
import secrets
import shutil
import statistics
import subprocess
import threading
import time
import wave
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from .audio_output import chunk_to_wav_bytes
from .clip_analysis import (
    MAX_SECONDS,
    MIN_WHOLE_SECONDS,
    SAMPLE_RATE,
    Measures,
    find_clips,
    recording_score,
)
from .drama_markup import strip_drama_markup
from .engine_setup import ensure_server, get_reference_transcriber
from .engines import Engine
from .files import read_text, write_atomic
from .remote_engines import EngineError
from .take_verification import get_cross_checker, get_speaker_similarity
from .transcript_verifier import normalize_for_scoring, word_error
from .voice_transcripts import ReferenceClip, VoiceReference

logger = logging.getLogger(__name__)

# What FFmpeg is asked to open. Playlists are left out: they can point elsewhere.
AUDIO_SUFFIXES = frozenset({
    ".wav", ".mp3", ".m4a", ".m4b", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif",
    ".mp4", ".mkv", ".webm", ".mov",
})

# Narration, a conversation, and strong feeling: a clip can do one well and
# another badly.
DEFAULT_LINES = (
    "The road out of the valley was longer than she remembered, and by the time the "
    "first lights of the town came into view, the rain had already stopped.",
    "\"You knew about this, didn't you?\" he asked. \"Every one of you knew, and nobody "
    "thought to tell me.\"",
    "I can't believe it! After all these years, after everything we went through, you "
    "actually came back.",
)
MAX_LINES = 5

# How many clips go to each step. Listening is cheap; auditions are not.
MAX_EMBEDDED = 600
MAX_TRANSCRIBED = 80
SHORTLIST = {"quick": 8, "thorough": 16}
TAKES = {"quick": 2, "thorough": 4}
MAX_CLIPS_TOGETHER = 3
FINALISTS = 3

# WavLM's model card uses 0.86 cosine for "same speaker"; scores here are
# (cosine + 1) / 2.
SAME_SPEAKER = 0.93
# Two transcribers disagreeing on more words than this means unclear speech, or a
# transcript that would teach the engine the wrong sounds.
MAX_DISAGREEMENT = 0.25
# Clips from the same minute sound alike; a shortlist should range further.
SPREAD_SECONDS = 60.0

_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")

RUNNING, DONE, FAILED, STOPPED = "running", "done", "failed", "stopped"


class Stopped(Exception):
    """The user asked the search to stop."""


@dataclass
class Clip:
    id: str
    source: int                 # index into Search.sources
    start: float
    end: float
    measures: dict
    score: float                # quality of the recording, 0-1
    speaker_match: float | None = None
    transcript: str | None = None
    disagreement: float | None = None

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass
class Trial:
    clips: list[str]            # ids, the main clip first
    score: float
    voice_match: float
    word_error: float
    takes: list[dict] = field(default_factory=list)     # {line, file, voice_match, word_error}

    @property
    def key(self) -> str:
        return "+".join(self.clips)


@dataclass
class Search:
    id: str
    name: str
    created_at: float
    engine: str
    depth: str                  # "quick" or "thorough"
    lines: list[str]
    seed: int
    # {name, seconds}, and for a clip of the voice library {voice, transcript}. ``problem``
    # says why nothing of a source was used.
    sources: list[dict] = field(default_factory=list)
    state: str = RUNNING
    error: str | None = None
    found: dict = field(default_factory=dict)           # counts, for the summary
    clips: list[Clip] = field(default_factory=list)
    target: list[float] | None = None                   # the speaker's embedding
    trials: list[Trial] = field(default_factory=list)
    finalists: list[str] = field(default_factory=list)  # trial keys, in listening order
    choice: str | None = None                           # the one the user preferred
    steps_done: list[str] = field(default_factory=list)

    def clip(self, clip_id: str) -> Clip:
        return next(c for c in self.clips if c.id == clip_id)

    def trial(self, key: str) -> Trial | None:
        return next((t for t in self.trials if t.key == key), None)

    def library_voice(self, clip: Clip) -> str | None:
        """The voice this clip is, if it is one as it stands and not cut from a longer one."""
        source = self.sources[clip.source]
        return source.get("voice") if (source["seconds"] or 0) <= MAX_SECONDS else None

    def note_left_out(self, clips: list[Clip], problem: str) -> None:
        """Say what was wrong with the sources that these dropped clips were the last of."""
        used = {c.source for c in self.clips}
        for clip in clips:
            if clip.source not in used:
                self.sources[clip.source].setdefault("problem", problem)

    @property
    def shortlist(self) -> list[Clip]:
        return pick_spread_out(
            [c for c in self.clips if c.transcript], SHORTLIST[self.depth]
        )


def pick_spread_out(clips: list[Clip], count: int) -> list[Clip]:
    """The best clips, preferring ones that are not from the same minute."""
    ranked = sorted(clips, key=lambda c: -c.score)
    picked: list[Clip] = []
    for clip in ranked:
        if len(picked) < count and all(
            c.source != clip.source or abs(c.start - clip.start) >= SPREAD_SECONDS for c in picked
        ):
            picked.append(clip)
    for clip in ranked:             # a short recording has to repeat itself
        if len(picked) < count and clip not in picked:
            picked.append(clip)
    return sorted(picked, key=lambda c: -c.score)


def main_speaker(embeddings: torch.Tensor) -> torch.Tensor:
    """Which rows belong to whoever speaks most, given one embedding per clip."""
    unit = torch.nn.functional.normalize(embeddings.float(), dim=1)
    similarity = (unit @ unit.T + 1) / 2
    alike = similarity >= SAME_SPEAKER
    # The clip that most others resemble stands for the main speaker.
    centre = int((alike.sum(dim=1) + similarity.mean(dim=1)).argmax())
    mean = unit[alike[centre]].mean(dim=0)
    return (torch.nn.functional.normalize(mean, dim=0) @ unit.T + 1) / 2 >= SAME_SPEAKER


def trial_score(takes: list[dict]) -> tuple[float, float, float]:
    """(score, mean voice match, mean word error) of a clip's takes.

    A clip that clones well once and badly the next time is worse than a steady
    one: a book has hundreds of chunks. Hence the spread counts against it.
    """
    matches = [t["voice_match"] for t in takes]
    errors = [t["word_error"] for t in takes]
    match, error = statistics.fmean(matches), statistics.fmean(errors)
    return round(match - 0.5 * statistics.pstdev(matches) - 0.3 * min(error, 1.0), 4), round(match, 4), round(error, 4)


def pick_finalists(trials: list[Trial]) -> list[Trial]:
    """The best trials to compare by ear, built on different main clips if possible."""
    ranked = sorted(trials, key=lambda t: -t.score)
    picked: list[Trial] = []
    for trial in ranked:
        if len(picked) < FINALISTS and trial.clips[0] not in {t.clips[0] for t in picked}:
            picked.append(trial)
    for trial in ranked:
        if len(picked) < FINALISTS and trial not in picked:
            picked.append(trial)
    return picked


class SearchStore:
    """Searches on disk: ``clip_finder/<id>/`` holds the audio, takes and state."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def folder(self, search_id: str) -> Path:
        if not _ID_RE.match(search_id or ""):
            raise ValueError(f"Invalid search id: {search_id!r}")
        return self.root / search_id

    def new_id(self) -> str:
        return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"

    def save(self, search: Search) -> None:
        write_atomic(self.folder(search.id) / "search.json", json.dumps(asdict(search)))

    def load(self, search_id: str) -> Search:
        """Raises KeyError if there is no such search, ValueError for a bad id."""
        try:
            data = json.loads(read_text(self.folder(search_id) / "search.json"))
        except FileNotFoundError:
            raise KeyError(search_id) from None
        data["clips"] = [Clip(**c) for c in data["clips"]]
        data["trials"] = [Trial(**t) for t in data["trials"]]
        return Search(**data)

    def list(self) -> list[Search]:
        searches = []
        for path in self.root.glob("*/search.json"):
            try:
                searches.append(self.load(path.parent.name))
            except (KeyError, ValueError, TypeError, OSError) as e:
                logger.error(f"Could not read {path}: {e}")
        return sorted(searches, key=lambda s: s.created_at, reverse=True)

    # --- audio -----------------------------------------------------------

    def upload_path(self, search_id: str, index: int, suffix: str) -> Path:
        return self.folder(search_id) / f"upload-{index}{suffix}"

    def samples(self, search_id: str, index: int) -> np.ndarray:
        """A recording as 16-bit mono samples, read from disk as needed."""
        path = self.folder(search_id) / f"source-{index}.pcm"
        if path.stat().st_size < 2:
            return np.zeros(0, dtype=np.int16)
        return np.memmap(path, dtype="<i2", mode="r")

    def clip_samples(self, search_id: str, clip: Clip) -> np.ndarray:
        pcm = self.samples(search_id, clip.source)
        return np.array(pcm[int(clip.start * SAMPLE_RATE):int(clip.end * SAMPLE_RATE)])

    def clip_wav(self, search_id: str, clip: Clip) -> bytes:
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(self.clip_samples(search_id, clip).tobytes())
        return out.getvalue()


def _tensor(samples: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(samples.astype(np.float32) / 32768.0).unsqueeze(0)


class ClipFinder:
    """Runs one search at a time and reports how it is going."""

    def __init__(self, app_state: Any, store: SearchStore):
        self._app_state = app_state
        self.store = store
        self.current: str | None = None
        self._task: asyncio.Task | None = None
        self._stop = threading.Event()
        self._process: subprocess.Popen | None = None
        self._status: dict = {}
        # Whatever was running when CandyEcho closed is waiting, not running.
        for search in store.list():
            if search.state == RUNNING:
                search.state = STOPPED
                store.save(search)

    # --- control ---------------------------------------------------------

    def start(self, search: Search) -> None:
        if self.current is not None:
            raise RuntimeError("Another search is still running")
        search.state, search.error = RUNNING, None
        self.store.save(search)
        self.current = search.id
        self._stop.clear()
        self._status = {"message": "Starting", "progress": 0.0}
        self._task = asyncio.create_task(self._run(search))

    def stop(self) -> None:
        """Stop after the clip or take being worked on."""
        self._stop.set()
        if self._process is not None:
            self._process.kill()

    async def close(self) -> None:
        if self._task is not None and not self._task.done():
            self.stop()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._task), timeout=5)

    def status(self, search: Search) -> dict:
        if self.current != search.id:
            return {"message": "", "progress": 0.0, "stopping": False}
        return {**self._status, "stopping": self._stop.is_set()}

    def _report(self, message: str, done: int = 0, total: int = 0, eta: float | None = None) -> None:
        if self._stop.is_set():
            raise Stopped
        self._status = {
            "message": message,
            "progress": round(done / total, 3) if total else 0.0,
            "eta_seconds": round(eta) if eta is not None else None,
        }

    # --- the search ------------------------------------------------------

    async def _run(self, search: Search) -> None:
        with self._app_state.awake.because("clip finder"):
            await self._search(search)
        if search.state in (DONE, FAILED):
            await asyncio.to_thread(
                self._app_state.notifier.send, f"Clip finder: {search.name}",
                "The best clips are ready for you to compare." if search.state == DONE
                else f"It had to stop: {search.error}",
            )

    async def _search(self, search: Search) -> None:
        steps: list[tuple[str, Callable[[Search], None]]] = [
            ("convert", self._convert),
            ("cut", self._cut),
            ("speaker", self._find_speaker),
            ("transcribe", self._transcribe),
        ]
        try:
            for name, step in steps:
                if name not in search.steps_done:
                    await asyncio.to_thread(step, search)
                    search.steps_done.append(name)
                    self.store.save(search)
            engine: Engine = self._app_state.engines[search.engine]
            async for event in ensure_server(self._app_state, engine):
                self._report(event["message"])
            await asyncio.to_thread(self._audition, search, engine)
            search.state = DONE
            logger.info(f"Clip search '{search.name}' finished")
        except Stopped:
            search.state = STOPPED
        except Exception as e:
            logger.error(f"Clip search '{search.name}' failed: {e}", exc_info=not isinstance(e, EngineError))
            search.state, search.error = FAILED, str(e) or "The search failed"
        finally:
            self.current = None
            with suppress(OSError):
                self.store.save(search)

    def _convert(self, search: Search) -> None:
        """Turn whatever was uploaded into plain samples, then drop the upload."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise EngineError("Reading recordings needs the ffmpeg command on your PATH. See the README.")
        folder = self.store.folder(search.id)
        for i, source in enumerate(search.sources):
            upload = next(folder.glob(f"upload-{i}.*"), None)
            if upload is None:
                continue            # converted before an earlier stop
            self._report(f"Reading {source['name']}", i, len(search.sources))
            target = folder / f"source-{i}.pcm"
            with open(folder / "ffmpeg.log", "w+", encoding="utf-8", errors="replace") as log:
                self._process = subprocess.Popen(
                    [ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-i", str(upload), "-vn",
                     "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", str(target)],
                    stderr=log,
                )
                code = self._process.wait()
                self._process = None
                if self._stop.is_set():
                    raise Stopped
                if source.get("voice") and (code != 0 or not target.exists()):
                    # One bad file should not spoil a search through forty.
                    source["problem"] = "could not be read"
                    target.write_bytes(b"")
                elif code != 0 or not target.exists():
                    log.seek(0)
                    raise EngineError(f"Could not read {source['name']}: {log.read().strip()[-200:]}")
            source["seconds"] = round(target.stat().st_size / 2 / SAMPLE_RATE, 1)
            upload.unlink()

    def _cut(self, search: Search) -> None:
        kept: list[Clip] = []
        problems: dict[str, int] = {}
        total = 0
        for i, source in enumerate(search.sources):
            self._report(f"Looking for clean clips in {source['name']}", i, len(search.sources))
            before, worst = len(kept), None
            for span in find_clips(self.store.samples(search.id, i)):
                total += 1
                problem = span.measures.problem
                if problem:
                    problems[problem] = problems.get(problem, 0) + 1
                    worst = problem
                    continue
                kept.append(Clip(
                    id=f"c{len(kept) + 1}", source=i,
                    start=round(span.start, 2), end=round(span.end, 2),
                    measures=asdict(span.measures),
                    score=recording_score(span.measures, span.seconds),
                ))
            if len(kept) == before:
                short = (source["seconds"] or 0) <= MAX_SECONDS
                source.setdefault("problem", worst or (
                    f"less than {MIN_WHOLE_SECONDS:.0f} seconds of speech" if short
                    else "no stretch of 10 seconds between pauses"
                ))
        search.found = {"cut": total, "problems": problems}
        if not kept:
            why = ", ".join(f"{n} with {p}" for p, n in problems.items()) or ", ".join(
                dict.fromkeys(s["problem"] for s in search.sources)
            )
            raise EngineError(f"No usable clip was found ({why}). Try a cleaner or longer recording.")
        search.clips = kept

    def _embed(self, search: Search, clip: Clip) -> list[torch.Tensor]:
        """Speaker embeddings of the whole clip and of each half."""
        model = get_speaker_similarity(self._app_state)
        audio = _tensor(self.store.clip_samples(search.id, clip))
        half = audio.shape[-1] // 2
        return [
            model.embed(part, SAMPLE_RATE).detach().float().cpu().flatten()
            for part in (audio, audio[..., :half], audio[..., half:])
        ]

    def _find_speaker(self, search: Search) -> None:
        """Keep the clips of whoever speaks most, and learn what they sound like."""
        self._report("Loading the voice-recognition model")
        clips = sorted(search.clips, key=lambda c: -c.score)[:MAX_EMBEDDED]
        parts = []
        for n, clip in enumerate(clips):
            self._report("Checking who is speaking", n, len(clips))
            parts.append(self._embed(search, clip))
        whole = torch.stack([p[0] for p in parts])
        same = main_speaker(whole)
        target = torch.nn.functional.normalize(
            torch.nn.functional.normalize(whole[same], dim=1).mean(dim=0), dim=0
        )
        score = get_speaker_similarity(self._app_state).score
        kept = []
        for clip, (full, first, second), is_same in zip(clips, parts, same.tolist()):
            clip.speaker_match = round(score(target, full), 4)
            # Halves are shorter, so they match less closely even for one speaker;
            # a second voice in half of the clip shows up as far less.
            if is_same and min(score(target, first), score(target, second)) >= SAME_SPEAKER - 0.05:
                kept.append(clip)
        search.found["other_speaker"] = len(clips) - len(kept)
        dropped = [c for c in clips if c not in kept]
        if not kept:
            raise EngineError("No clip has a single, consistent speaker. Try recordings of one person.")
        search.clips = kept
        search.note_left_out(dropped, "another or mixed voice")
        search.target = target.tolist()

    def _transcribe(self, search: Search) -> None:
        """Write down what each clip says, twice, and drop the ones in doubt."""
        self._report("Loading the speech-recognition models")
        transcriber = get_reference_transcriber(self._app_state)
        checker = get_cross_checker(self._app_state)
        clips = pick_spread_out(search.clips, MAX_TRANSCRIBED)
        unclear = 0
        for n, clip in enumerate(clips):
            self._report("Transcribing the best clips", n, len(clips))
            audio = _tensor(self.store.clip_samples(search.id, clip))
            # A library clip may have a transcript already, perhaps corrected by hand.
            known = search.library_voice(clip) and search.sources[clip.source].get("transcript")
            text = " ".join((known or transcriber.transcribe(audio, SAMPLE_RATE) or "").split())
            words = normalize_for_scoring(text)
            if len(words) < clip.seconds:       # under a word a second is not speech
                unclear += 1
                continue
            if checker is not None:
                heard = normalize_for_scoring(checker.transcribe(audio, SAMPLE_RATE))
                clip.disagreement = round(word_error(words, heard).weighted_rate, 3)
                if clip.disagreement > MAX_DISAGREEMENT:
                    unclear += 1
                    continue
                clip.score -= 0.5 * clip.disagreement
            if not (text[0].isupper() and text.rstrip("\"'”’").endswith((".", "!", "?"))):
                clip.score -= 0.15              # starts or stops mid-sentence
            clip.score = round(max(0.0, clip.score), 4)
            clip.transcript = text
        search.found["unclear"] = unclear
        if not any(c.transcript for c in clips):
            raise EngineError("The speech in these recordings could not be transcribed reliably.")
        search.clips = [c for c in clips if c.transcript]
        search.note_left_out(
            [c for c in clips if not c.transcript], "unclear speech, or a transcript that does not match"
        )

    # --- auditions -------------------------------------------------------

    def _audition(self, search: Search, engine: Engine) -> None:
        """Score what the engine makes of the clips, first alone, then together."""
        shortlist = search.shortlist
        together = min(MAX_CLIPS_TOGETHER, engine.max_extra_references + 1, len(shortlist))
        # Each round of combining tries the four next-best clips.
        partners = min(4, len(shortlist) - 1)
        per_trial = len(search.lines) * TAKES[search.depth]
        planned = (len(shortlist) + sum(max(0, partners - n) for n in range(together - 1))) * per_trial
        self._takes_done = len(search.trials) * per_trial
        self._take_times = deque([time.monotonic()], maxlen=21)

        alone = self._try_all(search, engine, [[clip.id] for clip in shortlist], planned)
        alone.sort(key=lambda t: -t.score)
        best, pool = alone[0], [t.clips[0] for t in alone[1:1 + partners]]
        while len(best.clips) < together:
            choices = [[*best.clips, c] for c in pool if c not in best.clips]
            if not choices:
                break
            combined = max(self._try_all(search, engine, choices, planned), key=lambda t: t.score)
            if combined.score <= best.score:
                break               # more clips stopped helping
            best = combined

        finalists = pick_finalists(search.trials)
        random.Random(search.seed).shuffle(finalists)       # so the order gives nothing away
        search.finalists = [t.key for t in finalists]
        self._tidy_takes(search)

    def _try_all(
        self, search: Search, engine: Engine, choices: list[list[str]], planned: int
    ) -> list[Trial]:
        """A trial for each choice of clips, those of an earlier run included.

        The engine is kept busy ahead of the judging: with as many takes as its
        server speaks at once, and one more to go on with.
        """
        todo = [ids for ids in choices if search.trial("+".join(ids)) is None]
        parallel = engine.generator.parallel
        script = [
            (line_no, take_no)
            for line_no in range(len(search.lines)) for take_no in range(TAKES[search.depth])
        ]

        def speak(reference: VoiceReference, line_no: int, take_no: int) -> tuple:
            # Every trial gets the same seeds, so only the clips differ.
            return engine.generator.synthesize_once(
                search.lines[line_no], reference, search.seed + line_no * 100 + take_no
            )

        wanted = ((ids, take) for ids in todo for take in script)
        references: dict[str, VoiceReference] = {}
        pending: deque[Future] = deque()
        pool = ThreadPoolExecutor(parallel, thread_name_prefix="clip-finder")

        def ask_for_more() -> None:
            while len(pending) <= parallel and (item := next(wanted, None)) is not None:
                ids, take = item
                key = "+".join(ids)
                if key not in references:
                    references[key] = self._reference(search, ids)
                pending.append(pool.submit(speak, references[key], *take))

        try:
            for ids in todo:
                what = (
                    f"Trying clip {choices.index(ids) + 1} of {len(choices)} on its own"
                    if len(ids) == 1 else f"Trying {len(ids)} clips together"
                )
                takes = []
                for line_no, take_no in script:
                    self._report(what, self._takes_done, planned, self._time_left(planned))
                    ask_for_more()
                    audio, rate = pending.popleft().result()
                    takes.append(self._judge(search, ids, line_no, take_no, audio, rate))
                    self._takes_done += 1
                    self._take_times.append(time.monotonic())
                search.trials.append(Trial(list(ids), *trial_score(takes), takes))
                self.store.save(search)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return [search.trial("+".join(ids)) for ids in choices]

    def _time_left(self, planned: int) -> float | None:
        times = self._take_times
        if len(times) < 2:
            return None
        return (times[-1] - times[0]) / (len(times) - 1) * (planned - self._takes_done)

    def _reference(self, search: Search, clip_ids: list[str]) -> VoiceReference:
        clips = [
            ReferenceClip(self.store.clip_wav(search.id, c), c.transcript or "", c.id)
            for c in (search.clip(i) for i in clip_ids)
        ]
        return VoiceReference(clips[0].name, clips[0].wav_bytes, clips[0].transcript, tuple(clips[1:]))

    def _judge(
        self, search: Search, clip_ids: list[str], line_no: int, take_no: int,
        audio: torch.Tensor, rate: int,
    ) -> dict:
        """Store one take and measure how close it is to the voice and to the words."""
        similarity = get_speaker_similarity(self._app_state)
        heard = normalize_for_scoring(
            get_reference_transcriber(self._app_state).transcribe(audio[0], rate)
        )
        wanted = normalize_for_scoring(strip_drama_markup(search.lines[line_no]))
        embedding = similarity.embed(audio[0], rate).detach().float().cpu().flatten()
        file = f"take-{'-'.join(clip_ids)}-{line_no}-{take_no}.wav"
        write_atomic(self.store.folder(search.id) / file, chunk_to_wav_bytes(audio, sample_rate=rate))
        return {
            "line": line_no,
            "file": file,
            "voice_match": round(similarity.score(torch.tensor(search.target), embedding), 4),
            "word_error": round(word_error(wanted, heard).weighted_rate, 4),
        }

    def _tidy_takes(self, search: Search) -> None:
        """Keep only the finalists' audio."""
        keep = {t["file"] for key in search.finalists for t in search.trial(key).takes}
        for path in self.store.folder(search.id).glob("take-*.wav"):
            if path.name not in keep:
                path.unlink(missing_ok=True)


def describe(search: Search, finder: ClipFinder) -> dict:
    """What the page needs. Scores are included; it hides them until a choice is made."""
    clips = {c.id: c for c in search.clips}

    def finalist(key: str) -> dict:
        trial = search.trial(key)
        # One take per line, the same take number for everyone: a fair comparison,
        # not each option's luckiest moment.
        samples = {t["line"]: t["file"] for t in reversed(trial.takes)}
        return {
            "key": key, "clips": trial.clips, "score": trial.score,
            "voice_match": trial.voice_match, "word_error": trial.word_error,
            "samples": [samples[i] for i in range(len(search.lines))],
        }

    return {
        "id": search.id, "name": search.name, "created_at": search.created_at,
        "engine": search.engine, "depth": search.depth, "lines": search.lines,
        "state": search.state, "error": search.error,
        "status": finder.status(search),
        "sources": search.sources, "found": search.found,
        "clips": [
            {
                "id": c.id, "seconds": round(c.seconds, 1), "start": c.start,
                "source": search.sources[c.source]["name"], "score": c.score,
                "voice": search.library_voice(c),
                "snr_db": Measures(**c.measures).snr_db, "transcript": c.transcript,
                "solo": t.score if (t := search.trial(c.id)) else None,
            }
            for c in sorted(clips.values(), key=lambda c: -c.score)[:40]
        ],
        "trials": len(search.trials),
        "finalists": [finalist(key) for key in search.finalists],
        "choice": search.choice,
    }
