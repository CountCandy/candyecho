"""Drama 3, driven over its own HTTP server.

``RemoteAudioGenerator`` mirrors the interface of the Echo ``AudioGenerator``
closely enough that the streaming, job and best-of-N code in ``generation.py`` can
drive either: it yields one ``[1, channels, samples]`` tensor per text chunk
and supports stopping after the current chunk.

What does *not* carry over is Echo's latent continuation. A remote engine
takes the reference clips and their transcripts on every request instead, so
each chunk is voiced from the same references rather than from the previous
chunk's audio.

Because no chunk depends on another, a server that can speak several lines at
once is given several: ``RemoteAudioGenerator`` works ahead by as many requests as
the server takes, and still hands the chunks over in order.

HTTP is done with ``urllib`` on purpose: adding a client library would mean
touching the locked dependency set for one small POST request.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import threading
import urllib.error
import urllib.request
import wave
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Generator, List

import torch

from .drama_markup import prepare_drama_chunks, strip_drama_markup  # noqa: F401 (re-exported)
from .transcript_verifier import Candidate
from .voice_transcripts import VoiceReference

logger = logging.getLogger(__name__)

# Generation ids are handed to the browser so it can stop "its" run. Each
# engine gets its own range so /stop can route an id to the right generator
# without the generators sharing state.
REMOTE_ID_BASE = 1_000_000
REMOTE_ID_SPAN = 1_000_000

# Same spacing as Echo's best-of-N, so a seed means the same thing everywhere.
SEED_STRIDE_CHUNK = 1000
SEED_STRIDE_ROUND = 100
MAX_SEED = 2_147_483_647


class EngineError(RuntimeError):
    """A remote engine refused or failed a request (message is user-facing)."""


class SetupError(EngineError):
    """Something the user has to put right; trying again would change nothing."""


# ---------------------------------------------------------------------------
# Audio decoding
# ---------------------------------------------------------------------------

def pcm16_to_tensor(data: bytes, channels: int = 1) -> torch.Tensor:
    """Signed 16-bit little-endian PCM -> float tensor ``[1, channels, samples]``."""
    usable = len(data) - (len(data) % (2 * channels))
    if usable <= 0:
        raise EngineError("The engine returned no audio.")
    samples = torch.frombuffer(bytearray(data[:usable]), dtype=torch.int16)
    audio = samples.to(torch.float32) / 32768.0
    return audio.reshape(-1, channels).transpose(0, 1).contiguous().unsqueeze(0)


def wav_to_tensor(data: bytes) -> tuple[torch.Tensor, int]:
    """WAV bytes -> (``[1, channels, samples]`` float tensor, sample rate)."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getsampwidth() != 2:
                raise wave.Error("not 16-bit PCM")
            rate, channels = wav.getframerate(), wav.getnchannels()
            frames = wav.readframes(wav.getnframes())
        if not frames:
            # A streamed WAV can carry a zero length in its header; the samples
            # are still everything after the 44-byte header.
            frames = data[44:]
        return pcm16_to_tensor(frames, channels), rate
    except (wave.Error, EOFError):
        pass

    # Float or otherwise unusual WAV: let torchaudio's decoder handle it.
    import tempfile
    from pathlib import Path

    import torchaudio

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        audio, rate = torchaudio.load(tmp_path)
    except Exception as e:
        raise EngineError(f"Could not decode the audio the engine returned: {e}") from e
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return audio.to(torch.float32).unsqueeze(0), int(rate)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _http_post(
    url: str, body: bytes, headers: dict[str, str], timeout: float
) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace").strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict):
                error = parsed.get("error")
                if isinstance(error, dict):         # the OpenAI shape
                    error = error.get("message")
                detail = str(parsed.get("detail") or parsed.get("message") or error or detail)
        except ValueError:
            pass
        raise EngineError(f"The engine rejected the request (HTTP {e.code}): {detail[:400]}") from e
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise EngineError(f"Could not reach the engine at {url}: {reason}") from e


Poster = Callable[[str, bytes, dict[str, str], float], tuple[bytes, dict[str, str]]]


class DramaClient:
    """Fish Speech API server (``POST /v1/tts``) with Drama 3 loaded."""

    key = "drama3"
    label = "Fish Audio Drama 3"
    sample_rate = 44_100
    PARAMS = ("temperature", "top_p", "top_k")
    # Fields the server wants as integers.
    INT_PARAMS = frozenset({"top_k"})

    def __init__(self, url: str, post: Poster = _http_post, timeout: float = 900.0):
        self.url = url.rstrip("/")
        self._post = post
        self.timeout = timeout

    def synthesize(
        self, text: str, reference: VoiceReference, seed: int, params: dict | None = None
    ) -> tuple[torch.Tensor, int]:
        payload: dict[str, Any] = {
            "text": text,
            "format": "wav",
            "streaming": False,
            "seed": int(seed) % (MAX_SEED + 1),
            # Every clip of the speaker is sent: Drama 3 conditions on all of
            # them. The server accepts base64 for the bytes when the body is JSON.
            "references": [
                {"audio": base64.b64encode(clip.wav_bytes).decode("ascii"), "text": clip.transcript}
                for clip in reference.clips
            ],
        }
        payload.update(self._sampling(params))
        return wav_to_tensor(self._send("/v1/tts", payload)[0])

    def _sampling(self, params: dict | None) -> dict[str, Any]:
        given = {name: (params or {}).get(name) for name in self.PARAMS}
        return {
            name: int(value) if name in self.INT_PARAMS else float(value)
            for name, value in given.items() if value is not None
        }

    def _send(self, path: str, payload: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        return self._post(
            self.url + path,
            json.dumps(payload).encode("utf-8"),
            {"Content-Type": "application/json", "Accept": "audio/wav"},
            self.timeout,
        )


class FastDramaClient(DramaClient):
    """SGLang-Omni (``POST /v1/audio/speech``) with Drama 3 loaded.

    It speaks many lines at once, and differs from Fish Speech's own server in two
    ways that matter here. It refuses a ``seed``, so takes cannot be reproduced.
    And its authors advise against a ``top_k`` for this model, because a low one
    lets a line fall silent after its first phrase, so that is not offered.
    """

    PARAMS = ("temperature", "top_p")
    # Now and then a take ends before it begins, or never ends. Both are bad luck.
    TRIES = 3
    # Drama 3 makes about 21.5 frames a second and people speak about 14 characters
    # in one. Room for three times that and ten seconds stops a runaway take early.
    FRAMES_PER_CHAR = 4.6
    SPARE_FRAMES = 215
    MAX_FRAMES = 2048           # the most the server accepts; about 95 seconds

    def synthesize(
        self, text: str, reference: VoiceReference, seed: int, params: dict | None = None
    ) -> tuple[torch.Tensor, int]:
        payload: dict[str, Any] = {
            "input": text,
            "response_format": "wav",
            "max_new_tokens": min(
                self.MAX_FRAMES, self.SPARE_FRAMES + round(len(text) * self.FRAMES_PER_CHAR)
            ),
            "references": [
                {
                    "audio_path": "data:audio/wav;base64," + base64.b64encode(clip.wav_bytes).decode("ascii"),
                    "text": clip.transcript,
                }
                for clip in reference.clips
            ],
            **self._sampling(params),
        }
        for tries_left in reversed(range(self.TRIES)):
            try:
                body, headers = self._send("/v1/audio/speech", payload)
            except EngineError as e:
                if tries_left and "no audio frames" in str(e):
                    continue
                raise
            if headers.get("x-finish-reason") != "length":
                break
            logger.warning(f"[{self.key}] a take did not come to an end: {text[:60]!r}")
        return wav_to_tensor(body)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class RemoteAudioGenerator:
    """Chunk-by-chunk generation against a remote engine."""

    def __init__(
        self,
        client: Any,
        id_base: int = REMOTE_ID_BASE,
        prepare_chunks: Callable[[List[str]], List[str]] | None = None,
        spoken_text: Callable[[str], str] | None = None,
        parallel: int = 1,
    ):
        self.use(client, parallel)
        self.key = client.key
        self.sample_rate = client.sample_rate
        self._prepare_chunks = prepare_chunks
        self._spoken_text = spoken_text
        self._id_base = id_base
        self._next_id = id_base
        self._stopped: set[int] = set()
        self._stop_all_below = id_base - 1
        self._active = 0
        self._id_lock = threading.Lock()
        # The judges are models on the GPU, and only one thread may use them.
        self._judge_lock = threading.Lock()

    def use(self, client: Any, parallel: int = 1) -> None:
        """Speak through this client, which takes ``parallel`` requests at a time."""
        self.client = client
        self.parallel = max(1, parallel)
        # Shared by everything that asks, so that a server is never given more
        # than it can take: the rest queue here.
        self._slots = threading.BoundedSemaphore(self.parallel)

    @property
    def is_generating(self) -> bool:
        return self._active > 0

    def owns(self, generation_id: int) -> bool:
        return self._id_base <= generation_id < self._id_base + REMOTE_ID_SPAN

    def request_stop(self, generation_id: int | None = None) -> None:
        with self._id_lock:
            if generation_id is None:
                self._stop_all_below = self._next_id
            else:
                self._stopped.add(generation_id)
        logger.info(f"Stop requested for {self.key} generation {generation_id or 'ALL'}")

    def _is_stopped(self, generation_id: int) -> bool:
        with self._id_lock:
            return generation_id in self._stopped or generation_id <= self._stop_all_below

    def synthesize_once(
        self,
        text: str,
        reference: VoiceReference,
        seed: int,
        params: dict | None = None,
    ) -> tuple[torch.Tensor, int]:
        """One standalone take (used for auditions). Safe to call from several threads."""
        script = self._prepare_chunks([text])[0] if self._prepare_chunks else text
        return self._request(script, reference, seed, params)

    def _request(
        self, script: str, reference: VoiceReference, seed: int, params: dict | None,
        over: threading.Event | None = None,
    ) -> tuple[torch.Tensor, int]:
        with self._slots:
            if over is not None and over.is_set():
                raise EngineError("Stopped")        # nobody is waiting for this one
            return self.client.synthesize(script, reference, seed, params)

    def generate_long_audio(
        self,
        text_chunks: List[str],
        reference: VoiceReference,
        rng_seed: int = 0,
        gen_params: dict | None = None,
        num_candidates: int = 1,
        selector: Any = None,
        max_rounds: int = 1,
        speaker_audio: torch.Tensor | None = None,
        on_selection: Callable[[int, dict], None] | None = None,
        start_index: int = 0,
        end_index: int | None = None,
        **_unused: Any,
    ) -> tuple[int, Generator[torch.Tensor, None, None]]:
        """Same contract as ``AudioGenerator.generate_long_audio``.

        ``end_index`` is where to stop, for a caller that wants only some of the
        chunks: with a server that takes several at once, the ones after are
        already being made while the first is handed over.

        Continuation arguments are accepted and ignored: there is no latent to
        carry between chunks for these engines.
        """
        with self._id_lock:
            self._next_id += 1
            generation_id = self._next_id
        scripts = self._prepare_chunks(list(text_chunks)) if self._prepare_chunks else list(text_chunks)
        return generation_id, self._generate_chunks(
            scripts, reference, rng_seed, generation_id, gen_params,
            num_candidates, selector, max_rounds, speaker_audio, on_selection,
            range(start_index, len(scripts) if end_index is None else min(end_index, len(scripts))),
        )

    def _generate_chunks(
        self,
        scripts: List[str],
        reference: VoiceReference,
        rng_seed: int,
        generation_id: int,
        gen_params: dict | None,
        num_candidates: int,
        selector: Any,
        max_rounds: int,
        speaker_audio: torch.Tensor | None,
        on_selection: Callable[[int, dict], None] | None,
        indices: range,
    ) -> Generator[torch.Tensor, None, None]:
        per_chunk = max(1, num_candidates) if selector is not None else 1
        # Enough chunks to fill the server, and one more to replace the first that
        # is done. A server that takes one request at a time is given one.
        ahead = 1 if self.parallel == 1 else -(-self.parallel // per_chunk) + 1
        over = threading.Event()
        pool = ThreadPoolExecutor(ahead, thread_name_prefix=f"{self.key}-chunk")
        pending: deque[Future] = deque()
        waiting = iter(indices)
        try:
            with self._id_lock:
                self._active += 1
            while True:
                stopped = self._is_stopped(generation_id)
                while not stopped and len(pending) < ahead and (i := next(waiting, None)) is not None:
                    logger.info(f"[{self.key}] chunk {i + 1}/{len(scripts)}")
                    pending.append(pool.submit(
                        self._best_take, i, scripts[i], reference, rng_seed, gen_params,
                        num_candidates, selector, max_rounds, speaker_audio, over,
                    ))
                # What is finished when the user stops is kept; the rest is not waited for.
                if not pending or (stopped and not pending[0].done()):
                    if stopped:
                        logger.info(f"{self.key} generation {generation_id} stopped by user")
                    return
                audio, chunk_index, selection = pending.popleft().result()
                # Reported here rather than when it was made, so that it arrives in order.
                if selection is not None and on_selection is not None:
                    try:
                        on_selection(chunk_index, selection)
                    except Exception as e:  # never let reporting break generation
                        logger.debug(f"on_selection callback failed: {e}")
                yield audio
        finally:
            over.set()
            pool.shutdown(wait=False, cancel_futures=True)
            with self._id_lock:
                self._active -= 1
                self._stopped.discard(generation_id)

    def _best_take(
        self,
        chunk_index: int,
        script: str,
        reference: VoiceReference,
        rng_seed: int,
        gen_params: dict | None,
        num_candidates: int,
        selector: Any,
        max_rounds: int,
        speaker_audio: torch.Tensor | None,
        over: threading.Event,
    ) -> tuple[torch.Tensor, int, dict | None]:
        """One take, or the best of several when a selector is supplied.

        Returns the audio, the chunk's index and what the selector said. Unlike
        Echo, takes cannot share a batched pass, so N takes cost N requests.
        """
        base_seed = rng_seed + chunk_index * SEED_STRIDE_CHUNK
        if selector is None:
            audio, _rate = self._request(script, reference, base_seed, gen_params, over)
            return audio, chunk_index, None

        # The verifier compares against what is spoken, not the markup.
        spoken = self._spoken_text(script) if self._spoken_text else script
        rounds, per_round = max(1, max_rounds), max(1, num_candidates)
        takes: list[Candidate] = []
        with ThreadPoolExecutor(min(per_round, self.parallel)) as pool:
            for round_index in range(rounds):
                round_seed = base_seed + round_index * SEED_STRIDE_ROUND
                made = pool.map(
                    lambda seed: (seed, *self._request(script, reference, seed, gen_params, over)),
                    range(round_seed, round_seed + per_round),
                )
                for seed, audio, rate in made:
                    takes.append(Candidate(index=len(takes), seed=seed, audio=audio, sample_rate=rate))
                try:
                    with self._judge_lock:
                        selection = selector.select(takes, spoken, speaker_audio)
                except Exception as e:
                    logger.error(f"Take verification failed, keeping the first take: {e}")
                    return takes[0].audio, chunk_index, None
                if selection.acceptable:
                    break
        return takes[selection.winner].audio, chunk_index, {**selection.as_dict(), "rounds": rounds}
