"""Running a saved job from text to audio on disk.

Nothing here knows about HTTP: ``run_job`` yields plain dict events, so a web
request can stream them and a background worker can simply consume them.
"""
import asyncio
import logging
import time
from collections import deque
from typing import AsyncGenerator

import torchaudio

from .audio_generator import AudioGenerator
from .audio_output import SAMPLE_RATE, chunk_to_wav_bytes
from .job_manager import (
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_RUNNING,
    STATUS_STOPPED,
    EtaTracker,
    Job,
    JobManager,
)
from .schemas import CleaningOptions
from .text_normalizer import NormalizationLevel, TextNormalizer
from .text_segmenter import segment_text
from .voice_manager import VoiceManager

logger = logging.getLogger(__name__)


def prepare_chunks(
    text: str, cleaning: CleaningOptions | None, level: NormalizationLevel
) -> list[str]:
    """Run the text pipeline: clean, normalize, segment.

    Cleaning comes first, so page furniture is gone and split sentences are
    rejoined before the segmenter turns line breaks into pauses.
    """
    source_text = cleaning.apply(text) if cleaning else text
    normalized_text = TextNormalizer(level=level).normalize(source_text)
    chunks = segment_text(normalized_text)
    logger.info(f"Prepared text ({len(text)} -> {len(normalized_text)} chars, {len(chunks)} chunks)")
    return chunks


def load_chunk_audio(job_manager: JobManager, job: Job, index: int):
    """Load a finished chunk as [1, 1, samples] for continuation seeding."""
    path = job_manager.chunk_path(job.id, index)
    if not path.exists():
        return None
    try:
        audio, _sr = torchaudio.load(str(path))
        return audio.unsqueeze(0)  # [channels, samples] -> [1, channels, samples]
    except Exception as e:
        logger.warning(f"Could not load chunk {index} of job {job.id}: {e}")
        return None


async def run_job(
    job: Job,
    *,
    job_manager: JobManager,
    audio_generator: AudioGenerator,
    voice_manager: VoiceManager,
    selector=None,
    speaker_audio=None,
) -> AsyncGenerator[dict, None]:
    """Generate a job's unfinished chunks, saving each and yielding events.

    A new job and an interrupted one take the same path: everything needed is in
    the job's own settings. When earlier chunks exist, the last one's audio seeds
    the continuation, so the join sounds as it would in an uninterrupted run.

    Events are dicts with a ``type`` of start, verification, progress, chunk
    (with the encoded audio under ``wav``) or complete.
    """
    settings = job.settings or {}
    text_chunks = [c.text for c in job.chunks]
    start_index = job.resume_index
    seed = int(settings.get("seed", 0))
    speaker_latent, speaker_mask = voice_manager.get_voice(job.voice)

    continuation_audio = None
    previous_text = ""
    if start_index > 0:
        continuation_audio = await asyncio.to_thread(
            load_chunk_audio, job_manager, job, start_index - 1
        )
        if continuation_audio is None:
            logger.warning(
                f"Job {job.id}: previous chunk audio missing, resuming without continuation"
            )
        else:
            previous_text = job.chunks[start_index - 1].text

    if job.status != STATUS_RUNNING:
        job.status = STATUS_RUNNING
        job_manager.save(job)

    # The generator runs on a worker thread, so selections land in a queue and
    # are drained here in order, after each chunk arrives.
    selections: deque = deque()

    generation_id, generator = audio_generator.generate_long_audio(
        text_chunks, speaker_latent, speaker_mask,
        rng_seed=seed,
        gen_params=settings.get("gen_params") or None,
        num_candidates=int(settings.get("candidates", 1)) if selector else 1,
        selector=selector,
        max_rounds=int(settings.get("max_rounds", 1)) if selector else 1,
        speaker_audio=speaker_audio,
        on_selection=(lambda idx, payload: selections.append((idx, payload))) if selector else None,
        start_index=start_index,
        initial_continuation_audio=continuation_audio,
        initial_previous_text=previous_text,
    )

    tracker = EtaTracker(len(text_chunks), already_done=start_index)
    index = start_index
    stopped_early = False

    try:
        start_event = {
            'type': 'start',
            'generation_id': generation_id,
            'job_id': job.id,
            'chunks': len(text_chunks),
            'start_index': start_index,
            'seed': seed,
            'verify': bool(selector),
        }
        if selector is not None:
            # Report what actually loaded, so a verifier that failed to come up
            # is visible in the UI rather than only in the console.
            start_event['verifiers'] = [t.name for t in selector.transcribers]
            start_event['speaker_check'] = bool(selector.speaker_similarity)
        yield start_event

        while True:
            started = time.monotonic()
            audio_chunk = await asyncio.to_thread(next, generator, None)
            if audio_chunk is None:
                stopped_early = index < len(text_chunks)
                break
            tracker.record(time.monotonic() - started)

            # Encode once: the same bytes go to disk and to the caller.
            wav_bytes = await asyncio.to_thread(
                chunk_to_wav_bytes, audio_chunk,
                bool(settings.get("normalize_volume")), bool(settings.get("clean_audio")),
            )
            duration = audio_chunk.shape[-1] / SAMPLE_RATE

            verification = None
            while selections:
                chunk_index, payload = selections.popleft()
                verification = payload
                yield {'type': 'verification', 'chunk': chunk_index, **payload}

            best = None
            if verification:
                best = next(
                    (c for c in verification["candidates"] if c["index"] == verification["winner"]),
                    None,
                )

            await asyncio.to_thread(
                job_manager.record_chunk,
                job, index, wav_bytes, duration,
                tracker.per_chunk[-1] if tracker.per_chunk else None,
                (best or {}).get("seed"),
                (best or {}).get("score"),
                (best or {}).get("wer"),
                len(verification["candidates"]) if verification else None,
            )

            yield {
                'type': 'progress',
                'message': f"Generated chunk {index + 1}/{len(text_chunks)}",
                **tracker.as_dict(),
            }
            yield {'type': 'chunk', 'index': index, 'wav': wav_bytes}
            index += 1

        job_manager.finish(job, STATUS_STOPPED if stopped_early else STATUS_COMPLETE)
        yield {'type': 'complete', 'job_id': job.id, 'stopped': stopped_early}
    except Exception:
        job_manager.finish(job, STATUS_FAILED)
        raise
    except (asyncio.CancelledError, GeneratorExit):
        # The caller went away (closed tab, Stop button): nobody is left to
        # drive this generation, so it is stopped rather than still running.
        job_manager.finish(job, STATUS_COMPLETE if job.complete else STATUS_STOPPED)
        raise
    finally:
        # Close the generator to clean up the active-generation count. The lock
        # is released per-chunk (before yield), so no lock leak here. If the
        # generator is still executing in the thread pool, close() raises
        # ValueError - in that case it stops on the next stop-flag check.
        try:
            generator.close()
        except ValueError:
            pass
