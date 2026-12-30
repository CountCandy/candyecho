"""Running a saved job from text to audio on disk.

Nothing here knows about HTTP: ``run_job`` yields plain dict events, so a web
request can stream them and a background worker can simply consume them.
"""
import asyncio
import logging
import random
import time
from collections import deque
from contextlib import aclosing, suppress
from typing import AsyncGenerator

import torchaudio

from .audio_output import chunk_to_wav_bytes
from .chapters import split_heading
from .drama_markup import protect_markup
from .engine_setup import RunSetup, find_engine, setup_run
from .engines import Engine
from .job_manager import (
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_RUNNING,
    STATUS_STOPPED,
    EtaTracker,
    Job,
    JobManager,
)
from .remote_engines import SetupError
from .schemas import CleaningOptions, GenerationSettings
from .text_normalizer import NormalizationLevel, TextNormalizer
from .text_segmenter import segment_text
from .voice_match import describe_selection, voice_match_summary

logger = logging.getLogger(__name__)


def prepare_chunks(
    text: str,
    cleaning: CleaningOptions | None,
    level: NormalizationLevel,
    engine: Engine | None = None,
    verify: bool = False,
    title: str = "",
) -> list[str]:
    """Run the text pipeline: clean, normalize, segment.

    Cleaning comes first, so page furniture is gone and split sentences are
    rejoined before the segmenter turns line breaks into pauses.

    For an engine with script markup (Drama 3) the markup is hidden from those
    stages and put back afterwards; otherwise they spell ``<soft>`` out as words
    and the engine reads it aloud. Such engines also get larger chunks than
    Echo's 30-second limit allows.

    ``title`` is a chapter's title. Its heading skips the cleaning, which would
    otherwise take "Night 2" for a page header and drop the number.
    """
    restore = None
    if engine is not None and engine.supports_tags:
        text, restore = protect_markup(text)

    source_text = text
    if cleaning:
        heading, body = split_heading(text, title) if title else ([], text)
        source_text = "\n\n".join(part for part in (*heading, cleaning.apply(body)) if part)
    normalized_text = TextNormalizer(level=level).normalize(source_text)
    if engine is None:
        chunks = segment_text(normalized_text)
    else:
        min_chunk, max_chunk = engine.chunk_limits(verify)
        chunks = segment_text(normalized_text, max_chunk=max_chunk, min_chunk=min_chunk)
    if restore is not None:
        chunks = [c for c in (restore(chunk) for chunk in chunks) if c]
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


async def continuation_for(job_manager: JobManager, job: Job, index: int) -> tuple:
    """(audio, text) of the chunk before ``index``, for Echo to carry on from."""
    if index <= 0:
        return None, ""
    audio = await asyncio.to_thread(load_chunk_audio, job_manager, job, index - 1)
    if audio is None:
        logger.warning(f"Job {job.id}: previous chunk audio missing, going on without continuation")
        return None, ""
    return audio, job.chunks[index - 1].text


async def take_of_chunk(
    job: Job, setup: RunSetup, job_manager: JobManager, index: int, seed: int
):
    """Another take of one chunk, made as the original was but with a new seed.

    None if the generation was stopped. With Echo it continues from the chunk
    before it. The chunk after it was made to follow the *old* take, so that one
    join can be slightly less smooth than the rest.
    """
    continuation_audio, previous_text = None, ""
    if setup.continues_audio:
        continuation_audio, previous_text = await continuation_for(job_manager, job, index)
    only_this_one = {"end_index": index + 1} if setup.engine else {}
    _generation_id, generator = setup.generator.generate_long_audio(
        [c.text for c in job.chunks], *setup.voice_args,
        rng_seed=seed,
        gen_params=(job.settings or {}).get("gen_params") or None,
        start_index=index,
        initial_continuation_audio=continuation_audio,
        initial_previous_text=previous_text,
        **only_this_one,
    )
    try:
        return await asyncio.to_thread(next, generator, None)
    finally:
        with suppress(ValueError):      # still running if we were cancelled
            generator.close()


async def _run_claimed(
    job: Job, setup: RunSetup, job_manager: JobManager
) -> AsyncGenerator[dict, None]:
    """The body of ``run_job``, once the job is ours alone to write to."""
    settings = job.settings or {}
    text_chunks = [c.text for c in job.chunks]
    start_index = job.resume_index
    seed = int(settings.get("seed", 0))
    sample_rate = setup.sample_rate
    selector = setup.selector

    continuation_audio, previous_text = None, ""
    if setup.continues_audio:
        continuation_audio, previous_text = await continuation_for(job_manager, job, start_index)

    if job.status != STATUS_RUNNING:
        job.status = STATUS_RUNNING
        job_manager.save(job)

    # The generator runs on a worker thread, so selections land in a queue and
    # are drained here in order, after each chunk arrives.
    selections: deque = deque()

    generation_id, generator = setup.generator.generate_long_audio(
        text_chunks, *setup.voice_args,
        rng_seed=seed,
        gen_params=settings.get("gen_params") or None,
        num_candidates=int(settings.get("candidates", 1)) if selector else 1,
        selector=selector,
        max_rounds=int(settings.get("max_rounds", 1)) if selector else 1,
        speaker_audio=setup.speaker_audio,
        on_selection=(lambda idx, payload: selections.append((idx, payload))) if selector else None,
        start_index=start_index,
        initial_continuation_audio=continuation_audio,
        initial_previous_text=previous_text,
    )

    # Chunks made side by side arrive in bursts, so the pace is taken over a few of them.
    tracker = EtaTracker(
        len(text_chunks), already_done=start_index, window=max(5, 2 * setup.parallel)
    )
    index = start_index
    stopped_early = False
    voice_scores: list[tuple[int, float, float]] = []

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

        # Every finished chunk is rated against the sample, so the result says
        # how close the output is whether or not best-of-N was on.
        reference_embedding = None
        if setup.voice_scorer is not None and setup.speaker_audio is not None:
            try:
                reference_embedding = await asyncio.to_thread(
                    setup.voice_scorer.embed, setup.speaker_audio, sample_rate
                )
            except Exception as e:
                logger.warning(f"Voice match will not be reported: {e}")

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
                bool(settings.get("normalize_volume")), bool(settings.get("clean_audio")), sample_rate,
            )
            duration = audio_chunk.shape[-1] / float(sample_rate)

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

            voice_match = (best or {}).get("speaker_similarity")
            if voice_match is None and reference_embedding is not None:
                try:
                    embedding = await asyncio.to_thread(
                        setup.voice_scorer.embed, audio_chunk, sample_rate
                    )
                    voice_match = round(setup.voice_scorer.score(reference_embedding, embedding), 4)
                except Exception as e:
                    logger.warning(f"Voice match failed for chunk {index + 1}: {e}")
            if voice_match is not None:
                voice_scores.append((index, voice_match, duration))
            if verification or voice_match is not None:
                logger.info(describe_selection(index, len(text_chunks), verification, voice_match))

            await asyncio.to_thread(
                job_manager.record_chunk,
                job, index, wav_bytes, duration,
                tracker.per_chunk[-1] if tracker.per_chunk else None,
                (best or {}).get("seed"),
                (best or {}).get("score"),
                (best or {}).get("wer"),
                len(verification["candidates"]) if verification else None,
                voice_match,
            )

            progress = {
                'type': 'progress',
                'message': f"Generated chunk {index + 1}/{len(text_chunks)}",
                **tracker.as_dict(),
            }
            if voice_match is not None:
                progress['voice_match'] = voice_match
            yield progress
            yield {'type': 'chunk', 'index': index, 'wav': wav_bytes}
            index += 1

        job_manager.finish(job, STATUS_STOPPED if stopped_early else STATUS_COMPLETE)
        complete = {'type': 'complete', 'job_id': job.id, 'stopped': stopped_early}
        summary = voice_match_summary(voice_scores)
        if summary:
            complete['voice_match'] = summary
            logger.info(
                f"Job {job.id}: voice match to '{job.voice}' {summary['mean'] * 100:.1f}% "
                f"over {summary['chunks']} chunk(s), lowest {summary['lowest'] * 100:.1f}% "
                f"(chunk {summary['lowest_chunk'] + 1})"
            )
        yield complete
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


async def run_job(job: Job, setup: RunSetup, job_manager: JobManager) -> AsyncGenerator[dict, None]:
    """Generate a job's unfinished chunks, saving each and yielding events.

    A new job and an interrupted one take the same path: everything needed is in
    the job's own settings, plus the engine and voice that ``setup_run`` got
    ready. When earlier chunks exist, Echo continues from the last one's audio,
    so the join sounds as it would in an uninterrupted run.

    Events are dicts with a ``type`` of start, verification, progress, chunk
    (with the encoded audio under ``wav``) or complete. Raises ``JobBusy`` if
    something else is already generating into this job.
    """
    with job_manager.claim(job.id):
        async with aclosing(_run_claimed(job, setup, job_manager)) as events:
            async for event in events:
                yield event


async def generate_text(
    app_state, text: str, settings: GenerationSettings, label: str = "", title: str = ""
) -> AsyncGenerator[dict, None]:
    """Turn a text into a new saved job, from cleaning it to the last chunk.

    Yields ``run_job``'s events, preceded by ``status`` ones while an engine or
    model gets ready. Raises ``EngineError`` with a user-facing message.
    ``label`` names the batch in the list; ``title`` is for ``prepare_chunks``.
    """
    if settings.voice not in app_state.voice_manager.get_voice_names():
        raise SetupError(f"Voice {settings.voice} not found")
    engine = find_engine(app_state, settings.engine)

    # Off the event loop: a whole book takes seconds, which would otherwise
    # freeze every other request.
    text_chunks = await asyncio.to_thread(
        prepare_chunks, text, settings.cleaning, settings.normalization_level, engine,
        settings.verify, title,
    )
    if not text_chunks:
        raise SetupError("There is nothing left to speak after cleaning the text.")

    job_settings = {
        # An explicit seed reproduces a run; a blank one varies each time and is
        # reported back so it can be reused.
        "seed": settings.seed if settings.seed is not None else random.randint(0, 2_147_483_647),
        "verify": settings.verify,
        "verify_voice": settings.verify and settings.verify_voice,
        "candidates": settings.candidates if settings.verify else 1,
        "max_rounds": settings.max_rounds if settings.verify else 1,
        "verify_threshold": settings.verify_threshold,
        "normalize_volume": settings.normalize_volume,
        "clean_audio": settings.clean_audio,
        "gen_params": settings.sampler_overrides(engine),
        "engine": settings.engine,
        "extra_voices": settings.extra_voices,
        # Kept so an exported ebook can leave out the same page furniture.
        "cleaning": settings.cleaning.model_dump() if settings.cleaning else None,
    }
    if label:
        job_settings["label"] = label
    prepared: dict = {}
    async for event in setup_run(app_state, settings.voice, job_settings, prepared):
        yield event
    setup: RunSetup = prepared["run"]
    job_settings.update(
        verify=bool(setup.selector),
        sample_rate=setup.sample_rate,
        extra_voices=setup.extra_voices,
    )

    job_manager: JobManager = app_state.job_manager
    job = job_manager.create(
        text_chunks, voice=settings.voice, settings=job_settings, source_text=text
    )
    with app_state.awake.because(f"job {job.id}"):
        async with aclosing(run_job(job, setup, job_manager)) as events:
            async for event in events:
                yield event


async def continue_job(app_state, job: Job) -> AsyncGenerator[dict, None]:
    """Carry on with an interrupted job from its first unfinished chunk."""
    if job.voice not in app_state.voice_manager.get_voice_names():
        raise SetupError(f"Voice '{job.voice}' is no longer available")
    prepared: dict = {}
    async for event in setup_run(app_state, job.voice, job.settings or {}, prepared):
        yield event
    with app_state.awake.because(f"job {job.id}"):
        async with aclosing(run_job(job, prepared["run"], app_state.job_manager)) as events:
            async for event in events:
                yield event
