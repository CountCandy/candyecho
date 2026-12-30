"""Auditioning reference clips: which recordings clone a speaker best."""
import asyncio
import base64
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..audio_output import chunk_to_wav_bytes
from ..dependencies import get_voice_manager
from ..engine_setup import prepare_remote_engine
from ..remote_engines import EngineError, wav_to_tensor
from ..schemas import AUDITION_LINE, AuditionRequest
from ..sse import encode_event
from ..take_verification import get_speaker_similarity
from ..voice_manager import VoiceManager
from ..voice_transcripts import ReferenceClip, VoiceReference

logger = logging.getLogger(__name__)
router = APIRouter()


def audition_trials(clips: list[ReferenceClip]) -> list[tuple[str, list[ReferenceClip]]]:
    """Which combinations of clips to try: each alone, all together, and (for
    three or more) all-but-one, which shows up a clip that drags the set down."""
    trials = [(f"{clip.name} alone", [clip]) for clip in clips]
    if len(clips) >= 2:
        trials.append(("All together", list(clips)))
    if len(clips) >= 3:
        for left_out in clips:
            trials.append(
                (f"All except {left_out.name}", [c for c in clips if c is not left_out])
            )
    return trials


@router.post("/audition")
async def audition(
    body: AuditionRequest,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
):
    """Find out which reference clips clone a speaker best (SSE stream).

    Generates the same line from each clip and from combinations of them, and
    scores every take by how close it sounds to the speaker, measured against
    *all* the clips rather than only the ones it was cloned from. Results arrive
    one trial at a time, each with its best take to listen to, then a ranking.
    """
    engine = request.app.state.engines.get(body.engine)
    if engine is None:
        raise HTTPException(
            status_code=400, detail="Auditions need an engine that clones from reference clips"
        )
    names = list(dict.fromkeys(body.voices))
    known = set(voice_manager.get_voice_names())
    missing = [n for n in names if n not in known]
    if missing:
        raise HTTPException(status_code=404, detail=f"Voice '{missing[0]}' not found")
    text = (body.text or "").strip() or AUDITION_LINE
    base_seed = body.seed if body.seed is not None else random.randint(0, 2_000_000_000)

    async def events() -> AsyncGenerator[str, None]:
        try:
            prepared: dict = {}
            async for event in prepare_remote_engine(
                request.app.state, engine, voice_manager, names[0], prepared, names[1:]
            ):
                yield encode_event(event)
            clips = prepared["reference"].clips

            if getattr(request.app.state, "selector", None) is None and getattr(request.app.state, "speaker_similarity", None) is None:
                yield encode_event({"type": "status", "message": "Loading the speaker-similarity model..."})
            similarity = await asyncio.to_thread(get_speaker_similarity, request.app.state)

            def embed_clip(clip: ReferenceClip):
                audio, rate = wav_to_tensor(clip.wav_bytes)
                return similarity.embed(audio[0], rate)

            targets = [await asyncio.to_thread(embed_clip, clip) for clip in clips]

            trials = audition_trials(clips)
            yield encode_event({
                "type": "start", "trials": len(trials), "takes": body.takes,
                "text": text, "seed": base_seed,
            })

            def run_trial(used: list[ReferenceClip]) -> dict:
                reference = VoiceReference(
                    name=used[0].name, wav_bytes=used[0].wav_bytes,
                    transcript=used[0].transcript, extras=tuple(used[1:]),
                )
                scores: list[float] = []
                best_audio, best_score, best_rate, best_seed = None, -1.0, engine.sample_rate, base_seed
                # Same seeds for every trial, so only the clips differ.
                seeds = range(base_seed, base_seed + body.takes)
                with ThreadPoolExecutor(min(body.takes, engine.generator.parallel)) as pool:
                    made = list(pool.map(
                        lambda seed: engine.generator.synthesize_once(text, reference, seed), seeds
                    ))
                for seed, (audio, rate) in zip(seeds, made):
                    embedding = similarity.embed(audio[0], rate)
                    score = sum(similarity.score(t, embedding) for t in targets) / len(targets)
                    scores.append(score)
                    if score > best_score:
                        best_audio, best_score, best_rate, best_seed = audio, score, rate, seed
                wav = chunk_to_wav_bytes(best_audio, False, False, best_rate)
                return {
                    "score": round(sum(scores) / len(scores), 4),
                    "best": round(best_score, 4),
                    "takes": [round(s, 4) for s in scores],
                    "seed": best_seed,
                    "audio": base64.b64encode(wav).decode("utf-8"),
                }

            results: list[dict] = []
            for number, (label, used) in enumerate(trials, start=1):
                yield encode_event({"type": "status", "message": f"Trial {number} of {len(trials)}: {label}..."})
                outcome = await asyncio.to_thread(run_trial, used)
                outcome.update(label=label, voices=[c.name for c in used])
                results.append(outcome)
                yield encode_event({"type": "trial", "number": number, **outcome})

            ranking = sorted(results, key=lambda r: r["score"], reverse=True)
            yield encode_event({
                "type": "complete",
                "ranking": [
                    {"label": r["label"], "voices": r["voices"], "score": r["score"]}
                    for r in ranking
                ],
            })
        except EngineError as e:
            yield encode_event({"type": "error", "message": str(e)})
        except Exception as e:
            logger.error(f"Audition error: {e}", exc_info=True)
            yield encode_event({"type": "error", "message": str(e)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
