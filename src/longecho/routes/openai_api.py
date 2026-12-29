"""OpenAI-compatible TTS API, for SillyTavern and other tools."""
import asyncio

import torch
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from ..audio_generator import AudioGenerator
from ..audio_output import clean_audio, encode_audio, normalize_audio
from ..dependencies import get_audio_generator, get_voice_manager
from ..engine_setup import ensure_echo_loaded, prepare_remote_engine
from ..engines import ECHO_SAMPLE_RATE, Engine
from ..generation import prepare_chunks
from ..remote_engines import EngineError
from ..schemas import SpeechRequest
from ..voice_manager import VoiceManager

router = APIRouter()


@router.get("/v1/audio/voices")
async def openai_list_voices(voice_manager: VoiceManager = Depends(get_voice_manager)):
    """List available voices (convenience endpoint for OpenAI-compatible clients)."""
    return {"voices": sorted(voice_manager.get_voice_names())}


@router.post("/v1/audio/speech")
async def openai_audio_speech(
    body: SpeechRequest,
    request: Request,
    voice_manager: VoiceManager = Depends(get_voice_manager),
    audio_generator: AudioGenerator = Depends(get_audio_generator),
):
    """
    Non-streaming, OpenAI-compatible speech synthesis.

    Generates the full clip for `input` in the requested `voice` and returns it
    as one audio response (WAV by default; mp3/flac/ogg via FFmpeg). This is the
    endpoint SillyTavern's "OpenAI Compatible" TTS provider expects.
    """
    if body.voice not in voice_manager.get_voice_names():
        raise HTTPException(status_code=404, detail=f"Voice '{body.voice}' not found")

    engine: Engine | None = request.app.state.engines.get(body.model.strip().lower())

    text_chunks = await asyncio.to_thread(
        prepare_chunks, body.input, body.cleaning, body.normalization_level, engine
    )
    if not text_chunks:
        raise HTTPException(status_code=400, detail="No speakable text in input")

    sample_rate = ECHO_SAMPLE_RATE
    if engine is None:
        async for _event in ensure_echo_loaded(request.app.state):
            pass
        speaker_latent, speaker_mask = voice_manager.get_voice(body.voice)
        _gen_id, generator = audio_generator.generate_long_audio(
            text_chunks, speaker_latent, speaker_mask
        )
    else:
        prepared: dict = {}
        try:
            async for _event in prepare_remote_engine(
                request.app.state, engine, voice_manager, body.voice, prepared
            ):
                pass
        except EngineError as e:
            raise HTTPException(status_code=503, detail=str(e))
        sample_rate = engine.sample_rate
        _gen_id, generator = engine.generator.generate_long_audio(
            text_chunks, prepared["reference"]
        )

    parts: list[torch.Tensor] = []
    try:
        while True:
            chunk = await asyncio.to_thread(next, generator, None)
            if chunk is None:
                break
            parts.append(chunk[0].detach().cpu())  # [channels, samples]
    except EngineError as e:
        raise HTTPException(status_code=502, detail=str(e))
    finally:
        try:
            generator.close()
        except ValueError:
            pass

    if not parts:
        raise HTTPException(status_code=500, detail="No audio was generated")

    audio = torch.cat(parts, dim=-1)
    if body.clean_audio:
        audio = clean_audio(audio, sample_rate)
    if body.normalize_volume:
        audio = normalize_audio(audio)

    data, media_type = encode_audio(audio, body.response_format, sample_rate)
    return Response(content=data, media_type=media_type)
