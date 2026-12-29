"""Turning generated audio into files: cleanup, loudness, encoding, joining."""
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import torchaudio

from .engines import ECHO_SAMPLE_RATE

logger = logging.getLogger(__name__)

# Target ~ -20 dBFS RMS with a peak safety limit, so quiet/loud voices land at a
# consistent perceived loudness when volume normalization is enabled.
_NORM_TARGET_RMS = 0.1
_NORM_MAX_GAIN = 8.0
_NORM_PEAK_LIMIT = 0.99


def normalize_audio(audio_cpu: torch.Tensor) -> torch.Tensor:
    """RMS-normalize audio toward a consistent loudness, clamped to avoid clipping."""
    rms = audio_cpu.pow(2).mean().sqrt()
    if not torch.isfinite(rms) or float(rms) < 1e-6:
        return audio_cpu
    gain = min(float(_NORM_TARGET_RMS / rms), _NORM_MAX_GAIN)
    out = audio_cpu * gain
    peak = out.abs().max()
    if float(peak) > _NORM_PEAK_LIMIT:
        out = out * (_NORM_PEAK_LIMIT / peak)
    return out


# Audio cleanup: a high-pass to drop sub-bass rumble/DC, plus a gentle,
# noise-floor-adaptive downward expander that pulls down hiss and low-level
# tails between phrases without touching speech. It won't remove true reverb
# (that needs a dedicated model), but it tames the common TTS nuisances.
_CLEAN_HPF_HZ = 85.0
_CLEAN_GATE_FLOOR = 0.06          # residual gain in the quietest sections
_CLEAN_NOISE_MULT = 3.0           # gate a bit above the estimated noise floor


def clean_audio(audio_cpu: torch.Tensor, sample_rate: int = ECHO_SAMPLE_RATE) -> torch.Tensor:
    """Reduce hiss/rumble/low-level artifacts. Returns the input unchanged on any error."""
    try:
        x = audio_cpu.float()
        if x.dim() == 1:
            x = x.unsqueeze(0)

        try:
            x = torchaudio.functional.highpass_biquad(x, sample_rate, cutoff_freq=_CLEAN_HPF_HZ)
        except Exception:
            pass

        peak = float(x.abs().max())
        if peak > 1e-6:
            # Smoothed amplitude envelope (~12 ms window).
            win = max(1, int(sample_rate * 0.012))
            kernel = torch.ones(1, 1, win) / win
            env = x.abs().mean(dim=0, keepdim=True)
            env_s = torch.nn.functional.conv1d(env.unsqueeze(0), kernel, padding=win // 2)[0][:, : x.shape[-1]]

            # Estimate the noise floor from a low percentile of the envelope.
            flat = env_s.flatten()
            if flat.numel() > 1_000_000:
                flat = flat[:: (flat.numel() // 1_000_000 + 1)]
            noise_floor = float(torch.quantile(flat, 0.10))
            thresh = max(noise_floor * _CLEAN_NOISE_MULT, peak * 1e-4)

            ratio = torch.clamp(env_s / thresh, 0.0, 1.0)
            gain = _CLEAN_GATE_FLOOR + (1.0 - _CLEAN_GATE_FLOOR) * ratio * ratio  # steeper knee
            gain = torch.nn.functional.conv1d(gain.unsqueeze(0), kernel, padding=win // 2)[0][:, : x.shape[-1]]
            x = x * gain

        x = torch.clamp(torch.nan_to_num(x), -1.0, 1.0)
        return x.to(audio_cpu.dtype)
    except Exception as e:
        logger.warning(f"Audio cleanup failed, returning original: {e}")
        return audio_cpu


AUDIO_MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
}


def encode_audio(
    audio_cpu: torch.Tensor, fmt: str, sample_rate: int = ECHO_SAMPLE_RATE
) -> tuple[bytes, str]:
    """Encode a [channels, samples] CPU tensor to audio bytes in the given format.

    Falls back to WAV for unknown formats. Compressed formats (mp3/flac/ogg)
    require the FFmpeg backend, which the project already depends on.
    """
    fmt = (fmt or "wav").lower()
    if fmt not in AUDIO_MEDIA_TYPES:
        fmt = "wav"
    # TorchCodec/torchaudio backends write to a path, not BytesIO.
    with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False) as tmp_file:
        tmp_path = tmp_file.name
    try:
        torchaudio.save(tmp_path, audio_cpu, sample_rate)
        with open(tmp_path, "rb") as f:
            return f.read(), AUDIO_MEDIA_TYPES[fmt]
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def chunk_to_wav_bytes(
    audio_tensor: torch.Tensor,
    normalize: bool = False,
    clean: bool = False,
    sample_rate: int = ECHO_SAMPLE_RATE,
) -> bytes:
    """Encode a generated chunk ([batch, channels, samples]) to WAV bytes.

    Optionally noise-cleaned and/or volume-normalized (cleanup runs first). The
    bytes are reused for both the on-disk chunk and the SSE payload, so a long
    book is not encoded twice per chunk.
    """
    audio_cpu = audio_tensor[0].cpu()
    if clean:
        audio_cpu = clean_audio(audio_cpu, sample_rate)
    if normalize:
        audio_cpu = normalize_audio(audio_cpu)
    data, _ = encode_audio(audio_cpu, "wav", sample_rate)
    return data


def concat_list(paths: list[Path]) -> str:
    """The list file FFmpeg's concat demuxer reads."""
    # Inside single quotes the format escapes a quote as '\''.
    quoted = (p.resolve().as_posix().replace("'", "'\\''") for p in paths)
    return "".join(f"file '{q}'\n" for q in quoted)


def assemble_audio(paths: list[Path], fmt: str) -> Path:
    """Join chunk files into one temp file, which the caller must delete.

    FFmpeg streams the chunks from disk, so memory stays flat however long the
    book is. Without the ``ffmpeg`` command the chunks are joined in memory,
    which is only comfortable for shorter jobs.
    """
    fd, name = tempfile.mkstemp(suffix=f".{fmt}")
    os.close(fd)
    out = Path(name)
    listing = out.with_suffix(".txt")
    try:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            listing.write_text(concat_list(paths), encoding="utf-8")
            # Chunks are already PCM, so WAV is a plain copy. RF64 lifts WAV's
            # 4 GB ceiling (about 13 hours) and is only used past it.
            codec = ["-c", "copy", "-rf64", "auto"] if fmt == "wav" else []
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-y", "-loglevel", "error",
                 "-f", "concat", "-safe", "0", "-i", str(listing), *codec, str(out)],
                capture_output=True, text=True, errors="replace",
            )
            if result.returncode == 0:
                return out
            logger.warning(f"FFmpeg could not join the chunks, joining in memory: {result.stderr.strip()}")

        loaded = [torchaudio.load(str(p)) for p in paths]
        audio = torch.cat([part for part, _rate in loaded], dim=-1)
        # Chunks carry their engine's own sample rate.
        torchaudio.save(str(out), audio, int(loaded[0][1]))
        return out
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    finally:
        listing.unlink(missing_ok=True)
