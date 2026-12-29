import contextlib
import pickle
import logging
import wave
from pathlib import Path
from typing import Dict, Tuple, List, Any

import torch

from longecho._vendor.echo_tts import load_audio, get_speaker_latent_and_mask

from .files import write_atomic

logger = logging.getLogger(__name__)


def _wav_duration(path: Path) -> float | None:
    """Best-effort duration in seconds of an audio file; None if unavailable.

    Uses torchcodec (the same decoder the model uses — it handles the many WAV
    encodings the stdlib ``wave`` module chokes on): first the header metadata,
    then, if that carries no duration (some rips have a missing/placeholder size
    in the header), an actual decode-and-count. Falls back to ``wave`` last.
    """
    try:
        from torchcodec.decoders import AudioDecoder

        decoder = AudioDecoder(str(path))
        meta = decoder.metadata

        # Fast path: duration straight from the header.
        for attr in ("duration_seconds", "duration_seconds_from_header"):
            dur = getattr(meta, attr, None)
            if dur and float(dur) > 0:
                return float(dur)

        # Reliable path: decode the samples and divide by the sample rate. This
        # works whenever the file is decodable at all (which voice files are).
        try:
            samples = decoder.get_all_samples()
            frames = samples.data.shape[-1]
            rate = getattr(samples, "sample_rate", None) or getattr(meta, "sample_rate", None)
            if frames and rate:
                return frames / float(rate)
        except Exception as e:
            logger.debug(f"torchcodec decode-count failed for '{path.name}': {e}")
    except Exception as e:
        logger.debug(f"torchcodec could not read '{path.name}': {e}")

    try:
        with contextlib.closing(wave.open(str(path), "rb")) as w:
            rate = w.getframerate()
            if rate:
                return w.getnframes() / float(rate)
    except Exception as e:
        logger.debug(f"wave reader could not read '{path.name}': {e}")

    logger.warning(f"Could not determine duration for voice file '{path.name}'")
    return None


class VoiceManager:
    """
    Manages voice sample preprocessing and caching.

    Scans voice_library/ for .wav files, preprocesses them using Echo's
    Fish autoencoder + PCA, and caches the speaker latents to .pkl files
    for fast loading.
    """

    def __init__(self, fish_ae: Any, pca_state: Any, voice_dir: Path = None):
        """
        Initialize voice manager.

        Args:
            fish_ae: Fish autoencoder model
            pca_state: PCA state for latent compression
            voice_dir: Directory containing voice .wav files
        """
        self.fish_ae = fish_ae
        self.pca_state = pca_state
        self.voice_dir = voice_dir or Path("voice_library")
        self.voices: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._durations: Dict[str, float | None] = {}

    def load_voices(self):
        """
        Load all voices from voice_library directory.

        For each .wav file:
        - Check if .pkl cache exists and is newer
        - Load from cache if valid, otherwise preprocess and cache
        """
        if not self.voice_dir.exists():
            logger.warning(f"Voice directory {self.voice_dir} does not exist")
            return

        wav_files = list(self.voice_dir.glob("*.wav"))
        logger.info(f"Found {len(wav_files)} voice files in {self.voice_dir}")

        for wav_path in wav_files:
            try:
                voice_name = wav_path.stem
                pkl_path = wav_path.with_suffix('.pkl')

                # Check if cache is valid
                if pkl_path.exists() and pkl_path.stat().st_mtime > wav_path.stat().st_mtime:
                    logger.info(f"Loading cached voice: {voice_name}")
                    with open(pkl_path, 'rb') as f:
                        speaker_latent, speaker_mask = pickle.load(f)
                else:
                    logger.info(f"Preprocessing voice: {voice_name}")
                    speaker_latent, speaker_mask = self._preprocess_voice(wav_path)

                    # Cache the preprocessed data
                    with open(pkl_path, 'wb') as f:
                        pickle.dump((speaker_latent, speaker_mask), f)

                self.voices[voice_name] = (speaker_latent, speaker_mask)
                logger.info(f"Loaded voice '{voice_name}': latent shape {speaker_latent.shape}")

            except Exception as e:
                logger.error(f"Failed to load voice {wav_path}: {e}")
                continue

        # Compute + log reference-audio durations now, so any file whose length
        # can't be read surfaces in the console at startup (and the cache warms).
        for info in self.get_voice_info():
            logger.info(f"Voice '{info['name']}' duration: {info['duration_seconds']}")

    def _preprocess_voice(self, wav_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Preprocess a voice file into speaker latents.

        Args:
            wav_path: Path to .wav file

        Returns:
            Tuple of (speaker_latent, speaker_mask)
        """
        # Load audio
        audio = load_audio(str(wav_path)).to(self.fish_ae.device)

        # Get speaker latent and mask
        speaker_latent, speaker_mask = get_speaker_latent_and_mask(
            self.fish_ae,
            self.pca_state,
            audio
        )

        return speaker_latent, speaker_mask

    def get_voice(self, voice_name: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get speaker latent and mask for a voice.

        Args:
            voice_name: Name of the voice (filename without extension)

        Returns:
            Tuple of (speaker_latent, speaker_mask)

        Raises:
            KeyError: If voice not found
        """
        if voice_name not in self.voices:
            raise KeyError(f"Voice '{voice_name}' not found. Available: {list(self.voices.keys())}")

        return self.voices[voice_name]

    def get_voice_names(self) -> List[str]:
        """Get list of available voice names."""
        return list(self.voices.keys())

    def get_voice_info(self) -> List[dict]:
        """List loaded voices with reference-audio duration (seconds, or None).

        Durations are read lazily from each voice's .wav and cached.
        """
        info = []
        for name in self.voices:
            if name not in self._durations:
                wav = self.voice_dir / f"{name}.wav"
                self._durations[name] = _wav_duration(wav) if wav.exists() else None
            info.append({"name": name, "duration_seconds": self._durations.get(name)})
        return info

    def add_voice(self, wav_path: Path) -> str | None:
        """
        Process a single voice file and add it to loaded voices.

        Args:
            wav_path: Path to .wav file

        Returns:
            Voice name if processed, None if already loaded

        Raises:
            Exception if processing fails
        """
        voice_name = wav_path.stem

        # Skip if already loaded
        if voice_name in self.voices:
            logger.info(f"Voice '{voice_name}' already loaded, skipping")
            return None

        logger.info(f"Processing new voice: {voice_name}")
        speaker_latent, speaker_mask = self._preprocess_voice(wav_path)

        # Cache the preprocessed data
        pkl_path = wav_path.with_suffix('.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump((speaker_latent, speaker_mask), f)

        self.voices[voice_name] = (speaker_latent, speaker_mask)
        logger.info(f"Added voice '{voice_name}': latent shape {speaker_latent.shape}")

        return voice_name

    def install_voice(self, voice_name: str, wav: bytes) -> None:
        """Save a clip into the library as a new voice, ready to use.

        Written whole and then moved into place, which the directory watcher
        ignores, so the voice is processed once. Raises if it cannot be processed.
        """
        wav_path = self.voice_dir / f"{voice_name}.wav"
        write_atomic(wav_path, wav)
        try:
            self.add_voice(wav_path)
        except Exception:
            wav_path.unlink(missing_ok=True)
            raise

    def remove_voice(self, voice_name: str) -> bool:
        """
        Remove a voice from loaded voices.

        Args:
            voice_name: Name of the voice to remove

        Returns:
            True if removed, False if not found
        """
        if voice_name not in self.voices:
            logger.info(f"Voice '{voice_name}' not loaded, nothing to remove")
            return False

        del self.voices[voice_name]
        self._durations.pop(voice_name, None)
        logger.info(f"Removed voice '{voice_name}'")
        return True

    def delete_voice(self, voice_name: str) -> None:
        """Delete a voice: its in-memory entry and its .wav + .pkl files.

        Removes the in-memory entry first so the directory watcher's delete
        event is a no-op (no duplicate 'removed' broadcast). Raises ValueError
        if the voice is not loaded.
        """
        if voice_name not in self.voices:
            raise ValueError(f"Voice '{voice_name}' not found")
        del self.voices[voice_name]
        self._durations.pop(voice_name, None)
        for suffix in (".wav", ".pkl"):
            (self.voice_dir / f"{voice_name}{suffix}").unlink(missing_ok=True)
        logger.info(f"Deleted voice '{voice_name}'")

    def get_voice_path(self, voice_name: str) -> Path | None:
        """Return the .wav path for a loaded voice, or None if unavailable.

        Only returns paths for voices that are actually loaded, so it cannot be
        used to read arbitrary files.
        """
        if voice_name not in self.voices:
            return None
        wav_path = self.voice_dir / f"{voice_name}.wav"
        return wav_path if wav_path.exists() else None

    def rename_voice(self, old_name: str, new_name: str) -> None:
        """Rename a voice's .wav (and .pkl cache) files and its in-memory entry.

        Raises ValueError if the source voice/file is missing or the target name
        is already taken.
        """
        if old_name not in self.voices:
            raise ValueError(f"Voice '{old_name}' not found")
        if new_name in self.voices:
            raise ValueError(f"Voice '{new_name}' already exists")

        old_wav = self.voice_dir / f"{old_name}.wav"
        new_wav = self.voice_dir / f"{new_name}.wav"
        if not old_wav.exists():
            raise ValueError(f"Voice file for '{old_name}' not found")
        if new_wav.exists():
            raise ValueError(f"A file named '{new_name}.wav' already exists")

        # Same-directory rename -> the watcher sees a "moved" event (ignored),
        # so this does not trigger reprocessing or a spurious remove.
        old_wav.rename(new_wav)

        old_pkl = self.voice_dir / f"{old_name}.pkl"
        new_pkl = self.voice_dir / f"{new_name}.pkl"
        if old_pkl.exists():
            try:
                old_pkl.rename(new_pkl)
            except OSError:
                # Cache will be rebuilt from the .wav on next load if this fails
                old_pkl.unlink(missing_ok=True)

        self.voices[new_name] = self.voices.pop(old_name)
        self._durations.pop(old_name, None)  # recomputed lazily under the new name
        logger.info(f"Renamed voice '{old_name}' -> '{new_name}'")
