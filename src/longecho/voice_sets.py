"""Named voices to give to chapters: a voice, with extra clips of the same speaker.

A chapter's ``voice`` is a choice: empty for whatever the page is set to, the name of
a voice for that one alone, or ``set:<id>`` for one of these. Sets are referred to
rather than copied, so improving one counts for every chapter that uses it.

Standard library only.
"""
from __future__ import annotations

import json
import logging
import secrets
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .files import read_text, write_atomic

logger = logging.getLogger(__name__)

PREFIX = "set:"         # no voice can be called this: a colon is not allowed in file names


@dataclass
class VoiceSet:
    id: str
    name: str
    voice: str
    extra_voices: list[str] = field(default_factory=list)

    @property
    def choice(self) -> str:
        return PREFIX + self.id


def renamed(names: list[str], old: str, new: str) -> list[str]:
    return [new if n == old else n for n in names]


class VoiceSets:
    def __init__(self, path: Path | str):
        self._path = Path(path)
        self._lock = threading.RLock()
        self._sets: list[VoiceSet] = []
        try:
            self._sets = [VoiceSet(**s) for s in json.loads(read_text(self._path))]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError) as e:
            logger.error(f"Could not read the voice sets: {e}")

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path, json.dumps([asdict(s) for s in self._sets], indent=1))

    def list(self) -> list[VoiceSet]:
        with self._lock:
            return sorted(self._sets, key=lambda s: s.name.casefold())

    def get(self, choice: str) -> VoiceSet | None:
        """The set a chapter's choice refers to. None if it is not one, or is gone."""
        with self._lock:
            return next((s for s in self._sets if s.choice == choice), None)

    def put(self, name: str, voice: str, extra_voices: list[str]) -> VoiceSet:
        """Save a set. One that has this name already is replaced, wherever it is used."""
        extras = [n for n in dict.fromkeys(extra_voices) if n != voice]
        with self._lock:
            found = next((s for s in self._sets if s.name.casefold() == name.casefold()), None)
            if found is None:
                found = VoiceSet(secrets.token_hex(4), name, voice)
                self._sets.append(found)
            found.name, found.voice, found.extra_voices = name, voice, extras
            self._save()
            return found

    def delete(self, choice: str) -> None:
        with self._lock:
            self._sets = [s for s in self._sets if s.choice != choice]
            self._save()

    def rename_voice(self, old: str, new: str) -> None:
        with self._lock:
            for s in self._sets:
                s.voice = new if s.voice == old else s.voice
                s.extra_voices = renamed(s.extra_voices, old, new)
            self._save()
