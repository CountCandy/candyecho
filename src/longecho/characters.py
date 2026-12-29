"""Which character each clip of the voice library belongs to.

A label beside the clips, not a folder on disk: a clip's name is what voice sets, books
and saved batches know it by, and moving files that may be playing fails on Windows.
Clips without an entry are unsorted. An entry whose clip is missing does no harm, and
counts again when the file comes back.

Standard library only.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Iterable

from .files import read_text, write_atomic

logger = logging.getLogger(__name__)


class Characters:
    """Raises KeyError for an unknown character and ValueError for a taken name."""

    def __init__(self, path: Path | str):
        self._path = Path(path)
        self._lock = threading.RLock()
        self._names: list[str] = []             # also those without clips
        self._of: dict[str, str] = {}           # clip -> character
        try:
            data = json.loads(read_text(self._path))
            self._names = [str(n) for n in data["characters"]]
            self._of = {str(c): str(n) for c, n in data["clips"].items() if n in self._names}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            logger.error(f"Could not read the characters: {e}")

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._path, json.dumps({"characters": self._names, "clips": self._of}, indent=1))

    @property
    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._names, key=str.casefold)

    def of(self, clip: str) -> str | None:
        with self._lock:
            return self._of.get(clip)

    def find(self, name: str) -> str | None:
        """A character by name, however it is capitalised."""
        with self._lock:
            return next((n for n in self._names if n.casefold() == name.casefold()), None)

    def create(self, name: str) -> str:
        """The character of this name, made if there is none yet."""
        with self._lock:
            found = self.find(name)
            if found is None:
                self._names.append(name)
                self._save()
            return found or name

    def rename(self, old: str, new: str) -> None:
        with self._lock:
            if old not in self._names:
                raise KeyError(old)
            if self.find(new) not in (None, old):
                raise ValueError(f"There is already a character called '{self.find(new)}'")
            self._names[self._names.index(old)] = new
            self._of = {clip: new if name == old else name for clip, name in self._of.items()}
            self._save()

    def delete(self, name: str) -> None:
        """Forget a character. Its clips become unsorted."""
        with self._lock:
            if name not in self._names:
                raise KeyError(name)
            self._names.remove(name)
            self._of = {clip: n for clip, n in self._of.items() if n != name}
            self._save()

    def move(self, clips: Iterable[str], name: str) -> None:
        """Put clips under a character, or with an empty name under none."""
        with self._lock:
            if name and name not in self._names:
                raise KeyError(name)
            for clip in clips:
                self._of.pop(clip, None)
                if name:
                    self._of[clip] = name
            self._save()

    # --- following the library -------------------------------------------

    def rename_clip(self, old: str, new: str) -> None:
        with self._lock:
            if old in self._of:
                self._of[new] = self._of.pop(old)
                self._save()

    def forget_clip(self, clip: str) -> None:
        with self._lock:
            if self._of.pop(clip, None) is not None:
                self._save()
