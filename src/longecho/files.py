"""Saving files so that neither a crash nor another reader can spoil them.

Standard library only.
"""
import os
import time
from pathlib import Path
from typing import Callable, TypeVar

T = TypeVar("T")

_ATTEMPTS = 40
_WAIT_SECONDS = 0.05


def _patiently(action: Callable[[], T]) -> T:
    """Retry while a file is briefly locked.

    Windows refuses to replace a file that something has open, and to open one
    that is being replaced. The page polling for progress, an antivirus scan or
    a backup can all do that for a moment, which must not end an overnight run.
    """
    for _ in range(_ATTEMPTS - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_WAIT_SECONDS)
    return action()


def replace(source: Path, target: Path) -> None:
    """Move ``source`` over ``target`` in one step."""
    _patiently(lambda: os.replace(source, target))


def write_atomic(path: Path, data: str | bytes) -> None:
    """Write a file whole or not at all, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    replace(tmp, path)


def read_text(path: Path) -> str:
    return _patiently(lambda: path.read_text(encoding="utf-8"))
