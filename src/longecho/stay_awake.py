"""Keeping the computer from going to sleep while there is work to do.

Windows counts a PC as idle when nobody touches it, however hard its GPU is
working, and would put an overnight run to sleep. The screen may still turn off,
and a sleep the user asks for still happens.

Windows ties the request to the thread that made it, so use this from one thread
only: the event loop's. Elsewhere it does nothing. Standard library only.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from contextlib import contextmanager
from typing import Callable

logger = logging.getLogger(__name__)

_CONTINUOUS = 0x80000000
_SYSTEM_REQUIRED = 0x00000001


def _tell_windows(awake: bool) -> None:
    flags = _CONTINUOUS | (_SYSTEM_REQUIRED if awake else 0)
    if not ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)):
        logger.warning("Windows refused the request to stay awake")


class StayAwake:
    """Holds the computer awake for as long as anyone has a reason to."""

    def __init__(self, tell: Callable[[bool], None] | None = None):
        self._tell = tell or (_tell_windows if sys.platform == "win32" else lambda awake: None)
        self._reasons: list[str] = []

    @contextmanager
    def because(self, reason: str):
        """Stay awake inside the ``with`` block. Reasons may overlap."""
        self._reasons.append(reason)
        if len(self._reasons) == 1:
            self._try(True)
        try:
            yield
        finally:
            self._reasons.remove(reason)
            if not self._reasons:
                self._try(False)

    def _try(self, awake: bool) -> None:
        try:
            self._tell(awake)
            logger.debug(f"Keeping the computer awake: {awake}")
        except Exception as e:      # never worth failing the work itself
            logger.warning(f"Could not change the sleep setting: {e}")
