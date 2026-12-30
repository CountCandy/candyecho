"""Small persistent preferences that must be known before the page opens.

Most preferences live in the browser. These cannot: which engines to start as
soon as CandyEcho launches, which server runs them, and where a model's weights live if not under the
default ``models/`` folder. Nor can an API key. They are kept in ``candyecho-settings.json`` beside
the project (git-ignored), written atomically, and tolerate a missing or
damaged file by falling back to defaults.

Stdlib-only.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from .files import write_atomic

logger = logging.getLogger(__name__)

DEFAULT_PATH = "candyecho-settings.json"


class Settings:
    def __init__(self, path: Path | str = DEFAULT_PATH):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, Any] = self._read()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            logger.error(f"Ignoring {self.path}: {e}")
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self) -> None:
        write_atomic(self.path, json.dumps(self._data, indent=2))

    # -- engines started at launch -------------------------------------------

    @property
    def autostart(self) -> list[str]:
        value = self._data.get("autostart")
        return [str(v) for v in value] if isinstance(value, list) else []

    def set_autostart(self, engine_key: str, enabled: bool) -> list[str]:
        with self._lock:
            current = [k for k in self.autostart if k != engine_key]
            if enabled:
                current.append(engine_key)
            self._data["autostart"] = current
            self._write()
            return current

    # -- which server runs an engine that has several ----------------------------

    @property
    def engine_servers(self) -> dict[str, str]:
        value = self._data.get("engine_servers")
        return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}

    def set_engine_server(self, engine_key: str, server: str) -> None:
        with self._lock:
            self._data["engine_servers"] = {**self.engine_servers, engine_key: server}
            self._write()

    # -- telling the user that something is done -------------------------------

    @property
    def notifications(self) -> dict[str, Any]:
        """``desktop`` (on this PC) and ``phone`` (an ntfy address, or empty)."""
        value = self._data.get("notifications")
        value = value if isinstance(value, dict) else {}
        return {"desktop": value.get("desktop") is not False, "phone": str(value.get("phone") or "")}

    def set_notifications(self, desktop: bool, phone: str) -> None:
        with self._lock:
            self._data["notifications"] = {"desktop": desktop, "phone": phone}
            self._write()

    # -- the language model that edits scripts --------------------------------

    @property
    def llm(self) -> dict[str, Any]:
        """``url``, ``model``, ``api_key`` (all may be empty) and ``part_chars`` (0: default)."""
        value = self._data.get("llm")
        value = value if isinstance(value, dict) else {}
        size = value.get("part_chars")
        return {
            **{name: str(value.get(name) or "") for name in ("url", "model", "api_key")},
            "part_chars": size if isinstance(size, int) and size > 0 else 0,
        }

    def set_llm(self, **values: Any) -> None:
        with self._lock:
            self._data["llm"] = values
            self._write()

    # -- where a model's weights live ----------------------------------------

    @property
    def model_dirs(self) -> dict[str, Path]:
        """Per-model overrides of the weights folder, e.g. a path on WSL's disk."""
        value = self._data.get("model_dirs")
        if not isinstance(value, dict):
            return {}
        return {str(k): Path(str(v)) for k, v in value.items() if v}
