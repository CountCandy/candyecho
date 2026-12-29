"""Telling the user that a long job is over when they are not watching.

Two ways, both optional: a notification on this PC (Windows), and a message to a
phone through ntfy (https://ntfy.sh, or a server of the user's own). The second
leaves the machine, so it is off until an address is entered.

Standard library only.
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .settings import Settings

logger = logging.getLogger(__name__)

_TOPIC_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Shown as coming from PowerShell: an app needs a Start menu entry to have a name
# of its own here. The text travels in the environment, so none of it is run.
_TOAST = """
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
$xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$lines = $xml.GetElementsByTagName('text')
$lines.Item(0).AppendChild($xml.CreateTextNode($env:CANDYECHO_TOAST_TITLE)) | Out-Null
$lines.Item(1).AppendChild($xml.CreateTextNode($env:CANDYECHO_TOAST_TEXT)) | Out-Null
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($xml))
"""


def desktop_supported() -> bool:
    return sys.platform == "win32"


def split_ntfy_address(address: str) -> tuple[str, str]:
    """(server, topic) of an address such as ``https://ntfy.sh/my-topic``.

    Raises ValueError, with a message for the user, if it is not one.
    """
    parts = urlsplit(address.strip())
    topic = parts.path.strip("/")
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
        raise ValueError("Enter a full address, such as https://ntfy.sh/your-topic")
    if not _TOPIC_RE.match(topic):
        raise ValueError("The address must end in a topic made of letters, digits, - and _")
    return f"{parts.scheme}://{parts.netloc}/", topic


def _send_to_phone(address: str, title: str, text: str) -> None:
    server, topic = split_ntfy_address(address)
    # Published as JSON: headers could not carry a title with accents in it.
    request = urllib.request.Request(
        server,
        data=json.dumps({"topic": topic, "title": title, "message": text}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "CandyEcho"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        response.read()


def _show_on_desktop(title: str, text: str) -> None:
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _TOAST],
        env={**os.environ, "CANDYECHO_TOAST_TITLE": title, "CANDYECHO_TOAST_TEXT": text},
        capture_output=True, text=True, errors="replace", timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip()[-300:] or "PowerShell could not show it")


class Notifier:
    def __init__(self, settings: Settings):
        self._settings = settings

    def send(self, title: str, text: str) -> list[str]:
        """Notify in every way that is switched on. Returns what went wrong.

        Blocking, and never raises: a finished book is finished either way.
        """
        problems = []
        chosen = self._settings.notifications
        ways = []
        if chosen["desktop"] and desktop_supported():
            ways.append(("This PC", lambda: _show_on_desktop(title, text)))
        if chosen["phone"]:
            ways.append(("Phone", lambda: _send_to_phone(chosen["phone"], title, text)))
        for name, way in ways:
            try:
                way()
            except urllib.error.HTTPError as e:
                problems.append(f"{name}: the server answered {e.code} {e.reason}")
            except Exception as e:
                problems.append(f"{name}: {getattr(e, 'reason', None) or e}")
        for problem in problems:
            logger.warning(f"Could not send a notification. {problem}")
        return problems
