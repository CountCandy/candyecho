"""Running unattended: retries, staying awake, and saying when it is over."""
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import Mock, patch

import pytest

from longecho.chapter_queue import RunReport
from longecho.notifications import Notifier, split_ntfy_address
from longecho.remote_engines import EngineError
from longecho.settings import Settings
from longecho.stay_awake import StayAwake

from .test_books import FakeEcho, enqueue, idle, new_book, running_app, states, wait_until


# --- staying awake ---------------------------------------------------------

def test_awake_for_as_long_as_there_is_any_reason():
    said = []
    awake = StayAwake(said.append)
    with awake.because("queue"):
        with awake.because("job"):
            pass
        assert said == [True]
    assert said == [True, False]


def test_failing_to_stay_awake_does_not_stop_the_work():
    with StayAwake(Mock(side_effect=OSError("no"))).because("queue"):
        pass


# --- notifications ---------------------------------------------------------

@contextmanager
def ntfy(status=200):
    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/my-topic", got
    finally:
        server.shutdown()


def test_phone_message(tmp_path):
    settings = Settings(tmp_path / "s.json")
    notifier = Notifier(settings)
    assert notifier.send("a", "b") == []        # nowhere to send it, and that is fine
    with ntfy() as (address, got):
        settings.set_notifications(False, address)
        assert notifier.send("Fertig: Märchen", "3 chapters") == []
        assert got == [("/", {"topic": "my-topic", "title": "Fertig: Märchen", "message": "3 chapters"})]
    with ntfy(403) as (address, _):
        settings.set_notifications(False, address)
        assert "403" in notifier.send("a", "b")[0]


@pytest.mark.parametrize("address", ["ntfy.sh/topic", "https://ntfy.sh", "https://ntfy.sh/a/b", "file:///etc/x", "https://u:p@h/t"])
def test_bad_addresses(address):
    with pytest.raises(ValueError):
        split_ntfy_address(address)


def test_desktop_text_is_passed_as_data(tmp_path):
    ran = Mock(return_value=Mock(returncode=0))
    with patch("longecho.notifications.sys.platform", "win32"), patch("longecho.notifications.subprocess.run", ran):
        assert Notifier(Settings(tmp_path / "s.json")).send("Done", "'; Remove-Item x") == []
    command, env = ran.call_args.args[0], ran.call_args.kwargs["env"]
    assert "Remove-Item" not in " ".join(command)
    assert env["CANDYECHO_TOAST_TEXT"] == "'; Remove-Item x"


def test_report_reads_like_a_sentence():
    report = RunReport(0, chapters=12, audio_seconds=34_800, flagged=3, failed=[["Tale · Chapter 4", "x"]])
    assert report.describe() == "12 chapters done, 9 h 40 min of audio. 3 parts to check by ear. 1 failed: Tale · Chapter 4."


# --- the queue on its own --------------------------------------------------

class Moody(FakeEcho):
    """Echo that fails at the takes it is told to."""

    def __init__(self):
        super().__init__()
        self.fails_at, self.takes = set(), 0

    def generate_long_audio(self, chunks, *voice, start_index=0, **kwargs):
        generation_id, takes = super().generate_long_audio(chunks, *voice, start_index=start_index, **kwargs)

        def run():
            for audio in takes:
                self.takes += 1
                if self.takes in self.fails_at:
                    takes.close()
                    raise EngineError("The engine hiccupped")
                yield audio

        return generation_id, run()


@pytest.fixture
def echo():
    return Moody()


@pytest.fixture
def told():
    return []


@pytest.fixture
def http(tmp_path, monkeypatch, echo, told):
    with running_app(tmp_path, monkeypatch, echo) as client:
        client.app.state.notifier = Mock(send=lambda title, text: told.append((title, text)))
        yield client


def report(http):
    return http.get("/queue").json()["report"]


def test_a_hiccup_is_retried_from_where_it_got_to(http, echo, told):
    echo.fails_at = {2}
    book = new_book(http)
    enqueue(http, book)
    wait_until(lambda: told)
    assert states(http, book) == ["done"] * 3
    assert [start for _, start in echo.calls] == [0, 1, 0, 0]       # chunk 1 was not made again
    done = report(http)
    assert (done["chapters"], done["retries"], done["failed"]) == (3, 1, [])
    assert told == [("Your chapters are ready", done["text"])]
    assert http.delete("/queue/report").json()["report"] is None


def test_getting_further_earns_new_tries(http, echo):
    # Four failures in one chapter, but never more than two at the same chunk.
    echo.fails_at = {1, 2, 4, 5}
    book = new_book(http)
    enqueue(http, book, chapter_ids=[book["chapters"][0]["id"]])
    wait_until(lambda: idle(http))
    assert states(http, book)[0] == "done"


def test_old_audio_does_not_hide_that_an_edited_chapter_failed(http, echo):
    book = new_book(http)
    chapter = book["chapters"][0]["id"]
    enqueue(http, book, chapter_ids=[chapter])
    wait_until(lambda: idle(http))
    http.patch(f"/books/{book['id']}/chapters/{chapter}", json={"text": "Quite another story."})
    assert states(http, book)[0] == "changed"
    echo.fail = "The engine fell over"
    enqueue(http, book, chapter_ids=[chapter], settings={"voice": "mina", "polish": True})
    wait_until(lambda: idle(http))
    done = report(http)
    assert done["chapters"] == 0 and len(done["failed"]) == 1


def test_what_waiting_cannot_fix_is_not_retried(http, echo, told):
    book = new_book(http)
    http.app.state.voice_manager.get_voice_names.side_effect = [["mina"], [], [], []]
    enqueue(http, book, chapter_ids=[book["chapters"][0]["id"]])
    wait_until(lambda: told)
    http.app.state.voice_manager.get_voice_names.side_effect = None
    assert report(http)["retries"] == 0 and "not found" in report(http)["failed"][0][1]
    assert "with problems" in told[0][0]


def test_a_pause_of_its_own_is_announced_and_the_users_is_not(http, echo, told):
    book = new_book(http)
    echo.gate = False
    enqueue(http, book)
    wait_until(lambda: echo.active)
    http.post("/queue/pause")
    wait_until(lambda: http.get("/queue").json()["current"] is None)
    assert told == []
    echo.gate, echo.fail = True, "The engine fell over"
    http.post("/queue/resume")
    wait_until(lambda: told)
    assert told[0][0] == "The chapter queue has paused" and "fell over" in told[0][1]


def test_the_computer_stays_awake_between_chapters(http, echo):
    said = []
    http.app.state.awake = StayAwake(said.append)
    book = new_book(http)
    enqueue(http, book)
    wait_until(lambda: idle(http) and said[-1:] == [False])
    assert said == [True, False]


def test_a_stuck_engine_is_cleared_away_before_a_retry(http):
    queue = http.app.state.chapter_queue
    server = Mock()
    server.is_running.return_value = True
    with patch.dict(http.app.state.engines, {"drama3": Mock(server=server, label="Drama")}):
        def revive(healthy, firmly):
            server.reset_mock()
            server.is_healthy.return_value = healthy
            http.portal.call(queue._revive_engine, "drama3", firmly)
            return server.stop.called

        assert revive(healthy=False, firmly=False)
        assert not revive(healthy=True, firmly=False)       # it answers: maybe just one bad request
        assert revive(healthy=True, firmly=True)
        server.is_running.return_value = False              # started by the user
        assert not revive(healthy=False, firmly=True)


def test_notification_settings(http):
    saved = http.put("/notifications", json={"desktop": False, "phone": " https://ntfy.sh/tale "}).json()
    assert (saved["desktop"], saved["phone"]) == (False, "https://ntfy.sh/tale")
    assert http.get("/notifications").json()["phone"] == "https://ntfy.sh/tale"
    assert http.put("/notifications", json={"phone": "nonsense"}).status_code == 400
    http.app.state.notifier = Mock(send=Mock(return_value=["Phone: no route"]))
    assert "no route" in http.post("/notifications/test").json()["detail"]
