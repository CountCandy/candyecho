"""Books, their chapters, and the queue, through the HTTP API."""
import json
import time
from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest
import torch
from fastapi.testclient import TestClient

from longecho.remote_engines import EngineError

TEXT = "\n\n".join(f"Chapter {n}\n\nThis is what happens in part {n}." for n in (1, 2, 3))


class FakeEcho:
    """Echo's generator: two chunks a chapter, held back until told to go on."""

    device = "cpu"

    def __init__(self):
        self.next_id = 0
        self.stopped = 0            # ids up to this one are stopped
        self.active = 0
        self.gate = True            # False holds generation before each chunk
        self.calls = []
        self.fail = None

    @property
    def is_generating(self):
        return self.active > 0

    def request_stop(self, generation_id=None):
        self.stopped = max(self.stopped, self.next_id if generation_id is None else generation_id)

    def generate_long_audio(self, chunks, *_voice, start_index=0, **_kwargs):
        self.next_id += 1
        mine = self.next_id
        self.stopped = max(self.stopped, mine - 1)      # as Echo does: newest wins
        self.calls.append((chunks[0], start_index))

        def run():
            self.active += 1
            try:
                for _ in chunks[start_index:]:
                    while not self.gate and self.stopped < mine:
                        time.sleep(0.005)
                    if self.stopped >= mine:
                        return
                    if self.fail:
                        raise EngineError(self.fail)
                    yield torch.zeros(1, 1, 4410)
            finally:
                self.active -= 1

        return mine, run()


@contextmanager
def running_app(tmp_path, monkeypatch, echo):
    monkeypatch.setenv("CANDYECHO_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CANDYECHO_SETTINGS", str(tmp_path / "settings.json"))
    voices = Mock()
    voices.get_voice_names.return_value = ["mina", "otto"]
    voices.get_voice.return_value = (None, None)
    voices.get_voice_path.return_value = None
    with patch("longecho.main.load_model_from_hf", Mock()), \
         patch("longecho.main.load_fish_ae_from_hf", Mock()), \
         patch("longecho.main.load_pca_state_from_hf", Mock()), \
         patch("longecho.main.VoiceManager", Mock(return_value=voices)), \
         patch("longecho.main.AudioGenerator", Mock(return_value=echo)), \
         patch("longecho.chapter_queue.IDLE_POLL_SECONDS", 0.01), \
         patch("longecho.chapter_queue.RETRY_DELAYS", (0, 0)), \
         patch("longecho.generation.segment_text", side_effect=lambda text: [text, "Second half."]):
        from longecho.main import app
        with TestClient(app) as http:
            yield http


@pytest.fixture
def echo():
    return FakeEcho()


@pytest.fixture
def http(tmp_path, monkeypatch, echo):
    with running_app(tmp_path, monkeypatch, echo) as client:
        yield client


def new_book(http, text=TEXT):
    resp = http.post("/books", json={"title": "Tale", "text": text})
    assert resp.status_code == 200, resp.text
    return resp.json()


def enqueue(http, book, **extra):
    settings = {"voice": "mina", **extra.pop("settings", {})}
    return http.post("/queue", json={"book_id": book["id"], "settings": settings, **extra})


def states(http, book):
    return [c["state"] for c in http.get(f"/books/{book['id']}").json()["chapters"]]


def wait_until(check, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if check():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def idle(http):
    queue = http.get("/queue").json()
    return queue["current"] is None and not queue["items"]


# --- books and chapters ----------------------------------------------------

def test_book_from_text_and_editing(http):
    book = new_book(http)
    url = f"/books/{book['id']}"
    assert [c["title"] for c in book["chapters"]] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert states(http, book) == ["new"] * 3
    assert http.get("/books").json()["books"][0]["chapters"] == 3

    first = f"{url}/chapters/{book['chapters'][0]['id']}"
    http.patch(first, json={"title": "The Start", "narrate": False})
    assert http.get(first).json()["text"].startswith("Chapter 1")
    changed = http.patch(first, json={"text": "[calm] New words."}).json()["chapters"][0]
    assert (changed["title"], changed["narrate"], changed["chars"]) == ("The Start", False, 17)

    assert http.patch(url, json={"title": "Tales", "author": "A"}).json()["title"] == "Tales"
    assert http.delete(url).status_code == 200
    assert http.get(url).status_code == 404


def test_split_and_merge(http):
    book = new_book(http)
    url = f"/books/{book['id']}/chapters"
    second = book["chapters"][1]["id"]
    after = http.post(f"{url}/{second}/split", json={"before": "One 🍬.", "after": "Two.", "title": "Half"}).json()
    assert [c["title"] for c in after["chapters"]] == ["Chapter 1", "Chapter 2", "Half", "Chapter 3"]

    half = after["chapters"][2]["id"]
    merged = http.post(f"{url}/{half}/merge").json()
    assert [c["title"] for c in merged["chapters"]] == ["Chapter 1", "Chapter 2", "Chapter 3"]
    assert http.get(f"{url}/{second}").json()["text"] == "One 🍬.\n\nTwo."
    assert http.post(f"{url}/{book['chapters'][0]['id']}/merge").status_code == 409


def test_bad_requests(http):
    assert http.get("/books/../secrets").status_code in (400, 404)
    assert http.get("/books/nope").status_code == 400
    assert http.get("/books/20260101-000000-abcdef").status_code == 404
    assert http.post("/books", json={"text": "   "}).status_code == 422
    assert http.post("/books/import", files={"file": ("a.pdf", b"x")}).status_code == 400
    assert http.post("/books/import", files={"file": ("a.epub", b"not a zip")}).status_code == 400
    book = new_book(http)
    assert enqueue(http, book, settings={"voice": "nobody"}).status_code == 404
    assert enqueue(http, book, settings={"engine": "nope"}).status_code == 409


def test_import_txt(http):
    book = http.post("/books/import", files={"file": ("My Tale.txt", TEXT.encode())}).json()
    assert book["title"] == "My Tale"
    assert len(book["chapters"]) == 3


# --- the queue -------------------------------------------------------------

def test_narrates_every_ticked_chapter_in_order(http, echo):
    book = new_book(http)
    http.patch(f"/books/{book['id']}/chapters/{book['chapters'][1]['id']}", json={"narrate": False})
    assert enqueue(http, book).json()["added"] == 2
    wait_until(lambda: idle(http))

    assert states(http, book) == ["done", "new", "done"]
    assert [text.split("\n")[0] for text, _ in echo.calls] == ["Chapter 1", "Chapter 3"]
    jobs = http.get("/jobs").json()["jobs"]
    assert {j["settings"]["label"] for j in jobs} == {"Tale · Chapter 1", "Tale · Chapter 3"}
    # Nothing is left to do, and asking again says so.
    http.patch(f"/books/{book['id']}/chapters/{book['chapters'][1]['id']}", json={"narrate": False})
    assert enqueue(http, book).status_code == 409


def test_editing_a_finished_chapter_marks_it_and_requeues_it(http, echo):
    book = new_book(http)
    enqueue(http, book)
    wait_until(lambda: idle(http))
    chapter = f"/books/{book['id']}/chapters/{book['chapters'][0]['id']}"
    http.patch(chapter, json={"text": "Different words."})
    assert states(http, book) == ["changed", "done", "done"]
    assert enqueue(http, book).json()["added"] == 1
    wait_until(lambda: idle(http))
    assert states(http, book) == ["done"] * 3
    assert echo.calls[-1] == ("Different words.", 0)


def test_pause_keeps_the_place_and_continue_resumes_mid_chapter(http, echo):
    book = new_book(http)
    enqueue(http, book)
    echo.gate = False
    wait_until(lambda: echo.active)
    before = http.post("/queue/pause").json()
    assert before["paused"]
    wait_until(lambda: http.get("/queue").json()["current"] is None)
    waiting = http.get("/queue").json()
    assert waiting["paused"] and len(waiting["items"]) >= 1

    echo.gate = True
    http.post("/queue/resume")
    wait_until(lambda: idle(http))
    assert states(http, book) == ["done"] * 3


def test_pause_then_continue_at_once_does_not_lose_the_chapter(http, echo):
    book = new_book(http)
    echo.gate = False
    enqueue(http, book)
    wait_until(lambda: echo.active)
    http.post("/queue/pause")
    http.post("/queue/resume")
    echo.gate = True
    wait_until(lambda: idle(http))
    assert states(http, book) == ["done"] * 3


def test_another_echo_generation_interrupts_only_for_a_while(http, echo):
    book = new_book(http)
    echo.gate = False
    enqueue(http, book)
    wait_until(lambda: echo.active)
    echo.gate = True
    resp = http.post("/v1/audio/speech", json={"input": "Chat line.", "voice": "otto"})
    assert resp.status_code == 200
    wait_until(lambda: idle(http))
    assert states(http, book) == ["done"] * 3
    # The chat request got all of its audio: the queue did not stop it in turn.
    assert len(resp.content) > 2 * 4410 * 2


def test_removing_the_running_chapter_moves_on(http, echo):
    book = new_book(http)
    echo.gate = False
    enqueue(http, book)
    wait_until(lambda: echo.active)
    http.delete(f"/queue/{book['id']}/{book['chapters'][0]['id']}")
    wait_until(lambda: http.get("/queue").json()["current"]["chapter_id"] == book["chapters"][1]["id"])
    echo.gate = True
    wait_until(lambda: idle(http))
    assert states(http, book) == ["partial", "done", "done"]


def test_running_chapter_is_protected(http, echo):
    book = new_book(http)
    echo.gate = False
    enqueue(http, book)
    wait_until(lambda: echo.active)
    wait_until(lambda: any(j["active"] for j in http.get("/jobs").json()["jobs"]))
    chapter = book["chapters"][0]["id"]
    url = f"/books/{book['id']}"
    assert http.patch(f"{url}/chapters/{chapter}", json={"text": "x"}).status_code == 409
    assert http.patch(f"{url}/chapters/{chapter}", json={"title": "Fine"}).status_code == 200
    assert http.delete(url).status_code == 409
    job = http.get("/jobs").json()["jobs"][0]["id"]
    # Two writers would overwrite each other's chunks.
    assert http.post(f"/jobs/{job}/resume").status_code == 409
    assert http.delete(f"/jobs/{job}").status_code == 409
    echo.gate = True
    wait_until(lambda: idle(http))


def test_repeated_failures_pause_the_queue(http, echo):
    book = new_book(http)
    echo.fail = "The engine fell over"
    enqueue(http, book)
    wait_until(lambda: http.get("/queue").json()["paused"])
    queue = http.get("/queue").json()
    assert "The engine fell over" in queue["message"]
    assert len(queue["items"]) == 1                 # the third was not wasted
    chapters = http.get(f"/books/{book['id']}").json()["chapters"]
    assert [c["state"] for c in chapters] == ["failed", "failed", "queued"]
    assert chapters[0]["error"] == "The engine fell over"

    echo.fail = None
    enqueue(http, book)
    http.post("/queue/resume")
    wait_until(lambda: idle(http))
    assert states(http, book) == ["done"] * 3


def test_restart_makes_new_audio_and_keeps_the_old(http, echo):
    book = new_book(http)
    enqueue(http, book)
    wait_until(lambda: idle(http))
    chapter = book["chapters"][0]["id"]
    enqueue(http, book, chapter_ids=[chapter], restart=True, settings={"voice": "otto"})
    wait_until(lambda: idle(http))
    first = http.get(f"/books/{book['id']}").json()["chapters"][0]
    assert (first["state"], first["voice"]) == ("done", "otto")
    assert len(http.get("/jobs").json()["jobs"]) == 4


def test_queue_survives_a_restart_but_waits_to_be_told(tmp_path, monkeypatch):
    echo = FakeEcho()
    echo.gate = False
    with running_app(tmp_path, monkeypatch, echo) as http:
        book = new_book(http)
        enqueue(http, book)
        wait_until(lambda: echo.active)
        echo.request_stop()     # lets the worker thread finish so the app can exit
    saved = json.loads((tmp_path / "books" / "queue.json").read_text())
    assert len(saved["items"]) == 3

    echo = FakeEcho()
    with running_app(tmp_path, monkeypatch, echo) as http:
        queue = http.get("/queue").json()
        assert queue["paused"] and "restarted" in queue["message"]
        assert not echo.calls
        http.post("/queue/resume")
        wait_until(lambda: idle(http))
        assert states(http, book) == ["done"] * 3


# --- the chapter's own heading ---------------------------------------------

@pytest.mark.parametrize("text,title,spoken", [
    ("Chapter 2\n\nNight 2\n\nRain fell.", "Chapter 2: Night 2", "Chapter 2. Night 2. Rain fell."),
    ("[calm] Night 2\n\nRain fell.", "Night 2", "[calm] Night 2. Rain fell."),
    ("1984\n\nRain fell.", "1984", "1984. Rain fell."),
    # Only the heading is spared: a real page number still goes.
    ("Night 2\n\nRain fell.\n\n37\n\nIt stopped.", "Night 2", "Night 2. Rain fell. It stopped."),
    # Without a matching title everything is cleaned, as for plain text.
    ("Night 2\n\nRain fell.", "Something else", "Night. Rain fell."),
])
def test_cleaning_spares_the_chapter_heading(text, title, spoken):
    from longecho.generation import prepare_chunks
    from longecho.schemas import CleaningOptions

    engine = Mock(supports_tags=True)
    engine.chunk_limits.return_value = (450, 700)
    assert prepare_chunks(text, CleaningOptions(), "moderate", engine, title=title) == [spoken]


# --- one file per chapter --------------------------------------------------

def txt(*names_and_texts):
    return [("files", (name, text.encode(), "text/plain")) for name, text in names_and_texts]


@pytest.mark.parametrize("names", [
    ["Chapter 1.txt", "Chapter 2.txt", "Chapter 10.txt"],
    ["Prologue.txt", "Chapter One.txt", "Chapter Two.txt", "Chapter Ten.txt", "Epilogue.txt"],
    ["01 - Zebra.txt", "02 - Apple.txt", "11 - Epilogue.txt"],
    ["ch_1_the_road.txt", "ch_2_the_river.txt", "ch_12_home.txt"],
    ["Part II.txt", "Part IX.txt"],
])
def test_files_are_put_in_reading_order(names):
    from longecho.chapters import file_order

    assert sorted(reversed(names), key=file_order) == names


@pytest.mark.parametrize("name,text,title", [
    ("03.txt", "It rained.", "Chapter 3"),
    ("03 - the_long_road.txt", "It rained.", "The long road"),
    ("1984.txt", "Chapter 1\n\nIt was cold.", "Chapter 1"),
    ("a.txt", "Chapter Two: The Storm\n\nIt rained.", "Chapter Two: The Storm"),
    ("b.txt", "Chapter 3\n\nThe River\n\nIt rained all day and all night.", "Chapter 3: The River"),
    ("c.txt", "# Rain\n\nIt rained.", "Rain"),
])
def test_a_file_names_its_chapter(name, text, title):
    from longecho.chapters import chapter_from_file

    chapter = chapter_from_file(name, text)
    assert chapter.title == title and chapter.narrate and "#" not in chapter.text


def test_files_become_a_book_and_can_be_added_to_one(http):
    book = http.post("/books/import-chapters", data={"title": "Tale"}, files=txt(
        ("Chapter 10.txt", "The last."), ("Chapter 2.txt", "Chapter 9 is mentioned here.\n\nChapter 5\n\nStill one file."),
        ("copyright.txt", "All rights reserved."), ("Chapter 1.txt", "The first."),
    )).json()
    assert book["title"] == "Tale"
    assert [c["title"] for c in book["chapters"]] == ["copyright".capitalize(), "Chapter 1", "Chapter 2", "Chapter 10"]
    assert [c["narrate"] for c in book["chapters"]] == [False, True, True, True]

    url = f"/books/{book['id']}/chapters"
    after = http.post(url, files=txt(("Chapter 11.txt", "One more."))).json()
    assert [c["title"] for c in after["chapters"]][-2:] == ["Chapter 10", "Chapter 11"]
    assert [c["id"] for c in after["chapters"]][:4] == [c["id"] for c in book["chapters"]]

    # One bad file and nothing is added, with the file named.
    for bad in (("x.epub", "zip"), ("blank.txt", "  \n"), ("nothing.txt", "")):
        resp = http.post(url, files=txt(("Chapter 12.txt", "Fine."), bad))
        assert resp.status_code in (400, 422) and bad[0] in resp.json()["detail"]
    assert len(http.get(f"/books/{book['id']}").json()["chapters"]) == 5


def test_chapters_can_be_moved_removed_and_downloaded(http):
    book = new_book(http)
    ids = [c["id"] for c in book["chapters"]]
    url = f"/books/{book['id']}/chapters"

    def order(resp):
        return [ids.index(c["id"]) for c in resp.json()["chapters"]]

    assert order(http.post(f"{url}/{ids[2]}/move", json={"by": -1})) == [0, 2, 1]
    assert order(http.post(f"{url}/{ids[0]}/move", json={"by": -1})) == [0, 2, 1]      # already first
    assert order(http.post(f"{url}/{ids[0]}/move", json={"by": 9})) == [2, 1, 0]
    http.patch(f"{url}/{ids[1]}", json={"title": "Wer? / Où"})
    resp = http.get(f"{url}/{ids[1]}/text")
    assert "02%20-%20Wer%20O%C3%B9.txt" in resp.headers["content-disposition"]
    assert resp.content.decode("utf-8").startswith("Chapter 2")
    assert order(http.delete(f"{url}/{ids[2]}")) == [1, 0]
    http.delete(f"{url}/{ids[1]}")
    assert http.delete(f"{url}/{ids[0]}").status_code == 409


def test_a_chapter_says_how_fast_it_was_made(http):
    book = new_book(http)
    enqueue(http, book, chapter_ids=[book["chapters"][0]["id"]])
    wait_until(lambda: idle(http))
    first, second = http.get(f"/books/{book['id']}").json()["chapters"][:2]
    assert first["made_chars"] > 0 and first["made_seconds"] >= 0
    assert second["made_chars"] == 0
