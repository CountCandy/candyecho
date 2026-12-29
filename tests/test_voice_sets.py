"""Chapters read by different voices, or by the same voice from other clips."""
import json
from unittest.mock import patch

import pytest

from longecho.book_store import Chapter, chapter_state
from longecho.job_manager import Job, JobChunk
from longecho.voice_sets import VoiceSets

from .test_books import FakeEcho, enqueue, idle, new_book, running_app, states, wait_until

LIBRARY = ["mina", "mina soft", "mina angry", "otto"]


@pytest.fixture
def echo():
    return FakeEcho()


@pytest.fixture
def made():
    """(voice, extra clips, engine) of every run that was set up."""
    return []


@pytest.fixture
def http(tmp_path, monkeypatch, echo, made):
    from longecho.engine_setup import setup_run

    async def spy(app_state, voice, settings, out):
        made.append((voice, settings.get("extra_voices"), settings.get("engine")))
        # The clips only matter to other engines; Echo stands in for them here.
        async for event in setup_run(app_state, voice, {**settings, "engine": "echo"}, out):
            yield event

    with patch("longecho.generation.setup_run", spy), running_app(tmp_path, monkeypatch, echo) as client:
        manager = client.app.state.voice_manager
        manager.get_voice_names.return_value = list(LIBRARY)

        def rename(old, new):
            names = manager.get_voice_names.return_value
            names[names.index(old)] = new

        manager.rename_voice.side_effect = rename
        yield client


def save_set(http, name, voice, *extras):
    resp = http.put("/voice-sets", json={"name": name, "voice": voice, "extra_voices": list(extras)})
    assert resp.status_code == 200, resp.text
    return resp.json()["choice"]


def give(http, book, voice, *indexes):
    ids = [book["chapters"][i]["id"] for i in indexes]
    return http.post(f"/books/{book['id']}/voices", json={"chapter_ids": ids, "voice": voice})


def chapters(http, book):
    return http.get(f"/books/{book['id']}").json()["chapters"]


DRAMA = {"voice": "mina", "engine": "drama3"}


# --- the sets themselves ---------------------------------------------------

def test_sets_are_saved_replaced_and_kept(tmp_path):
    path = tmp_path / "books" / "voice-sets.json"
    sets = VoiceSets(path)
    calm = sets.put("Calm", "mina", ["mina soft", "mina", "mina soft"])
    assert calm.extra_voices == ["mina soft"]
    again = sets.put("calm", "mina soft", [])
    assert again.choice == calm.choice                      # same set, so chapters keep it
    kept = VoiceSets(path)
    assert [(s.name, s.voice) for s in kept.list()] == [("calm", "mina soft")]
    kept.rename_voice("mina soft", "mina whisper")
    assert VoiceSets(path).get(calm.choice).voice == "mina whisper"
    path.write_text("{broken")
    assert VoiceSets(path).list() == []


def test_echo_does_not_care_about_extra_clips():
    chapter = Chapter("a", "A", "Text.")

    def state(engine):
        job = Job("j", 0, "mina", settings={"engine": engine, "extra_voices": []}, source_text="Text.",
                  chunks=[JobChunk(0, "Text.", status="done")])
        return chapter_state(chapter, job, ("mina", ["mina soft"]))

    assert state("echo") == "done" and state("drama3") == "changed"


# --- narrating -------------------------------------------------------------

def test_each_chapter_is_read_by_its_own_voice(http, made):
    book = new_book(http)
    angry = save_set(http, "Mina, angry", "mina", "mina angry", "mina soft")
    assert give(http, book, "otto", 1).status_code == 200
    after = give(http, book, angry, 2).json()["chapters"]
    assert [c["voice_choice"] for c in after] == ["", "otto", angry]

    with patch("longecho.routes.books.find_engine"), patch("longecho.generation.find_engine", return_value=None):
        enqueue(http, book, settings={**DRAMA, "extra_voices": ["mina soft"]})
        wait_until(lambda: idle(http))
    assert made == [
        ("mina", ["mina soft"], "drama3"), ("otto", [], "drama3"), ("mina", ["mina angry", "mina soft"], "drama3"),
    ]
    assert states(http, book) == ["done"] * 3
    assert [c["voice"] for c in chapters(http, book)] == ["mina", "otto", "mina"]

    # Improving the set makes its chapter, and only that, worth narrating again.
    save_set(http, "Mina, angry", "mina", "mina angry")
    assert [(c["state"], c["changed"]) for c in chapters(http, book)] == [
        ("done", None), ("done", None), ("changed", "voice"),
    ]


def test_choosing_another_voice_asks_for_new_audio_only_there(http, made):
    book = new_book(http)
    enqueue(http, book)
    wait_until(lambda: idle(http))
    give(http, book, "mina", 0)                 # what it was read by anyway
    give(http, book, "otto", 1)
    assert states(http, book) == ["done", "changed", "done"]
    made.clear()
    assert enqueue(http, book).json()["added"] == 1
    wait_until(lambda: idle(http))
    assert [voice for voice, *_ in made] == ["otto"]
    assert states(http, book) == ["done"] * 3


def test_the_choice_counts_until_a_chapter_starts(http, echo, made):
    book = new_book(http)
    echo.gate = False
    enqueue(http, book)
    wait_until(lambda: echo.active)
    assert give(http, book, "otto", 2).status_code == 200       # already in the queue
    assert give(http, book, "otto", 0).status_code == 409       # being narrated
    echo.gate = True
    wait_until(lambda: idle(http))
    assert [voice for voice, *_ in made] == ["mina", "mina", "otto"]


def test_a_chapter_never_changes_voice_halfway(http, echo, made):
    book = new_book(http)
    one = book["chapters"][0]["id"]
    echo.gate = False
    enqueue(http, book, chapter_ids=[one])
    wait_until(lambda: echo.active)
    http.post("/queue/pause")
    wait_until(lambda: http.get("/queue").json()["current"] is None)
    give(http, book, "otto", 0)
    echo.gate = True
    http.post("/queue/resume")
    wait_until(lambda: idle(http))
    assert [voice for voice, *_ in made] == ["mina", "otto"]
    assert [start for _, start in echo.calls] == [0, 0]
    assert chapters(http, book)[0]["voice"] == "otto"


def test_a_missing_voice_is_said_before_the_night_starts(http):
    book = new_book(http)
    choice = save_set(http, "Angry", "mina", "mina angry")
    give(http, book, choice, 1)
    http.app.state.voice_manager.get_voice_names.return_value = ["mina", "otto"]
    resp = enqueue(http, book)
    assert resp.status_code == 409
    assert "Chapter 2" in resp.json()["detail"] and "mina angry" in resp.json()["detail"]
    assert http.get("/queue").json()["items"] == []


# --- keeping up with changes -----------------------------------------------

def test_renaming_a_voice_changes_nothing_else(http, echo, made):
    book = new_book(http)
    choice = save_set(http, "Soft", "mina soft", "mina")
    give(http, book, "otto", 0)
    give(http, book, choice, 1)
    enqueue(http, book, chapter_ids=[c["id"] for c in book["chapters"][:2]])
    wait_until(lambda: idle(http))
    assert states(http, book)[:2] == ["done", "done"]

    http.post("/queue/pause")
    echo.gate = False
    enqueue(http, book, chapter_ids=[book["chapters"][2]["id"]], settings={"voice": "otto"})
    http.post("/queue/pause")
    wait_until(lambda: http.get("/queue").json()["current"] is None)
    for old, new in (("otto", "Otto the Old"), ("mina soft", "mina calm")):
        assert http.post(f"/voices/{old}/rename", json={"new_name": new}).status_code == 200
    now = chapters(http, book)
    assert [c["state"] for c in now[:2]] == ["done", "done"]
    assert now[0]["voice_choice"] == "Otto the Old"
    assert http.get("/voice-sets").json()["voice_sets"][0]["voice"] == "mina calm"

    echo.gate = True                            # and what was waiting still works
    http.post("/queue/resume")
    wait_until(lambda: idle(http))
    assert states(http, book) == ["done"] * 3 and made[-1][0] == "Otto the Old"


def test_deleting_a_set_gives_its_chapters_back(http):
    book = new_book(http)
    choice = save_set(http, "Soft", "mina soft")
    give(http, book, choice, 0, 2)
    assert http.delete(f"/voice-sets/{choice}").json()["voice_sets"] == []
    assert [c["voice_choice"] for c in chapters(http, book)] == ["", "", ""]


def test_a_split_chapter_keeps_its_voice(http):
    book = new_book(http)
    give(http, book, "otto", 0)
    url = f"/books/{book['id']}/chapters/{book['chapters'][0]['id']}/split"
    after = http.post(url, json={"before": "One.", "after": "Two.", "title": "Half"}).json()
    assert [c["voice_choice"] for c in after["chapters"]] == ["otto", "otto", "", ""]


def test_bad_choices_are_refused(http):
    book = new_book(http)
    for voice in ("nobody", "set:nothing"):
        assert give(http, book, voice, 0).status_code == 404
    assert http.put("/voice-sets", json={"name": " ", "voice": "mina"}).status_code == 422
    assert http.put("/voice-sets", json={"name": "x", "voice": "mina", "extra_voices": ["nobody"]}).status_code == 404


def test_books_from_before_still_open(http):
    book = new_book(http)
    path = http.app.state.books.folder(book["id"]) / "book.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for chapter in data["chapters"]:
        del chapter["voice"], chapter["made_with"]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert states(http, book) == ["new"] * 3
