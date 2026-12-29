"""Clips sorted by character, with the real voice manager on a temporary library."""
import json
import wave
from unittest.mock import Mock, patch

import pytest
import torch
from fastapi.testclient import TestClient

from longecho.characters import Characters
from longecho.voice_manager import VoiceManager

from .test_books import FakeEcho


def clip(seed: int) -> bytes:
    """A little .wav, different for every seed."""
    import io

    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes([seed % 256, 1]) * 800)
    return out.getvalue()


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "voice_library"
    folder.mkdir()
    return folder


@pytest.fixture
def http(tmp_path, library, monkeypatch):
    monkeypatch.setenv("CANDYECHO_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CANDYECHO_SETTINGS", str(tmp_path / "settings.json"))
    manager = VoiceManager(Mock(), Mock(), library)
    with patch.object(VoiceManager, "_preprocess_voice", return_value=(torch.zeros(1), torch.zeros(1))), \
         patch("longecho.main.load_model_from_hf", Mock()), \
         patch("longecho.main.load_fish_ae_from_hf", Mock()), \
         patch("longecho.main.load_pca_state_from_hf", Mock()), \
         patch("longecho.main.VoiceManager", Mock(return_value=manager)), \
         patch("longecho.main.AudioGenerator", Mock(return_value=FakeEcho())):
        from longecho.main import app

        with TestClient(app) as client:
            app.state.transcripts.voice_dir = library
            yield client


def upload(http, name, seed, character=""):
    return http.post("/voices", files={"file": (name, clip(seed), "audio/wav")}, data={"character": character})


def sorted_clips(http):
    data = http.get("/characters").json()
    return {c: sorted(v for v, of in data["clips"].items() if of == c) for c in data["characters"]}


# --- on disk ---------------------------------------------------------------

def test_what_is_sorted_stays_sorted(tmp_path):
    path = tmp_path / "characters.json"
    first = Characters(path)
    first.create("Ranni")
    assert first.create("RANNI") == "Ranni"
    first.create("Blaidd")
    first.move(["a", "b"], "Ranni")
    first.rename("Ranni", "Ranni the Witch")
    first.rename_clip("a", "calm")
    again = Characters(path)
    assert again.names == ["Blaidd", "Ranni the Witch"]
    assert [again.of(c) for c in ("a", "b", "calm")] == [None, "Ranni the Witch", "Ranni the Witch"]
    with pytest.raises(ValueError):
        again.rename("Blaidd", "ranni the witch")
    with pytest.raises(KeyError):
        again.move(["b"], "Nobody")
    path.write_text("[]")
    assert Characters(path).names == []


# --- through the app -------------------------------------------------------

def test_a_batch_goes_to_a_new_character(http, library):
    for n in range(12):
        assert upload(http, f"line {n}.wav", n, "Ranni").json()["character"] == "Ranni"
    assert len(sorted_clips(http)["Ranni"]) == 12
    listed = http.get("/voices").json()
    assert listed["characters"] == ["Ranni"]
    assert {v["character"] for v in listed["voices"]} == {"Ranni"}
    assert len(list(library.glob("*.wav"))) == 12


def test_the_same_file_names_for_every_character(http, library):
    assert upload(http, "01.wav", 1, "Ranni").json()["voice"] == "01"
    assert upload(http, "01.wav", 2, "Blaidd").json()["voice"] == "Blaidd 01"
    assert upload(http, "01.wav", 3, "Blaidd").json()["voice"] == "Blaidd 01 2"
    assert sorted_clips(http) == {"Blaidd": ["Blaidd 01", "Blaidd 01 2"], "Ranni": ["01"]}
    assert (library / "01.wav").read_bytes() == clip(1)             # nothing was overwritten
    assert upload(http, "01.wav", 4).status_code == 409             # outside characters as before


def test_a_clip_is_not_added_twice(http, library):
    upload(http, "calm.wav", 1)
    again = upload(http, "other name.wav", 1, "Ranni").json()
    assert again == {"status": "duplicate", "voice": "calm", "character": "Ranni"}
    # One that is filed already stays where it is.
    assert upload(http, "calm.wav", 1, "Blaidd").json()["character"] == "Ranni"
    assert [p.name for p in library.glob("*.wav")] == ["calm.wav"]
    assert not list(library.glob("*.upload"))


def test_moving_and_renaming_follow_the_clips(http):
    for n, name in enumerate(("a", "b", "c")):
        upload(http, f"{name}.wav", n, "Ranni")
    http.post("/characters", json={"name": "  Blaidd "})
    assert http.post("/characters/move", json={"voices": ["a", "b"], "character": "Blaidd"}).status_code == 200
    assert sorted_clips(http) == {"Blaidd": ["a", "b"], "Ranni": ["c"]}
    http.post("/voices/a/rename", json={"new_name": "howl"})
    http.delete("/voices/b")
    http.patch("/characters", json={"name": "Blaidd", "new_name": "Half/Wolf?"})
    assert sorted_clips(http) == {"Half/Wolf?": ["howl"], "Ranni": ["c"]}
    http.post("/characters/move", json={"voices": ["howl"], "character": ""})
    assert sorted_clips(http) == {"Half/Wolf?": [], "Ranni": ["c"]}


def test_deleting_a_character_keeps_its_clips(http, library):
    upload(http, "a.wav", 1, "Half/Wolf?")
    assert http.delete("/characters", params={"name": "Half/Wolf?"}).json() == {"characters": [], "clips": {}}
    assert [v["name"] for v in http.get("/voices").json()["voices"]] == ["a"]
    assert (library / "a.wav").exists()


def test_what_makes_no_sense_is_refused(http):
    upload(http, "a.wav", 1, "Ranni")
    assert http.post("/characters", json={"name": "ranni"}).status_code == 409
    assert http.post("/characters", json={"name": "   "}).status_code == 422
    assert http.patch("/characters", json={"name": "Nobody", "new_name": "X"}).status_code == 404
    assert http.delete("/characters", params={"name": "Nobody"}).status_code == 404
    assert http.post("/characters/move", json={"voices": ["a"], "character": "Nobody"}).status_code == 404
    assert http.post("/characters/move", json={"voices": ["nothing"], "character": "Ranni"}).status_code == 404


def test_a_broken_clip_leaves_nothing_behind(http, library):
    with patch.object(VoiceManager, "_preprocess_voice", side_effect=RuntimeError("not audio")):
        assert upload(http, "a.wav", 1, "Ranni").status_code == 400
    assert list(library.glob("*.wav")) == [] and http.get("/characters").json()["clips"] == {}


def test_other_pages_are_told(http):
    heard = http.app.state.voice_broadcaster = Mock()
    http.post("/characters", json={"name": "Ranni"})
    heard.broadcast.assert_called_once_with({"type": "characters"})
    assert json.loads(http.get("/characters").text)["characters"] == ["Ranni"]
