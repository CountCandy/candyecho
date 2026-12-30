"""The clip finder: cutting recordings, choosing by output, and the blind test."""
import io
import json
import shutil
import threading
import time
import wave
from contextlib import contextmanager
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from longecho.clip_analysis import SAMPLE_RATE, find_clips
from longecho.clip_finder import (
    Clip,
    Trial,
    main_speaker,
    pick_finalists,
    pick_spread_out,
    trial_score,
)
from longecho.remote_engines import EngineError
from longecho.voice_transcripts import TranscriptStore

from .test_books import wait_until

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg command not installed")
RNG = np.random.default_rng(0)


# --- a stand-in for speech -------------------------------------------------

def phrase(seconds, pitch=140.0, level=0.3):
    """A buzz with syllables and treble: enough like speech to be measured as it."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    buzz = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 50))
    hiss = RNG.normal(0, 0.15, len(t))
    return (buzz * 0.5 + hiss) * (0.65 + 0.35 * np.sin(2 * np.pi * 4 * t)) * level


def recording(minutes=1.0, noise=0.0003, **kwargs):
    """Sentences of about four seconds with 0.6 s between them."""
    parts = [np.zeros(int(0.5 * SAMPLE_RATE))]
    while sum(map(len, parts)) < minutes * 60 * SAMPLE_RATE:
        parts += [phrase(4.0, **kwargs), np.zeros(int(0.6 * SAMPLE_RATE))]
    audio = np.concatenate(parts)
    return pcm(audio + RNG.normal(0, noise, len(audio)))


def pcm(audio):
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


def wav_bytes(samples):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    return out.getvalue()


# --- cutting and measuring -------------------------------------------------

def test_clips_begin_and_end_in_pauses():
    samples = recording()
    clips = find_clips(samples)
    assert len(clips) >= 2
    for clip in clips:
        assert 10 <= clip.seconds <= 28
        assert clip.measures.problem is None
        for edge in (clip.start, clip.end - 0.05):
            around = samples[int(edge * SAMPLE_RATE):int((edge + 0.05) * SAMPLE_RATE)] / 32768
            assert np.abs(around).max() < 0.01, "cut into speech"


@pytest.mark.parametrize("samples,problem", [
    (lambda: recording(noise=0.06), "background noise"),
    (lambda: pcm(np.asarray(recording(), dtype=float) / 32768 * 6), "distorted (too loud when recorded)"),
])
def test_bad_recordings_are_named(samples, problem):
    assert {c.measures.problem for c in find_clips(samples())} == {problem}


@pytest.mark.parametrize("seconds,found", [(3, 0), (6, 1), (15, 1)])
def test_clips_cut_by_hand_are_taken_whole(seconds, found):
    clips = find_clips(pcm(phrase(seconds) + RNG.normal(0, 0.0003, int(seconds * SAMPLE_RATE))))
    assert [round(c.seconds) for c in clips] == [seconds] * found


def test_a_fast_talker_still_gives_clips():
    parts = [x for _ in range(20) for x in (phrase(4.0), np.zeros(int(0.3 * SAMPLE_RATE)))]
    assert find_clips(pcm(np.concatenate(parts)))


def test_silence_and_steady_noise_give_nothing():
    assert find_clips(np.zeros(SAMPLE_RATE * 40, dtype=np.int16)) == []
    assert find_clips(pcm(RNG.normal(0, 0.1, SAMPLE_RATE * 40))) == []
    assert find_clips(np.zeros(0, dtype=np.int16)) == []


# --- choosing --------------------------------------------------------------

def test_main_speaker_is_whoever_speaks_most():
    host, guest = torch.eye(16)[0], torch.eye(16)[1]
    rows = [host + 0.02 * torch.randn(16) for _ in range(6)] + [guest + 0.02 * torch.randn(16) for _ in range(3)]
    assert main_speaker(torch.stack(rows)).tolist() == [True] * 6 + [False] * 3


def clip(id, score, start=0.0, source=0):
    return Clip(id, source, start, start + 15, {}, score)


def test_shortlist_ranges_over_the_recording():
    clips = [clip("a", 0.9, 0), clip("b", 0.8, 20), clip("c", 0.7, 100), clip("d", 0.6, 0, source=1)]
    assert [c.id for c in pick_spread_out(clips, 3)] == ["a", "c", "d"]
    assert [c.id for c in pick_spread_out(clips, 4)] == ["a", "b", "c", "d"]      # repeats if it must


def test_a_steady_clip_beats_an_erratic_one():
    steady = [{"voice_match": 0.94, "word_error": 0.0}] * 4
    erratic = [{"voice_match": m, "word_error": 0.0} for m in (0.99, 0.90, 0.99, 0.90)]
    misread = [{"voice_match": 0.96, "word_error": 0.2}] * 4
    assert trial_score(steady)[0] > trial_score(erratic)[0]
    assert trial_score(steady)[0] > trial_score(misread)[0]


def test_finalists_are_built_on_different_clips():
    trials = [Trial(ids, s, 0, 0) for ids, s in ((["a", "b"], .9), (["a"], .8), (["a", "c"], .85), (["c"], .7), (["b"], .6))]
    assert [t.key for t in pick_finalists(trials)] == ["a+b", "c", "b"]
    assert [t.key for t in pick_finalists(trials[:3])] == ["a+b", "a+c", "a"]


# --- the whole search ------------------------------------------------------

class FakeSpeaker:
    """Embeds by level, so the tests decide who a sound belongs to."""

    def embed(self, audio, rate):
        guest = float(audio.abs().max()) > 0.55
        drift = float(getattr(audio, "drift", 0.0))
        return torch.tensor([0.0, 1.0, 0.0]) if guest else torch.tensor([1.0, 0.0, drift])

    @staticmethod
    def score(a, b):
        return float((torch.nn.functional.cosine_similarity(a, b, dim=0) + 1) / 2)


class FakeListener:
    name = "listener"

    def __init__(self):
        self.text = "This is what the person in the recording says, and it takes quite a while to say all of it out loud."

    def transcribe(self, audio, rate):
        return getattr(audio, "says", self.text)


class Spoken(torch.Tensor):
    """Engine output that carries what the fakes should hear in it."""


class FakeDrama:
    label, max_extra_references, model_key, sample_rate = "Drama", 2, "drama3", 44100
    parallel = 1

    def __init__(self):
        self.generator = self
        self.server = Mock()
        self.server.is_healthy.return_value = True
        self.drift = {}             # clip id -> how far its clones stray
        self.calls = []
        self.fail_at = None
        self.gate = None

    def synthesize_once(self, line, reference, seed, params=None):
        self.calls.append(([c.name for c in reference.clips], line, seed))
        if self.gate:
            self.gate()
        if self.fail_at and len(self.calls) == self.fail_at:
            raise EngineError("The engine fell over")
        names = [c.name for c in reference.clips]
        # A combination is as good as its average, a little better for having more.
        drift = sum(self.drift.get(n, 0.5) for n in names) / len(names) - 0.05 * (len(names) - 1)
        audio = torch.full((1, 1, 4410), 0.1).as_subclass(Spoken)
        inner = audio[0]
        inner.says, inner.drift = line, max(0.0, drift)
        return [inner], 44100


@contextmanager
def app_with(tmp_path, monkeypatch, drama, listener=None):
    monkeypatch.setenv("CANDYECHO_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("CANDYECHO_SETTINGS", str(tmp_path / "settings.json"))
    voices = Mock()
    voices.get_voice_names.return_value = ["mina"]
    voices.get_voice_info.return_value = []
    listener = listener or FakeListener()
    with patch("longecho.main.load_model_from_hf", Mock()), \
         patch("longecho.main.load_fish_ae_from_hf", Mock()), \
         patch("longecho.main.load_pca_state_from_hf", Mock()), \
         patch("longecho.main.VoiceManager", Mock(return_value=voices)), \
         patch("longecho.main.AudioGenerator", Mock()), \
         patch("longecho.main.build_engines", Mock(return_value={"drama3": drama})), \
         patch("longecho.main.TranscriptStore", Mock(return_value=TranscriptStore(tmp_path / "voices"))), \
         patch("longecho.clip_finder.get_speaker_similarity", return_value=FakeSpeaker()), \
         patch("longecho.clip_finder.get_reference_transcriber", return_value=listener), \
         patch("longecho.clip_finder.get_cross_checker", return_value=listener), \
         patch("longecho.clip_finder.chunk_to_wav_bytes", side_effect=lambda a, sample_rate: wav_bytes(np.zeros(10, np.int16))):
        from longecho.main import app
        with TestClient(app) as http:
            http.voices = voices
            yield http


def begin(http, *recordings, **form):
    files = [("files", (f"talk {i}.wav", wav_bytes(r))) for i, r in enumerate(recordings)]
    return http.post("/clip-finder", files=files, data={"name": "Mina", "lines": "First line.\nSecond line.", **form})


def finished(http, search_id, *states):
    url = f"/clip-finder/{search_id}"
    wait_until(lambda: http.get(url).json()["state"] in (states or ("done", "failed", "stopped")), timeout=20)
    return http.get(url).json()


@needs_ffmpeg
def test_the_winner_is_chosen_by_what_the_engine_makes_of_it(tmp_path, monkeypatch):
    drama = FakeDrama()
    drama.drift = {"c3": 0.0, "c2": 0.1}        # the rest clone badly
    with app_with(tmp_path, monkeypatch, drama) as http:
        started = begin(http, recording(2.0))
        assert started.status_code == 200, started.text
        search = finished(http, started.json()["id"])
        assert search["state"] == "done", search["error"]

        best = max(search["finalists"], key=lambda f: f["score"])
        assert best["clips"][0] == "c3"
        assert len(search["finalists"]) == 3
        # Every trial heard the same lines with the same seeds.
        per_trial = {}
        for names, line, seed in drama.calls:
            per_trial.setdefault(tuple(names), []).append((line, seed))
        assert len({tuple(v) for v in per_trial.values()}) == 1
        # Combinations grow from the best clip on its own.
        assert all(names[0] == "c3" for names in per_trial if len(names) > 1)

        url = f"/clip-finder/{search['id']}"
        for finalist in search["finalists"]:
            assert len(finalist["samples"]) == 2
            assert http.get(f"{url}/takes/{finalist['samples'][0]}").status_code == 200
        kept = {p.name for p in (tmp_path / "clip_finder" / search["id"]).glob("take-*.wav")}
        assert len(kept) == 3 * 2 * 2           # only the finalists' takes are kept

        # The listener's pick wins over the score.
        other = min(search["finalists"], key=lambda f: f["score"])
        assert http.post(f"{url}/choice", json={"key": other["key"]}).json()["choice"] == other["key"]
        assert http.post(f"{url}/choice", json={"key": "nope"}).status_code == 409

        saved = http.post(f"{url}/save", json={"name": "Mina: best", "clips": ["c3", "c2"]}).json()
        assert saved["voices"] == ["Mina_ best", "Mina_ best 2"]
        name, wav = http.voices.install_voice.call_args_list[0].args
        with wave.open(io.BytesIO(wav)) as w:
            assert 10 <= w.getnframes() / w.getframerate() <= 28
        assert (tmp_path / "voices" / "Mina_ best.transcript.txt").read_text().startswith("This is what")
        assert http.post(f"{url}/save", json={"name": "mina", "clips": ["c3"]}).status_code == 409


def spoken_line(seconds, noise=0.0003, **kwargs):
    """A short clip: two phrases, and between them a pause to hear the room in."""
    pause = np.zeros(int(0.6 * SAMPLE_RATE))
    audio = np.concatenate([phrase(seconds / 2, **kwargs), pause, phrase(seconds / 2, **kwargs)])
    return pcm(audio + RNG.normal(0, noise, len(audio)))


def with_library(http, folder, clips):
    """Put {name: samples} into the voice library."""
    folder.mkdir(exist_ok=True)
    for name, samples in clips.items():
        (folder / f"{name}.wav").write_bytes(samples if isinstance(samples, bytes) else wav_bytes(samples))
    http.voices.get_voice_names.return_value = list(clips)
    http.voices.get_voice_path.side_effect = lambda n: folder / f"{n}.wav" if n in clips else None


def from_library(http, *names, **form):
    return http.post("/clip-finder", data={"name": "Mina", "voices": names, "lines": "One line.", **form})


@needs_ffmpeg
def test_library_clips_are_tried_whole_and_saved_as_a_set(tmp_path, monkeypatch):
    drama = FakeDrama()
    drama.drift = {"c2": 0.0, "c1": 0.1}
    with app_with(tmp_path, monkeypatch, drama) as http:
        library = tmp_path / "library"
        good = {f"mina {n}": spoken_line(6 + n) for n in range(1, 4)}
        with_library(http, library, {
            **good,
            "mina hum": spoken_line(8, noise=0.06),
            "mina hey": spoken_line(2),
            "guest": spoken_line(9, level=0.6),
            "broken": b"not a sound",
            "not asked for": good["mina 1"],
        })
        before = {p.name: p.read_bytes() for p in library.iterdir()}
        transcripts = http.app.state.transcripts
        by_hand = "Every word in this one was checked by hand, down to the name of Caria Manor, and it is long enough."
        transcripts.set("mina 1", by_hand)

        class Listener(FakeListener):
            def transcribe(self, audio, rate):
                return getattr(audio, "says", by_hand)

        with patch("longecho.clip_finder.get_cross_checker", return_value=Listener()):
            started = from_library(http, *good, "mina hum", "mina hey", "guest", "broken")
            assert started.status_code == 200, started.text
            search = finished(http, started.json()["id"])
        # The checker hears what was typed for mina 1, and not what was heard for the others.
        assert search["state"] == "done", search["error"]
        assert {c["voice"]: c["transcript"] for c in search["clips"]} == {"mina 1": by_hand}
        problems = {s["name"]: s.get("problem") for s in search["sources"]}
        assert problems["mina 1"] is None
        assert "background noise" in problems["mina hum"] and "4 seconds" in problems["mina hey"]
        assert "another" in problems["guest"] and "read" in problems["broken"] and "transcript" in problems["mina 2"]
        assert "not asked for" not in problems

        search = finished(http, from_library(http, "mina 2", "mina 3").json()["id"])
        ids = {c["voice"]: c["id"] for c in search["clips"]}
        url = f"/clip-finder/{search['id']}/save"
        saved = http.post(url, json={"name": "Mina, best", "clips": [ids["mina 3"], ids["mina 2"]]}).json()
        assert saved["voices"] == ["mina 3", "mina 2"]
        kept = http.get("/voice-sets").json()["voice_sets"]
        assert [(s["name"], s["voice"], s["extra_voices"]) for s in kept] == [("Mina, best", "mina 3", ["mina 2"])]
        assert transcripts.get("mina 3").startswith("This is what") and transcripts.get("mina 1") == by_hand
        assert http.post(url, json={"name": "mina, BEST", "clips": [ids["mina 2"]]}).status_code == 409
        http.voices.install_voice.assert_not_called()
        assert {p.name: p.read_bytes() for p in library.iterdir()} == before

        # Gone from the library since: the search has its own copy to save from.
        http.voices.get_voice_names.return_value = ["mina 2"]
        again = http.post(url, json={"name": "Rescued", "clips": [ids["mina 3"]]}).json()
        assert again["voices"] == ["Rescued"] and "voice_set" not in again


@needs_ffmpeg
def test_library_clips_and_recordings_go_together(tmp_path, monkeypatch):
    with app_with(tmp_path, monkeypatch, FakeDrama()) as http:
        with_library(http, tmp_path / "library", {"mina": recording(1.0)})      # too long to be one clip
        search = finished(http, http.post(
            "/clip-finder", files=[("files", ("talk.wav", wav_bytes(recording(1.0))))],
            data={"name": "Mina", "voices": ["mina"], "lines": "One line."},
        ).json()["id"])
        assert search["state"] == "done", search["error"]
        assert {c["source"] for c in search["clips"]} == {"talk.wav", "mina"}
        assert {c["voice"] for c in search["clips"]} == {None}


def test_a_search_needs_something_to_search(tmp_path, monkeypatch):
    with app_with(tmp_path, monkeypatch, FakeDrama()) as http:
        with_library(http, tmp_path / "library", {"mina": b""})
        assert http.post("/clip-finder", data={"name": "Mina"}).status_code == 400
        assert from_library(http, "nobody").status_code == 404
        assert from_library(http, *(f"v{n}" for n in range(201))).status_code == 400
        assert http.get("/clip-finder").json()["searches"] == []


@needs_ffmpeg
def test_other_speakers_and_doubtful_transcripts_are_dropped(tmp_path, monkeypatch):
    with app_with(tmp_path, monkeypatch, FakeDrama()) as http:
        search = finished(http, begin(http, recording(1.5), recording(0.7, level=0.6)).json()["id"])
        assert search["state"] == "done", search["error"]
        assert search["found"]["other_speaker"] >= 1
        assert {c["source"] for c in search["clips"]} == {"talk 0.wav"}

    class Mumble(FakeListener):
        def transcribe(self, audio, rate):
            self.calls = getattr(self, "calls", 0) + 1
            return "Completely different words every single time, number " + " ".join(f"w{self.calls}{i}" for i in range(30))

    with app_with(tmp_path, monkeypatch, FakeDrama(), Mumble()) as http:
        search = finished(http, begin(http, recording()).json()["id"])
        assert search["state"] == "failed" and "transcribed reliably" in search["error"]


@needs_ffmpeg
def test_a_failure_can_be_continued_without_repeating_work(tmp_path, monkeypatch):
    drama = FakeDrama()
    drama.fail_at = 6                           # during the second trial
    with app_with(tmp_path, monkeypatch, drama) as http:
        search_id = begin(http, recording()).json()["id"]
        search = finished(http, search_id)
        assert (search["state"], search["error"]) == ("failed", "The engine fell over")
        assert search["trials"] == 1
        # The clips can be used even if the auditions never finish.
        assert search["clips"]
        first = drama.calls[0]
        assert http.post(f"/clip-finder/{search_id}/resume").status_code == 200
        assert finished(http, search_id, "done")["state"] == "done"
        assert drama.calls.count(first) == 1


@needs_ffmpeg
def test_stop_restart_and_one_at_a_time(tmp_path, monkeypatch):
    import threading

    drama, entered, go = FakeDrama(), threading.Event(), threading.Event()
    drama.gate = lambda: (entered.set(), go.wait(10))
    with app_with(tmp_path, monkeypatch, drama) as http:
        search_id = begin(http, recording()).json()["id"]
        assert entered.wait(15)
        assert begin(http, recording()).status_code == 409
        assert http.delete(f"/clip-finder/{search_id}").status_code == 409
        assert http.post(f"/clip-finder/{search_id}/stop").json()["status"]["stopping"]
        go.set()
        assert finished(http, search_id)["state"] == "stopped"

    path = tmp_path / "clip_finder" / search_id / "search.json"
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "state": "running"}))       # as a crash leaves it
    with app_with(tmp_path, monkeypatch, drama) as http:
        assert http.get(f"/clip-finder/{search_id}").json()["state"] == "stopped"
        http.post(f"/clip-finder/{search_id}/resume")
        assert finished(http, search_id, "done")["finalists"]
        assert http.delete(f"/clip-finder/{search_id}").status_code == 200
        assert not path.parent.exists()


@needs_ffmpeg
def test_unusable_recordings_say_why(tmp_path, monkeypatch):
    with app_with(tmp_path, monkeypatch, FakeDrama()) as http:
        search = finished(http, begin(http, recording(noise=0.06)).json()["id"])
        assert search["state"] == "failed" and "background noise" in search["error"]
        assert http.post("/clip-finder", files=[("files", ("list.m3u8", b"x"))], data={"name": "M"}).status_code == 400
        broken = http.post("/clip-finder", files=[("files", ("a.mp3", b"not audio"))], data={"name": "M"}).json()
        assert "Could not read a.mp3" in finished(http, broken["id"])["error"]
        assert http.get("/clip-finder/..%2Fx").status_code in (400, 404)
        assert http.get(f"/clip-finder/{broken['id']}/takes/search.json").status_code == 404


@needs_ffmpeg
def test_a_parallel_server_is_kept_busy_and_the_result_is_the_same(tmp_path, monkeypatch):
    results = []
    for parallel in (1, 6):
        drama = FakeDrama()
        drama.parallel = parallel
        drama.drift = {"c3": 0.0, "c2": 0.1}
        inside, most, lock = [0], [0], threading.Lock()

        def gate():
            with lock:
                inside[0] += 1
                most[0] = max(most[0], inside[0])
            time.sleep(0.01)
            with lock:
                inside[0] -= 1

        drama.gate = gate
        folder = tmp_path / str(parallel)
        folder.mkdir()
        with app_with(folder, monkeypatch, drama) as http:
            search = finished(http, begin(http, recording(2.0)).json()["id"])
            assert search["state"] == "done", search["error"]
            results.append(sorted((f["key"], f["score"]) for f in search["finalists"]))
        assert most[0] == parallel
    assert results[0] == results[1]
