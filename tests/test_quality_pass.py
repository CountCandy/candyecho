"""The quality pass: judging chunks within their chapter and improving weak ones."""
import torch
import pytest
from unittest.mock import Mock, patch

from longecho.engine_setup import RunSetup
from longecho.quality_pass import Heard, Normal, find_problems, find_slips, listen
from longecho.remote_engines import wav_to_tensor
from longecho.transcript_verifier import CandidateSelector, WhisperTranscriber, split_at_pauses

from .test_books import FakeEcho, enqueue, idle, new_book, running_app, wait_until

TEN = "one two three four five six seven eight nine ten"


def heard(**kwargs):
    return Heard(**{"score": 0.02, "words": 0.02, "wer": 0.0, "voice_match": 0.95, "pace": 14.0, **kwargs})


NORMAL = Normal.of([heard(voice_match=v, pace=p) for v, p in ((.95, 14), (.94, 13), (.96, 15), (.95, 14), (.80, 24))])


# --- judging ---------------------------------------------------------------

def test_the_odd_one_out_does_not_define_normal():
    assert NORMAL.voice == 0.95 and NORMAL.pace == 14
    assert NORMAL.voice_apart < 0.06


@pytest.mark.parametrize("take,problems", [
    (heard(), []),
    (heard(left_out=4, words=0.2, cut_short=True), ["words left out"]),
    (heard(added=5, words=0.2), ["extra words"]),
    (heard(words=0.12), ["words misread"]),
    (heard(cut_short=True), ["ends too early"]),
    (heard(voice_match=0.80), ["voice drifts"]),
    (heard(voice_match=None), []),
    (heard(pace=20.0), ["rushed"]),
    (heard(pace=8.0), ["dragging"]),
])
def test_problems(take, problems):
    assert find_problems(take, NORMAL) == problems


def test_a_whisper_is_allowed_to_sound_different():
    take = heard(voice_match=0.88, pace=9.0)
    assert find_problems(take, NORMAL) == ["voice drifts", "dragging"]
    assert find_problems(take, NORMAL, "He said <whisper>come alone</whisper>.") == []


def test_a_chapter_the_checkers_find_hard_is_judged_by_its_own_standard():
    hard = Normal.of([heard(words=w) for w in (0.10, 0.12, 0.11, 0.13)])
    assert find_problems(heard(words=0.13), hard) == []
    assert find_problems(heard(words=0.30), hard) == ["words misread"]


def test_slips_name_what_was_expected_and_heard():
    assert find_slips("a b c d".split(), "a x c".split()) == [("b", "x"), ("d", "")]


class Listener:
    def __init__(self, name, hears):
        self.name, self.hears = name, hears

    def transcribe(self, audio, rate):
        return self.hears


def test_only_what_every_model_misses_counts_as_left_out():
    from longecho.audio_output import chunk_to_wav_bytes

    wav = chunk_to_wav_bytes(torch.zeros(1, 1, 44100 * 4))
    short, full = "one two three four nine ten", TEN
    both = listen(CandidateSelector([Listener("a", short), Listener("b", short)]), wav, TEN, None)
    one = listen(CandidateSelector([Listener("a", short), Listener("b", full)]), wav, TEN, None)
    assert (both.left_out, one.left_out) == (4, 0)
    assert both.slips == [["five six seven eight", ""]]


# --- hearing long chunks ---------------------------------------------------

def test_long_audio_is_cut_in_its_pauses():
    rate = 16_000
    wave = torch.ones(rate * 70)
    for second in (24, 47):
        wave[second * rate:second * rate + rate // 2] = 0
    pieces = split_at_pauses(wave)
    assert torch.equal(torch.cat(pieces), wave)
    assert [round(len(p) / rate) for p in pieces] == [24, 23, 23]
    assert all(p[-1] == 0 for p in pieces[:-1])
    assert len(split_at_pauses(torch.ones(rate * 20))) == 1


def test_whisper_hears_all_of_a_long_chunk():
    whisper = WhisperTranscriber.__new__(WhisperTranscriber)
    whisper._transcribe_piece = lambda piece: f" {len(piece) // 16_000} "
    assert sum(map(int, whisper.transcribe(torch.ones(1, 16_000 * 50), 16_000).split())) >= 49


# --- the pass itself, through the queue ------------------------------------

class Studio(FakeEcho):
    """Echo whose takes carry a number, so that the listener can tell them apart."""

    def __init__(self):
        super().__init__()
        self.redone = []            # (chunk, seed) of every take made by the pass
        self.quality = lambda chunk, attempt: 0.95

    def generate_long_audio(self, chunks, *voice, start_index=0, rng_seed=0, **kwargs):
        generation_id, original = super().generate_long_audio(chunks, *voice, start_index=start_index, **kwargs)

        def run():
            for offset, _audio in enumerate(original):
                chunk = start_index + offset
                attempt = 0
                if self.passing:
                    self.redone.append((chunk, rng_seed))
                    attempt = sum(1 for c, _ in self.redone if c == chunk)
                yield torch.full((1, 1, 44100), 0.1 + 0.1 * chunk + 0.01 * attempt)
            original.close()

        return generation_id, run()

    passing = False
    engine = None


class ParallelStudio(Studio):
    """A remote engine that makes the takes of a round side by side."""

    engine, parallel = Mock(spoken_text=lambda text: text), 8
    together = 0

    def generate_long_audio(self, chunks, *voice, start_index=0, end_index=None, rng_seed=0, **kwargs):
        if not self.passing:
            return super().generate_long_audio(chunks, *voice, start_index=start_index)
        assert end_index == start_index + 1
        self.redone.append((start_index, rng_seed))
        attempt = sum(1 for c, _ in self.redone if c == start_index)

        def run():
            self.together += 1
            wait_until(lambda: self.together % 3 == 0)
            yield torch.full((1, 1, 44100), 0.1 + 0.1 * start_index + 0.01 * attempt)

        return 1, run()


@pytest.fixture
def studio():
    return Studio()


@pytest.fixture
def http(tmp_path, monkeypatch, studio):
    """The app, with six chunks a chapter and takes judged by ``studio.quality``."""
    class Selector:
        accept_threshold, transcribers, speaker_similarity = 0.1, [], None

    async def setup(app_state, voice, settings, out):
        studio.passing = bool(settings.get("verify"))
        out["run"] = RunSetup(studio.engine, studio, (None, None), selector=Selector() if studio.passing else None)
        if False:
            yield {}

    def judge(selector, wav, text, speaker_audio):
        level = round(float(wav_to_tensor(wav)[0].abs().max()) * 100)
        chunk, attempt = divmod(level - 10, 10)
        match = studio.quality(chunk, attempt)
        return heard(voice_match=match, score=1 - match, slips=[["a", "b"]])

    with patch("longecho.generation.setup_run", setup), \
         patch("longecho.quality_pass.setup_run", setup), \
         patch("longecho.quality_pass.listen", judge), \
         running_app(tmp_path, monkeypatch, studio) as client, \
         patch("longecho.generation.segment_text", side_effect=lambda text: [f"{text} {i}" for i in range(6)]):
        yield client


def narrate(http, polish=True, **extra):
    book = new_book(http, "Chapter 1\n\nSome words.")
    assert enqueue(http, book, settings={"polish": polish}, **extra).status_code == 200
    wait_until(lambda: idle(http))
    return http.get(f"/books/{book['id']}").json()


def job_of(http, book):
    return http.get(f"/jobs/{book['chapters'][0]['job_id']}").json()


def test_only_weak_chunks_get_new_takes_and_the_best_is_kept(http, studio):
    # Chunk 2 is off until its second new take, chunk 4 is always off.
    studio.quality = lambda chunk, attempt: {2: [.7, .75, .95, .8][min(attempt, 3)], 4: .7}.get(chunk, .95)
    book = narrate(http)
    chapter = book["chapters"][0]
    assert chapter["state"] == "done"
    assert {k: chapter["review"][k] for k in ("checked", "improved", "flagged")} == {
        "checked": 6, "improved": 1, "flagged": 1,
    }
    assert {c for c, _ in studio.redone} == {2, 4}
    # Nothing got better, so it gave up after one round instead of three.
    assert sum(1 for c, _ in studio.redone if c == 4) == 3

    job = job_of(http, book)
    fixed, stuck = job["chunks"][2], job["chunks"][4]
    assert fixed["review"]["improved"] and not fixed["review"]["problems"]
    audio = http.get(f"/jobs/{job['id']}/chunks/2/audio").content
    assert round(float(wav_to_tensor(audio)[0].max()), 2) == 0.32       # the second take
    assert stuck["review"]["problems"] == ["voice drifts"]
    assert not stuck["review"]["improved"] and stuck["review"]["slips"] == [["a", "b"]]

    # The listener has the last word.
    url = f"/jobs/{job['id']}/chunks"
    assert http.post(f"{url}/1/approve").status_code == 404
    assert http.post(f"{url}/4/approve").json()["flagged"] == 0


@pytest.mark.parametrize("studio", [ParallelStudio()])
def test_a_round_is_made_side_by_side_where_the_server_can(http, studio):
    studio.quality = lambda chunk, attempt: [.7, .75, .95, .8][min(attempt, 3)] if chunk == 2 else .95
    job = job_of(http, narrate(http))
    assert [chunk for chunk, _seed in studio.redone] == [2, 2, 2]
    best = job["chunks"][2]
    assert best["review"]["tries"] == 3 and best["review"]["improved"]
    assert best["seed"] == studio.redone[1][1]


def test_a_worse_take_is_never_used(http, studio):
    studio.quality = lambda chunk, attempt: {3: .7 - .1 * attempt}.get(chunk, .95)
    job = job_of(http, narrate(http))
    assert not job["chunks"][3]["review"]["improved"]
    audio = http.get(f"/jobs/{job['id']}/chunks/3/audio").content
    assert round(float(wav_to_tensor(audio)[0].max()), 2) == 0.40       # the original


def test_a_bad_chapter_cannot_eat_the_night(http, studio):
    # Two bad chunks that keep getting slightly better but never good.
    studio.quality = lambda chunk, attempt: {1: .5 + .02 * attempt, 2: .5 + .02 * attempt}.get(chunk, .95)
    narrate(http)
    assert len(studio.redone) <= 9              # 1.5 per chunk of six


def test_a_finished_chapter_can_be_gone_over_later_and_again(http, studio):
    studio.quality = lambda chunk, attempt: {4: .7}.get(chunk, .95)
    book = narrate(http, polish=False)
    assert book["chapters"][0]["review"] is None and not studio.redone

    def polish(**extra):
        resp = http.post("/queue", json={"book_id": book["id"], "settings": {"voice": "mina"}, "polish_only": True, **extra})
        wait_until(lambda: idle(http))
        return resp

    assert polish().json()["added"] == 1
    assert http.get(f"/books/{book['id']}").json()["chapters"][0]["review"]["flagged"] == 1
    assert polish().status_code == 409          # all of it has been gone over
    studio.redone.clear()
    studio.quality = lambda chunk, attempt: .95 if attempt else {4: .7}.get(chunk, .95)
    assert polish(chapter_ids=[book["chapters"][0]["id"]]).status_code == 200
    after = http.get(f"/books/{book['id']}").json()["chapters"][0]
    assert after["review"]["flagged"] == 0 and {c for c, _ in studio.redone} == {4}


def test_a_pause_does_not_repeat_what_was_settled(http, studio):
    studio.quality = lambda chunk, attempt: {2: [.7, .95][min(attempt, 1)], 4: [.6, .95][min(attempt, 1)]}.get(chunk, .95)
    real, stopped = studio.quality, []

    def pause_once(chunk, attempt):
        if attempt and chunk == 2 and not stopped:     # the worst, chunk 4, is done by now
            stopped.append(1)
            http.app.state.chapter_queue._stop_wanted = True
            http.app.state.chapter_queue.paused = True
        return real(chunk, attempt)

    studio.quality = pause_once
    book = new_book(http, "Chapter 1\n\nSome words.")
    enqueue(http, book, settings={"polish": True})
    wait_until(lambda: http.get("/queue").json()["current"] is None and stopped)
    assert len(http.get("/queue").json()["items"]) == 1
    http.post("/queue/resume")
    wait_until(lambda: idle(http))
    assert http.get(f"/books/{book['id']}").json()["chapters"][0]["review"]["improved"] == 2
    assert sum(1 for c, _ in studio.redone if c == 4) == 3


def test_a_failing_check_does_not_fail_the_book(http, studio):
    with patch("longecho.quality_pass.listen", side_effect=RuntimeError("no such model")):
        book = narrate(http)
    chapter = book["chapters"][0]
    assert chapter["state"] == "done" and "no such model" in chapter["error"]
    assert not http.get("/queue").json()["paused"]
