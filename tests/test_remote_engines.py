"""Remote engine clients and the chunk generator that drives them."""
import base64
import io
import json
import threading
import time
import wave

import pytest
import torch

from longecho.remote_engines import (
    REMOTE_ID_BASE,
    DramaClient,
    EngineError,
    FastDramaClient,
    RemoteAudioGenerator,
    pcm16_to_tensor,
    wav_to_tensor,
)
from longecho.voice_transcripts import ReferenceClip, VoiceReference

REF = VoiceReference(name="mina", wav_bytes=b"RIFF" + b"\x00" * 600, transcript="Hello there.")


def wav_bytes(samples, rate=44100, channels=1):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples))
    return out.getvalue()


def test_pcm16_to_tensor_shape_and_scale():
    data = (16384).to_bytes(2, "little", signed=True) + (-32768).to_bytes(2, "little", signed=True)
    audio = pcm16_to_tensor(data)
    assert audio.shape == (1, 1, 2)
    assert audio[0, 0].tolist() == pytest.approx([0.5, -1.0])


def test_pcm16_ignores_a_dangling_byte_and_rejects_empty():
    assert pcm16_to_tensor(b"\x00\x00\x01").shape == (1, 1, 1)
    with pytest.raises(EngineError):
        pcm16_to_tensor(b"")


def test_wav_to_tensor_reads_rate_and_channels():
    audio, rate = wav_to_tensor(wav_bytes([0, 100, 200, 300], rate=24000, channels=2))
    assert rate == 24000
    assert audio.shape == (1, 2, 2)


def test_drama_client_sends_reference_and_decodes_wav():
    seen = {}

    def post(url, body, headers, timeout):
        seen.update(url=url, body=json.loads(body), headers=headers)
        return wav_bytes([0] * 441), {}

    client = DramaClient("http://127.0.0.1:8080/", post=post)
    audio, rate = client.synthesize("[calm] Hi.", REF, seed=7, params={"temperature": 0.5, "steps": 40})
    assert seen["url"] == "http://127.0.0.1:8080/v1/tts"
    assert seen["headers"]["Content-Type"] == "application/json"
    body = seen["body"]
    assert body["text"] == "[calm] Hi." and body["seed"] == 7 and body["format"] == "wav"
    assert body["temperature"] == 0.5 and "steps" not in body and "top_p" not in body
    ref = body["references"][0]
    assert ref["text"] == "Hello there."
    assert base64.b64decode(ref["audio"]) == REF.wav_bytes
    assert rate == 44100 and audio.shape == (1, 1, 441)


class FakeClient:
    key = "fake"
    label = "Fake"
    sample_rate = 24000
    PARAMS = ()

    def __init__(self, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def synthesize(self, text, reference, seed, params=None):
        self.calls.append((text, seed, params))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise EngineError("engine exploded")
        return torch.full((1, 1, 2400), float(len(self.calls))), self.sample_rate


def test_generator_yields_one_tensor_per_chunk_in_order():
    client = FakeClient()
    gen = RemoteAudioGenerator(client)
    gen_id, stream = gen.generate_long_audio(["a", "b", "c"], REF, rng_seed=10)
    assert gen.owns(gen_id) and gen_id > REMOTE_ID_BASE
    chunks = list(stream)
    assert [c.shape for c in chunks] == [(1, 1, 2400)] * 3
    assert [text for text, _s, _p in client.calls] == ["a", "b", "c"]
    # Seeds are spaced per chunk like Echo's.
    assert [seed for _t, seed, _p in client.calls] == [10, 1010, 2010]
    assert not gen.is_generating


def test_generator_resumes_from_start_index():
    client = FakeClient()
    _id, stream = RemoteAudioGenerator(client).generate_long_audio(["a", "b", "c"], REF, start_index=2)
    assert len(list(stream)) == 1
    assert client.calls[0][0] == "c"


def test_generator_applies_chunk_preparation():
    client = FakeClient()
    gen = RemoteAudioGenerator(client, prepare_chunks=lambda chunks: [c.upper() for c in chunks])
    list(gen.generate_long_audio(["a", "b"], REF)[1])
    assert [t for t, _s, _p in client.calls] == ["A", "B"]


def test_stop_ends_after_the_current_chunk():
    client = FakeClient()
    gen = RemoteAudioGenerator(client)
    gen_id, stream = gen.generate_long_audio(["a", "b", "c"], REF)
    next(stream)
    gen.request_stop(gen_id)
    assert list(stream) == []
    assert len(client.calls) == 1


def test_stop_all_does_not_affect_later_generations():
    client = FakeClient()
    gen = RemoteAudioGenerator(client)
    _id, first = gen.generate_long_audio(["a", "b"], REF)
    next(first)
    gen.request_stop()
    assert list(first) == []
    _id, second = gen.generate_long_audio(["c"], REF)
    assert len(list(second)) == 1


def test_stopping_another_generators_id_is_ignored():
    a = RemoteAudioGenerator(FakeClient(), id_base=REMOTE_ID_BASE)
    b = RemoteAudioGenerator(FakeClient(), id_base=REMOTE_ID_BASE * 2)
    id_a, stream_a = a.generate_long_audio(["x", "y"], REF)
    assert a.owns(id_a) and not b.owns(id_a)


def test_engine_error_propagates_to_the_caller():
    gen = RemoteAudioGenerator(FakeClient(fail_at=2))
    _id, stream = gen.generate_long_audio(["a", "b"], REF)
    next(stream)
    with pytest.raises(EngineError, match="exploded"):
        next(stream)
    assert not gen.is_generating


class FakeSelection:
    def __init__(self, winner, acceptable):
        self.winner = winner
        self.acceptable = acceptable

    def as_dict(self):
        return {"winner": self.winner, "candidates": []}


class FakeSelector:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.seen = []

    def select(self, candidates, text, speaker_audio):
        self.seen.append((len(candidates), text, [c.sample_rate for c in candidates]))
        return self.verdicts.pop(0)


def test_best_of_n_requests_takes_one_by_one_and_returns_the_winner():
    client = FakeClient()
    selector = FakeSelector([FakeSelection(winner=1, acceptable=True)])
    reports = []
    gen = RemoteAudioGenerator(client, spoken_text=lambda s: s.replace("[calm] ", ""))
    _id, stream = gen.generate_long_audio(
        ["[calm] hello"], REF, rng_seed=5, num_candidates=3, selector=selector, max_rounds=2,
        on_selection=lambda idx, payload: reports.append((idx, payload)),
    )
    chunk = next(stream)
    assert len(client.calls) == 3
    assert [seed for _t, seed, _p in client.calls] == [5, 6, 7]
    # The verifier is given the spoken words (no markup) at the engine's rate.
    assert selector.seen == [(3, "hello", [24000, 24000, 24000])]
    assert float(chunk[0, 0, 0]) == 2.0  # the second take won
    assert reports[0][0] == 0 and reports[0][1]["rounds"] == 2


def test_best_of_n_retries_when_no_take_is_acceptable():
    client = FakeClient()
    selector = FakeSelector([FakeSelection(0, False), FakeSelection(3, True)])
    gen = RemoteAudioGenerator(client)
    _id, stream = gen.generate_long_audio(
        ["hello"], REF, num_candidates=2, selector=selector, max_rounds=2
    )
    chunk = next(stream)
    assert len(client.calls) == 4
    assert [n for n, _t, _r in selector.seen] == [2, 4]
    assert float(chunk[0, 0, 0]) == 4.0


def test_drama_client_sends_every_reference_clip_and_integer_top_k():
    seen = {}

    def post(url, body, headers, timeout):
        seen["body"] = json.loads(body)
        return wav_bytes([0] * 10), {}

    ref = VoiceReference(
        "mina", b"M" * 400, "Main clip.",
        extras=(ReferenceClip(b"X" * 400, "Second clip.", "mina2"),
                ReferenceClip(b"Y" * 400, "Third clip.", "mina3")),
    )
    DramaClient("http://x", post=post).synthesize("Hi.", ref, seed=1, params={"top_k": 40.0})
    refs = seen["body"]["references"]
    assert [r["text"] for r in refs] == ["Main clip.", "Second clip.", "Third clip."]
    assert base64.b64decode(refs[1]["audio"]) == b"X" * 400
    assert seen["body"]["top_k"] == 40 and isinstance(seen["body"]["top_k"], int)

def test_synthesize_once_prepares_the_script_like_a_normal_chunk():
    client = FakeClient()
    gen = RemoteAudioGenerator(client, prepare_chunks=lambda chunks: [c + "!" for c in chunks])
    audio, rate = gen.synthesize_once("hello", REF, seed=9)
    assert client.calls == [("hello!", 9, None)]
    assert rate == 24000 and audio.shape == (1, 1, 2400)


# --- the fast server, which speaks several lines at once ------------------

def fast_client(*replies):
    """A FastDramaClient that gets these replies in turn: headers, or an error."""
    sent, replies = [], list(replies)

    def post(url, body, headers, timeout):
        sent.append((url, json.loads(body)))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return wav_bytes([0] * 441), reply

    return FastDramaClient("http://127.0.0.1:8082/", post=post), sent


def test_fast_client_speaks_the_openai_dialect_without_what_that_server_refuses():
    client, sent = fast_client({"x-finish-reason": "stop"})
    reference = VoiceReference("mina", b"M" * 40, "Main.", (ReferenceClip(b"X" * 40, "Second.", "mina2"),))
    client.synthesize("[calm] Hi.", reference, 7, {"temperature": 0.7, "top_p": 0.8, "top_k": 30})
    (url, body), = sent
    assert url == "http://127.0.0.1:8082/v1/audio/speech"
    assert body["input"] == "[calm] Hi." and body["response_format"] == "wav"
    assert body["temperature"] == 0.7 and body["top_p"] == 0.8
    assert not {"seed", "top_k"} & set(body)
    assert [r["text"] for r in body["references"]] == ["Main.", "Second."]
    prefix, data = body["references"][1]["audio_path"].split(",")
    assert prefix == "data:audio/wav;base64" and base64.b64decode(data) == b"X" * 40


def test_fast_client_caps_a_take_by_the_length_of_its_text():
    client, sent = fast_client({}, {})
    client.synthesize("Short.", REF, 0)
    client.synthesize("word " * 400, REF, 0)
    assert [body["max_new_tokens"] for _url, body in sent] == [243, 2048]


def test_fast_client_tries_again_after_a_take_that_never_began_or_never_ended():
    nothing = EngineError("HTTP 500: Request x: Drama 3 generated no audio frames")
    client, sent = fast_client(nothing, {"x-finish-reason": "length"}, {"x-finish-reason": "stop"})
    assert client.synthesize("Hi.", REF, 0)[0].shape[-1] == 441
    assert len(sent) == 3
    # It gives up on silence, keeps the last take that ran on, and does not retry the rest.
    client, sent = fast_client(nothing, nothing, nothing)
    with pytest.raises(EngineError, match="no audio frames"):
        client.synthesize("Hi.", REF, 0)
    client, sent = fast_client(*[{"x-finish-reason": "length"}] * 3)
    assert client.synthesize("Hi.", REF, 0)[0].shape[-1] == 441
    client, sent = fast_client(EngineError("HTTP 400: too long"))
    with pytest.raises(EngineError, match="too long"):
        client.synthesize("Hi.", REF, 0)
    assert len(sent) == 1


class SlowClient(FakeClient):
    """Holds every request until ``width`` are in it at once (or time is up)."""

    def __init__(self, width, slow=()):
        super().__init__()
        self.width, self.slow = width, slow
        self.inside = self.most = 0
        self.change = threading.Condition()

    def synthesize(self, text, reference, seed, params=None):
        with self.change:
            self.calls.append((text, seed, params))
            self.inside += 1
            self.most = max(self.most, self.inside)
            self.change.notify_all()
            self.change.wait_for(lambda: self.most >= self.width, timeout=3)
        if text in self.slow:
            time.sleep(0.1)
        with self.change:
            self.inside -= 1
        return torch.full((1, 1, 10), float(text.split()[-1])), self.sample_rate


def test_a_parallel_server_is_kept_full_and_the_chunks_still_come_in_order():
    client = SlowClient(4, slow=("line 0", "line 5"))
    gen = RemoteAudioGenerator(client, parallel=4)
    _id, stream = gen.generate_long_audio([f"line {i}" for i in range(12)], REF, rng_seed=1)
    assert [int(audio[0, 0, 0]) for audio in stream] == list(range(12))
    assert client.most == 4                         # full, and never more than it takes
    assert sorted(seed for _t, seed, _p in client.calls) == [1 + 1000 * i for i in range(12)]
    assert not gen.is_generating


def test_only_the_chunks_asked_for_are_made():
    client = SlowClient(1)
    _id, stream = RemoteAudioGenerator(client, parallel=8).generate_long_audio(
        [f"line {i}" for i in range(12)], REF, start_index=3, end_index=4
    )
    assert [int(audio[0, 0, 0]) for audio in stream] == [3]
    assert [text for text, _s, _p in client.calls] == ["line 3"]


def test_stopping_a_parallel_run_starts_nothing_new():
    client = SlowClient(2)
    gen = RemoteAudioGenerator(client, parallel=2)
    gen_id, stream = gen.generate_long_audio([f"line {i}" for i in range(50)], REF)
    next(stream)
    gen.request_stop(gen_id)
    assert len(list(stream)) <= 3                   # at most what was already done
    time.sleep(0.05)
    assert len(client.calls) <= 5 and not gen.is_generating


def test_an_error_in_a_parallel_run_comes_after_the_chunks_before_it():
    class Failing(FakeClient):
        def synthesize(self, text, *_args):
            if text == "2":
                raise EngineError("engine exploded")
            time.sleep(0.02)
            return torch.zeros(1, 1, 10), 24000

    _id, stream = RemoteAudioGenerator(Failing(), parallel=4).generate_long_audio(list("0123456"), REF)
    next(stream), next(stream)
    with pytest.raises(EngineError, match="exploded"):
        next(stream)


def test_best_of_n_in_parallel_reports_each_chunk_as_it_is_handed_over():
    class LastTake:
        busy = False

        def select(self, candidates, text, speaker_audio):
            assert not self.busy                    # the models take one judge at a time
            self.busy = True
            time.sleep(0.01)
            self.busy = False
            assert [c.seed for c in candidates] == sorted(c.seed for c in candidates)
            return FakeSelection(len(candidates) - 1, True)

    reports = []
    client = SlowClient(6)
    _id, stream = RemoteAudioGenerator(client, parallel=6).generate_long_audio(
        [f"line {i}" for i in range(5)], REF, num_candidates=3, selector=LastTake(),
        on_selection=lambda index, payload: reports.append(index),
    )
    for expected, audio in enumerate(stream):
        assert int(audio[0, 0, 0]) == expected and reports == list(range(expected + 1))
    assert len(client.calls) == 15 and client.most == 6


def test_the_message_is_taken_out_of_an_openai_error(monkeypatch):
    import urllib.error

    def refuse(request, timeout):
        body = io.BytesIO(b'{"error": {"message": "seed is not supported", "code": null}}')
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, body)

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    with pytest.raises(EngineError, match=r"\(HTTP 400\): seed is not supported$"):
        FastDramaClient("http://x").synthesize("Hi.", REF, 0)
