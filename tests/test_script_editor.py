"""A connected language model editing scripts, against a small real HTTP server."""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from longecho.script_editor import (
    Connection,
    LLMError,
    clean_reply,
    compare,
    edit_script,
    list_models,
    normalize_url,
    split_parts,
)

from .test_books import echo, http, wait_until  # noqa: F401 - fixtures

PASSAGE = re.compile(r"<passage>\n(.*)\n</passage>", re.DOTALL)


class FakeLLM:
    """An OpenAI-compatible server whose answers are ``self.answer(passage, request)``."""

    def __init__(self):
        self.requests, self.keys = [], []
        self.answer = lambda passage, request: passage.replace("cat", "dog")
        self.stream, self.finish, self.refuse, self.pause = True, "stop", None, 0.0
        self.hung_up = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, data, kind="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.keys.append(self.headers.get("Authorization"))
                if self.path == "/v1/models":
                    self._send(200, b'{"data": [{"id": "small"}, {"id": "large"}]}')
                else:
                    self._send(200, b"<html>hello</html>", "text/html")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                fake.keys.append(self.headers.get("Authorization"))
                if fake.refuse and (refusal := fake.refuse(body)):
                    return self._send(refusal[0], json.dumps({"error": {"message": refusal[1]}}).encode())
                asked = body["messages"][-1]["content"]
                reply = fake.answer(PASSAGE.search(asked)[1], asked)
                if not fake.stream:
                    return self._send(200, json.dumps(
                        {"choices": [{"message": {"content": reply}, "finish_reason": fake.finish}]}).encode())
                self._send(200, b"", "text/event-stream")
                try:
                    for i in range(0, len(reply), 20):
                        chunk = {"choices": [{"delta": {"content": reply[i:i + 20]}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(fake.pause)
                    last = {"choices": [{"delta": {}, "finish_reason": fake.finish}]}
                    self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
                except OSError:
                    fake.hung_up.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"


@pytest.fixture
def llm():
    fake = FakeLLM()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def edit(llm, text, instruction="Make it a dog", part_chars=6000, **extra):
    return list(edit_script(Connection(llm.url, "small", part_chars=part_chars), text, instruction, **extra))


# --- without a server ------------------------------------------------------

@pytest.mark.parametrize("address,url", [
    ("localhost:1234", "http://localhost:1234/v1"),
    (" http://localhost:11434/ ", "http://localhost:11434/v1"),
    ("http://localhost:1234/v1/chat/completions", "http://localhost:1234/v1"),
    ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1"),
])
def test_addresses_people_paste(address, url):
    assert normalize_url(address) == url


@pytest.mark.parametrize("address", ["file:///etc/passwd", "http://", "http://me:secret@host/v1", "http://host:abc"])
def test_addresses_that_are_refused(address):
    with pytest.raises(ValueError):
        normalize_url(address)


def test_parts_are_whole_paragraphs_and_lose_nothing():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 30 + "end." for i in range(20))
    parts = split_parts(text, 500)
    assert "".join(p + s for p, s in parts) == text
    assert len(parts) > 5 and all(len(p) <= 500 for p, _ in parts)


@pytest.mark.parametrize("reply", [
    "The text.", "<think>hm</think>\nThe text.", "```text\nThe text.\n```", "<passage>\nThe text.\n</passage>",
    "Sure! Here it is:\n<passage>The text.</passage>\nAnything else?",
])
def test_wrapping_is_taken_off(reply):
    assert clean_reply(reply) == "The text."


@pytest.mark.parametrize("old,new", [
    ("One cat sat.\n\nTwo cats ran.", "One dog sat.\n\nTwo cats ran."),
    ("One.\n\nTwo.\n\nThree.", "One.\n\nThree.\n\nFour, which is new."),
    ("Same.", "Same."),
    ("Something else entirely here.", "Nothing in common with that, really!"),
    ("  Indented\n\n\nand spaced.", "Indented\nand spaced  oddly."),
])
def test_a_comparison_spells_out_both_texts(old, new):
    changes = compare(old, new)
    assert "".join(t for k, t in changes if k != "new") == old
    assert "".join(t for k, t in changes if k != "gone") == new


def test_a_small_change_is_shown_small():
    assert compare("The cat sat down.", "The dog sat down.") == [
        ["same", "The "], ["gone", "cat"], ["new", "dog"], ["same", " sat down."],
    ]


# --- editing ---------------------------------------------------------------

@pytest.mark.parametrize("stream", [True, False])
def test_an_edit(llm, stream):
    llm.stream = stream
    events = edit(llm, "\n[softly] The cat sat.\n\nThe cat ran.\n", title="Night 1")
    done = events[-1]
    assert done["text"] == "\n[softly] The dog sat.\n\nThe dog ran.\n"       # the edges are kept
    assert done["warning"] is None
    asked = llm.requests[0]["messages"][-1]["content"]
    assert "Make it a dog" in asked and "Night 1" in asked and "passage 1 of" not in asked


def test_a_long_chapter_goes_in_parts_with_the_text_before_each(llm):
    text = "\n\n".join(f"The cat in paragraph {i} " + "walked on " * 20 + "home." for i in range(12))
    events = edit(llm, text, part_chars=1000)
    assert events[-1]["text"] == text.replace("cat", "dog")
    progress = [e["progress"] for e in events[:-1]]
    assert len(llm.requests) >= 3 and progress == sorted(progress) and events[0]["parts"] == len(llm.requests)
    second = llm.requests[1]["messages"][-1]["content"]
    assert "passage 2 of" in second and "The dog in paragraph" in second.split("</before>")[0]


def test_untouched_parts_stay_exactly_as_they_were(llm):
    llm.answer = lambda passage, request: "NO_CHANGE."
    done = edit(llm, "Odd  spacing,\n\n\nkept.")[-1]
    assert done["text"] == "Odd  spacing,\n\n\nkept."
    assert [kind for kind, _ in done["changes"]] == ["same"]


def test_a_shrunken_result_comes_with_a_warning(llm):
    llm.answer = lambda passage, request: "It was about a cat."
    assert "much shorter" in edit(llm, "The cat sat on the mat. " * 20)[-1]["warning"]


def test_a_cut_off_reply_is_never_passed_off_as_an_edit(llm):
    llm.finish = "length"
    with pytest.raises(LLMError, match="ran out of room"):
        edit(llm, "The cat sat.")


def test_an_empty_reply_is_an_error(llm):
    llm.answer = lambda passage, request: "<think>I wonder"
    with pytest.raises(LLMError, match="nothing"):
        edit(llm, "The cat sat.")


def test_a_model_that_takes_no_token_limit(llm):
    llm.refuse = lambda body: (400, "Unsupported parameter: 'max_tokens'") if "max_tokens" in body else None
    assert edit(llm, "The cat sat.")[-1]["text"] == "The dog sat."
    assert len(llm.requests) == 2


def test_the_servers_own_words_reach_the_user(llm):
    llm.refuse = lambda body: (404, "model 'small' not found")
    with pytest.raises(LLMError, match="model 'small' not found"):
        edit(llm, "The cat sat.")
    with pytest.raises(LLMError, match="Is it running"):
        list_models(Connection("http://127.0.0.1:9/v1"))
    with pytest.raises(LLMError, match="not like an OpenAI"):
        list_models(Connection(llm.url + "/elsewhere"))


# --- through the app -------------------------------------------------------

def stream(http, **body):  # noqa: F811
    with http.stream("POST", "/llm/edit", json=body) as resp:
        assert resp.status_code == 200, resp.read()
        return [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]


def test_connecting_and_editing(http, llm):  # noqa: F811
    assert http.get("/llm").json()["url"] == ""
    assert http.post("/llm/edit", json={"text": "a", "instruction": "b"}).status_code == 409
    saved = http.put("/llm", json={"url": llm.url.removeprefix("http://"), "api_key": "sk-secret"}).json()
    assert saved["url"] == llm.url and saved["has_key"]
    assert "sk-secret" not in json.dumps(saved) + http.get("/llm").text
    assert http.get("/llm/models").json()["models"] == ["small", "large"]
    assert http.post("/llm/edit", json={"text": "a", "instruction": "b"}).status_code == 409    # no model yet
    http.put("/llm", json={"url": llm.url, "model": "small"})

    events = stream(http, text="The cat sat.", instruction="Make it a dog")
    assert events[-1]["type"] == "complete" and events[-1]["text"] == "The dog sat."
    assert set(llm.keys) == {"Bearer sk-secret"}

    llm.refuse = lambda body: (500, "out of memory")
    assert "out of memory" in stream(http, text="The cat sat.", instruction="x")[-1]["message"]
    assert http.put("/llm", json={"url": "nonsense://x"}).status_code == 400


def test_a_key_is_not_handed_to_another_server(http, llm):  # noqa: F811
    http.put("/llm", json={"url": "https://api.example.com/v1", "api_key": "sk-secret"})
    assert http.put("/llm", json={"url": "https://api.example.com/v1", "model": "x"}).json()["has_key"]
    assert not http.put("/llm", json={"url": llm.url}).json()["has_key"]
    http.get("/llm/models")
    assert llm.keys == [None]


def test_stopping_hangs_up_on_the_model(llm):
    import asyncio

    from longecho.routes.llm import _run
    from longecho.schemas import EditScriptRequest

    llm.pause = 0.01

    async def start_and_leave():
        events = _run(Connection(llm.url, "small"), EditScriptRequest(text="The cat sat. " * 900, instruction="x"))
        await anext(events)
        await anext(events)
        await events.aclose()

    asyncio.run(start_and_leave())
    wait_until(llm.hung_up.is_set)
