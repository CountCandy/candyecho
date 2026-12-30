# CandyEcho - Agent Guidelines

The product is called CandyEcho; the Python package is still `longecho`.

## Running Commands

Always use `uv run` prefix for all Python commands:
```bash
uv run python -m longecho.main      # Run server
uv run pytest                        # Run tests
uv run uvicorn longecho.main:app    # Run with uvicorn
```

Do NOT use bare `python` or `pytest` - they won't have the venv dependencies.

## Vendored Echo-TTS

Echo-TTS inference code is vendored at `src/longecho/_vendor/echo_tts/`.

**Imports:**
```python
# Correct
from longecho._vendor.echo_tts import load_model_from_hf, ae_decode

# Wrong - there is no external echo-tts package
from inference import load_model_from_hf
from echo_tts import load_model_from_hf
```

**Internal imports** within `_vendor/echo_tts/` use relative imports (`.inference`, `.model`, etc.).

## Dependencies

- PyTorch 2.11 (CUDA 13.0) installs from the `pytorch-cu130` index (`download.pytorch.org/whl/cu130`), configured in `pyproject.toml` — the CUDA wheels for Windows/Linux live only there, not on PyPI (PyPI's Windows torch is CPU-only)
- torch/torchaudio are pinned to the 2.11 line (torchaudio's final release is 2.11.0); torchcodec tracks it at 0.11
- CUDA 13 requires an NVIDIA driver R580+ on the GPU host
- `torchcodec` on Windows requires FFmpeg shared libraries in PATH (system dependency)
- Run `uv sync` to install/update dependencies
- **After any change to dependencies in `pyproject.toml`, run `uv lock` and
  commit `uv.lock`.** CI installs with `uv sync --locked` and fails if the
  lockfile is stale; that is what kept CI red from August to November 2026.
  `uv lock` needs to reach `download.pytorch.org`.
- `httpx` is in the `dev` extra because FastAPI's `TestClient` needs it and
  nothing else pulls it in any more (huggingface-hub moved to `httpx2`).

## Licensing

- Code: MIT (most files) and Apache-2.0 (autoencoder.py)
- Model weights: CC-BY-NC-SA-4.0 (non-commercial only)
- Generated audio inherits CC-BY-NC-SA-4.0 license
- Optional engines are not bundled; their weights carry their own licences
  (Drama 3: Fish Audio Community License)

## Project Structure

```
src/longecho/
├── main.py                     # App startup (lifespan), web page, router wiring
├── routes/                     # HTTP endpoints: voices, text, engines, audition,
│                               #   characters, clip_finder, generate, jobs, books, llm, notifications,
│                               #   openai_api
├── dependencies.py             # FastAPI dependencies (objects on app.state)
├── schemas.py                  # Request bodies, MAX_TEXT_CHARS
├── sse.py                      # Server-sent event formatting
├── files.py                    # Atomic saves that survive Windows file locks (stdlib only)
├── generation.py               # generate_text, continue_job, run_job: text -> audio on disk (no HTTP)
├── clip_analysis.py            # Cutting recordings into clips, measuring them (numpy only)
├── clip_finder.py              # Background search for the clips that clone best
├── chapters.py                 # Splitting plain text into chapters, one file per chapter (stdlib only)
├── voice_sets.py               # Named voices (a voice + extra clips) to give to chapters (stdlib only)
├── book_store.py               # Books and chapter scripts on disk (stdlib only)
├── chapter_queue.py            # Background worker that narrates chapters
├── quality_pass.py             # Going over a finished job: find weak chunks, improve them
├── script_editor.py            # A connected LLM edits a script on request (stdlib only)
├── stay_awake.py               # Keeps Windows awake while there is work (stdlib only)
├── notifications.py            # Desktop and ntfy messages when a run is over (stdlib only)
├── storyteller_export.py       # EPUB + M4B for Storyteller, built in the background
├── engine_setup.py             # setup_run: engine, voice and checks ready for a job (no HTTP)
├── audio_generator.py          # Echo chunk generation with context
├── audio_output.py             # Loudness, noise cleanup, encoding, joining chunks
├── job_manager.py              # Saved batches on disk (stdlib only), ETA
├── subtitles.py                # SRT / VTT (stdlib only)
├── take_verification.py        # Best-of-N and speaker model configuration and loading
├── transcript_verifier.py      # Best-of-N scoring
├── voice_match.py              # Rating output against the voice sample
├── characters.py               # Which character each clip belongs to (stdlib only)
├── voice_manager.py            # Voice preprocessing & caching
├── file_watcher.py             # voice_library/ auto-detection
├── voice_event_broadcaster.py  # SSE voice events
├── text_extractor.py           # .txt / .epub import, EPUB chapters (stdlib only)
├── text_cleaner.py             # Textbook cleaning (page furniture, reflow)
├── text_normalizer.py          # Currency, abbreviations, etc.
├── text_segmenter.py           # Text chunking logic
├── engines.py                  # Registry of the optional engines (Drama 3)
├── engine_servers.py           # Launch/stop/health of their servers (stdlib only)
├── remote_engines.py           # HTTP clients + RemoteAudioGenerator
├── model_store.py              # Weight downloads, manifest, status (stdlib only)
├── settings.py                 # Autostart + weight-folder preferences (stdlib only)
├── voice_transcripts.py        # Reference clips + transcripts (stdlib only)
├── drama_markup.py             # Drama 3 tags (stdlib only)
├── tag_enhancer.py             # LLM that writes Drama 3 tags
├── enhancer_service.py         # Which backend runs the enhancer; load/unload
├── llama_runtime.py            # llama.cpp server for the enhancer's GGUF (stdlib only)
└── _vendor/echo_tts/           # Vendored inference code (don't modify unless necessary)

static/js/                      # Plain scripts sharing one global scope, no build step.
                                # index.html loads core.js first and main.js last.
static/style.css, icons.css     # The look: themes as variables, icons as CSS masks
static/fonts/                   # Bundled fonts and their licences
```

## The Page

- **Tabs hold the work, the side column holds the settings** every tab uses (engine,
  voice, sound). `showTab(name)` switches and fires `candy:tab`.
- **Colours only through the variables** at the top of `style.css`, defined for every
  theme. Text needs a contrast of at least 4.5 on every surface in each.
- **Icons are `data-icon` names from `icons.css`**, set with `setIcon` in scripts.
  No emoji: Windows draws several as dark smudges.
- **Nothing on the page loads from the internet**, fonts included.

## Optional Engines

Drama 3 runs in its own server (inside WSL on Windows) because it pins a
different torch/transformers than Echo. Rules that follow from that:

- **Never add an engine's dependencies to `pyproject.toml`.** The engine lives
  in `~/candyecho-engines`, set up by `scripts/setup_engines.sh`.
- **HTTP to the engines uses `urllib`**, for the same reason: no new dependency.
- **Echo stays the default and untouched.** `engine` defaults to `"echo"` in
  every request model, and `AudioGenerator` is not modified. Remote engines go
  through `RemoteAudioGenerator`, which mirrors its interface but takes a
  `VoiceReference` (clip + transcript) instead of speaker latents.
- **`generate_text` and `continue_job` are the ways to run a job**, for the page
  and for the chapter queue alike. They yield dict events; only `routes/` turns
  those into SSE.
- **Drama 3 has two servers and is one engine.** `Engine.use_server` swaps Fish's own
  (one request at a time) for SGLang-Omni (`drama3-fast`, eight). Read
  `engine.server`, `engine.params` and `generator.parallel` when needed; do not keep
  copies. The fast one refuses `seed`, so never rely on a take being reproducible.
- **Only `RemoteAudioGenerator` talks to a server**, and its `_slots` limit how much is
  asked at once. Chunks may be made out of order but are yielded in order, and
  whoever wants one chunk must pass `end_index`. The judges (Whisper, WavLM) stay on
  one thread at a time.
- **Sample rate is per engine.** Pass it through; do not hard-code 44100 in
  new code.
- **Engine markup must be hidden from the text pipeline.** The cleaner and
  normalizer spell `<soft>` out as words. `prepare_chunks` in `generation.py`
  wraps the pipeline with `protect_markup` for engines that have script tags;
  route any new entry point through it rather than calling the stages directly.
- **Chunk size is per engine** (`Engine.chunk_limits`). Echo's 220-character
  limit comes from its 30-second cap and does not apply to the others, except
  with best-of-N on, where takes must fit the verifier's 30-second window.
- **A server that answers its health check is "ready"**, however it was
  started. Do not track readiness any other way.
- **A model is "downloaded" only if `models/<key>/candyecho-model.json` exists,
  was written for the model the key currently means, and every file in it is
  present at the recorded size.**
- **The tag enhancer is a GGUF run by llama.cpp's server**, a child process
  like Drama 3's (`llama_runtime.py`, `ManagedLlamaLLM`). Do not add
  `llama-cpp-python` or a quantisation library to `pyproject.toml`. Reasoning
  stays off, and every reply is still validated word for word, including when
  the user supplies tagging notes.
- Tests fake the engine servers and Hugging Face; none need a GPU or network:

```bash
uv run pytest tests/test_model_store.py tests/test_engine_servers.py tests/test_remote_engines.py tests/test_engines_api.py tests/test_tag_enhancer.py tests/test_llama_runtime.py
```

## Books and the Queue

- **A chapter's audio is a saved job**, linked by `Chapter.job_id`. Do not store
  audio or progress in the book; `chapter_state` derives it from the job.
- **`Chapter.voice` is a choice, not a copy**: empty (the page's voice), a voice's name,
  or `set:<id>`. `BookStore.speaker_for` resolves it when a chapter starts, and
  `state_of` calls finished audio `changed` when it is in another voice. Anything that
  renames a voice must go through `BookStore.rename_voice` and the queue's.
- **Only one writer per job.** `run_job` and the chunk redo hold
  `JobManager.claim`; anything else that writes chunks must too.
- **`ChapterQueue` lives on the event loop** and has no locks. Call it from async
  code, never from a worker thread.
- **The quality pass never makes a chunk worse.** A new take replaces the old one
  only if `_better` says so. `JobChunk.review` is what it decided (None: not looked
  at, or redone since) and `Job.review` that it finished, which is what makes it
  resumable. If the pass itself fails, the chapter still counts as narrated.
- **Raise `SetupError` for what only the user can fix**, and `EngineError` for what
  may pass: the queue retries everything except `SetupError`.
- **Long work holds `app.state.awake.because(...)`**, on the event loop only: Windows
  ties the request to the thread that made it.
- **Nothing is sent off the PC unless the user entered an address** (ntfy, or the LLM
  that edits scripts). `Notifier.send` blocks and never raises; call it on a worker thread.
- **The LLM never changes a script by itself.** `edit_script` returns a proposal and
  its changes; the page saves only what the user keeps. A cut-off reply is an error,
  never an edit. Its API key is never sent to the page, or to a server other than the
  one it was entered for. (The tag enhancer is separate, and has its own model.)
- **Whisper hears 30 seconds.** `WhisperTranscriber` cuts longer audio at pauses;
  do not feed the model directly.
- **Storyteller syncs by listening**, matching audio to the EPUB's text; it has no
  transcript import. The EPUB must therefore hold what was spoken, minus directions,
  in the author's own spelling (`reading_text`), and narrated chapters need an
  `epub:type` it includes. Its engine is the npm package `estie`, which can check an
  export for real.
- **Echo stops the running generation when a new one starts.** The queue relies on
  that: it waits for Echo to be idle, then continues the interrupted chapter.

## Clip Finder

- **Clips are judged by the engine's output**, not by how nice the recording is.
  Recording quality only decides which clips are worth auditioning.
- **The user's ear decides.** The page must not show scores, or anything else that
  gives an option away, before a choice is made.
- **Library clips are copied into the search, never changed.** `Search.library_voice`
  says whether a clip is one of them as it stands; those are saved as a voice set.
- Every trial uses the same lines and seeds, so that only the clips differ.
- Its steps run on a worker thread and are resumable: save after each one, call
  `_report` often (it is also what notices a stop).

## Text Pipeline

Order matters — each stage assumes the previous one ran:

```
extract → clean → normalize → segment → generate
```

`text_cleaner` must run before `text_segmenter`, because the segmenter turns a
single newline into a comma and a blank line into a period. Page furniture left
in place is therefore *spoken*, and a sentence split across a page break is
severed permanently. `text_normalizer` must keep line breaks, or those pauses
never happen. `text_cleaner` and `text_normalizer` are stdlib-only and
import no torch, so they can be tested without the CUDA stack:

```bash
uv run pytest tests/test_text_cleaner.py tests/test_text_normalizer.py tests/test_text_segmenter.py
```

## Saving Files

Save through `files.write_atomic` and read shared files with `files.read_text`.
Windows refuses to replace a file that is open elsewhere, even for a moment, and
the page polls progress files while they are being written.

## Testing

- Tests are in `tests/` directory
- Use `uv run pytest -v` for verbose output
- Tests mock the heavy ML components - they don't require GPU
- Patch names where they are used, e.g. `longecho.generation.segment_text`

## Voice Library

- Voice `.wav` files go in `voice_library/`
- Voices can be added at runtime: upload a `.wav` via the web UI (`POST /voices`) or drop one into `voice_library/` (directory watcher)
- A clip's name is its identity everywhere (sets, books, jobs), so names are unique across characters. Characters are labels in `voice_library/characters.json`, not folders: never move the `.wav` files to sort them
- Preprocessed voices are cached as `.pkl` files
- Cache invalidates automatically if `.wav` file changes
