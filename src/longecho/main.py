"""FastAPI application: startup, shutdown and the web page itself."""
import asyncio
import logging
import os
import signal
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from longecho._vendor.echo_tts import (
    load_fish_ae_from_hf,
    load_model_from_hf,
    load_pca_state_from_hf,
)
from .audio_generator import AudioGenerator
from .book_store import BookStore
from .chapter_queue import ChapterQueue
from .characters import Characters
from .clip_finder import ClipFinder, SearchStore
from .dependencies import get_voice_manager
from .engines import build_engines
from .file_watcher import FileWatcher
from .job_manager import STATUS_COMPLETE, STATUS_RUNNING, STATUS_STOPPED, JobManager
from .model_store import ModelStore
from .notifications import Notifier
from .routes import (
    audition,
    books,
    characters,
    clip_finder,
    engines,
    generate,
    jobs,
    llm,
    notifications,
    openai_api,
    text,
    voices,
)
from .settings import Settings
from .stay_awake import StayAwake
from .storyteller_export import Exporter
from .voice_event_broadcaster import VoiceEventBroadcaster
from .voice_manager import VoiceManager
from .voice_transcripts import TranscriptStore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
# Hugging Face's HTTP client logs every request at INFO, which buries the
# useful lines the first time a model loads.
for _noisy in ("httpx", "httpx2", "httpcore", "httpcore2"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


class _QuietStatusPolls(logging.Filter):
    """Keep routine status polls out of the access log."""

    _POLLS = ('"GET /engines ', '"GET /queue ', '"GET /clip-finder')

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(poll in message for poll in self._POLLS)


logging.getLogger("uvicorn.access").addFilter(_QuietStatusPolls())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and voices on startup, cleanup on shutdown"""
    # Startup
    logger.info("Loading Echo models...")
    model = load_model_from_hf()
    fish_ae = load_fish_ae_from_hf()
    pca_state = load_pca_state_from_hf()
    logger.info("Models loaded successfully")

    # Initialize voice manager and load voices
    logger.info("Loading voices...")
    app.state.voice_manager = VoiceManager(fish_ae, pca_state)
    app.state.voice_manager.load_voices()
    logger.info(f"Loaded {len(app.state.voice_manager.get_voice_names())} voices")

    # Initialize audio generator
    app.state.audio_generator = AudioGenerator(model, fish_ae, pca_state)
    logger.info("Audio generator initialized")
    # Kept so Echo can be moved off the GPU and back (see engine_setup.set_echo_loaded).
    app.state.echo_model = model
    app.state.echo_device = getattr(app.state.audio_generator, "device", "cuda")
    app.state.echo_loaded = True

    # Initialize voice event broadcaster
    app.state.voice_broadcaster = VoiceEventBroadcaster()
    logger.info("Voice event broadcaster initialized")

    # Generation jobs are written to disk as they are produced, so a closed tab
    # or a crash no longer destroys hours of GPU work.
    app.state.job_manager = JobManager(root=Path(os.environ.get("CANDYECHO_JOBS_DIR", "jobs")))
    # Optional engines (Drama 3) run in their own servers; nothing is
    # loaded or downloaded here, only the bookkeeping is set up.
    app.state.settings = Settings(os.environ.get("CANDYECHO_SETTINGS", "candyecho-settings.json"))
    app.state.notifier = Notifier(app.state.settings)
    app.state.awake = StayAwake()
    app.state.model_store = ModelStore(
        Path(os.environ.get("CANDYECHO_MODELS_DIR", "models")),
        dirs=app.state.settings.model_dirs,
    )
    app.state.engines = build_engines(
        app.state.model_store,
        log_dir=Path(os.environ.get("CANDYECHO_LOGS_DIR", "logs")),
        chosen_servers=app.state.settings.engine_servers,
    )
    app.state.transcripts = TranscriptStore(Path("voice_library"))
    app.state.characters = Characters(
        os.environ.get("CANDYECHO_CHARACTERS", "voice_library/characters.json")
    )

    # Engines the user asked to have ready: launched now, in the background, so
    # their model is loading while Echo's voices and the page come up.
    for key in app.state.settings.autostart:
        engine = app.state.engines.get(key)
        if engine is None:
            continue
        if not app.state.model_store.is_ready(engine.model_key):
            logger.info(f"{engine.label} is set to start with CandyEcho but is not downloaded yet")
            continue
        logger.info(f"Starting {engine.label} (set to start with CandyEcho)")
        try:
            engine.server.start()
        except Exception as e:
            logger.error(f"Could not start {engine.label}: {e}")

    saved_jobs = app.state.job_manager.list_jobs(limit=None)
    for job in saved_jobs:
        # Nothing can be running yet, so this was cut off by a crash or shutdown.
        if job.status == STATUS_RUNNING:
            app.state.job_manager.finish(job, STATUS_COMPLETE if job.complete else STATUS_STOPPED)
    unfinished = [j for j in saved_jobs if not j.complete]
    if unfinished:
        logger.info(f"{len(unfinished)} unfinished job(s) available to resume")

    books_dir = Path(os.environ.get("CANDYECHO_BOOKS_DIR", "books"))
    app.state.books = BookStore(books_dir, app.state.job_manager)
    app.state.chapter_queue = ChapterQueue(app.state, app.state.books, books_dir / "queue.json")
    app.state.chapter_queue.start()
    app.state.exporter = Exporter(app.state.books, app.state.job_manager, app.state.awake)

    clips_dir = Path(os.environ.get("CANDYECHO_CLIPS_DIR", "clip_finder"))
    app.state.clip_finder = ClipFinder(app.state, SearchStore(clips_dir))

    # Create callback for new voice files
    async def on_new_voice_file(wav_path: Path):
        if not wav_path.exists():
            logger.warning(f"Voice file '{wav_path}' was deleted before processing")
            return

        voice_name = wav_path.stem
        logger.info(f"New voice file detected: {voice_name}")

        # Broadcast processing event
        app.state.voice_broadcaster.broadcast({
            "type": "processing",
            "voice": voice_name,
        })

        try:
            # Process the voice (runs in thread pool to avoid blocking)
            result = await asyncio.to_thread(
                app.state.voice_manager.add_voice, wav_path
            )

            if result is not None:
                # Broadcast ready event
                app.state.voice_broadcaster.broadcast({
                    "type": "ready",
                    "voice": voice_name,
                })
                logger.info(f"Voice '{voice_name}' ready")
            else:
                logger.info(f"Voice '{voice_name}' was already loaded")
        except Exception as e:
            logger.error(f"Failed to process voice '{voice_name}': {e}")
            app.state.voice_broadcaster.broadcast({
                "type": "error",
                "voice": voice_name,
                "reason": str(e),
            })

    # Create callback for deleted voice files
    async def on_deleted_voice_file(wav_path: Path):
        voice_name = wav_path.stem
        logger.info(f"Voice file deleted: {voice_name}")

        # Remove from loaded voices
        removed = app.state.voice_manager.remove_voice(voice_name)

        if removed:
            # Broadcast removed event
            app.state.voice_broadcaster.broadcast({
                "type": "removed",
                "voice": voice_name,
            })

    # Start file watcher
    app.state.file_watcher = FileWatcher(
        watch_dir=Path("voice_library"),
        on_new_wav=on_new_voice_file,
        on_deleted_wav=on_deleted_voice_file,
    )
    app.state.file_watcher.start(asyncio.get_running_loop())
    logger.info("File watcher started")

    # Set up Ctrl+C handler to stop generation gracefully
    original_sigint_handler = signal.getsignal(signal.SIGINT)
    loop = asyncio.get_running_loop()

    def handle_sigint(signum, frame):
        remote = [e.generator for e in app.state.engines.values()]
        queue = app.state.chapter_queue
        if queue.busy:
            # Otherwise it would simply pick the chapter up again.
            logger.info("Ctrl+C received - pausing the chapter queue")
            loop.call_soon_threadsafe(queue.pause)
        elif app.state.audio_generator.is_generating or any(g.is_generating for g in remote):
            logger.info("Ctrl+C received - requesting generation stop")
            app.state.audio_generator.request_stop()
            for generator in remote:
                generator.request_stop()
        else:
            logger.info("Ctrl+C received - shutting down")
            # Call the original handler to exit normally
            if callable(original_sigint_handler):
                original_sigint_handler(signum, frame)
            else:
                raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGINT, handle_sigint)
        logger.info("Ctrl+C handler installed")
    except ValueError:
        # Signal handlers can only be set in the main thread
        logger.debug("Skipping signal handler (not in main thread)")

    yield

    # Shutdown (cleanup if needed)
    logger.info("Shutting down...")

    # First, while its engine is still there to stop cleanly.
    await app.state.chapter_queue.close()
    await app.state.exporter.close()
    await app.state.clip_finder.close()

    # Stop file watcher
    if hasattr(app.state, 'file_watcher'):
        app.state.file_watcher.stop()

    # The tag enhancer's llama.cpp server is a child of this process too.
    enhancer_server = getattr(app.state, "enhancer_server", None)
    if enhancer_server is not None:
        try:
            enhancer_server.stop()
        except Exception as e:
            logger.warning(f"Could not stop the tag enhancer server: {e}")

    # Shut down engine servers this session launched, so their VRAM is freed.
    for engine in getattr(app.state, "engines", {}).values():
        try:
            engine.server.stop()
        except Exception as e:
            logger.warning(f"Could not stop the {engine.label} server: {e}")


# Browsers may keep a file, but must ask whether it changed. Without this they guess,
# and after an update mix the new page with old scripts and styles.
ASK_FIRST = {"Cache-Control": "no-cache"}


class PageFiles(StaticFiles):
    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(ASK_FIRST)
        return response


app = FastAPI(title="CandyEcho", lifespan=lifespan)
app.mount("/static", PageFiles(directory="static"), name="static")
for module in (
    voices, characters, text, engines, audition, clip_finder, generate, jobs, books, llm, notifications,
    openai_api,
):
    app.include_router(module.router)


@app.get("/")
async def root():
    """Serve the main page"""
    return FileResponse("static/index.html", headers=ASK_FIRST)


@app.get("/favicon.ico")
async def favicon():
    """Return 204 No Content for favicon requests"""
    return Response(status_code=204)


@app.get("/health")
async def health(voice_manager: VoiceManager = Depends(get_voice_manager)):
    """Health check endpoint"""
    return {
        "status": "ok",
        "voices_loaded": len(voice_manager.get_voice_names())
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("longecho.main:app", host="127.0.0.1", port=8100, reload=True)
