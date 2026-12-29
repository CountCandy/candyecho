"""FastAPI dependencies: shared objects created at startup."""
from fastapi import Request

from .audio_generator import AudioGenerator
from .book_store import BookStore
from .chapter_queue import ChapterQueue
from .characters import Characters
from .clip_finder import ClipFinder
from .job_manager import JobManager
from .storyteller_export import Exporter
from .voice_event_broadcaster import VoiceEventBroadcaster
from .voice_manager import VoiceManager


def get_voice_manager(request: Request) -> VoiceManager:
    return request.app.state.voice_manager


def get_characters(request: Request) -> Characters:
    return request.app.state.characters


def get_audio_generator(request: Request) -> AudioGenerator:
    return request.app.state.audio_generator


def get_voice_broadcaster(request: Request) -> VoiceEventBroadcaster:
    return request.app.state.voice_broadcaster


def get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def get_books(request: Request) -> BookStore:
    return request.app.state.books


def get_queue(request: Request) -> ChapterQueue:
    return request.app.state.chapter_queue


def get_exporter(request: Request) -> Exporter:
    return request.app.state.exporter


def get_clip_finder(request: Request) -> ClipFinder:
    return request.app.state.clip_finder
