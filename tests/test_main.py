"""
Test FastAPI app initialization and lifespan context manager.

This test verifies that the lifespan context manager properly initializes
the application on startup without using the deprecated @app.on_event decorator.
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch


@pytest.fixture
def mock_dependencies(tmp_path, monkeypatch):
    """Mock all heavy dependencies for faster testing"""
    # Never write batches into the checkout.
    monkeypatch.setenv("CANDYECHO_JOBS_DIR", str(tmp_path / "jobs"))

    mock_model = Mock()
    mock_fish_ae = Mock()
    mock_pca_state = Mock()

    # Mock VoiceManager
    mock_voice_manager_class = Mock()
    mock_voice_manager_instance = Mock()
    mock_voice_manager_instance.get_voice_names.return_value = ["voice1", "voice2"]
    mock_voice_manager_instance.get_voice_info.return_value = [
        {"name": "voice1", "duration_seconds": 1.5},
        {"name": "voice2", "duration_seconds": 2.0},
    ]
    mock_voice_manager_class.return_value = mock_voice_manager_instance

    # Mock AudioGenerator
    mock_audio_generator_class = Mock()
    mock_audio_generator_instance = Mock()
    mock_audio_generator_class.return_value = mock_audio_generator_instance

    with patch('longecho.main.load_model_from_hf', return_value=mock_model), \
         patch('longecho.main.load_fish_ae_from_hf', return_value=mock_fish_ae), \
         patch('longecho.main.load_pca_state_from_hf', return_value=mock_pca_state), \
         patch('longecho.main.VoiceManager', mock_voice_manager_class), \
         patch('longecho.main.AudioGenerator', mock_audio_generator_class):

        yield {
            'model': mock_model,
            'fish_ae': mock_fish_ae,
            'pca_state': mock_pca_state,
            'voice_manager': mock_voice_manager_instance,
            'audio_generator': mock_audio_generator_instance,
        }


def test_lifespan_initializes_app(mock_dependencies):
    """
    Test that the lifespan context manager properly initializes the app.

    This verifies:
    1. Models are loaded on startup
    2. VoiceManager is initialized
    3. AudioGenerator is initialized
    4. Health endpoint returns correct status
    """
    from longecho.main import app

    with TestClient(app) as client:
        # Test health endpoint to verify app started successfully
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "ok"
        assert data["voices_loaded"] == 2  # Should match mock_voice_manager.get_voice_names


def test_voices_endpoint(mock_dependencies):
    """Test that the voices endpoint returns available voices"""
    from longecho.main import app

    with TestClient(app) as client:
        response = client.get("/voices")
        assert response.status_code == 200

        data = response.json()
        assert "voices" in data
        assert [v["name"] for v in data["voices"]] == ["voice1", "voice2"]
        assert data["voices"][0]["duration_seconds"] == 1.5


def test_root_endpoint(mock_dependencies):
    """Test that root endpoint returns the main page"""
    from longecho.main import app

    with TestClient(app) as client:
        # This will fail if static/index.html doesn't exist,
        # but we're mainly testing that the endpoint is registered
        response = client.get("/")
        # We expect either 200 (if file exists) or 404 (if file doesn't exist)
        # Both are valid - we're just testing the app initialized
        assert response.status_code in [200, 404]


@pytest.mark.parametrize("path", ["/", "/static/style.css", "/static/js/core.js"])
def test_an_updated_page_is_not_hidden_by_the_browsers_cache(mock_dependencies, path):
    from longecho.main import app

    with TestClient(app) as client:
        first = client.get(path)
        assert first.headers["cache-control"] == "no-cache"
        again = client.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert again.headers["cache-control"] == "no-cache"


def test_generate_validation_empty_text(mock_dependencies):
    """Test that generate endpoint rejects empty text"""
    from longecho.main import app

    with TestClient(app) as client:
        response = client.post("/generate", json={"text": "", "voice": "voice1"})
        assert response.status_code == 422  # Unprocessable Entity

        # Check that the error message mentions text validation
        data = response.json()
        assert "detail" in data


def test_generate_validation_text_too_long(mock_dependencies):
    """Test that generate endpoint rejects text longer than max_length"""
    from longecho.main import app
    from longecho.schemas import MAX_TEXT_CHARS

    with TestClient(app) as client:
        long_text = "a" * (MAX_TEXT_CHARS + 1)
        response = client.post("/generate", json={"text": long_text, "voice": "voice1"})
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data


def test_generate_validation_empty_voice(mock_dependencies):
    """Test that generate endpoint rejects empty voice"""
    from longecho.main import app

    with TestClient(app) as client:
        response = client.post("/generate", json={"text": "Hello world", "voice": ""})
        assert response.status_code == 422  # Unprocessable Entity

        # Check that the error message mentions voice validation
        data = response.json()
        assert "detail" in data


def test_generate_validation_valid_inputs(mock_dependencies):
    """Test that generate endpoint accepts valid inputs"""
    from longecho.main import app
    import torch

    # Mock the voice manager to return valid voice data
    mock_voice_manager = mock_dependencies['voice_manager']
    mock_voice_manager.get_voice_names.return_value = ["voice1"]
    mock_voice_manager.get_voice.return_value = (
        torch.randn(1, 10, 256),  # speaker_latent
        torch.ones(1, 10)         # speaker_mask
    )

    # Mock the audio generator to yield a single audio chunk
    mock_audio_generator = mock_dependencies['audio_generator']
    mock_audio_tensor = torch.randn(1, 1, 44100)  # 1 second of audio
    mock_audio_generator.generate_long_audio.return_value = iter([mock_audio_tensor])

    # Mock segment_text to return a single chunk
    with patch('longecho.generation.segment_text', return_value=["Hello world"]):
        with TestClient(app) as client:
            response = client.post("/generate", json={"text": "Hello world", "voice": "voice1"})
            # SSE endpoint should return 200 for successful stream initiation
            assert response.status_code == 200
            assert response.headers["content-type"] == "text/event-stream; charset=utf-8"


def test_generate_validation_max_length_boundary(mock_dependencies):
    """Test that generate endpoint accepts text below max_length"""
    from longecho.main import app
    import torch

    # Mock the voice manager to return valid voice data
    mock_voice_manager = mock_dependencies['voice_manager']
    mock_voice_manager.get_voice_names.return_value = ["voice1"]
    mock_voice_manager.get_voice.return_value = (
        torch.randn(1, 10, 256),  # speaker_latent
        torch.ones(1, 10)         # speaker_mask
    )

    # Mock the audio generator to yield a single audio chunk
    mock_audio_generator = mock_dependencies['audio_generator']
    mock_audio_tensor = torch.randn(1, 1, 44100)
    mock_audio_generator.generate_long_audio.return_value = iter([mock_audio_tensor])

    test_text = "This is a test sentence. " * 200  # ~5000 characters

    # Mock segment_text to return a single chunk
    with patch('longecho.generation.segment_text', return_value=[test_text[:100]]):
        with TestClient(app) as client:
            response = client.post("/generate", json={"text": test_text, "voice": "voice1"})
            # Should accept text below max length
            assert response.status_code == 200


def test_stop_endpoint(mock_dependencies):
    """Test that stop endpoint calls request_stop on audio generator"""
    from longecho.main import app

    mock_audio_generator = mock_dependencies['audio_generator']

    with TestClient(app) as client:
        response = client.post("/stop")
        assert response.status_code == 200

        data = response.json()
        assert data["status"] == "stop requested"

        # Verify request_stop was called
        mock_audio_generator.request_stop.assert_called_once()


def test_generate_with_normalization_level_moderate(mock_dependencies):
    """Test that generate endpoint accepts normalization_level parameter"""
    from longecho.main import app
    import torch

    mock_voice_manager = mock_dependencies['voice_manager']
    mock_voice_manager.get_voice_names.return_value = ["voice1"]
    mock_voice_manager.get_voice.return_value = (
        torch.randn(1, 10, 256),
        torch.ones(1, 10)
    )

    mock_audio_generator = mock_dependencies['audio_generator']
    mock_audio_tensor = torch.randn(1, 1, 44100)
    mock_audio_generator.generate_long_audio.return_value = iter([mock_audio_tensor])

    with patch('longecho.generation.segment_text', return_value=["Hello world"]):
        with TestClient(app) as client:
            response = client.post("/generate", json={
                "text": "Hello world",
                "voice": "voice1",
                "normalization_level": "moderate"
            })
            assert response.status_code == 200


def test_generate_with_normalization_level_full(mock_dependencies):
    """Test that generate endpoint accepts normalization_level='full'"""
    from longecho.main import app
    import torch

    mock_voice_manager = mock_dependencies['voice_manager']
    mock_voice_manager.get_voice_names.return_value = ["voice1"]
    mock_voice_manager.get_voice.return_value = (
        torch.randn(1, 10, 256),
        torch.ones(1, 10)
    )

    mock_audio_generator = mock_dependencies['audio_generator']
    mock_audio_tensor = torch.randn(1, 1, 44100)
    mock_audio_generator.generate_long_audio.return_value = iter([mock_audio_tensor])

    with patch('longecho.generation.segment_text', return_value=["Hello world"]):
        with TestClient(app) as client:
            response = client.post("/generate", json={
                "text": "Hello world",
                "voice": "voice1",
                "normalization_level": "full"
            })
            assert response.status_code == 200


def test_generate_with_invalid_normalization_level(mock_dependencies):
    """Test that generate endpoint rejects invalid normalization_level"""
    from longecho.main import app

    with TestClient(app) as client:
        response = client.post("/generate", json={
            "text": "Hello world",
            "voice": "voice1",
            "normalization_level": "invalid"
        })
        # Should get 422 validation error
        assert response.status_code == 422


def test_generate_normalizes_text_before_segmentation(mock_dependencies):
    """Test that text is normalized before being segmented"""
    from longecho.main import app
    import torch

    mock_voice_manager = mock_dependencies['voice_manager']
    mock_voice_manager.get_voice_names.return_value = ["voice1"]
    mock_voice_manager.get_voice.return_value = (
        torch.randn(1, 10, 256),
        torch.ones(1, 10)
    )

    mock_audio_generator = mock_dependencies['audio_generator']
    mock_audio_tensor = torch.randn(1, 1, 44100)
    mock_audio_generator.generate_long_audio.return_value = iter([mock_audio_tensor])

    # Use a mock for segment_text to capture what it receives
    captured_text = []

    def capture_segment_text(text):
        captured_text.append(text)
        return [text]

    with patch('longecho.generation.segment_text', side_effect=capture_segment_text):
        with TestClient(app) as client:
            # Input with currency that should be normalized
            response = client.post("/generate", json={
                "text": "The cost is $5M.",
                "voice": "voice1",
            })
            assert response.status_code == 200

            # Verify segment_text received normalized text (without $ sign)
            assert len(captured_text) == 1
            assert "$" not in captured_text[0]
            assert "million dollars" in captured_text[0].lower() or "5M" not in captured_text[0]


def test_upload_voice_success(mock_dependencies, tmp_path):
    """Uploading a .wav saves it to the voice dir and preprocesses it."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = []
    vm.voice_dir = tmp_path
    vm.add_voice = Mock(return_value="myvoice")

    with TestClient(app) as client:
        response = client.post(
            "/voices",
            files={"file": ("myvoice.wav", b"RIFF....WAVEfakeaudio", "audio/wav")},
        )
        assert response.status_code == 200
        assert response.json() == {"status": "ready", "voice": "myvoice"}

    # File was saved into the voice dir and handed to the preprocessor
    assert (tmp_path / "myvoice.wav").exists()
    vm.add_voice.assert_called_once()
    # No leftover temp upload files
    assert not list(tmp_path.glob(".*.upload"))


def test_upload_voice_rejects_non_wav(mock_dependencies, tmp_path):
    """Non-.wav uploads are rejected with 400."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = []
    vm.voice_dir = tmp_path

    with TestClient(app) as client:
        response = client.post(
            "/voices",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert response.status_code == 400

    assert list(tmp_path.iterdir()) == []


def test_upload_voice_rejects_duplicate(mock_dependencies, tmp_path):
    """Uploading a voice whose name already exists returns 409."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["existing"]
    vm.voice_dir = tmp_path
    vm.add_voice = Mock()

    with TestClient(app) as client:
        response = client.post(
            "/voices",
            files={"file": ("existing.wav", b"RIFF....WAVE", "audio/wav")},
        )
        assert response.status_code == 409

    vm.add_voice.assert_not_called()


def test_upload_voice_sanitizes_filename(mock_dependencies, tmp_path):
    """Path components in the filename are stripped (no traversal)."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = []
    vm.voice_dir = tmp_path
    vm.add_voice = Mock(return_value="passwd")

    with TestClient(app) as client:
        response = client.post(
            "/voices",
            files={"file": ("../../etc/passwd.wav", b"RIFF....WAVE", "audio/wav")},
        )
        assert response.status_code == 200
        assert response.json()["voice"] == "passwd"

    # Written inside the voice dir, not outside it
    assert (tmp_path / "passwd.wav").exists()


def test_upload_voice_cleans_up_on_processing_failure(mock_dependencies, tmp_path):
    """If preprocessing fails, the saved .wav is removed and 400 returned."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = []
    vm.voice_dir = tmp_path
    vm.add_voice = Mock(side_effect=RuntimeError("bad audio"))

    with TestClient(app) as client:
        response = client.post(
            "/voices",
            files={"file": ("broken.wav", b"not really audio", "audio/wav")},
        )
        assert response.status_code == 400

    # The broken sample must not be left behind
    assert not (tmp_path / "broken.wav").exists()
    assert not list(tmp_path.glob(".*.upload"))


def test_voice_audio_preview(mock_dependencies, tmp_path):
    """GET /voices/{name}/audio serves the reference .wav."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    wav = tmp_path / "myvoice.wav"
    wav.write_bytes(b"RIFF....WAVEfakeaudio")
    vm.get_voice_path = Mock(return_value=wav)

    with TestClient(app) as client:
        resp = client.get("/voices/myvoice/audio")
        assert resp.status_code == 200
        assert resp.content == b"RIFF....WAVEfakeaudio"
        assert resp.headers["content-type"].startswith("audio/")


def test_voice_audio_preview_not_found(mock_dependencies):
    """Previewing an unknown voice returns 404."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_path = Mock(return_value=None)

    with TestClient(app) as client:
        assert client.get("/voices/nope/audio").status_code == 404


def test_rename_voice_success(mock_dependencies):
    """Renaming a voice calls VoiceManager.rename_voice with the sanitized name."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["old"]
    vm.rename_voice = Mock()

    with TestClient(app) as client:
        resp = client.post("/voices/old/rename", json={"new_name": "New Name"})
        assert resp.status_code == 200
        assert resp.json()["new"] == "New Name"
        vm.rename_voice.assert_called_once_with("old", "New Name")


def test_rename_voice_not_found(mock_dependencies):
    """Renaming a missing voice returns 404."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["other"]

    with TestClient(app) as client:
        resp = client.post("/voices/missing/rename", json={"new_name": "x"})
        assert resp.status_code == 404


def test_rename_voice_conflict(mock_dependencies):
    """A name collision surfaces as 409."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["old"]
    vm.rename_voice = Mock(side_effect=ValueError("Voice 'taken' already exists"))

    with TestClient(app) as client:
        resp = client.post("/voices/old/rename", json={"new_name": "taken"})
        assert resp.status_code == 409


def test_delete_voice_success(mock_dependencies):
    """Deleting a voice calls VoiceManager.delete_voice and returns 200."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["gone"]
    vm.delete_voice = Mock()

    with TestClient(app) as client:
        resp = client.delete("/voices/gone")
        assert resp.status_code == 200
        assert resp.json() == {"status": "deleted", "voice": "gone"}
        vm.delete_voice.assert_called_once_with("gone")


def test_delete_voice_not_found(mock_dependencies):
    """Deleting a missing voice returns 404 without touching the manager."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["other"]
    vm.delete_voice = Mock()

    with TestClient(app) as client:
        resp = client.delete("/voices/missing")
        assert resp.status_code == 404
        vm.delete_voice.assert_not_called()


def test_voice_manager_delete_voice_removes_files(tmp_path):
    """delete_voice drops the in-memory entry and unlinks .wav + .pkl."""
    from longecho.voice_manager import VoiceManager

    wav = tmp_path / "v.wav"
    pkl = tmp_path / "v.pkl"
    wav.write_bytes(b"RIFF....WAVE")
    pkl.write_bytes(b"cache")

    vm = VoiceManager.__new__(VoiceManager)  # skip __init__ (needs models)
    vm.voice_dir = tmp_path
    vm.voices = {"v": (None, None)}
    vm._durations = {"v": 1.0}

    vm.delete_voice("v")

    assert "v" not in vm.voices
    assert not wav.exists()
    assert not pkl.exists()

    with pytest.raises(ValueError):
        vm.delete_voice("v")  # already gone -> ValueError


def test_extract_text_from_txt(mock_dependencies):
    """POST /extract-text decodes a .txt upload to plain text."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post("/extract-text", files={"file": ("notes.txt", b"Hello candy world", "text/plain")})
        assert resp.status_code == 200
        assert resp.json()["text"] == "Hello candy world"
        assert resp.json()["chars"] == len("Hello candy world")


def test_extract_text_from_epub(mock_dependencies):
    """POST /extract-text pulls reading-order text out of a minimal .epub."""
    import io
    import zipfile
    from longecho.main import app

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" version="1.0">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        z.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><manifest>'
            '<item id="c1" href="chap1.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest><spine><itemref idref="c1"/></spine></package>',
        )
        z.writestr(
            "OEBPS/chap1.xhtml",
            "<html><body><h1>Chapter One</h1><p>Hello from the candy book.</p></body></html>",
        )

    with TestClient(app) as client:
        resp = client.post(
            "/extract-text",
            files={"file": ("book.epub", buf.getvalue(), "application/epub+zip")},
        )
        assert resp.status_code == 200
        text = resp.json()["text"]
        assert "Chapter One" in text
        assert "candy book" in text


def test_extract_text_rejects_unsupported(mock_dependencies):
    """Unsupported extensions are rejected with 400."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post("/extract-text", files={"file": ("x.pdf", b"%PDF-1.4", "application/pdf")})
        assert resp.status_code == 400


def test_generate_forwards_advanced_params(mock_dependencies):
    """Advanced controls reach generate_long_audio as rng_seed + gen_params."""
    from longecho.main import app
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _one_chunk():
        yield torch.randn(1, 1, 4410)

    ag.generate_long_audio.return_value = (5, _one_chunk())

    with patch('longecho.generation.segment_text', return_value=["Hello"]):
        with TestClient(app) as client:
            resp = client.post("/generate", json={
                "text": "Hello", "voice": "voice1",
                "seed": 123, "steps": 24, "cfg_text": 4.5, "cfg_speaker": 6.0,
            })
            assert resp.status_code == 200

    _, kwargs = ag.generate_long_audio.call_args
    assert kwargs.get("rng_seed") == 123
    gp = kwargs.get("gen_params") or {}
    assert gp.get("num_steps") == 24
    assert gp.get("cfg_scale_text") == 4.5
    assert gp.get("cfg_scale_speaker") == 6.0


def test_generate_rejects_out_of_range_steps(mock_dependencies):
    """Advanced controls are range-validated (steps capped at 64)."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]

    with TestClient(app) as client:
        resp = client.post("/generate", json={"text": "Hi", "voice": "voice1", "steps": 500})
        assert resp.status_code == 422


def test_openai_list_voices(mock_dependencies):
    """GET /v1/audio/voices returns a sorted voice list."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["bravo", "alpha"]

    with TestClient(app) as client:
        resp = client.get("/v1/audio/voices")
        assert resp.status_code == 200
        assert resp.json()["voices"] == ["alpha", "bravo"]


def test_openai_speech_returns_audio(mock_dependencies):
    """POST /v1/audio/speech returns a single audio response (non-streaming)."""
    from longecho.main import app
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _one_chunk():
        yield torch.randn(1, 1, 22050)

    ag.generate_long_audio.return_value = (0, _one_chunk())

    with patch('longecho.generation.segment_text', return_value=["Hello world"]):
        with TestClient(app) as client:
            resp = client.post("/v1/audio/speech", json={"input": "Hello world", "voice": "voice1"})
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("audio/")
            assert len(resp.content) > 44  # more than just a WAV header


def test_openai_speech_voice_not_found(mock_dependencies):
    """Unknown voice on the OpenAI endpoint returns 404."""
    from longecho.main import app

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]

    with TestClient(app) as client:
        resp = client.post("/v1/audio/speech", json={"input": "Hi", "voice": "nope"})
        assert resp.status_code == 404


def test_normalize_audio_tensor_scales_quiet_audio():
    """Volume normalization boosts quiet audio without clipping."""
    import torch
    from longecho.audio_output import normalize_audio

    quiet = torch.full((1, 1000), 0.01)
    out = normalize_audio(quiet)
    assert out.abs().max() <= 0.99 + 1e-6
    assert float(out.abs().mean()) > float(quiet.abs().mean())  # got louder

    silence = torch.zeros(1, 1000)
    assert torch.equal(normalize_audio(silence), silence)  # silence untouched


def test_clean_audio_tensor_reduces_noise_floor():
    """Cleanup attenuates quiet hiss while preserving loud speech; stays finite/in-range."""
    import torch
    from longecho.audio_output import clean_audio

    sr = 44100
    torch.manual_seed(0)
    quiet = torch.randn(1, sr // 2) * 0.01                                   # hiss
    loud = torch.sin(2 * torch.pi * 220 * torch.arange(sr // 2) / sr).unsqueeze(0) * 0.5
    sig = torch.cat([quiet, loud], dim=-1)

    out = clean_audio(sig, sr)
    assert out.shape == sig.shape
    assert bool(torch.isfinite(out).all())
    assert float(out.abs().max()) <= 1.0

    def rms(a):
        return float(a.pow(2).mean().sqrt())

    assert rms(out[:, : sr // 2]) < rms(sig[:, : sr // 2]) * 0.6   # hiss pulled down
    assert rms(out[:, sr // 2:]) > rms(sig[:, sr // 2:]) * 0.8     # speech preserved


def test_clean_audio_tensor_handles_silence():
    """Silence doesn't produce NaNs or blow up."""
    import torch
    from longecho.audio_output import clean_audio

    out = clean_audio(torch.zeros(1, 2000))
    assert out.shape == (1, 2000)
    assert bool(torch.isfinite(out).all())


def test_wav_duration_and_voice_info(tmp_path):
    """_wav_duration reads PCM wav length; get_voice_info reports it per voice."""
    import wave
    from longecho.voice_manager import _wav_duration, VoiceManager

    wav = tmp_path / "v.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000)  # 1.0 s of silence
    assert abs(_wav_duration(wav) - 1.0) < 1e-6
    assert _wav_duration(tmp_path / "missing.wav") is None

    vm = VoiceManager.__new__(VoiceManager)  # skip __init__ (needs models)
    vm.voice_dir = tmp_path
    vm.voices = {"v": (None, None)}
    vm._durations = {}
    info = vm.get_voice_info()
    assert info == [{"name": "v", "duration_seconds": _wav_duration(wav)}]
    assert abs(info[0]["duration_seconds"] - 1.0) < 1e-6


def test_wav_duration_reads_float_wav(tmp_path):
    """Float/extensible WAVs that the stdlib wave module rejects still report a
    duration (via the torchcodec reader) — this is why real voices showed none."""
    import struct
    import wave as wave_mod
    from longecho.voice_manager import _wav_duration

    # Hand-write a 32-bit IEEE-float WAV (format code 3).
    sr, n = 8000, 8000
    data = struct.pack("<%df" % n, *([0.0] * n))
    wav = tmp_path / "float.wav"
    wav.write_bytes(
        b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, sr, sr * 4, 4, 32)
        + b"data" + struct.pack("<I", len(data)) + data
    )

    # The stdlib wave module can't read this...
    with pytest.raises(Exception):
        with wave_mod.open(str(wav), "rb"):
            pass

    # ...but _wav_duration should still return ~1.0s.
    dur = _wav_duration(wav)
    assert dur is not None
    assert abs(dur - 1.0) < 0.05


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# Textbook cleaning
# ---------------------------------------------------------------------------

# A page break the way page-extracted text delivers it: the sentence is severed,
# print furniture sits in the gap, and the second half resumes lowercase.
SPLIT_PAGE_TEXT = (
    "the council met and agreed to proceed. Once in control\n"
    "\n"
    "Se\n"
    "\n"
    "7714_004.indd 2\n"
    "\n"
    "11/02/2018 3:47:12 PM\n"
    "\n"
    "PROPERTY OF THE EXAMPLE PRESS FOR PROOFREADING AND PROMOTIONAL PURPOSES ONLY Revenue 3\n"
    "\n"
    "of the chamber, the member championed a different plan.\n"
)


def test_cleaning_rules_endpoint(mock_dependencies):
    """GET /cleaning-rules describes the rules and presets for the UI panel."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.get("/cleaning-rules")
        assert resp.status_code == 200
        data = resp.json()

        names = {r["name"] for r in data["rules"]}
        assert {"reflow", "running_headers", "footnote_markers"} <= names
        for rule in data["rules"]:
            assert rule["label"] and rule["description"]

        assert set(data["presets"]) == {"off", "light", "textbook"}
        assert data["presets"]["off"] == []
        # Every preset entry must name a real rule.
        for rules in data["presets"].values():
            assert set(rules) <= names


def test_clean_text_endpoint_strips_furniture_and_rejoins(mock_dependencies):
    """POST /clean-text removes page furniture and repairs the split sentence."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post("/clean-text", json={"text": SPLIT_PAGE_TEXT})
        assert resp.status_code == 200
        data = resp.json()

        assert "Once in control of the chamber" in data["text"]
        assert "PROOFREADING" not in data["text"]
        assert ".indd" not in data["text"]
        assert "3:47:12" not in data["text"]
        assert data["chars_after"] < data["chars_before"]


def test_clean_text_endpoint_reports_removals(mock_dependencies):
    """The preview report names each rule and carries samples of what it took."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post("/clean-text", json={"text": SPLIT_PAGE_TEXT})
        report = {r["rule"]: r for r in resp.json()["report"]}

        assert "typesetter_stamps" in report
        assert report["typesetter_stamps"]["count"] >= 1
        assert report["typesetter_stamps"]["samples"]
        assert "reflow" in report


def test_clean_text_endpoint_respects_off_preset(mock_dependencies):
    """The 'off' preset is a pass-through, so nothing is silently altered."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post("/clean-text", json={"text": SPLIT_PAGE_TEXT, "preset": "off"})
        assert resp.json()["text"] == SPLIT_PAGE_TEXT
        assert resp.json()["report"] == []


def test_clean_text_endpoint_honours_rule_overrides(mock_dependencies):
    """Disabling a single rule leaves that behaviour off, others still on."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/clean-text",
            json={"text": SPLIT_PAGE_TEXT, "rules": {"reflow": False}},
        )
        text = resp.json()["text"]
        # Reflow off -> the page-split sentence stays split.
        assert "Once in control of the chamber" not in text
        # Every other rule still ran.
        assert "PROOFREADING" not in text
        assert ".indd" not in text


def test_clean_text_endpoint_applies_substitutions(mock_dependencies):
    """The pronunciation dictionary is applied to the preview."""
    from longecho.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/clean-text",
            json={"text": "The GDP deflator rose.", "substitutions": {"GDP": "G D P"}},
        )
        assert "G D P deflator" in resp.json()["text"]


def test_generate_applies_cleaning_before_segmentation(mock_dependencies):
    """/generate cleans the text before it reaches the segmenter."""
    from longecho.main import app
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _one_chunk():
        yield torch.randn(1, 1, 4410)

    ag.generate_long_audio.return_value = (1, _one_chunk())

    with patch('longecho.generation.segment_text', return_value=["chunk"]) as seg:
        with TestClient(app) as client:
            resp = client.post("/generate", json={
                "text": SPLIT_PAGE_TEXT,
                "voice": "voice1",
                "cleaning": {"enabled": True, "preset": "textbook"},
            })
            assert resp.status_code == 200

    segmented = seg.call_args[0][0]
    assert "Once in control of the chamber" in segmented
    assert "PROOFREADING" not in segmented
    assert ".indd" not in segmented


def test_generate_without_cleaning_block_is_unchanged(mock_dependencies):
    """Older clients that omit `cleaning` get the previous behaviour."""
    from longecho.main import app
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _one_chunk():
        yield torch.randn(1, 1, 4410)

    ag.generate_long_audio.return_value = (1, _one_chunk())

    with patch('longecho.generation.segment_text', return_value=["chunk"]) as seg:
        with TestClient(app) as client:
            resp = client.post("/generate", json={
                "text": SPLIT_PAGE_TEXT, "voice": "voice1",
            })
            assert resp.status_code == 200

    # No cleaning block -> furniture still present in what reaches the segmenter.
    assert ".indd" in seg.call_args[0][0]


def test_generate_cleaning_can_be_disabled(mock_dependencies):
    """`enabled: false` turns cleaning off even when a preset is supplied."""
    from longecho.main import app
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _one_chunk():
        yield torch.randn(1, 1, 4410)

    ag.generate_long_audio.return_value = (1, _one_chunk())

    with patch('longecho.generation.segment_text', return_value=["chunk"]) as seg:
        with TestClient(app) as client:
            resp = client.post("/generate", json={
                "text": SPLIT_PAGE_TEXT,
                "voice": "voice1",
                "cleaning": {"enabled": False, "preset": "textbook"},
            })
            assert resp.status_code == 200

    assert ".indd" in seg.call_args[0][0]


# ---------------------------------------------------------------------------
# Jobs, subtitles and resume
# ---------------------------------------------------------------------------

def _job_app(tmp_path, monkeypatch):
    """Point the app's job store at a temp dir and return the app."""
    from longecho import main as main_module
    from longecho.job_manager import JobManager

    monkeypatch.setenv("CANDYECHO_JOBS_DIR", str(tmp_path / "jobs"))
    return main_module, JobManager(root=tmp_path / "jobs")


def test_generate_persists_a_job(mock_dependencies, tmp_path, monkeypatch):
    """A generation is written to disk chunk by chunk, not just streamed."""
    main_module, manager = _job_app(tmp_path, monkeypatch)
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _chunks():
        yield torch.randn(1, 1, 44100)
        yield torch.randn(1, 1, 44100)

    ag.generate_long_audio.return_value = (1, _chunks())

    with patch('longecho.generation.segment_text', return_value=["one", "two"]):
        with TestClient(main_module.app) as client:
            resp = client.post("/generate", json={"text": "hello", "voice": "voice1"})
            assert resp.status_code == 200
            body = resp.text

    assert '"type": "start"' in body or "'type': 'start'" in body
    jobs = manager.list_jobs()
    assert len(jobs) == 1
    job = jobs[0]
    assert job.total == 2
    assert job.done_count == 2
    assert job.complete
    assert manager.chunk_path(job.id, 0).exists()


def test_progress_events_carry_an_eta(mock_dependencies, tmp_path, monkeypatch):
    """The stream reports remaining time so a long book is predictable."""
    main_module, _manager = _job_app(tmp_path, monkeypatch)
    import json as _json
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _chunks():
        for _ in range(3):
            yield torch.randn(1, 1, 44100)

    ag.generate_long_audio.return_value = (1, _chunks())

    with patch('longecho.generation.segment_text', return_value=["a", "b", "c"]):
        with TestClient(main_module.app) as client:
            body = client.post("/generate", json={"text": "hi", "voice": "voice1"}).text

    progress = [
        _json.loads(line[6:]) for line in body.split("\n")
        if line.startswith("data: ") and '"progress"' in line
    ]
    assert progress
    assert all("eta_seconds" in p for p in progress)
    # The last chunk has nothing left to estimate.
    assert progress[-1]["eta_seconds"] is None
    assert progress[0]["total"] == 3


def test_jobs_endpoints(mock_dependencies, tmp_path, monkeypatch):
    """List, fetch, subtitles and delete all work off the manifest."""
    main_module, manager = _job_app(tmp_path, monkeypatch)

    with TestClient(main_module.app) as client:
        job = client.app.state.job_manager.create(
            ["first chunk of text.", "second chunk of text."], voice="voice1"
        )
        client.app.state.job_manager.record_chunk(job, 0, b"RIFF", duration=4.0)

        listing = client.get("/jobs").json()["jobs"]
        assert [j["id"] for j in listing] == [job.id]
        assert listing[0]["done"] == 1
        assert listing[0]["complete"] is False
        assert listing[0]["resume_index"] == 1

        detail = client.get(f"/jobs/{job.id}").json()
        assert len(detail["chunks"]) == 2

        srt = client.get(f"/jobs/{job.id}/subtitles").text
        assert "00:00:00,000 --> " in srt
        assert "first chunk" in srt

        vtt = client.get(f"/jobs/{job.id}/subtitles?format=vtt").text
        assert vtt.startswith("WEBVTT")

        assert client.delete(f"/jobs/{job.id}").status_code == 200
        assert client.get("/jobs").json()["jobs"] == []


def test_job_endpoints_reject_bad_ids(mock_dependencies, tmp_path, monkeypatch):
    """A job id becomes a path, so traversal attempts must not reach disk."""
    main_module, _ = _job_app(tmp_path, monkeypatch)

    with TestClient(main_module.app) as client:
        assert client.get("/jobs/not-an-id").status_code == 400
        assert client.get("/jobs/20260101-000000-abcdef").status_code == 404


def test_subtitles_404_before_any_audio(mock_dependencies, tmp_path, monkeypatch):
    main_module, _ = _job_app(tmp_path, monkeypatch)

    with TestClient(main_module.app) as client:
        job = client.app.state.job_manager.create(["text"], voice="voice1")
        assert client.get(f"/jobs/{job.id}/subtitles").status_code == 404
        assert client.get(f"/jobs/{job.id}/audio").status_code == 404


def test_resume_rejects_a_finished_job(mock_dependencies, tmp_path, monkeypatch):
    main_module, _ = _job_app(tmp_path, monkeypatch)

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]

    with TestClient(main_module.app) as client:
        manager = client.app.state.job_manager
        job = manager.create(["only chunk"], voice="voice1")
        manager.record_chunk(job, 0, b"RIFF", duration=1.0)
        assert client.post(f"/jobs/{job.id}/resume").status_code == 409


def test_resume_requires_the_voice_to_still_exist(mock_dependencies, tmp_path, monkeypatch):
    main_module, _ = _job_app(tmp_path, monkeypatch)

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["someone_else"]

    with TestClient(main_module.app) as client:
        job = client.app.state.job_manager.create(["a", "b"], voice="deleted_voice")
        assert client.post(f"/jobs/{job.id}/resume").status_code == 404


def test_resume_continues_from_the_first_pending_chunk(mock_dependencies, tmp_path, monkeypatch):
    """Resuming must not regenerate hours of finished audio."""
    main_module, _ = _job_app(tmp_path, monkeypatch)
    import torch

    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))

    ag = mock_dependencies['audio_generator']

    def _chunks():
        yield torch.randn(1, 1, 44100)

    ag.generate_long_audio.return_value = (2, _chunks())

    with TestClient(main_module.app) as client:
        manager = client.app.state.job_manager
        job = manager.create(["chunk one", "chunk two"], voice="voice1")
        manager.record_chunk(job, 0, b"RIFF", duration=3.0)

        with patch('longecho.generation.load_chunk_audio', return_value=torch.randn(1, 1, 44100)):
            resp = client.post(f"/jobs/{job.id}/resume")
            assert resp.status_code == 200

    _, kwargs = ag.generate_long_audio.call_args
    assert kwargs["start_index"] == 1
    assert kwargs["initial_previous_text"] == "chunk one"
    assert kwargs["initial_continuation_audio"] is not None


def _tone_wav(seconds=0.5):
    import torch
    from longecho.audio_output import chunk_to_wav_bytes

    return chunk_to_wav_bytes(torch.full((1, 1, int(44100 * seconds)), 0.25))


def test_import_and_generate_share_one_length_limit(mock_dependencies):
    """A file that loads must also be accepted by /generate."""
    from longecho.schemas import CleanTextRequest, GenerateRequest

    with patch("longecho.routes.text.MAX_TEXT_CHARS", 100):
        from longecho.main import app
        with TestClient(app) as client:
            resp = client.post("/extract-text", files={"file": ("b.txt", b"a" * 101)})
    assert resp.status_code == 413
    assert "101 characters" in resp.json()["detail"]

    novel = "a" * 1_000_000
    assert GenerateRequest(text=novel, voice="v").text == novel
    assert CleanTextRequest(text=novel).text == novel


@pytest.mark.parametrize("have_ffmpeg", [True, False])
@pytest.mark.parametrize("fmt", ["wav", "mp3"])
def test_job_audio_joins_chunks(mock_dependencies, tmp_path, monkeypatch, have_ffmpeg, fmt):
    import io
    import shutil
    import torchaudio

    if have_ffmpeg and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg command not installed")
    if not have_ffmpeg:
        monkeypatch.setattr("longecho.audio_output.shutil.which", lambda _name: None)
    # A quote in the path must not break FFmpeg's list file.
    main_module, _ = _job_app(tmp_path / "it's here", monkeypatch)

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    with TestClient(main_module.app) as client:
        manager = client.app.state.job_manager
        job = manager.create(["a", "b", "c"], voice="voice1")
        for i in range(3):
            manager.record_chunk(job, i, _tone_wav(), duration=0.5)
        resp = client.get(f"/jobs/{job.id}/audio?format={fmt}")

    assert resp.status_code == 200
    assert resp.headers["content-disposition"] == f'attachment; filename="candyecho-{job.id}.{fmt}"'
    audio, rate = torchaudio.load(io.BytesIO(resp.content))
    assert rate == 44100
    # MP3 pads to whole frames; WAV must be sample-exact.
    assert abs(audio.shape[-1] - 66150) <= (0 if fmt == "wav" else 5000)
    assert not list(scratch.iterdir()), "temp files left behind"


def test_resume_keeps_the_verify_threshold(mock_dependencies, tmp_path, monkeypatch):
    import torch

    main_module, _ = _job_app(tmp_path, monkeypatch)
    vm = mock_dependencies['voice_manager']
    vm.get_voice_names.return_value = ["voice1"]
    vm.get_voice.return_value = (torch.randn(1, 10, 256), torch.ones(1, 10))
    vm.get_voice_path.return_value = None
    ag = mock_dependencies['audio_generator']
    # The first run is cut short after one of its two chunks.
    ag.generate_long_audio.side_effect = lambda *a, **k: (1, iter_chunks(1))

    def iter_chunks(n):
        for _ in range(n):
            yield torch.randn(1, 1, 4410)

    selector = Mock(transcribers=[], speaker_similarity=None)
    with patch('longecho.engine_setup.get_selector', return_value=selector) as get_selector, \
         patch('longecho.generation.segment_text', return_value=["one", "two"]):
        with TestClient(main_module.app) as client:
            client.post("/generate", json={
                "text": "hi", "voice": "voice1", "verify": True, "verify_threshold": 0.03,
            })
            job = client.app.state.job_manager.list_jobs()[0]
            assert not job.complete
            assert client.post(f"/jobs/{job.id}/resume").status_code == 200

    assert [call.args[1] for call in get_selector.call_args_list] == [0.03, 0.03]


@pytest.mark.parametrize("consumed,status", [(1, "stopped"), (2, "complete")])
def test_disconnect_does_not_leave_a_job_running(tmp_path, consumed, status):
    """Closing the tab abandons the stream; the batch must not say 'running'."""
    import asyncio
    import torch
    from longecho.job_manager import JobManager
    from longecho.engine_setup import RunSetup
    from longecho.generation import run_job

    manager = JobManager(root=tmp_path)
    job = manager.create(["one", "two"], voice="v")
    generator = Mock()
    generator.generate_long_audio.return_value = (1, (torch.zeros(1, 1, 441) for _ in range(2)))
    setup = RunSetup(engine=None, generator=generator, voice_args=(None, None))

    async def run():
        stream = run_job(job, setup, manager)
        seen = 0
        async for event in stream:
            seen += event["type"] == "chunk"
            if seen == consumed:
                break
        await stream.aclose()

    asyncio.run(run())
    assert manager.load(job.id).status == status


def test_startup_marks_crashed_jobs_as_stopped(mock_dependencies, tmp_path, monkeypatch):
    main_module, manager = _job_app(tmp_path, monkeypatch)
    job = manager.create(["one", "two"], voice="v")
    assert manager.load(job.id).status == "running"
    with TestClient(main_module.app):
        pass
    assert manager.load(job.id).status == "stopped"


def test_generate_reports_text_with_nothing_to_say(mock_dependencies, tmp_path):
    """Cleaning can remove everything; that must not generate noise or a job."""
    from longecho.main import app

    mock_dependencies['voice_manager'].get_voice_names.return_value = ["voice1"]
    with TestClient(app) as client:
        body = client.post("/generate", json={"text": " ... ", "voice": "voice1"}).text
        assert client.get("/jobs").json()["jobs"] == []
    assert "nothing left to speak" in body
    mock_dependencies['audio_generator'].generate_long_audio.assert_not_called()
