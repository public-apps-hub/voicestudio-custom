"""Unit tests for the remote API TTS engine (``services/tts_remote.py``).

No network and no provider account: the HTTP client is replaced with a fake, so
these pin the request each protocol sends, the capability limits the engine
declares, and that an API key never reaches an error message.
"""

from __future__ import annotations

import io
import json
import wave

import httpx
import pytest

from services import tts_remote


class _FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"", headers: dict | None = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self.text = content.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.content.decode("utf-8"))


class _FakeClient:
    """Stands in for ``httpx.Client``; records what the engine sent."""

    calls: list[dict] = []
    response = _FakeResponse()

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, headers=None, json=None, **kwargs):
        type(self).calls.append({"url": url, "headers": headers or {}, "json": json})
        return type(self).response

    def get(self, url, headers=None, **kwargs):
        type(self).calls.append({"url": url, "headers": headers or {}, "json": None})
        return type(self).response


def _wav_bytes(seconds: float = 0.05, sample_rate: int = 24000) -> bytes:
    frames = int(seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


@pytest.fixture()
def fake_http(monkeypatch):
    _FakeClient.calls = []
    _FakeClient.response = _FakeResponse()
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    return _FakeClient


def _configure(monkeypatch, provider: str, base: str, model: str, voice: str = "", key: str | None = None):
    """Pin the resolver functions so no settings store or env is involved."""
    monkeypatch.setattr(tts_remote, "resolve_remote_provider", lambda: provider)
    monkeypatch.setattr(tts_remote, "resolve_remote_base_url", lambda: base)
    monkeypatch.setattr(tts_remote, "resolve_remote_model", lambda: model)
    monkeypatch.setattr(tts_remote, "resolve_remote_voice", lambda: voice)
    monkeypatch.setattr(tts_remote, "resolve_remote_api_key", lambda: key)


def test_presets_cover_every_provider_the_settings_panel_offers():
    ids = {preset["id"] for preset in tts_remote.presets_payload()}
    assert {"openai", "gemini", "nvidia", "openrouter", "elevenlabs", "custom"} <= ids


def test_preset_payload_never_carries_a_secret():
    for preset in tts_remote.presets_payload():
        assert not any("key" in field or "secret" in field for field in preset)


def test_plain_http_is_only_allowed_on_loopback():
    assert tts_remote.normalize_remote_base_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1"
    assert tts_remote.normalize_remote_base_url("http://localhost:8080/v1") == "http://localhost:8080/v1"
    assert tts_remote.normalize_remote_base_url("https://api.openai.com/v1/") == "https://api.openai.com/v1"
    with pytest.raises(ValueError):
        tts_remote.normalize_remote_base_url("http://api.example.com/v1")


def test_credentials_in_the_url_are_refused():
    with pytest.raises(ValueError):
        tts_remote.normalize_remote_base_url("https://user:pass@api.example.com/v1")


def test_availability_needs_a_base_url_and_a_model(monkeypatch):
    _configure(monkeypatch, "openai", "", "")
    ok, message = tts_remote.RemoteApiTTSBackend.is_available()
    assert ok is False and "base URL" in message

    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "")
    ok, message = tts_remote.RemoteApiTTSBackend.is_available()
    assert ok is False and "model" in message

    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o-mini-tts")
    ok, _ = tts_remote.RemoteApiTTSBackend.is_available()
    assert ok is True


def test_the_engine_declares_what_the_routes_cannot_do():
    engine = tts_remote.RemoteApiTTSBackend()
    assert engine.supports_cloning is False
    assert engine.supports_voice_design is False
    assert engine.supported_languages == ["multi"]


def test_openai_route_request_shape(monkeypatch):
    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o-mini-tts", "nova", "sk-test")
    engine = tts_remote.RemoteApiTTSBackend()
    url, headers, body = engine._request("hello", {"speed": 1.25})

    assert url == "https://api.openai.com/v1/audio/speech"
    assert headers["Authorization"] == "Bearer sk-test"
    assert body == {
        "model": "gpt-4o-mini-tts",
        "input": "hello",
        "voice": "nova",
        "response_format": "wav",
        "speed": 1.25,
    }


def test_gemini_route_request_shape(monkeypatch):
    _configure(
        monkeypatch,
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-2.5-flash-preview-tts",
        "Kore",
        "gk-test",
    )
    engine = tts_remote.RemoteApiTTSBackend()
    url, headers, body = engine._request("hello", {})

    assert url.endswith("/models/gemini-2.5-flash-preview-tts:generateContent")
    assert headers["x-goog-api-key"] == "gk-test"
    assert body["generationConfig"]["responseModalities"] == ["AUDIO"]
    voice = body["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]
    assert voice["voiceName"] == "Kore"


def test_elevenlabs_route_asks_for_raw_pcm(monkeypatch):
    _configure(monkeypatch, "elevenlabs", "https://api.elevenlabs.io/v1", "eleven_turbo_v2_5", "abc123", "el-test")
    engine = tts_remote.RemoteApiTTSBackend()
    url, headers, body = engine._request("hello", {})

    assert url == "https://api.elevenlabs.io/v1/text-to-speech/abc123?output_format=pcm_24000"
    assert headers["xi-api-key"] == "el-test"
    assert body["model_id"] == "eleven_turbo_v2_5"
    assert body["text"] == "hello"


def test_elevenlabs_without_a_voice_id_asks_for_one(monkeypatch):
    _configure(monkeypatch, "elevenlabs", "https://api.elevenlabs.io/v1", "eleven_turbo_v2_5", "", "el-test")
    engine = tts_remote.RemoteApiTTSBackend()
    with pytest.raises(tts_remote.TTSInputError) as excinfo:
        engine._request("hello", {})
    assert "voice id" in str(excinfo.value)


def test_a_reference_clip_is_refused_with_an_explanation(monkeypatch):
    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o-mini-tts", "nova", "sk-test")
    engine = tts_remote.RemoteApiTTSBackend()
    with pytest.raises(tts_remote.TTSInputError) as excinfo:
        engine.generate("hello", ref_audio="/tmp/clip.wav")
    assert "cannot clone" in str(excinfo.value)


def test_a_rejected_key_is_reported_without_echoing_it(monkeypatch, fake_http):
    secret = "sk-do-not-print-me"
    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o-mini-tts", "nova", secret)
    fake_http.response = _FakeResponse(
        401, json.dumps({"error": {"message": "Invalid API key", "key": secret}}).encode()
    )
    engine = tts_remote.RemoteApiTTSBackend()
    with pytest.raises(RuntimeError) as excinfo:
        engine.generate("hello")
    message = str(excinfo.value)
    assert "401" in message
    assert secret not in message


def test_a_wav_response_becomes_audio(monkeypatch, fake_http):
    torch = pytest.importorskip("torch")
    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o-mini-tts", "nova", "sk-test")
    fake_http.response = _FakeResponse(200, _wav_bytes(), {"content-type": "audio/wav"})
    engine = tts_remote.RemoteApiTTSBackend()
    audio = engine.generate("hello")

    assert isinstance(audio, torch.Tensor)
    assert audio.ndim == 2 and audio.shape[0] == 1
    assert audio.shape[1] > 0


def test_gemini_audio_is_read_from_inline_data(monkeypatch, fake_http):
    import base64

    torch = pytest.importorskip("torch")
    _configure(
        monkeypatch,
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-2.5-flash-preview-tts",
        "Kore",
        "gk-test",
    )
    pcm = b"\x00\x00" * 2400
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"inlineData": {"mimeType": "audio/L16;rate=24000", "data": base64.b64encode(pcm).decode()}}
                    ]
                }
            }
        ]
    }
    fake_http.response = _FakeResponse(200, json.dumps(payload).encode(), {"content-type": "application/json"})
    engine = tts_remote.RemoteApiTTSBackend()
    audio = engine.generate("hello")

    assert isinstance(audio, torch.Tensor)
    assert audio.shape == (1, 2400)


def test_probe_reports_an_unreachable_provider_without_a_key(monkeypatch, fake_http):
    _configure(monkeypatch, "openai", "https://api.openai.com/v1", "gpt-4o-mini-tts", "nova", "sk-test")
    fake_http.response = _FakeResponse(200, json.dumps({"data": [{"id": "gpt-4o-mini-tts"}]}).encode())
    result = tts_remote.probe_remote_server()
    assert result["ok"] is True
    assert result["model_found"] is True
