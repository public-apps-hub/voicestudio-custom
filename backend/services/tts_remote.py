"""Remote TTS engine — speech from a provider over the network.

This is the networked twin of the local engines. The user names a base URL, an
API key and a model, and the engine speaks through whatever provider answers
there. Three wire protocols cover the providers people actually use:

  * ``openai``      POST {base}/audio/speech  (OpenAI, and every server that
                    copies that route: vLLM, LM Studio, LocalAI, Kokoro-FastAPI,
                    NVIDIA NIM's OpenAI-compatible surface, ...)
  * ``elevenlabs``  POST {base}/text-to-speech/{voice_id}
  * ``gemini``      POST {base}/models/{model}:generateContent with the AUDIO
                    response modality

Settings mirror the ASR OpenAI-compatible convention
(``services/asr_backend.py``): base_url / model / provider / voice are plain
``settings_store`` text rows, and the API key is Fernet-encrypted through
``settings_store.set_secret`` — never a .env row, never echoed back to a client.

Capabilities are declared honestly, because a provider that cannot do a thing
should say so in the UI instead of failing half-way through a render:

  * no reference-clip cloning (``supports_cloning = False``): every one of these
    routes synthesizes with a preset voice id, and a provider-side clone (an
    ElevenLabs voice, a Gemini voice) is picked by id, not by uploading a clip;
  * no voice design (``supports_voice_design = False``): a text description is
    not a voice id any of these routes accept;
  * no quality knobs (``supports_num_step`` / ``supports_guidance_scale``
    False): the request body has nowhere to put them.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Optional
from urllib.parse import urlsplit

from core.scrub import scrub_text

# Imported here (not inside a function) because this module is only ever loaded
# lazily, through ``services.tts_backend._LAZY_REGISTRY``, after the engine base
# class exists — the same arrangement the ``engines/`` packages use.
from services.tts_backend import TTSBackend, TTSInputError, _apply_speed  # noqa: E402

logger = logging.getLogger("omnivoice.tts_remote")

# ── Settings keys (mirror the ASR OpenAI-compatible naming) ────────────────

TTS_REMOTE_PROVIDER_KEY = "tts.remote.provider"
TTS_REMOTE_BASE_URL_KEY = "tts.remote.base_url"
TTS_REMOTE_MODEL_KEY = "tts.remote.model"
TTS_REMOTE_VOICE_KEY = "tts.remote.voice"
TTS_REMOTE_SECRET_NAME = "tts_remote_api_key"

#: Provider presets. Each one fills the four settings with a starting point the
#: user can edit; ``note`` is shown verbatim in Settings so a preset never
#: promises something the provider does not do.
PRESETS: dict[str, dict] = {
    "openai": {
        "label": "OpenAI",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini-tts",
        "voice": "alloy",
        "docs": "https://platform.openai.com/docs/guides/text-to-speech",
        "note": "Preset voices only — no voice cloning.",
    },
    "gemini": {
        "label": "Google Gemini",
        "protocol": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-2.5-flash-preview-tts",
        "voice": "Kore",
        "docs": "https://ai.google.dev/gemini-api/docs/speech-generation",
        "note": "Preset voices only (Kore, Puck, Charon, …); multilingual.",
    },
    "nvidia": {
        "label": "NVIDIA (OpenAI-compatible)",
        "protocol": "openai",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "",
        "voice": "",
        "docs": "https://build.nvidia.com",
        "note": "Paste the model id from your NVIDIA build page; only models that expose "
                "/audio/speech work through this route.",
    },
    "openrouter": {
        "label": "OpenRouter",
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "",
        "voice": "",
        "docs": "https://openrouter.ai/docs",
        "note": "OpenRouter serves chat models only and has no speech route; use it only "
                "if that changes, otherwise pick another provider.",
    },
    "elevenlabs": {
        "label": "ElevenLabs",
        "protocol": "elevenlabs",
        "base_url": "https://api.elevenlabs.io/v1",
        "model": "eleven_turbo_v2_5",
        "voice": "21m00Tcm4TlvDq8ikWAM",
        "docs": "https://elevenlabs.io/docs/api-reference/text-to-speech",
        "note": "The voice field is an ElevenLabs voice id; cloning is done on their "
                "site, then the cloned voice id goes here.",
    },
    "custom": {
        "label": "Custom base URL",
        "protocol": "openai",
        "base_url": "",
        "model": "",
        "voice": "",
        "docs": "",
        "note": "Any server that speaks POST {base}/audio/speech (OpenAI-compatible).",
    },
}

DEFAULT_PROVIDER = "custom"


def preset_for(provider: str) -> dict:
    return PRESETS.get((provider or "").strip().lower() or DEFAULT_PROVIDER, PRESETS[DEFAULT_PROVIDER])


def presets_payload() -> list[dict]:
    """Presets as the Settings UI consumes them (never contains a secret)."""
    return [
        {
            "id": pid,
            "label": p["label"],
            "protocol": p["protocol"],
            "base_url": p["base_url"],
            "model": p["model"],
            "voice": p["voice"],
            "docs": p["docs"],
            "note": p["note"],
        }
        for pid, p in PRESETS.items()
    ]


def normalize_remote_base_url(value: str) -> str:
    """Normalize a provider base URL, allowing plain HTTP only on loopback.

    A key travels with every request, so a non-loopback endpoint must be HTTPS:
    an http:// provider URL would put the key on the wire in clear text.
    """
    base = (value or "").strip().rstrip("/")
    if not base:
        return ""
    try:
        parsed = urlsplit(base)
        _ = parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid provider base URL") from exc
    scheme = parsed.scheme.lower()
    if (
        scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Provider base URL must be a credential-free HTTP(S) URL")
    host = parsed.hostname.lower()
    loopback = host == "localhost"
    if not loopback:
        import ipaddress

        try:
            address = ipaddress.ip_address(host)
            address = getattr(address, "ipv4_mapped", None) or address
            loopback = address.is_loopback
        except ValueError:
            loopback = False
    if scheme == "http" and not loopback:
        raise ValueError("Non-loopback provider endpoints require HTTPS")
    return base


# ── Resolvers: env → stored setting → preset default ───────────────────────


def resolve_remote_provider() -> str:
    from services import settings_store

    return (
        os.environ.get("TTS_REMOTE_PROVIDER")
        or settings_store.get_text(TTS_REMOTE_PROVIDER_KEY)
        or DEFAULT_PROVIDER
    ).strip().lower()


def resolve_remote_base_url() -> str:
    from services import settings_store

    stored = os.environ.get("TTS_REMOTE_BASE_URL") or settings_store.get_text(TTS_REMOTE_BASE_URL_KEY)
    return (stored or "").strip() or preset_for(resolve_remote_provider())["base_url"]


def resolve_remote_model() -> str:
    from services import settings_store

    stored = os.environ.get("TTS_REMOTE_MODEL") or settings_store.get_text(TTS_REMOTE_MODEL_KEY)
    return (stored or "").strip() or preset_for(resolve_remote_provider())["model"]


def resolve_remote_voice() -> str:
    from services import settings_store

    stored = os.environ.get("TTS_REMOTE_VOICE") or settings_store.get_text(TTS_REMOTE_VOICE_KEY)
    return (stored or "").strip() or preset_for(resolve_remote_provider())["voice"]


def resolve_remote_api_key() -> Optional[str]:
    """Env → encrypted stored key → None.

    ``None`` is a real state: a self-hosted OpenAI-compatible server (LocalAI,
    Kokoro-FastAPI, LM Studio) often accepts no key at all, so the request goes
    out without an Authorization header rather than pretending it is unconfigured.
    """
    from services import settings_store

    return os.environ.get("TTS_REMOTE_API_KEY") or settings_store.get_secret(TTS_REMOTE_SECRET_NAME)


def remote_has_key() -> bool:
    """Whether a key is configured, without decrypting it."""
    from services import settings_store

    if os.environ.get("TTS_REMOTE_API_KEY"):
        return True
    return TTS_REMOTE_SECRET_NAME in settings_store.list_secret_names()


def _protocol_for(provider: str) -> str:
    return preset_for(provider)["protocol"]


def _headers(protocol: str, key: Optional[str]) -> dict[str, str]:
    if not key:
        return {}
    if protocol == "elevenlabs":
        return {"xi-api-key": key}
    if protocol == "gemini":
        return {"x-goog-api-key": key}
    return {"Authorization": f"Bearer {key}"}


def probe_remote_server(
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    provider: str | None = None,
    *,
    timeout_s: float = 8.0,
) -> dict:
    """Cheap reachability probe for the Settings "Test connection" button.

    No audio is synthesized: it asks the provider for its model list. Returns
    ``{ok, status, latency_ms, http_status, models_count, model_found, detail,
    protocol}``. The key never appears in the result — every failure detail is
    passed through ``core.scrub``.
    """
    from time import perf_counter

    import httpx

    prov = (provider or resolve_remote_provider()).strip().lower()
    protocol = _protocol_for(prov)
    configured_base = base_url if base_url is not None else resolve_remote_base_url()
    mdl = (model if model is not None else resolve_remote_model()).strip()
    key = resolve_remote_api_key() if api_key is None else (api_key.strip() or None)

    out: dict = {
        "ok": False,
        "status": "not_configured",
        "protocol": protocol,
        "latency_ms": None,
        "http_status": None,
        "models_count": None,
        "model_found": None,
        "detail": None,
    }
    if not (configured_base or "").strip():
        return out
    try:
        base = normalize_remote_base_url(configured_base)
    except ValueError:
        out["status"] = "invalid_url"
        return out

    if protocol == "elevenlabs":
        url = f"{base}/user"
    elif protocol == "gemini":
        url = f"{base}/models"
    else:
        url = f"{base}/models"

    t0 = perf_counter()
    try:
        with httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=min(5.0, timeout_s)),
            follow_redirects=False,
        ) as client:
            resp = client.get(url, headers=_headers(protocol, key))
    except httpx.TimeoutException as exc:
        out.update(
            status="timeout",
            latency_ms=round((perf_counter() - t0) * 1000.0, 1),
            detail=scrub_text(f"{type(exc).__name__}: {exc}"),
        )
        return out
    except Exception as exc:  # noqa: BLE001 — ConnectError, SSL, UnsupportedProtocol…
        out.update(
            status="unreachable",
            latency_ms=round((perf_counter() - t0) * 1000.0, 1),
            detail=scrub_text(f"{type(exc).__name__}: {exc}"),
        )
        return out

    out["latency_ms"] = round((perf_counter() - t0) * 1000.0, 1)
    out["http_status"] = resp.status_code

    if 200 <= resp.status_code < 300:
        out.update(ok=True, status="ok")
        ids: Optional[list[str]] = None
        try:
            data = resp.json()
            entries = data.get("data") if isinstance(data, dict) else data
            if isinstance(entries, list):
                ids = [e.get("id") or e.get("name") for e in entries if isinstance(e, dict)]
                ids = [i for i in ids if i]
            elif isinstance(data, dict) and isinstance(data.get("models"), list):
                ids = [m.get("name") or m.get("id") for m in data["models"] if isinstance(m, dict)]
                ids = [i.split("/")[-1] for i in ids if i]
        except Exception:  # noqa: BLE001 — a non-JSON 200 still proves reachability
            ids = None
        if ids is not None:
            out["models_count"] = len(ids)
            out["model_found"] = mdl in ids if mdl else None
        return out

    if resp.status_code in (401, 403):
        out["status"] = "auth_failed"
    elif resp.status_code in (404, 405, 501):
        # Reachable, but this provider exposes no model list — synthesis may
        # still work, so this is a qualified success.
        out.update(ok=True, status="ok_no_models")
    else:
        out["status"] = "http_error"
        out["detail"] = _redact_secret((resp.text or "")[:300], key) or None
    return out


# ── The engine ────────────────────────────────────────────────────────────


def _pcm16_to_tensor(raw: bytes, sample_rate: int):
    import numpy as np
    import torch

    if not raw:
        raise RuntimeError("The provider returned no audio")
    if len(raw) % 2:
        raw = raw[: len(raw) - 1]
    samples = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768.0
    return torch.from_numpy(samples).float().view(1, -1)


def _decode_audio_bytes(payload: bytes, content_type: str):
    """Turn a provider response into (tensor, sample_rate).

    WAV/anything a decoder knows goes through ``services.audio_io.load_audio``;
    raw PCM (what the ElevenLabs and Gemini routes are asked for) is wrapped
    here so no mp3 decoder is needed on a fresh install.
    """
    ctype = (content_type or "").lower()
    if "pcm" in ctype or ctype.startswith("application/octet-stream"):
        return _pcm16_to_tensor(payload, 24000), 24000
    from services.audio_io import load_audio

    return load_audio(io.BytesIO(payload))


def _redact_secret(text: str, secret: Optional[str]) -> str:
    """Scrub a provider's error body before it reaches a caller.

    ``core.scrub`` knows the shapes of tokens it has seen; a provider that
    quotes the key it just rejected would still echo it, so the configured key
    is removed explicitly first.
    """
    out = text or ""
    if secret and len(secret) >= 6:
        out = out.replace(secret, "***")
    return scrub_text(out).strip()


class RemoteApiTTSBackend(TTSBackend):
    """Speech from a provider over HTTP — OpenAI-compatible, Gemini, ElevenLabs.

    Configure it in Settings → Remote TTS (base URL, API key, model, voice),
    or through the ``TTS_REMOTE_*`` environment variables. Nothing is
    downloaded and no model is loaded locally: the phone/desktop can speak
    on a machine that cannot run a local engine at all.
    """

    id = "remote-api"
    display_name = "Remote API (your provider: OpenAI-compatible, Gemini, ElevenLabs)"
    # Declared honestly: see the module docstring.
    supports_cloning = False
    supports_voice_design = False
    supports_num_step = False
    supports_guidance_scale = False
    # The work happens on the provider's machines; the local host only
    # streams bytes, so no GPU class applies.
    gpu_compat = ("cpu",)

    PRESET_VOICES = [
        "alloy", "ash", "ballad", "coral", "echo", "fable",
        "nova", "onyx", "sage", "shimmer", "verse",
    ]
    DEFAULT_VOICE = "alloy"

    _DEFAULT_SAMPLE_RATE = 24000

    @property
    def sample_rate(self) -> int:
        return self._DEFAULT_SAMPLE_RATE

    @property
    def supported_languages(self) -> list[str]:
        # Providers pick their own language handling from the text; none of
        # the three routes takes a language code we could enforce.
        return ["multi"]

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        base = resolve_remote_base_url()
        if not base:
            return False, (
                "No remote provider configured. Add a base URL, API key and model in "
                "Settings → Remote TTS."
            )
        try:
            host = urlsplit(base).hostname or base
        except ValueError:
            host = base
        if not resolve_remote_model():
            return False, f"{host} is configured but no model name is set."
        return True, f"ready (remote: {preset_for(resolve_remote_provider())['label']} at {host})"

    # ── request building ───────────────────────────────────────────────

    def _request(self, text: str, kw: dict) -> tuple[str, dict, dict]:
        """Return (url, headers, json_body) for the configured protocol."""
        provider = resolve_remote_provider()
        protocol = _protocol_for(provider)
        base = resolve_remote_base_url()
        model = resolve_remote_model()
        voice = (kw.get("voice") or resolve_remote_voice() or "").strip()
        key = resolve_remote_api_key()
        headers = {"Content-Type": "application/json", **_headers(protocol, key)}
        speed = float(kw.get("speed") or 1.0)

        if not base or not model:
            raise TTSInputError(
                "The remote engine needs a base URL and a model name. Set them in "
                "Settings → Remote TTS."
            )

        if protocol == "elevenlabs":
            if not voice:
                raise TTSInputError(
                    "ElevenLabs needs a voice id. Paste one from your ElevenLabs "
                    "account into the voice field in Settings → Remote TTS."
                )
            url = f"{base}/text-to-speech/{voice}?output_format=pcm_24000"
            body = {
                "text": text,
                "model_id": model,
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
            }
            if speed != 1.0:
                logger.info("remote-api: ElevenLabs route ignores speed=%s", speed)
            return url, headers, body

        if protocol == "gemini":
            url = f"{base}/models/{model}:generateContent"
            body = {
                "contents": [{"parts": [{"text": text}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": {"voiceName": voice or "Kore"}
                        }
                    },
                },
            }
            if speed != 1.0:
                logger.info("remote-api: Gemini route ignores speed=%s", speed)
            return url, headers, body

        # OpenAI-compatible /audio/speech.
        url = f"{base}/audio/speech"
        body = {
            "model": model,
            "input": text,
            "voice": voice or self.DEFAULT_VOICE,
            "response_format": "wav",
        }
        if speed != 1.0:
            body["speed"] = speed
        return url, headers, body

    def generate(self, text: str, **kw):
        import httpx

        if kw.get("ref_audio"):
            raise TTSInputError(
                "The remote engine cannot clone a voice from a reference clip. "
                "Pick the provider's own voice id in Settings → Remote TTS, or switch "
                "to a local engine for cloning."
            )
        if not (text or "").strip():
            raise TTSInputError("Nothing to speak: the text is empty.")

        provider = resolve_remote_provider()
        protocol = _protocol_for(provider)
        url, headers, body = self._request(text, kw)
        timeout = float(os.environ.get("TTS_REMOTE_TIMEOUT_S", "120"))

        try:
            with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0), follow_redirects=False) as client:
                resp = client.post(url, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise RuntimeError(
                f"The provider at {urlsplit(url).hostname} did not answer within {int(timeout)}s."
            ) from exc
        except Exception as exc:  # noqa: BLE001 — connect/SSL/DNS failures
            raise RuntimeError(
                scrub_text(f"Could not reach the provider at {urlsplit(url).hostname}: {type(exc).__name__}: {exc}")
            ) from exc

        if resp.status_code >= 400:
            detail = _redact_secret((resp.text or "")[:300], resolve_remote_api_key())
            hint = {
                401: "The provider rejected the API key.",
                403: "The provider refused this key or model.",
                404: "The provider has no such route or model — check the base URL and model name.",
                429: "The provider is rate-limiting or out of credit for this key.",
            }.get(resp.status_code, "The provider returned an error.")
            raise RuntimeError(f"HTTP {resp.status_code}: {hint} {detail}".strip())

        payload = resp.content
        if not payload:
            raise RuntimeError("The provider returned an empty response.")

        if protocol == "gemini":
            import json

            try:
                data = json.loads(payload.decode("utf-8"))
                part = data["candidates"][0]["content"]["parts"][0]["inlineData"]
                raw = base64.b64decode(part["data"])
                mime = str(part.get("mimeType") or "audio/L16;rate=24000")
            except Exception as exc:  # noqa: BLE001 — a provider-side shape change
                raise RuntimeError(
                    "Gemini answered without audio. Check that the model name is a "
                    "*tts* model and that the key is allowed to use it."
                ) from exc
            rate = 24000
            for chunk in mime.split(";"):
                chunk = chunk.strip()
                if chunk.lower().startswith("rate="):
                    try:
                        rate = int(chunk.split("=", 1)[1])
                    except ValueError:
                        pass
            wav = _pcm16_to_tensor(raw, rate)
            sr = rate
        else:
            wav, sr = _decode_audio_bytes(payload, resp.headers.get("content-type", ""))

        if sr != self.sample_rate:
            try:
                import torchaudio

                wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
            except Exception:  # noqa: BLE001 — resampling is a nicety, not a gate
                logger.warning("remote-api: could not resample %s Hz to %s Hz", sr, self.sample_rate)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 2 and wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        speed = float(kw.get("speed") or 1.0)
        if speed != 1.0 and protocol != "openai":
            wav = _apply_speed(wav, self.sample_rate, speed)
        return wav
