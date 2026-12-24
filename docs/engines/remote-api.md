# VoiceStudio — Remote API engine

The **Remote API** engine speaks through a provider on the network instead of a
model on your machine. You give it a base URL, an API key and a model name, and
every render is made by that provider.

It is the engine to pick when the computer or phone cannot (or should not) run a
local model: a low-power laptop, a phone, or a machine where you would rather
pay per character than download several gigabytes.

## When to pick it

- You already pay for a speech provider (OpenAI, Google Gemini, ElevenLabs) and
  want to use that voice from VoiceStudio.
- The machine cannot run a local engine — no GPU, not enough RAM, or a phone.
- You run your own OpenAI-compatible server (LocalAI, Kokoro-FastAPI, vLLM with
  a speech route) and want VoiceStudio to use it.

## Setup

1. Open **Settings → Remote TTS**.
2. Pick a provider preset (OpenAI, Google Gemini, NVIDIA, OpenRouter,
   ElevenLabs) or **Custom base URL** and type your own.
3. Fill in the base URL, the model and the voice id. The preset fills a starting
   point; every field stays editable.
4. Paste the API key. It is stored encrypted on this machine and is never shown
   again, never written to a log and never sent anywhere except the provider you
   named.
5. Press **Test connection** — it saves first, then asks the provider for its
   model list without synthesizing anything.

Then choose **Remote API** as the TTS engine.

## Wire protocols

The preset decides which route is used. The base URL is everything before the
route:

| Preset | Route | Notes |
| --- | --- | --- |
| OpenAI, NVIDIA, custom | `POST {base}/audio/speech` | Any OpenAI-compatible speech server. Response is read as WAV. |
| Google Gemini | `POST {base}/models/{model}:generateContent` | The AUDIO response modality; the model must be a `*tts*` model. |
| ElevenLabs | `POST {base}/text-to-speech/{voice_id}` | The voice field is an ElevenLabs voice id; audio is requested as raw PCM. |

OpenRouter is listed for completeness and its panel says so: it serves chat
models only and has no speech route.

## Configuration

Settings → Remote TTS writes these `settings_store` rows; the `TTS_REMOTE_*`
environment variables override them (useful for a headless install):

| Variable | Meaning |
| --- | --- |
| `TTS_REMOTE_PROVIDER` | `openai`, `gemini`, `nvidia`, `openrouter`, `elevenlabs` or `custom` |
| `TTS_REMOTE_BASE_URL` | Provider base URL, e.g. `https://api.openai.com/v1` |
| `TTS_REMOTE_MODEL` | Model name the provider expects |
| `TTS_REMOTE_VOICE` | Voice id (OpenAI voice name, Gemini voice name, ElevenLabs voice id) |
| `TTS_REMOTE_API_KEY` | API key. Stored encrypted when set in Settings; the environment variable is never written to disk by the app. |
| `TTS_REMOTE_TIMEOUT_S` | Per-request timeout, default `120` |

Non-loopback base URLs must be HTTPS: the key travels with every request, and
plain HTTP would put it on the wire in clear text. Loopback (`http://localhost`,
`http://127.0.0.1`) is allowed for a server on your own machine.

## What it cannot do

These routes synthesize with a provider voice id, so the engine declares its
limits up front instead of failing half-way through a render:

- **No voice cloning.** A reference clip is refused with a clear message. If the
  provider offers cloning, do it on their site and paste the resulting voice id
  into the voice field (ElevenLabs works this way).
- **No voice design.** A text description is not a voice id any of these routes
  accept.
- **No quality knobs.** `num_step` and `guidance_scale` have nowhere to go in
  the request body.

Speed is passed to OpenAI-compatible servers; the Gemini and ElevenLabs routes
ignore it.

## Privacy

Your text leaves this machine and goes to the provider you configured, under
their terms and their data policy. Local engines keep everything on the device;
this one does not. VoiceStudio sends only the text and the voice id, never your
project files, reference audio or settings.
