# 0045. Gemini voices through Vertex AI

- **Status:** Held
- **Issue:** #935
- **Requirements:** REQ-CNT-202

## Context

The bundled voice profiles use `provider: gemini`, which calls the Cloud Text-to-Speech API with `gemini-2.5-flash-tts`. Google retires the Gemini 2.5 and 3.1 preview TTS models on that API (the 3.1 preview on 2027-02-28, `gemini-2.5-flash-tts` on 2027-06-15), and names `gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` as the replacements. A probe (google-cloud-texttospeech 2.36) found that the Cloud TTS API refuses both 3.8 models with HTTP 400 "model is not supported", on `v1` and `v1beta1`. Google's migration guide puts the 3.8 models on the Gemini platform API only (`generateContent`), with the style in `speech_metadata.style` on each part and angle-bracket tags (evidence: primary source, and a live probe).

The `gemini_api` provider (design 0040) already voices 3.8 models, through the Gemini API's Interactions endpoint with an API key. That path's quota is a daily request count per project, which a day of renders can exhaust. The same service account the Cloud TTS provider uses can call Vertex AI `generateContent` for both 3.8 models: a probe request with `speech_metadata.style` and a `<short pause>` tag returned a 24 kHz mono WAV, and Whisper heard the text alone.

## Goals

- A `gemini_api` profile can voice through Vertex AI with the service account, with the same segments, styles, tags, word check and fallbacks.
- No API key is needed or collected on that path.

## Non-goals

- Moving the bundled profiles to 3.8. That changes every default render's voice and ships as its own change once this backend has run a real render.
- Streaming, custom voices and multi-speaker requests.

## Design

`tts_config.gemini_api.backend` picks the endpoint: `gemini_api` (default) posts to the Interactions `endpoint` with the key in `api_key_env_var`; `vertex` posts to `https://<host>/v1/projects/<project>/locations/<vertex_location>/publishers/google/models/<model>:generateContent`, where the host is `aiplatform.googleapis.com` for `global` and `<location>-aiplatform.googleapis.com` otherwise. The project is the key file's `project_id`; the key file's path is read from `vertex_credentials_env_var` (default `GOOGLE_APPLICATION_CREDENTIALS`, the variable the Cloud TTS provider reads).

`src/video/gemini_api_tts.py` builds a `SpeechTarget` per backend: its URL, its request headers (an API key, or a bearer token refreshed from the service account when it lapses), its request body and its reply parser. A Vertex request has one part with the segment's tagged text and `speech_metadata.style`, and `generationConfig` asks for audio in the profile's prebuilt voice. A unary reply carries a WAV; raw 16-bit PCM (`audio/L16`) is wrapped in a WAV header at the rate the MIME type names. Everything after the reply (joining segments with their gaps, the word check, retries, a pinned profile's refusal to fall back) is shared.

A missing credentials variable or an unreadable key file fails the voice like a missing API key does: the provider order applies, or a pinned profile stops the render (REQ-CNT-198). `collect_producer_secrets` asks for the API key only when the backend is `gemini_api`. Each voiced take logs its backend and model, so a check of the render log shows which path spoke.

Tests: `tests/video/test_vertex_voice.py` pins the request body, the URL per location, both reply shapes and the refusals, the bearer token and its refresh, the location's form, and the manager's choice of backend.

## Alternatives considered

- **Move the bundled profiles to the API-key backend.** Every default install would need a second credential, and renders would share the Gemini API's daily request quota.
- **The google-genai SDK with `vertexai=True`.** Its `Part` model has no `speech_metadata` field in the installed release, so styles would go into the text, where the 3.8 models read them aloud. Plain REST keeps the request shape the Interactions path already uses.
- **Keep Cloud TTS on the 3.1 preview.** It retires before the 2.5 model does.

## Rollout

The backend ships set to `gemini_api`, so nothing changes until an installation sets `backend: vertex` on a profile set that uses `provider: gemini_api`. Turn it on after one real render through Vertex AI matches a render through the API key: the same voice, the same tags honoured, no style read aloud. The bundled profiles then move to `gemini-3.8-flash-tts` on this backend in a separate change (#935).

Remove the switch when: never; the two backends bill and limit differently, and an installation picks the one it has credentials for.

## As built

As designed. The location must be lowercase letters, digits and hyphens, so wrong case, a space or a slash fails at config load; a misspelled region name still fails at the first request. Only `global` was run live.

A real voiceover step through the `vertex` backend on a 3.8 profile at `global`: the joined take was a 24 kHz mono WAV (a single probe request had replied `audio/wav`), the transcript matched the script word for word with no style read aloud, and the log named the backend. The tag and normalisation probes in `tools/` still call the API-key endpoint only (#945).

## Open questions

- Vertex AI's request quota for the 3.8 TTS models on a new project, measured on a day of renders.
