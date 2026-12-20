"""Voice delivery segments through the Gemini API speech model (REQ-CNT-181).

One request per segment, to the Interactions endpoint with an API key or to
Vertex AI `generateContent` with a service account (REQ-CNT-202): the text
with its events as inline tags and its style as `speech_metadata`.
The WAV replies are joined with each segment's planned gap. An optional word
check re-voices, once, each segment whose words came out changed
(REQ-CNT-197).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import re
import wave
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from google.oauth2 import service_account

from src.video.delivery_plan import DeliverySegment, text_with_tags

logger = logging.getLogger(__name__)


# The joined take and each segment's length -> per segment index, the script
# words its voicing changed (REQ-CNT-197).
WordCheck = Callable[[Path, list[float]], Awaitable[dict[int, list[str]]]]


class GeminiApiTTSError(RuntimeError):
    """A segment could not be voiced; the whole voice fails."""


class _NotRetried(Exception):  # noqa: N818 - a carrier, not an error type
    """A client error a retry can't fix (bad key, bad request)."""

    def __init__(self, error: GeminiApiTTSError) -> None:
        super().__init__(str(error))
        self.error = error


def request_body(
    text: str, style: str, voice: str | None, model: str
) -> dict[str, Any]:
    content: dict[str, Any] = {"type": "text", "text": text}
    if style:
        content["annotations"] = [{"type": "speech_metadata", "style": style}]
    body: dict[str, Any] = {
        "model": model,
        "input": [{"type": "user_input", "content": [content]}],
        "response_format": {"type": "audio"},
    }
    if voice:
        body["generation_config"] = {"speech_config": [{"voice": voice}]}
    return body


def audio_of(reply: dict[str, Any]) -> bytes:
    """The WAV bytes of an Interactions reply (`steps[].content[].data`)."""
    steps = reply.get("steps") if isinstance(reply, dict) else None
    for step in steps if isinstance(steps, list) else []:
        parts = step.get("content") if isinstance(step, dict) else None
        for part in parts if isinstance(parts, list) else []:
            data = part.get("data") if isinstance(part, dict) else None
            if isinstance(data, str) and data:
                try:
                    return base64.b64decode(data, validate=True)
                except (binascii.Error, ValueError) as e:
                    raise GeminiApiTTSError(f"undecodable audio: {e}") from e
    status = reply.get("status") if isinstance(reply, dict) else None
    raise GeminiApiTTSError(f"no audio in reply (status {status!r})")


def vertex_request_body(text: str, style: str, voice: str | None) -> dict[str, Any]:
    """A Vertex AI `generateContent` request: one part, its style as
    `speech_metadata.style` (REQ-CNT-202).
    """
    part: dict[str, Any] = {"text": text}
    if style:
        part["speech_metadata"] = {"style": style}
    config: dict[str, Any] = {"responseModalities": ["AUDIO"]}
    if voice:
        config["speechConfig"] = {
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
        }
    return {"contents": [{"role": "user", "parts": [part]}], "generationConfig": config}


_PCM_RATE = re.compile(r"rate=(\d+)")


def vertex_audio_of(reply: dict[str, Any]) -> bytes:
    """The WAV bytes of a `generateContent` reply. A unary reply is a WAV
    file; raw 16-bit PCM (`audio/L16`) is wrapped in a mono WAV header.
    """
    candidates = reply.get("candidates") if isinstance(reply, dict) else None
    for candidate in candidates if isinstance(candidates, list) else []:
        content = candidate.get("content") if isinstance(candidate, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts if isinstance(parts, list) else []:
            inline = part.get("inlineData") if isinstance(part, dict) else None
            data = inline.get("data") if isinstance(inline, dict) else None
            if not isinstance(inline, dict) or not isinstance(data, str) or not data:
                continue
            try:
                audio = base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError) as e:
                raise GeminiApiTTSError(f"undecodable audio: {e}") from e
            mime = str(inline.get("mimeType", "")).lower()
            if "l16" in mime or "pcm" in mime:
                rate = _PCM_RATE.search(mime)
                return _wav_of_pcm(audio, int(rate.group(1)) if rate else 24000)
            return audio
    reason = None
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        reason = candidates[0].get("finishReason")
    raise GeminiApiTTSError(f"no audio in reply (finish reason {reason!r})")


def _wav_of_pcm(pcm: bytes, rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm)
    return buffer.getvalue()


@dataclass
class SpeechTarget:
    """Where a segment is sent and how its request and reply look."""

    url: str
    headers: Callable[[], Awaitable[dict[str, str]]]
    body: Callable[[str, str], dict[str, Any]]
    audio: Callable[[dict[str, Any]], bytes]


def api_key_target(
    endpoint: str, api_key: str, model: str, voice: str | None
) -> SpeechTarget:
    """The Gemini API Interactions endpoint, authorised by an API key."""

    async def headers() -> dict[str, str]:
        return {"x-goog-api-key": api_key}

    return SpeechTarget(
        url=endpoint,
        headers=headers,
        body=lambda text, style: request_body(text, style, voice, model),
        audio=audio_of,
    )


VERTEX_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def vertex_url(project: str, location: str, model: str) -> str:
    host = (
        "aiplatform.googleapis.com"
        if location == "global"
        else f"{location}-aiplatform.googleapis.com"
    )
    return (
        f"https://{host}/v1/projects/{project}/locations/{location}"
        f"/publishers/google/models/{model}:generateContent"
    )


def vertex_target(
    credentials_path: str, location: str, model: str, voice: str | None
) -> SpeechTarget:
    """Vertex AI `generateContent`, authorised by a service account key file
    whose project is billed (REQ-CNT-202). Raises GeminiApiTTSError when the
    file can't be read.
    """
    try:
        with open(credentials_path, encoding="utf-8") as f:
            project = json.load(f)["project_id"]
        credentials = service_account.Credentials.from_service_account_file(
            credentials_path, scopes=[VERTEX_SCOPE]
        )
    except (OSError, ValueError, KeyError, TypeError, GoogleAuthError) as e:
        raise GeminiApiTTSError(f"service account unusable: {e}") from e

    async def headers() -> dict[str, str]:
        if not credentials.valid:
            try:
                await asyncio.to_thread(credentials.refresh, Request())
            except (GoogleAuthError, OSError) as e:
                raise GeminiApiTTSError(f"token refresh failed: {e}") from e
        return {"Authorization": f"Bearer {credentials.token}"}

    return SpeechTarget(
        url=vertex_url(str(project), location, model),
        headers=headers,
        body=lambda text, style: vertex_request_body(text, style, voice),
        audio=vertex_audio_of,
    )


def join_wavs(parts: list[bytes], gaps_ms: list[int], output_path: Path) -> list[float]:
    """Concatenate WAV parts with silence after each, all one format.

    Returns each part's length in seconds, gaps excluded.
    """
    durations: list[float] = []
    params: tuple[int, int, int] | None = None
    frames: list[bytes] = []
    for i, part in enumerate(parts):
        try:
            with wave.open(io.BytesIO(part)) as w:
                p = (w.getnchannels(), w.getsampwidth(), w.getframerate())
                data = w.readframes(w.getnframes())
        except (wave.Error, EOFError) as e:
            raise GeminiApiTTSError(f"segment {i}: not a WAV reply: {e}") from e
        if params is None:
            params = p
        elif p != params:
            raise GeminiApiTTSError(f"segment {i}: format {p} differs from {params}")
        frames.append(data)
        durations.append(len(data) / (p[0] * p[1] * p[2]))
        if i < len(parts) - 1 and gaps_ms[i] > 0:
            channels, width, rate = params
            silence = b"\x80" if width == 1 else b"\x00"  # 8-bit WAV is unsigned
            frames.append(silence * (rate * gaps_ms[i] // 1000) * channels * width)
    if params is None:
        raise GeminiApiTTSError("no segments")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as out:
        out.setnchannels(params[0])
        out.setsampwidth(params[1])
        out.setframerate(params[2])
        out.writeframes(b"".join(frames))
    return durations


async def _voice_one(
    session: aiohttp.ClientSession,
    target: SpeechTarget,
    body: dict[str, Any],
    retries: int,
    retry_delay_sec: float,
) -> bytes:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            async with session.post(
                target.url,
                json=body,
                headers=await target.headers(),
            ) as resp:
                if resp.status != 200:
                    detail = (await resp.text())[:300]
                    error = GeminiApiTTSError(f"HTTP {resp.status}: {detail}")
                    if 400 <= resp.status < 500 and resp.status != 429:
                        raise _NotRetried(error)
                    raise error
                return target.audio(await resp.json())
        except (aiohttp.ClientError, TimeoutError, ValueError, GeminiApiTTSError) as e:
            last = e
            logger.warning("Gemini API speech attempt %d failed: %s", attempt + 1, e)
            if attempt < retries:
                await asyncio.sleep(retry_delay_sec)
        except _NotRetried as e:
            raise e.error from None
    raise GeminiApiTTSError(str(last))


async def synthesize_segments(
    segments: list[DeliverySegment],
    output_path: Path,
    *,
    api_key: str = "",
    model: str,
    voice: str | None,
    endpoint: str = "",
    target: SpeechTarget | None = None,
    timeout_sec: float = 120,
    retries: int = 1,
    retry_delay_sec: float = 2,
    prepare: Callable[[str], str] | None = None,
    durations_out: list[float] | None = None,
    check: WordCheck | None = None,
) -> Path:
    """Voice each segment and join them; raises GeminiApiTTSError on failure.

    `target` is where each segment goes; without one, the Interactions
    `endpoint` with `api_key`. `prepare` rewrites each segment's tagged text
    for the voice (the normalisation the other providers get) before it is
    sent. Each segment's length in seconds is appended to `durations_out`
    when one is given.
    `check` maps the joined take and its segment lengths to the words each
    segment changed; those segments are voiced once more, and what is still
    changed after that is logged and kept.
    """
    if not segments:
        raise GeminiApiTTSError("no segments")
    if target is None:
        target = api_key_target(endpoint, api_key, model, voice)
    parts: list[bytes] = []
    gaps = [s.gap_after_ms for s in segments]
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def voice_segment(i: int) -> bytes:
            text = text_with_tags(segments[i])
            if prepare is not None:
                text = prepare(text)
            body = target.body(text, segments[i].style)
            return await _voice_one(session, target, body, retries, retry_delay_sec)

        for i in range(len(segments)):
            parts.append(await voice_segment(i))
            logger.debug("Voiced segment %d of %d", i + 1, len(segments))
        durations = join_wavs(parts, gaps, output_path)
        changed = await check(output_path, durations) if check else {}
        if check and not changed:
            logger.info("Word check: every segment kept its words")
        if check and changed:
            for i, words in sorted(changed.items()):
                logger.info(
                    "Segment %d changed words (%s); voicing it again",
                    i + 1,
                    ", ".join(words),
                )
                try:
                    parts[i] = await voice_segment(i)
                except GeminiApiTTSError as e:
                    # The first take is complete; a failed retry keeps it.
                    logger.warning(
                        "Segment %d not voiced again (%s); keeping the first take",
                        i + 1,
                        e,
                    )
            durations = join_wavs(parts, gaps, output_path)
            for i, words in sorted((await check(output_path, durations)).items()):
                logger.warning(
                    "Segment %d still changes words after a second voicing: %s",
                    i + 1,
                    ", ".join(words),
                )
    if durations_out is not None:
        durations_out.extend(durations)
    return output_path
