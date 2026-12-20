"""Text-to-Speech (TTS) Module

This module provides a unified interface for generating speech from text using multiple
TTS providers. It implements a multi-provider architecture with automatic fallback
mechanisms to ensure reliable speech generation even when a primary provider fails.

Supported TTS providers:
- Google Cloud Text-to-Speech: High-quality cloud-based TTS with many voices
- Coqui TTS: Local open-source TTS for offline generation

Features:
- Asynchronous generation for improved performance
- Automatic provider fallback on failure
- Voice selection based on language, gender, and quality preferences
- Configurable speech parameters (pitch, rate, volume)
- Debug output for troubleshooting

The module dynamically checks for available providers at runtime and gracefully
disables those that aren't available, with appropriate logging.
"""

import asyncio
import hashlib
import html
import importlib.util
import logging
import os
import random
import re
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from src.utils import ensure_dirs_exist
from src.utils.circuit_breaker import google_stt_circuit_breaker
from src.utils.retry import retry_network
from src.video.config import (
    CoquiTTSSettings,
    GoogleCloudTTSSettings,
    GoogleCloudVoiceCriteria,
    PausePlan,
    TextMarkupRule,
    TTSConfig,
    VoiceProfileConfig,
)

# Configure module logger
from src.video.delivery_plan import (
    DeliveryPlan,
    DeliverySegment,
    segment_changes,
    with_base_style,
    with_style_suffix,
)
from src.video.gemini_api_tts import (
    GeminiApiTTSError,
    synthesize_segments,
    vertex_target,
)
from src.video.vocal_events import event_windows

logger = logging.getLogger(__name__)

# A take's words with `word`, `start_time` and `end_time` (REQ-CNT-197).
Transcriber = Callable[[Path], Awaitable[list[dict[str, Any]]]]

# Provider availability flags - set dynamically during import
GOOGLE_CLOUD_AVAILABLE = False
COQUI_AVAILABLE = False
AIOFILES_AVAILABLE = False

# Global variables for conditional imports
Voice: Any = None
GoogleAPIError: Any = None
FailedPreconditionError: Any = None
DeadlineExceededError: Any = None
DefaultCredentialsError: Any = None
texttospeech: Any = None

# Try to import Google Cloud TTS dependencies
try:
    import google.cloud.texttospeech_v1 as texttospeech
    from google.api_core.exceptions import (
        DeadlineExceeded,
        FailedPrecondition,
        GoogleAPIError,
    )
    from google.auth.exceptions import DefaultCredentialsError

    GOOGLE_CLOUD_AVAILABLE = True
    Voice = texttospeech.types.Voice
    # Map to the actual exception classes
    DeadlineExceededError = DeadlineExceeded
    FailedPreconditionError = FailedPrecondition
except (ImportError, AttributeError) as e:
    logger.warning(
        "Google Cloud Text-to-Speech import failed: %s. This provider will be "
        "disabled.",
        e,
    )

    # Dummy classes for when Google Cloud TTS is not available
    # These allow the rest of the code to function without excessive conditionals
    class DummyVoice:
        """Dummy Voice class that mimics the structure of
        google.cloud.texttospeech_v1.types.Voice
        """

        name: str = "Dummy Voice"
        language_codes: list[str] = []
        ssml_gender: Any | None = None

    class DummyGoogleAPIError(Exception):
        """Dummy exception for Google API errors"""

        pass

    class DummyFailedPreconditionError(Exception):
        """Dummy exception for precondition failures"""

        pass

    class DummyDeadlineExceededError(Exception):
        """Dummy exception for deadline exceeded errors"""

        pass

    class DummyDefaultCredentialsError(Exception):
        """Dummy exception for credential errors"""

        pass

    # Use dummy classes directly to avoid type conflicts
    Voice = DummyVoice
    GoogleAPIError = DummyGoogleAPIError
    FailedPreconditionError = DummyFailedPreconditionError
    DeadlineExceededError = DummyDeadlineExceededError
    DefaultCredentialsError = DummyDefaultCredentialsError


# Coqui TTS availability is checked without actually importing the package.
# The TTS package transitively loads torch, and torch's overrides module
# raises `RuntimeError("function '_has_torch_function' already has a docstring")`
# when reimported under pytest-cov instrumentation. Deferring the real import
# to first use (see _load_coqui_tts_class) keeps coverage runs that don't
# exercise Coqui TTS off that path.
COQUI_AVAILABLE = importlib.util.find_spec("TTS") is not None
if not COQUI_AVAILABLE:
    logger.debug("Coqui TTS library not available; this provider will be disabled.")
_TTS_CLASS: Any = None  # populated lazily on first use


def _load_coqui_tts_class() -> Any | None:
    """Lazy-import the TTS class on first use, cached afterwards.

    Returns None when Coqui isn't installed or when the import raises
    (e.g. torch/runtime issues). Callers should treat None the same as
    `not COQUI_AVAILABLE`.
    """
    global _TTS_CLASS
    if _TTS_CLASS is not None:
        return _TTS_CLASS
    if not COQUI_AVAILABLE:
        return None
    try:
        from TTS.api import TTS as _TTS

        _TTS_CLASS = _TTS
        return _TTS_CLASS
    except (ImportError, OSError) as e:
        logger.warning("Coqui TTS load failed at first use: %s. Provider disabled.", e)
        return None


try:
    import aiofiles

    AIOFILES_AVAILABLE = True
except ImportError:
    logger.critical(
        "The 'aiofiles' library is required for async file operations. "
        "Please install it."
    )
    AIOFILES_AVAILABLE = False

    class Aiofiles:
        @staticmethod
        async def open(*_args: Any, **_kwargs: Any) -> Any:
            raise NotImplementedError("aiofiles library not installed.")


coqui_tts_lock = threading.Lock()
_global_coqui_tts_model: Any | None = None
_global_google_cloud_client: Any | None = None
_cached_google_cloud_voices: list[Voice] | None = None


def _initialize_coqui_tts_model(settings: CoquiTTSSettings) -> Any | None:
    global _global_coqui_tts_model
    with coqui_tts_lock:
        tts_class = _load_coqui_tts_class()
        if tts_class is None:
            return None
        if _global_coqui_tts_model is not None:
            return _global_coqui_tts_model
        try:
            logger.info("Loading Coqui TTS model: %s", settings.model_name)
            # Use configurable GPU setting
            from src.video.config import config

            use_gpu = (
                config.audio_processing.coqui_gpu_enabled
                if hasattr(config, "audio_processing") and config.audio_processing
                else os.getenv("COQUI_TTS_GPU", "false").lower() == "true"
            )
            _global_coqui_tts_model = tts_class(
                model_name=settings.model_name, progress_bar=False, gpu=use_gpu
            )
            logger.info("Coqui TTS model loaded: %s", settings.model_name)
        except Exception as e:
            logger.exception(
                "Failed to load Coqui TTS model '%s': %s",
                settings.model_name,
                e,
            )
            _global_coqui_tts_model = None
        return _global_coqui_tts_model


def _generate_coqui_speech_sync(
    text: str, file_path: str, model: Any, settings: CoquiTTSSettings
):
    with coqui_tts_lock:
        kwargs: dict[str, Any] = {"text": text, "file_path": file_path}
        if settings.speaker_name:
            kwargs["speaker"] = settings.speaker_name
        try:
            model.tts_to_file(**kwargs)
        except Exception as e:
            logger.exception("Error during Coqui TTS call: %s", e)
            raise


async def _initialize_google_cloud_client():
    global _global_google_cloud_client
    if not GOOGLE_CLOUD_AVAILABLE or not texttospeech:
        return
    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not credentials_path or not os.path.exists(credentials_path):
        logger.error("GOOGLE_APPLICATION_CREDENTIALS not set or file not found.")
        return
    if _global_google_cloud_client is None:
        try:
            logger.info("Initializing Google Cloud TTS client...")
            _global_google_cloud_client = (
                texttospeech.TextToSpeechAsyncClient.from_service_account_file(
                    filename=credentials_path
                )
            )
            logger.info("Google Cloud TTS client initialized.")
        except Exception as e:
            logger.exception("Failed to initialize Google Cloud TTS client: %s", e)
            _global_google_cloud_client = None


async def _fetch_available_voices() -> list[Voice] | None:
    global _cached_google_cloud_voices
    if _cached_google_cloud_voices is not None:
        return _cached_google_cloud_voices
    if _global_google_cloud_client is None:
        await _initialize_google_cloud_client()
        if _global_google_cloud_client is None:
            return None
    try:
        logger.info("Fetching available Google Cloud TTS voices...")
        response = await _global_google_cloud_client.list_voices()
        _cached_google_cloud_voices = list(response.voices) if response else []
        logger.info("Fetched %s voices.", len(_cached_google_cloud_voices))
        return _cached_google_cloud_voices
    except Exception as e:
        logger.exception("Failed to fetch voices: %s", e)
        return None


def _filter_and_select_voice(
    voices: list[Voice],
    criteria_list: list[GoogleCloudVoiceCriteria],
    product_id: str | None = None,
) -> Voice | None:
    if not voices or not criteria_list:
        return None
    ssml_gender_enum = (
        texttospeech.SsmlVoiceGender
        if GOOGLE_CLOUD_AVAILABLE and texttospeech
        else None
    )
    candidate_voices: list[Voice] = []
    for voice in voices:
        for criteria in criteria_list:
            match = True
            if criteria.language_code and not any(
                lc.lower().startswith(criteria.language_code.lower())
                for lc in voice.language_codes
            ):
                match = False
            if (
                match
                and criteria.name_contains
                and criteria.name_contains.lower() not in voice.name.lower()
            ):
                match = False
            if match and criteria.ssml_gender and ssml_gender_enum:
                criteria_gender_enum = getattr(
                    ssml_gender_enum, criteria.ssml_gender.upper(), None
                )
                if voice.ssml_gender != criteria_gender_enum:
                    match = False
            if match:
                candidate_voices.append(voice)
                break
    if not candidate_voices:
        logger.warning("No voices found matching criteria.")
        return None

    # Prioritize Chirp 3 HD voices if available
    chirp3_voices = [v for v in candidate_voices if "Chirp3" in v.name]
    chirp_voices = [
        v for v in candidate_voices if "Chirp" in v.name and "Chirp3" not in v.name
    ]
    neural2_voices = [v for v in candidate_voices if "Neural2" in v.name]

    logger.debug(
        "Voice selection breakdown: %s total candidates, Chirp 3 HD: %s, Chirp: %s, "
        "Neural2: %s",
        len(candidate_voices),
        len(chirp3_voices),
        len(chirp_voices),
        len(neural2_voices),
    )

    # Build a deterministic RNG when product_id is provided
    if product_id:
        hash_obj = hashlib.md5(product_id.encode(), usedforsecurity=False)
        voice_seed = int(hash_obj.hexdigest()[24:32], 16)
        rng = random.Random(voice_seed)  # noqa: S311
    else:
        rng = random.Random()  # noqa: S311

    # Select from highest priority group available
    if chirp3_voices:
        selected_voice = rng.choice(chirp3_voices)
        logger.info("Selected Chirp 3 HD voice: %s", selected_voice.name)
    elif chirp_voices:
        selected_voice = rng.choice(chirp_voices)
        logger.info("Selected Chirp voice: %s", selected_voice.name)
    elif neural2_voices:
        selected_voice = rng.choice(neural2_voices)
        logger.info("Selected Neural2 voice: %s", selected_voice.name)
    else:
        selected_voice = rng.choice(candidate_voices)
        logger.info("Selected standard voice: %s", selected_voice.name)

    gender_name = (
        ssml_gender_enum(selected_voice.ssml_gender).name
        if ssml_gender_enum
        else "Unknown"
    )
    logger.info(
        "Final TTS voice selection: %s (Gender: %s)", selected_voice.name, gender_name
    )
    return selected_voice


@google_stt_circuit_breaker
async def _generate_google_cloud_speech(
    text: str,
    output_path: Path,
    settings: GoogleCloudTTSSettings,
    product_id: str | None = None,
    voice_criteria_override: list[GoogleCloudVoiceCriteria] | None = None,
    speaking_rate_override: float | None = None,
    pitch_override: float | None = None,
    errors_out: list[str] | None = None,
) -> tuple[Path | None, str | None]:
    """Each reason no audio came back is appended to `errors_out` when given."""
    errors = errors_out if errors_out is not None else []
    if not GOOGLE_CLOUD_AVAILABLE or not AIOFILES_AVAILABLE:
        errors.append("the Google Cloud TTS libraries are not installed")
        return None, None
    if _global_google_cloud_client is None:
        await _initialize_google_cloud_client()
        if _global_google_cloud_client is None:
            errors.append("the Google Cloud TTS client could not be created")
            return None, None
    available_voices = await _fetch_available_voices()
    if not available_voices:
        errors.append("Google Cloud TTS listed no voices")
        return None, None
    criteria = voice_criteria_override or settings.voice_selection_criteria
    selected_voice = _filter_and_select_voice(
        available_voices, criteria, product_id=product_id
    )
    if not selected_voice:
        errors.append("no Google Cloud voice matches the voice criteria")
        return None, None

    ensure_dirs_exist(output_path)
    # Use SSML with break at the end to prevent last word truncation
    break_time_ms = int(settings.last_word_buffer_sec * 1000)
    escaped_text = html.escape(text)
    ssml_text = f"<speak>{escaped_text}<break time='{break_time_ms}ms'/></speak>"
    synthesis_input = texttospeech.SynthesisInput(ssml=ssml_text)
    voice_params = texttospeech.VoiceSelectionParams(
        language_code=selected_voice.language_codes[0],
        name=selected_voice.name,
    )
    # Use configurable audio encoding
    from src.video.config import config

    encoding_name = (
        config.audio_processing.google_tts_audio_encoding
        if hasattr(config, "audio_processing") and config.audio_processing
        else "LINEAR16"
    )
    audio_encoding = getattr(
        texttospeech.AudioEncoding, encoding_name, texttospeech.AudioEncoding.LINEAR16
    )

    effective_rate = (
        speaking_rate_override
        if speaking_rate_override is not None
        else settings.speaking_rate
    )
    effective_pitch = pitch_override if pitch_override is not None else settings.pitch

    audio_config = texttospeech.AudioConfig(
        audio_encoding=audio_encoding,
        speaking_rate=effective_rate,
        pitch=effective_pitch,
        volume_gain_db=settings.volume_gain_db,
    )
    request = texttospeech.SynthesizeSpeechRequest(
        input=synthesis_input, voice=voice_params, audio_config=audio_config
    )

    logger.info("Calling Google Cloud TTS API for text (length: %s)", len(text))
    for attempt in range(settings.api_max_retries + 1):
        try:
            response = await asyncio.wait_for(
                _global_google_cloud_client.synthesize_speech(request=request),
                timeout=settings.api_timeout_sec,
            )
            async with aiofiles.open(output_path, "wb") as out_file:
                await out_file.write(response.audio_content)
            if not output_path.exists() or output_path.stat().st_size == 0:
                raise OSError("Generated voiceover file is empty.")
            logger.info("Google Cloud voiceover created: %s", output_path)
            return output_path, selected_voice.name
        except (
            OSError,
            GoogleAPIError,
            DeadlineExceededError,
            FailedPreconditionError,
            DefaultCredentialsError,
        ) as e:
            logger.error(
                "TTS API error (attempt %s): %s",
                attempt + 1,
                e,
                exc_info=settings.debug,
            )
            errors.append(str(e) or type(e).__name__)
            if (
                isinstance(e, DefaultCredentialsError)
                or attempt >= settings.api_max_retries
            ):
                break
            await asyncio.sleep(settings.api_retry_delay_sec)
        except TimeoutError:
            logger.error("TTS API call timed out (attempt %s).", attempt + 1)
            errors.append("timed out")
            if attempt >= settings.api_max_retries:
                break
            await asyncio.sleep(settings.api_retry_delay_sec)
        except Exception as e:
            logger.exception("Unexpected TTS error (attempt %s): %s", attempt + 1, e)
            errors.append(str(e) or type(e).__name__)
            if attempt >= settings.api_max_retries:
                break
            await asyncio.sleep(settings.api_retry_delay_sec)

    if output_path.exists():
        output_path.unlink(missing_ok=True)
    return None, None


# Cloud TTS models that take a style prompt in SynthesisInput.prompt.
STYLE_PROMPT_MODELS = frozenset({"gemini-2.5-flash-tts", "gemini-2.5-pro-tts"})


def _style_prompt_to_send(profile: VoiceProfileConfig) -> str | None:
    """Return the profile's style prompt when it is safe to send, else None.

    Safe means a model that takes a prompt and a prompt in instruction form,
    ending in a colon ("Say the following calmly:"); a descriptive one
    ("Warm but grounded.") is read aloud, so it is skipped with a warning.
    """
    prompt = (profile.style_prompt or "").strip()
    if not prompt or profile.gemini_model_name not in STYLE_PROMPT_MODELS:
        return None
    if not prompt.endswith(":"):
        logger.warning(
            "Style prompt not sent: it doesn't end in a colon, and a "
            "descriptive prompt is read aloud (%s)",
            prompt[:60],
        )
        return None
    return prompt


@google_stt_circuit_breaker
async def _generate_gemini_speech(
    text: str,
    output_path: Path,
    settings: GoogleCloudTTSSettings,
    profile: VoiceProfileConfig,
    product_id: str | None = None,
    send_style_prompt: bool = False,
    errors_out: list[str] | None = None,
) -> tuple[Path | None, str | None]:
    """Generate speech using Gemini TTS (same API, with prompt field for style).

    Each failed attempt's error is appended to `errors_out` when given.

    Gemini voices use simple names (Kore, Charon, Aoede, Puck, etc.)
    and require model_name on VoiceSelectionParams. Also requires
    Vertex AI API enabled on the GCP project.
    """
    if not GOOGLE_CLOUD_AVAILABLE or not AIOFILES_AVAILABLE:
        return None, None
    if _global_google_cloud_client is None:
        await _initialize_google_cloud_client()
        if _global_google_cloud_client is None:
            return None, None
    available_voices = await _fetch_available_voices()
    if not available_voices:
        if errors_out is not None:
            errors_out.append("Google Cloud TTS listed no voices")
        return None, None

    # Gemini voices use simple names (no "en-US-" prefix), so filter separately
    lang = settings.language_code
    criteria = profile.voice_criteria
    if not criteria:
        criteria = [
            GoogleCloudVoiceCriteria(
                language_code=lang,
                ssml_gender=None,
                name_contains=None,
            )
        ]

    # Filter for Gemini-compatible voices (simple names, no locale prefix)
    gemini_voices = [
        v
        for v in available_voices
        if "-" not in v.name  # Gemini voices: Kore, Charon, Aoede, Puck...
        and any(lc.startswith(lang) for lc in v.language_codes)
    ]
    if not gemini_voices:
        logger.warning("No Gemini voices found in voice catalog")
        return None, None

    selected_voice = _filter_and_select_voice(
        gemini_voices, criteria, product_id=product_id
    )
    if not selected_voice:
        return None, None

    ensure_dirs_exist(output_path)

    # The style prompt goes in the request's own `prompt` field, never into
    # the text (REQ-CNT-185). Only an instruction ending in a colon is sent:
    # a descriptive prompt was read aloud in every probe take.
    prompt = _style_prompt_to_send(profile) if send_style_prompt else None
    if prompt:
        synthesis_input = texttospeech.SynthesisInput(text=text, prompt=prompt)
    else:
        synthesis_input = texttospeech.SynthesisInput(text=text)

    voice_params = texttospeech.VoiceSelectionParams(
        language_code=selected_voice.language_codes[0],
        name=selected_voice.name,
        model_name=profile.gemini_model_name,
    )

    from src.video.config import config

    encoding_name = (
        config.audio_processing.google_tts_audio_encoding
        if hasattr(config, "audio_processing") and config.audio_processing
        else "LINEAR16"
    )
    audio_encoding = getattr(
        texttospeech.AudioEncoding, encoding_name, texttospeech.AudioEncoding.LINEAR16
    )

    effective_rate = (
        profile.speaking_rate
        if profile.speaking_rate is not None
        else settings.speaking_rate
    )
    effective_pitch = profile.pitch if profile.pitch is not None else settings.pitch

    audio_config = texttospeech.AudioConfig(
        audio_encoding=audio_encoding,
        speaking_rate=effective_rate,
        pitch=effective_pitch,
        volume_gain_db=settings.volume_gain_db,
    )
    request = texttospeech.SynthesizeSpeechRequest(
        input=synthesis_input, voice=voice_params, audio_config=audio_config
    )

    logger.info(
        "Calling Gemini TTS API (voice: %s, style: %s)",
        selected_voice.name,
        profile.style_prompt[:60] if profile.style_prompt else "none",
    )
    for attempt in range(settings.api_max_retries + 1):
        try:
            response = await asyncio.wait_for(
                _global_google_cloud_client.synthesize_speech(request=request),
                timeout=settings.api_timeout_sec,
            )
            async with aiofiles.open(output_path, "wb") as out_file:
                await out_file.write(response.audio_content)
            if not output_path.exists() or output_path.stat().st_size == 0:
                raise OSError("Generated voiceover file is empty.")
            logger.info("Gemini TTS voiceover created: %s", output_path)
            return output_path, selected_voice.name
        except (
            OSError,
            GoogleAPIError,
            DeadlineExceededError,
            FailedPreconditionError,
            DefaultCredentialsError,
        ) as e:
            if errors_out is not None:
                # A timeout is an OSError with no message.
                errors_out.append(str(e) or type(e).__name__)
            logger.error(
                "Gemini TTS error (attempt %d): %s",
                attempt + 1,
                e,
                exc_info=settings.debug,
            )
            if (
                isinstance(e, DefaultCredentialsError)
                or attempt >= settings.api_max_retries
            ):
                break
            await asyncio.sleep(settings.api_retry_delay_sec)
        except TimeoutError:
            if errors_out is not None:
                errors_out.append("timed out")
            logger.error("Gemini TTS call timed out (attempt %d).", attempt + 1)
            if attempt >= settings.api_max_retries:
                break
            await asyncio.sleep(settings.api_retry_delay_sec)
        except Exception as e:
            if errors_out is not None:
                errors_out.append(str(e))
            logger.exception(
                "Unexpected Gemini TTS error (attempt %d): %s",
                attempt + 1,
                e,
            )
            if attempt >= settings.api_max_retries:
                break
            await asyncio.sleep(settings.api_retry_delay_sec)

    if output_path.exists():
        output_path.unlink(missing_ok=True)
    return None, None


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def normalise_for_tts(text: str, settings: Any) -> str:
    """`text` with the configured misread strings rewritten for the voice.

    A unit is rewritten only straight after a digit, with an optional space or
    hyphen between ("5000mAh", "65 W", "1.83-inch"), so the same letters
    inside a word ("Watch") stay. A lexicon term is rewritten only as a whole
    term.
    """
    if not settings.enabled:
        return text
    for unit, spoken in settings.units.items():
        text = re.sub(
            rf"(?<=\d)[ -]?{re.escape(unit)}(?![\w-])",
            " " + spoken.replace("\\", r"\\"),
            text,
        )
    for term, spoken in settings.lexicon.items():
        text = re.sub(
            rf"(?<![\w-]){re.escape(term)}(?![\w-])",
            spoken.replace("\\", r"\\"),
            text,
        )
    return text


def spoken_script(script: str | None, tts_config: Any) -> str | None:
    """The script as the voice says it, for captions built from the script.

    Captions are transcribed from the audio, but a run whose speech-to-text
    returns no timings falls back to the script; that copy must match what
    was said. With normalisation off it is the script itself.
    """
    if script is None:
        return None
    return normalise_for_tts(script, tts_config.tts_normalisation)


def apply_pause_plan(text: str, plan: PausePlan, seed_key: str | None) -> str:
    """Insert the plan's pause tags at sentence and paragraph boundaries.

    A line break is a paragraph boundary, since the scripts carry their beats
    as lines. The first boundary follows the hook, the last one precedes the
    closing line, and each of those takes its own tag even where it also ends
    a paragraph; every other one takes the paragraph or sentence pause, and
    the jittered share of sentence pauses becomes none or the paragraph
    pause, half each. The jitter is
    seeded by `seed_key` (the product id), so a product renders the same
    pauses every time; with no key it is not applied at all rather than
    drawn at random, which would make a render irreproducible.
    """
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    sentences: list[tuple[str, bool]] = []  # (sentence, ends its paragraph)
    for para in paragraphs:
        parts = [s for s in _SENTENCE_END.split(para) if s]
        sentences.extend((s, i == len(parts) - 1) for i, s in enumerate(parts))
    if len(sentences) < 2:
        return text

    rng = None
    if seed_key and plan.jitter > 0:
        digest = hashlib.md5(f"{seed_key}:pauses".encode(), usedforsecurity=False)
        rng = random.Random(int(digest.hexdigest()[:8], 16))  # noqa: S311

    last_gap = len(sentences) - 2
    out: list[str] = []
    for i, (sentence, ends_paragraph) in enumerate(sentences):
        out.append(sentence)
        if i > last_gap:
            break
        if i == 0:
            tag = plan.after_hook
        elif i == last_gap:
            tag = plan.before_last
        elif ends_paragraph:
            tag = plan.paragraph
        else:
            tag = plan.sentence
            if rng is not None:
                draw = rng.random()
                if draw < plan.jitter / 2:
                    tag = ""
                elif draw < plan.jitter:
                    tag = plan.paragraph
        # A paragraph end keeps its line break, so a hook line with no full
        # stop is not run into the next sentence when no tag separates them.
        separator = "\n" if ends_paragraph else " "
        out.append(f" {tag}{separator}" if tag else separator)
    return "".join(out)


class PinnedVoiceError(RuntimeError):
    """A pinned voice profile failed and `pinned_voice_fallback` is off."""


class TTSManager:
    """Manages text-to-speech generation across multiple providers.

    This class orchestrates the process of converting text to speech using multiple
    TTS providers in a prioritized order. It handles provider selection, fallback logic,
    and error recovery to ensure reliable speech generation.

    The manager attempts each configured provider in the order specified in the config,
    falling back to the next provider if one fails. This provides resilience against
    API outages, credential issues, or other provider-specific problems.

    Attributes
    ----------
        config (TTSConfig): Configuration for all TTS providers and settings
        secrets (dict[str, str]): API keys and credentials for TTS services

    """

    def __init__(
        self,
        config: TTSConfig,
        secrets: dict[str, str],
        product_id: str | None = None,
        voice_profile_override: str | None = None,
    ):
        self.config = config
        self.secrets = secrets
        self.product_id = product_id
        self.voice_profile_override = voice_profile_override
        # Populated after generate_speech() for metadata tracking
        self.selected_profile_name: str | None = None
        self.selected_voice_name: str | None = None
        # The voiced plan's event windows, set by a gemini_api take only
        # (REQ-CNT-183).
        self.vocal_event_windows: list[dict[str, Any]] = []
        # Set by _select_voice_profile: the profile came from the CLI flag or
        # default_voice_profile rather than a pool or a random pick.
        self.profile_pinned = False
        self._voice_error: str | None = None

    def voice_profile(self) -> VoiceProfileConfig | None:
        """The profile this manager would voice with."""
        return self._select_voice_profile()[1]

    def _select_voice_profile(self) -> tuple[str | None, VoiceProfileConfig | None]:
        """Select a voice profile, deterministic by product_id when available."""
        if not self.config.voice_profiles_enabled or not self.config.voice_profiles:
            return None, None

        # CLI override takes priority
        if self.voice_profile_override:
            if self.voice_profile_override in self.config.voice_profiles:
                logger.info(
                    "Using CLI voice profile override: '%s'",
                    self.voice_profile_override,
                )
                self.profile_pinned = True
                return self.voice_profile_override, self.config.voice_profiles[
                    self.voice_profile_override
                ]
            logger.warning(
                "Voice profile override '%s' not found, falling back",
                self.voice_profile_override,
            )

        # Explicit pool wins next: use it for random selection (testing path).
        # Otherwise honor default_voice_profile if set (pinned voice).
        # Final fallback: random across all profiles (back-compat).
        if self.config.voice_profile_pool:
            pool = [
                p
                for p in self.config.voice_profile_pool
                if p in self.config.voice_profiles
            ]
        elif self.config.default_voice_profile:
            pinned = self.config.default_voice_profile
            if pinned in self.config.voice_profiles:
                logger.info("Using default voice profile: '%s'", pinned)
                self.profile_pinned = True
                return pinned, self.config.voice_profiles[pinned]
            logger.warning(
                "default_voice_profile '%s' not found in voice_profiles, "
                "falling back to random selection",
                pinned,
            )
            pool = list(self.config.voice_profiles.keys())
        else:
            pool = list(self.config.voice_profiles.keys())

        if not pool:
            return None, None

        if self.product_id:
            hash_obj = hashlib.md5(self.product_id.encode(), usedforsecurity=False)
            seed = int(hash_obj.hexdigest()[16:24], 16)
            rng = random.Random(seed)  # noqa: S311
            name = rng.choice(pool)
        else:
            name = random.choice(pool)  # noqa: S311

        logger.info(
            "Selected voice profile '%s' for product '%s'", name, self.product_id
        )
        return name, self.config.voice_profiles[name]

    # Regex to strip Gemini inline markup like [short pause], [whispering], etc.
    # [medium pause] was missing, so a fallback provider would have read it
    # aloud once a pause plan started emitting it.
    # Trailing spaces only, not newlines: a pause plan ends a paragraph with
    # "tag\n", and eating the break would run an unpunctuated line into the
    # next one on the fallback voice.
    _MARKUP_PATTERN = re.compile(
        r"\[(?:short |medium |long )?pause\][^\S\n]*|\[\w+\][^\S\n]*"
    )

    @staticmethod
    def _apply_markup_rules(text: str, rules: list[TextMarkupRule]) -> str:
        """Insert inline markup into text based on profile rules."""
        for rule in rules:

            def _replacer(
                m: re.Match[str],
                b: str = rule.insert_before,
                a: str = rule.insert_after,
            ) -> str:
                return b + m.group(0) + a

            text = re.sub(rule.pattern, _replacer, text)
        return text

    @classmethod
    def _strip_markup(cls, text: str) -> str:
        """Remove Gemini inline markup tags so they aren't spoken literally."""
        return cls._MARKUP_PATTERN.sub("", text)

    async def _generate_gemini_api(
        self,
        profile: VoiceProfileConfig,
        text: str,
        plan: DeliveryPlan | None,
        output_path: Path,
        transcribe: Transcriber | None = None,
    ) -> Path | None:
        """Voice through the Gemini API speech model (REQ-CNT-181): the plan's
        segments, or the script as one segment with the profile's style.

        The plan's tags are inserted here, in the request text only
        (REQ-CNT-184); nothing returned carries them.
        """
        settings = self.config.gemini_api
        target = None
        api_key = ""
        if settings.backend == "vertex":
            credentials = os.getenv(settings.vertex_credentials_env_var, "")
            if not credentials:
                self._voice_error = f"{settings.vertex_credentials_env_var} is not set"
                logger.warning("Vertex AI voice skipped: %s", self._voice_error)
                return None
            try:
                target = vertex_target(
                    credentials,
                    settings.vertex_location,
                    profile.gemini_model_name,
                    profile.voice_name,
                )
            except GeminiApiTTSError as e:
                self._voice_error = str(e)
                logger.warning("Vertex AI voice skipped: %s", e)
                return None
        else:
            api_key = self.secrets.get(settings.api_key_env_var, "")
            if not api_key:
                self._voice_error = f"{settings.api_key_env_var} is not set"
                logger.warning("Gemini API voice skipped: %s", self._voice_error)
                return None
        logger.info(
            "Gemini voice backend: %s (model %s)",
            settings.backend,
            profile.gemini_model_name,
        )
        if plan is not None and plan.segments:
            segments = with_base_style(plan.segments, profile.base_style)
        elif profile.base_style.strip():
            segments = with_base_style([DeliverySegment(text=text)], profile.base_style)
        else:
            segments = [DeliverySegment(text=text, style=profile.style_prompt or "")]
        segments = with_style_suffix(
            segments, self.config.performed_delivery.style_suffix
        )
        durations: list[float] = []
        check = None
        if transcribe is not None:

            async def check(path: Path, lengths: list[float]) -> dict[int, list[str]]:
                return segment_changes(segments, lengths, await transcribe(path))

        try:
            path = await synthesize_segments(
                segments,
                output_path,
                api_key=api_key,
                model=profile.gemini_model_name,
                voice=profile.voice_name,
                endpoint=settings.endpoint,
                target=target,
                timeout_sec=settings.api_timeout_sec,
                retries=settings.api_max_retries,
                retry_delay_sec=settings.api_retry_delay_sec,
                prepare=lambda t: normalise_for_tts(t, self.config.tts_normalisation),
                durations_out=durations,
                check=check,
            )
        except GeminiApiTTSError as e:
            self._voice_error = str(e)
            logger.warning("Gemini API voice failed: %s", e)
            output_path.unlink(missing_ok=True)
            return None
        self.vocal_event_windows = event_windows(segments, durations)
        return path

    async def generate_speech(
        self,
        text: str,
        output_path: Path,
        delivery_plan: DeliveryPlan | None = None,
        transcribe: Transcriber | None = None,
    ) -> Path | None:
        """Generate speech from text, selecting voice profile and provider.

        A `delivery_plan` and `transcribe` are used only by a `gemini_api`
        profile: `transcribe` returns a take's words with their times, for the
        word check that re-voices a changed segment (REQ-CNT-197).
        """
        self.vocal_event_windows = []
        self._voice_error = None
        if not text.strip():
            logger.warning("Empty text provided to TTS.")
            return None
        ensure_dirs_exist(output_path)

        profile_name, profile = self._select_voice_profile()
        self.selected_profile_name = profile_name

        # A pause plan replaces the profile's markup rules; otherwise apply
        # the rules if the profile defines them.
        # A gemini_api profile voices the written script and its plan's gaps;
        # the pause plan and markup rules are for the Cloud TTS models.
        markup_profile = (
            profile if profile and profile.provider != "gemini_api" else None
        )
        markup_rules = markup_profile.markup_rules if markup_profile else []
        pause_plan = markup_profile.pause_plan if markup_profile else None
        # The voice's copy only: the caller's script, the script file and
        # the state keep the written form.
        processed_text = normalise_for_tts(text, self.config.tts_normalisation)
        if processed_text != text:
            logger.info("Rewrote misread strings for the voice")
        if pause_plan is not None:
            processed_text = apply_pause_plan(
                processed_text, pause_plan, self.product_id
            )
            logger.info("Applied the pause plan of voice profile '%s'", profile_name)
        elif markup_rules:
            processed_text = self._apply_markup_rules(processed_text, markup_rules)
            logger.debug(
                "Applied %d markup rules from profile '%s'",
                len(markup_rules),
                profile_name,
            )
        has_markup = pause_plan is not None or bool(markup_rules)

        # Try Gemini provider first if profile requests it
        if profile and profile.provider == "gemini" and self.config.google_cloud:
            gemini_errors: list[str] = []
            try:
                path, voice_name = await _generate_gemini_speech(
                    processed_text,
                    output_path,
                    self.config.google_cloud,
                    profile,
                    product_id=self.product_id,
                    send_style_prompt=self.config.send_style_prompt,
                    errors_out=gemini_errors,
                )
                if path:
                    self.selected_voice_name = voice_name
                    logger.info("Gemini TTS succeeded (profile: %s).", profile_name)
                    return path
                if gemini_errors:
                    self._voice_error = gemini_errors[-1]
            except Exception as e:
                self._voice_error = str(e)
                logger.warning("Gemini TTS failed: %s", e)
            self._refuse_fallback(profile_name)

        if profile and profile.provider == "gemini_api":
            # The written script: the provider normalises each segment once,
            # and the pause plan's square tags are for the Cloud TTS model,
            # while this model reads text strictly.
            path = await self._generate_gemini_api(
                profile, text, delivery_plan, output_path, transcribe
            )
            if path:
                self.selected_voice_name = (
                    profile.voice_name or f"{profile.gemini_model_name} default"
                )
                logger.info("Gemini API TTS succeeded (profile: %s).", profile_name)
                return path
            self._refuse_fallback(profile_name)

        # Strip markup before falling back to non-Gemini providers
        # (SSML and Coqui would speak "[short pause]" literally)
        fallback_text = (
            self._strip_markup(processed_text) if has_markup else processed_text
        )

        # Standard provider fallback loop. A pinned profile on one of these
        # providers keeps to its own provider when fallback is off.
        providers = self.config.provider_order
        if profile and self._fallback_refused():
            providers = [p for p in providers if p == profile.provider]
            if not providers:
                # Config load drops a listed provider whose settings block
                # or libraries are missing, so the order alone isn't the cause.
                self._voice_error = (
                    f"provider '{profile.provider}' is not usable: it is not in "
                    "provider_order, or its settings or libraries are missing"
                )
        for provider_name in providers:
            logger.info("Attempting TTS provider: %s", provider_name)
            try:
                if provider_name == "google_cloud" and self.config.google_cloud:
                    # Apply profile overrides for voice/rate/pitch
                    voice_override = (
                        profile.voice_criteria
                        if profile and profile.provider == "google_cloud"
                        else None
                    )
                    rate_override = (
                        profile.speaking_rate
                        if profile and profile.provider == "google_cloud"
                        else None
                    )
                    pitch_override = (
                        profile.pitch
                        if profile and profile.provider == "google_cloud"
                        else None
                    )

                    cloud_errors: list[str] = []
                    voiceover_path, voice_name = await _generate_google_cloud_speech(
                        fallback_text,
                        output_path,
                        self.config.google_cloud,
                        product_id=self.product_id,
                        voice_criteria_override=voice_override,
                        speaking_rate_override=rate_override,
                        pitch_override=pitch_override,
                        errors_out=cloud_errors,
                    )
                    if voiceover_path:
                        self.selected_voice_name = voice_name
                        logger.info("Google Cloud TTS succeeded.")
                        return voiceover_path
                    if cloud_errors:
                        self._voice_error = cloud_errors[-1]
                elif provider_name == "coqui" and self.config.coqui:
                    if not COQUI_AVAILABLE:
                        continue
                    model = await asyncio.to_thread(
                        _initialize_coqui_tts_model, self.config.coqui
                    )
                    if not model:
                        continue
                    await asyncio.to_thread(
                        _generate_coqui_speech_sync,
                        fallback_text,
                        str(output_path),
                        model,
                        self.config.coqui,
                    )
                    if output_path.exists() and output_path.stat().st_size > 0:
                        self.selected_voice_name = self.config.coqui.model_name
                        logger.info("Coqui TTS succeeded.")
                        return output_path
            except Exception as e:
                self._voice_error = str(e)
                logger.exception("Error with provider '%s': %s", provider_name, e)

            logger.warning("Provider '%s' failed.", provider_name)

        logger.error("All configured TTS providers failed.")
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        if profile:
            self._refuse_fallback(profile_name)
        return None

    def _fallback_refused(self) -> bool:
        return self.profile_pinned and not self.config.pinned_voice_fallback

    def _refuse_fallback(self, profile_name: str | None) -> None:
        """Raise when the pinned profile failed and may not be replaced."""
        if not self._fallback_refused():
            return
        reason = self._voice_error or "no audio returned"
        logger.error(
            "Pinned voice profile '%s' failed and tts_config.pinned_voice_fallback "
            "is off, so no other voice is used: %s",
            profile_name,
            reason,
        )
        raise PinnedVoiceError(
            f"pinned voice profile '{profile_name}' failed: {reason}"
        )
