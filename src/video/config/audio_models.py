# src/video/config/audio_models.py
"""Audio-related configuration models for TTS, STT, and audio processing."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

from src.video.config.constants import (
    DEFAULT_WHISPER_MODEL_DIR,
    FREESOUND_TOKEN_EXPIRY_SEC,
    FREESOUND_TOKEN_REFRESH_BUFFER_SEC,
    TTS_PITCH_MAX,
    TTS_PITCH_MIN,
    TTS_SPEAKING_RATE_MAX,
    TTS_SPEAKING_RATE_MIN,
)

logger = logging.getLogger(__name__)


class AudioProviderConfig(BaseModel):
    """Config for a single audio provider instance."""

    name: str
    enabled: bool = True
    settings: dict[str, Any] = Field(default_factory=dict)


class VoiceChainSettings(BaseModel):
    """Polish on the voiceover before the mix (design 0004), off by default.

    High-pass, a small cut at the harsh 2-4 kHz peak, gentle compression,
    de-essing, an air shelf and a limiter. Only the mix hears it: captions
    are transcribed from the TTS file, and the final loudness pass still
    sets the programme level.
    """

    model_config = {"extra": "forbid"}

    enabled: bool = Field(False)
    highpass_hz: float = Field(80.0, gt=0, le=400)
    harsh_cut_hz: float = Field(3000.0, ge=1000, le=6000)
    harsh_cut_db: float = Field(-2.0, ge=-12, le=0)
    compressor_threshold_db: float = Field(-18.0, ge=-60, le=0)
    compressor_ratio: float = Field(3.0, ge=1, le=20)
    compressor_attack_ms: float = Field(5.0, ge=0.01, le=2000)
    compressor_release_ms: float = Field(80.0, ge=0.01, le=9000)
    # `deesser` does nothing at its own default intensity of 0; 0 turns it off.
    deess_intensity: float = Field(0.4, ge=0, le=1)
    air_shelf_hz: float = Field(9000.0, ge=4000, le=16000)
    air_shelf_db: float = Field(1.5, ge=0, le=6)
    limiter: bool = Field(True)


MotifPlacement = Literal["first_word", "turn"]
_ALL_MOTIF_PLACEMENTS: tuple[MotifPlacement, ...] = ("first_word", "turn")


class Motif(BaseModel):
    """A short recurring motif mixed under the voice (REQ-CNT-192).

    Placed under the first spoken word and under the first word of the
    script's turn sentence, each copy trimmed to `max_sec` with a short fade,
    and mastered with the rest of the programme.
    """

    model_config = {"extra": "forbid"}

    path: Path
    at: list[MotifPlacement] = Field(
        default_factory=lambda: list(_ALL_MOTIF_PLACEMENTS)
    )
    volume_db: float = Field(-14.0, le=6.0)
    max_sec: float = Field(1.5, gt=0.0, le=5.0)


class SignatureSting(BaseModel):
    """A short recurring audio mark mixed into every render.

    Mixed through the same `amix` and `loudnorm` as the music bed, so it is
    mastered with the rest of the programme. `start` places it `offset_sec`
    into the narration; `end` places it so it finishes `offset_sec` before
    the narration ends, under the closing line.
    """

    model_config = {"extra": "forbid"}

    path: Path
    position: Literal["start", "end"] = Field("start")
    offset_sec: float = Field(0.0, ge=0.0)
    volume_db: float = Field(-6.0, le=6.0)


class SoundEffectsSettings(BaseModel):
    """Sparse effects on a few beats (design 0003), off by default.

    One pool of local files per event, empty by default; the bundled config
    points at the CC0 files under static/sfx. Mixed through the
    same `amix` and `loudnorm` as the music, `level_db` relative to the voice.
    """

    model_config = {"extra": "forbid"}

    enabled: bool = Field(False)
    level_db: float = Field(-15.0, ge=-40.0, le=0.0)
    max_per_10_sec: int = Field(2, ge=1, le=10)
    hook: list[Path] = Field(default_factory=list)
    reveal: list[Path] = Field(default_factory=list)
    cta: list[Path] = Field(default_factory=list)


class MusicLiftSettings(BaseModel):
    """Music that rises between voice lines and ducks under them (#592).

    On, the music sits at `gap_volume_db` and a voice-keyed duck set by
    `duck_threshold` and `duck_ratio` pushes it down while narration plays,
    in place of `music_volume_db` and the `music_ducking_*` depth. The duck
    keeps `music_ducking_attack_ms` and `music_ducking_release_ms`.
    """

    enabled: bool = Field(False)
    gap_volume_db: float = Field(-10.0, ge=-40.0, le=0.0)
    # Bounds as `music_ducking_threshold` and `music_ducking_ratio`.
    duck_threshold: float = Field(0.05, ge=0.000977, le=1.0)
    duck_ratio: float = Field(6.0, ge=1.0, le=20.0)


class MusicLibrarySettings(BaseModel):
    """A folder of cleared tracks with a manifest (design 0048, REQ-CNT-207).

    Used only by a content kind whose narrator identity sets
    `music_library: true`. The manifest is read and checked at config load.
    """

    model_config = {"extra": "forbid"}

    # Relative paths resolve against the project root.
    path: Path
    # Each track is brought to this loudness before the mix's music level
    # applies, so every bed sits the same distance under the voice.
    track_lufs: float = Field(-20.0, ge=-50.0, le=-5.0)
    # A model picks the mood from the script, out of the manifest's moods
    # (REQ-CNT-211); off, the kind's mood applies.
    mood_from_script: bool = Field(False)
    # The model for the mood pick; empty uses the first of `llm_settings.models`.
    mood_model: str = Field("")

    _manifest: Any = PrivateAttr(default=None)

    @property
    def manifest(self) -> Any:
        """The loaded `LibraryManifest`, set when the config loads."""
        return self._manifest


class AudioSettings(BaseModel):
    music_volume_db: float
    voiceover_volume_db: float
    audio_mix_duration: str = Field("longest")
    background_music_paths: list[Path]
    audio_providers: list[AudioProviderConfig] = Field(default_factory=list)
    freesound_api_key_env_var: str
    freesound_client_id_env_var: str = Field("FREESOUND_CLIENT_ID")
    freesound_client_secret_env_var: str = Field("FREESOUND_CLIENT_SECRET")  # noqa: S106
    freesound_refresh_token_env_var: str = Field("FREESOUND_REFRESH_TOKEN")  # noqa: S106
    # Relevance order. "rating_desc" ranked the highest-rated sounds the
    # text search loosely matched, which is how a calm query got a drill
    # instrumental; the provider also never read this field until then.
    freesound_sort: str = Field("score")
    freesound_search_query: str
    freesound_filters: str
    freesound_max_results: int
    freesound_max_search_duration_sec: int = Field(9999)
    freesound_api_timeout_sec: int = Field(15)
    freesound_download_timeout_sec: int = Field(60)
    # The whole provider chain, searches and downloads together; under the
    # 180 s per-step warning. When spent, local files are used.
    music_search_budget_sec: float = Field(120.0, gt=0)
    # Licence codes a provider's track may carry (`src/audio/licence.py`);
    # the default allows commercial use and derivatives. Null takes every
    # licence. Local stock files are not filtered.
    allowed_music_licenses: list[str] | None = Field(
        default_factory=lambda: ["cc0", "by", "by-sa", "fal"]
    )

    @field_validator("allowed_music_licenses")
    @classmethod
    def _known_licence_codes(cls, value: list[str] | None) -> list[str] | None:
        # A code that matches nothing ("CC-BY") would refuse every track and
        # send each render to the local files without a word.
        from src.audio.licence import KNOWN_CODES

        unknown = [c for c in value or [] if c.lower() not in KNOWN_CODES]
        if unknown:
            raise ValueError(
                f"unknown licence codes {unknown}; use {sorted(KNOWN_CODES)}"
            )
        return value

    # Fallback lifetime when a token response states none, and how early
    # before expiry the client refreshes.
    freesound_token_expiry_sec: int = Field(FREESOUND_TOKEN_EXPIRY_SEC, gt=0)
    freesound_token_refresh_buffer_sec: int = Field(
        FREESOUND_TOKEN_REFRESH_BUFFER_SEC, ge=0
    )
    output_audio_codec: str = Field("aac")
    output_audio_bitrate: str = Field("192k")
    music_fade_in_duration: float = Field(2.0)
    music_fade_out_duration: float = Field(3.0)
    # Recurring audio identity mark. None (the default) mixes nothing.
    signature_sting: SignatureSting | None = Field(None)
    # Set from a narrator identity's `motif` on the record's copy (REQ-CNT-192).
    motif: Motif | None = Field(None)
    # A local library a narrator identity can draw from (design 0048).
    music_library: MusicLibrarySettings | None = Field(None)
    sound_effects: SoundEffectsSettings = Field(
        default_factory=SoundEffectsSettings  # type: ignore[arg-type]
    )
    voice_chain: VoiceChainSettings = Field(
        default_factory=VoiceChainSettings  # type: ignore[arg-type]
    )

    # Voice-keyed ducking. `sidechaincompress` attenuates the music while
    # narration plays and lets it back up in the gaps, instead of holding one
    # level for the whole clip. Off by default: it changes the sound of every
    # render, and `music_volume_db` alone is a working mix.
    music_ducking_enabled: bool = Field(False)
    # Floor is `sidechaincompress`'s own lower bound. `gt=0.0` let a value
    # below it pass config load and abort the render at final assembly,
    # after the script, voiceover and subtitles had all been paid for.
    music_ducking_threshold: float = Field(0.1, ge=0.000977, le=1.0)
    music_ducking_ratio: float = Field(4.0, ge=1.0, le=20.0)
    music_ducking_attack_ms: float = Field(20.0, ge=0.01, le=2000.0)
    music_ducking_release_ms: float = Field(300.0, ge=0.01, le=9000.0)
    music_lift: MusicLiftSettings = Field(
        default_factory=MusicLiftSettings  # type: ignore[arg-type]
    )

    # Final loudness normalization (EBU R128). Platforms normalize on
    # playback, so mastering near the target keeps the video level with the
    # feed around it rather than being pushed up or down.
    loudness_normalization_enabled: bool = Field(True)
    loudness_target_lufs: float = Field(-14.0, ge=-70.0, le=-5.0)
    loudness_true_peak_db: float = Field(-1.0, ge=-9.0, le=0.0)
    loudness_range_lu: float = Field(7.0, ge=1.0, le=50.0)
    # Applied whether or not the loudness pass runs: this names a property of
    # the output, not a `loudnorm` side effect. Coupling it to normalization
    # is the bug it shipped with -- switching normalization off then dropped
    # the rate control silently. (`loudnorm` emitting at 192 kHz whatever it
    # was given is what made a resample necessary at all.)
    #
    # Two things stand between this and the delivered file, both silent.
    #
    # The bound is the filter's, not the encoder's. A rate the encoder does
    # not support is re-negotiated to the nearest one it does; AAC's list is
    # 96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000,
    # 11025, 8000, 7350. Verified: 192000 lands at 96000, 40000 at 44100.
    # Left wide because `output_audio_codec` is configurable, so no bound
    # here can be codec-aware.
    #
    # And on the pycaps engine -- the bundled default -- the burn re-mixes
    # the audio after the assembler at `max()` of its clips' rates, so a
    # value below the template's sound-effect rates is not what lands in the
    # file. At the 48000 default nothing bundled exceeds it, so the shipped
    # path does deliver 48 kHz.
    output_audio_sample_rate: int = Field(48000, ge=8000, le=192000)


class GoogleCloudVoiceCriteria(BaseModel):
    language_code: str
    ssml_gender: str | None = Field(None)
    name_contains: str | None = Field(None)


class GoogleCloudTTSSettings(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str = Field("")
    language_code: str
    voice_selection_criteria: list[GoogleCloudVoiceCriteria] = Field(..., min_length=1)
    speaking_rate: float = Field(1.0)
    pitch: float = Field(0.0)
    volume_gain_db: float = Field(0.0)
    debug: bool = Field(False)
    api_timeout_sec: int = Field(60)
    api_max_retries: int = Field(2)
    api_retry_delay_sec: int = Field(5)
    last_word_buffer_sec: float = Field(0.3)

    @model_validator(mode="after")
    def check_audio_config_ranges(self) -> "GoogleCloudTTSSettings":
        if not (TTS_SPEAKING_RATE_MIN <= self.speaking_rate <= TTS_SPEAKING_RATE_MAX):
            logger.warning("Google TTS rate %s outside range.", self.speaking_rate)
        if not (TTS_PITCH_MIN <= self.pitch <= TTS_PITCH_MAX):
            logger.warning("Google TTS pitch %s outside range.", self.pitch)
        return self


class CoquiTTSSettings(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str
    speaker_name: str | None = Field(None)


class TextMarkupRule(BaseModel):
    """Rule for inserting inline markup into TTS text."""

    pattern: str  # regex pattern to match
    insert_before: str = Field("")
    insert_after: str = Field("")


# Gemini-TTS tags measured as honored and never transcribed; the numbers are
# in docs/notes/audio.md. Re-measure with tools/tts_tag_probe.py.
SILENT_TTS_TAGS = frozenset(
    {"[short pause]", "[medium pause]", "[long pause]", "[sigh]"}
)

# Gemini API speech model tags measured as changing the delivery without their
# own word being spoken (REQ-CNT-182); the performed-delivery allowlist.
# Re-measure with `tools/tts_tag_probe.py --gemini-api`.
PERFORMED_TTS_TAGS = frozenset(
    {
        "<short pause>",
        "<long pause>",
        "<sigh>",
        "<laugh>",
        "<breath>",
        "<gasp>",
        "<cough>",
        "<throat-clearing>",
    }
)
# Words the transcript carried for a tag's sound, for the caption filter
# (REQ-CNT-183): the probe's extra words plus a listening probe's "ugh".
PERFORMED_TAG_TRANSCRIPTIONS: dict[str, frozenset[str]] = {
    "<sigh>": frozenset({"ugh", "but"}),
    "<breath>": frozenset({"but"}),
}


class PausePlan(BaseModel):
    """Context-dependent pauses in place of one pause after every sentence.

    A tag after every sentence is a metronome, and uniform pause length is a
    robotic tell. The plan pauses longer where the script turns (a paragraph
    break, and before the closing line), not at all after the opening hook,
    and varies the rest with a jitter seeded by the product, so a render is
    reproducible and a batch is not uniform. Every tag must be one measured
    as silent: a spoken tag would reach the captions, which are transcribed
    from this audio.
    """

    model_config = {"extra": "forbid"}

    sentence: str = Field("[short pause]")
    paragraph: str = Field("[medium pause]")
    after_hook: str = Field("")
    before_last: str = Field("[medium pause]")
    # Share of ordinary sentence boundaries that deviate: half take no
    # pause, half take the paragraph pause.
    jitter: float = Field(0.3, ge=0.0, le=1.0)

    @field_validator("sentence", "paragraph", "after_hook", "before_last")
    @classmethod
    def _silent_tag_or_nothing(cls, tag: str) -> str:
        if tag and tag not in SILENT_TTS_TAGS:
            raise ValueError(
                f"{tag!r} is not a tag measured as silent; "
                f"use one of {sorted(SILENT_TTS_TAGS)} or an empty string"
            )
        return tag


class VoiceProfileConfig(BaseModel):
    """A named voice profile with style, markup, and voice preferences."""

    model_config = {"protected_namespaces": ()}

    provider: str = Field("google_cloud")
    style_prompt: str | None = Field(None)
    gemini_model_name: str = Field("gemini-2.5-flash-tts")
    voice_criteria: list[GoogleCloudVoiceCriteria] | None = Field(None)
    # The voice a `provider: gemini_api` profile asks for by name (REQ-CNT-181).
    voice_name: str | None = Field(None)
    # The narrator's register for a `gemini_api` profile, in descriptive form:
    # given to the plan prompt and put before every segment's style
    # (REQ-CNT-201). Empty: off.
    base_style: str = Field("")
    speaking_rate: float | None = Field(None)
    pitch: float | None = Field(None)
    markup_rules: list[TextMarkupRule] = Field(default_factory=list)
    # When set, replaces markup_rules for this profile.
    pause_plan: PausePlan | None = Field(None)


class TTSNormalisationSettings(BaseModel):
    """Rewrite strings the voice misreads, in the text sent to TTS only.

    Design 0014. `units` maps a unit spelling to its spoken form and applies
    only straight after a number ("5000mAh", "65 W"), never inside a word;
    `lexicon` maps a whole term to how it should be said. Only strings
    `tools/tts_normalisation_probe.py` shows the voice misreading belong
    here. The script file, the state and the captions are untouched.
    """

    model_config = {"extra": "forbid"}

    enabled: bool = Field(False)
    units: dict[str, str] = Field(default_factory=dict)
    lexicon: dict[str, str] = Field(default_factory=dict)


class GeminiApiTTSSettings(BaseModel):
    """The speech endpoint a `gemini_api` profile calls: the Gemini API with
    an API key, or Vertex AI with a service account (REQ-CNT-202).
    """

    backend: Literal["gemini_api", "vertex"] = Field("gemini_api")
    api_key_env_var: str = Field("GEMINI_API_KEY")
    endpoint: str = Field(
        "https://generativelanguage.googleapis.com/v1beta/interactions"
    )
    # The service account key file's path is read from this variable; its
    # project is the one billed.
    vertex_credentials_env_var: str = Field("GOOGLE_APPLICATION_CREDENTIALS")
    vertex_location: str = Field("global", pattern=r"^[a-z0-9-]+$")
    api_timeout_sec: float = Field(120, gt=0)
    api_max_retries: int = Field(1, ge=0)
    api_retry_delay_sec: float = Field(2, ge=0)


class PerformedDeliverySettings(BaseModel):
    """A delivery plan per script, voiced by a `gemini_api` profile (design 0040)."""

    enabled: bool = Field(False)
    max_events: int = Field(4, ge=0)
    retry_on_invalid: int = Field(1, ge=0)
    # Placement rules in the plan prompt and its checks (REQ-CNT-196).
    placement_rules: bool = Field(True)
    # Tags a plan may never use, taken out of the allowed set (REQ-CNT-196).
    forbidden_tags: list[str] = Field(
        default_factory=lambda: ["<cough>", "<throat-clearing>", "<gasp>", "<sigh>"]
    )
    # Transcribe each take and re-voice a segment whose words changed, once
    # (REQ-CNT-197).
    word_check: bool = Field(True)
    # Appended to every segment's style, for sounds the voice adds untagged
    # (REQ-CNT-200); empty sends each style as written.
    style_suffix: str = Field(
        "No coughs, sighs, throat-clearing or other sounds the text " "doesn't contain."
    )

    @field_validator("forbidden_tags")
    @classmethod
    def _known_tags(cls, tags: list[str]) -> list[str]:
        unknown = sorted(set(tags) - PERFORMED_TTS_TAGS)
        if unknown:
            raise ValueError(f"not performed-delivery tags: {unknown}")
        return tags

    def allowed_tags(self) -> frozenset[str]:
        """The tags a plan may use: the voice's set less the forbidden ones."""
        return PERFORMED_TTS_TAGS - frozenset(self.forbidden_tags)


class TTSConfig(BaseModel):
    provider_order: list[str] = Field(..., min_length=1)
    google_cloud: GoogleCloudTTSSettings | None = Field(None)
    coqui: CoquiTTSSettings | None = Field(None)
    voice_profiles_enabled: bool = Field(True)
    voice_profiles: dict[str, VoiceProfileConfig] = Field(default_factory=dict)
    voice_profile_pool: list[str] = Field(default_factory=list)
    default_voice_profile: str | None = Field(None)
    # Send a Gemini profile's style_prompt in the request's prompt field on
    # models that accept one (REQ-CNT-185). Off: the text is sent alone.
    send_style_prompt: bool = Field(False)
    # When false, a pinned voice profile (`--voice-profile` or
    # `default_voice_profile`) that fails raises instead of voicing the
    # script with another provider or voice (REQ-CNT-198).
    pinned_voice_fallback: bool = Field(False)
    performed_delivery: PerformedDeliverySettings = Field(
        default_factory=PerformedDeliverySettings  # type: ignore[arg-type]
    )
    gemini_api: GeminiApiTTSSettings = Field(
        default_factory=GeminiApiTTSSettings  # type: ignore[arg-type]
    )
    tts_normalisation: TTSNormalisationSettings = Field(
        default_factory=TTSNormalisationSettings  # type: ignore[arg-type]
    )

    @model_validator(mode="after")
    def check_provider_settings_exist(self) -> "TTSConfig":
        valid_providers = []
        try:
            from src.video.tts import COQUI_AVAILABLE, GOOGLE_CLOUD_AVAILABLE
        except ImportError:
            GOOGLE_CLOUD_AVAILABLE, COQUI_AVAILABLE = False, False

        for name in self.provider_order:
            if (
                name in ("google_cloud", "gemini")
                and self.google_cloud
                and GOOGLE_CLOUD_AVAILABLE
            ) or (name == "coqui" and self.coqui and COQUI_AVAILABLE):
                valid_providers.append(name)
            else:
                logger.warning(
                    "TTS provider '%s' skipped (unavailable or config missing).", name
                )
        if not valid_providers:
            # In test environments or when no providers are available,
            # allow empty provider list but log warning
            logger.warning(
                "No usable TTS providers configured/available. "
                "This configuration can only be used for testing or components "
                "that don't require TTS."
            )
            self.provider_order = []
        else:
            self.provider_order = valid_providers
        return self


class GoogleCloudSTTSettings(BaseModel):
    enabled: bool = Field(True)
    language_code: str = Field("en-US")
    encoding: str = Field("LINEAR16")
    sample_rate_hertz: int = Field(24000)
    use_enhanced: bool = Field(True)
    api_timeout_sec: int = Field(120)
    api_max_retries: int = Field(2)
    api_retry_delay_sec: int = Field(10)
    use_speech_adaptation_if_script_provided: bool = Field(True)
    adaptation_boost_value: float = Field(15.0, gt=0, le=20)


class AudioProcessingSettings(BaseModel):
    """Configuration for audio processing and TTS settings."""

    coqui_gpu_enabled: bool = Field(False)
    google_tts_audio_encoding: str = Field("LINEAR16")

    # Silence removal settings for TTS voiceover trimming
    # These settings ensure Whisper STT timestamps align with actual audio
    # Whisper normalizes timestamps to start at first detected speech
    silence_removal_enabled: bool = Field(
        True,
        description="Enable silence trimming from TTS-generated voiceover. "
        "CRITICAL: Whisper STT normalizes timestamps to start at 0, removing "
        "leading silence offset. If disabled, subtitles will desync with audio.",
    )
    silence_threshold_db: int = Field(
        -40,
        description="dB threshold for silence detection. Lower = more sensitive. "
        "-40dB catches most background silence while preserving speech. "
        "Range: -60 (very sensitive) to -20 (only very quiet silence).",
    )
    silence_min_duration_sec: float = Field(
        default=0.0,
        ge=0,
        description="ffmpeg silenceremove start_duration: the continuous "
        "non-silence window the filter must detect before it stops trimming. "
        "Audio during this window is DISCARDED, not kept, at both ends of the "
        "voiceover, so any value above 0 cuts that much speech. 0 trims "
        "silence only.",
    )
