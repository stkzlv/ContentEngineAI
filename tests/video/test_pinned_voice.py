"""A pinned voice profile is never swapped for another voice (REQ-CNT-198)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from src.video import gemini_api_tts
from src.video import tts as tts_module
from src.video.config.audio_models import (
    CoquiTTSSettings,
    GoogleCloudTTSSettings,
    GoogleCloudVoiceCriteria,
    TTSConfig,
    VoiceProfileConfig,
)
from src.video.gemini_api_tts import GeminiApiTTSError
from src.video.tts import PinnedVoiceError, TTSManager

SCRIPT = "The clocks stop on purpose."

GEMINI_PROFILE = VoiceProfileConfig(provider="gemini", style_prompt="Calm.")
API_PROFILE = VoiceProfileConfig(
    provider="gemini_api", gemini_model_name="gemini-3.8-flash-tts", voice_name="X"
)
CLOUD_PROFILE = VoiceProfileConfig(
    provider="google_cloud",
    voice_criteria=[GoogleCloudVoiceCriteria(language_code="en-US")],
)


def _manager(
    profile: VoiceProfileConfig,
    *,
    pinned: bool = True,
    fallback: bool = False,
    order: tuple[str, ...] = ("google_cloud",),
    override: str | None = None,
) -> TTSManager:
    config = TTSConfig(
        provider_order=list(order),
        google_cloud=GoogleCloudTTSSettings(
            language_code="en-US",
            voice_selection_criteria=[GoogleCloudVoiceCriteria(language_code="en-US")],
        ),
        voice_profiles={"p": profile},
        default_voice_profile="p" if pinned and not override else None,
        voice_profile_pool=[] if pinned else ["p"],
        pinned_voice_fallback=fallback,
    )
    return TTSManager(
        config,
        {"GEMINI_API_KEY": "k"},
        product_id="B0TEST001",
        voice_profile_override=override,
    )


def _rate_limited():
    return patch.object(
        gemini_api_tts, "_voice_one", side_effect=GeminiApiTTSError("HTTP 429")
    )


def _cloud():
    return patch("src.video.tts._generate_google_cloud_speech", new_callable=AsyncMock)


@pytest.mark.req("REQ-CNT-198")
class TestPinnedVoice:
    def test_the_bundled_default_refuses_the_fallback(self):
        assert TTSConfig(provider_order=["google_cloud"]).pinned_voice_fallback is (
            False
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("override", [None, "p"])
    async def test_a_failed_pinned_voice_raises_and_tries_no_other(
        self, tmp_path, override
    ):
        out = tmp_path / "v.wav"
        mgr = _manager(API_PROFILE, override=override)
        with (
            _rate_limited(),
            _cloud() as cloud,
            pytest.raises(PinnedVoiceError, match="HTTP 429"),
        ):
            await mgr.generate_speech(SCRIPT, out)
        cloud.assert_not_awaited()
        assert not out.exists()

    @pytest.mark.asyncio
    async def test_a_missing_key_raises_for_a_pinned_voice(self, tmp_path):
        mgr = _manager(API_PROFILE)
        mgr.secrets = {}
        with _cloud() as cloud, pytest.raises(PinnedVoiceError, match="not set"):
            await mgr.generate_speech(SCRIPT, tmp_path / "v.wav")
        cloud.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_the_switch_on_falls_back(self, tmp_path):
        out = tmp_path / "v.wav"
        with _rate_limited(), _cloud() as cloud:
            cloud.return_value = (out, "en-US-x")
            assert (
                await _manager(API_PROFILE, fallback=True).generate_speech(SCRIPT, out)
                == out
            )
        cloud.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_pooled_profile_still_falls_back(self, tmp_path):
        out = tmp_path / "v.wav"
        with _rate_limited(), _cloud() as cloud:
            cloud.return_value = (out, "en-US-x")
            assert (
                await _manager(API_PROFILE, pinned=False).generate_speech(SCRIPT, out)
                == out
            )

    @pytest.mark.asyncio
    async def test_a_pinned_cloud_profile_keeps_to_its_own_provider(self, tmp_path):
        out = tmp_path / "v.wav"
        mgr = _manager(CLOUD_PROFILE)
        # Set after validation, which drops a provider that isn't installed.
        mgr.config.coqui = CoquiTTSSettings(model_name="m")
        mgr.config.provider_order = ["google_cloud", "coqui"]

        async def refused(*args, errors_out, **kwargs):
            errors_out.append("Quota exceeded")
            return None, None

        with (
            _cloud() as cloud,
            patch("src.video.tts.COQUI_AVAILABLE", True),
            patch("src.video.tts._initialize_coqui_tts_model") as coqui,
        ):
            cloud.side_effect = refused
            with pytest.raises(PinnedVoiceError, match="Quota exceeded"):
                await mgr.generate_speech(SCRIPT, out)
        cloud.assert_awaited_once()
        coqui.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_pinned_provider_outside_the_order_is_named(self, tmp_path):
        mgr = _manager(CLOUD_PROFILE, order=("coqui",))
        with (
            _cloud() as cloud,
            pytest.raises(PinnedVoiceError, match="'google_cloud' is not usable"),
        ):
            await mgr.generate_speech(SCRIPT, tmp_path / "v.wav")
        cloud.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_refused_cloud_call_reports_its_error(self, tmp_path):
        errors: list[str] = []
        with (
            patch("src.video.tts.GOOGLE_CLOUD_AVAILABLE", True),
            patch("src.video.tts.AIOFILES_AVAILABLE", True),
            patch("src.video.tts._global_google_cloud_client", object()),
            patch(
                "src.video.tts._fetch_available_voices",
                new_callable=AsyncMock,
                return_value=[],
            ),
        ):
            result = await tts_module._generate_google_cloud_speech(
                SCRIPT,
                tmp_path / "v.wav",
                GoogleCloudTTSSettings(
                    language_code="en-US",
                    voice_selection_criteria=[
                        GoogleCloudVoiceCriteria(language_code="en-US")
                    ],
                ),
                errors_out=errors,
            )
        assert result == (None, None)
        assert errors == ["Google Cloud TTS listed no voices"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("raised", "recorded"),
        [
            (OSError("Quota exceeded"), "Quota exceeded"),
            (TimeoutError(), "TimeoutError"),
        ],
    )
    async def test_a_failed_cloud_attempt_records_its_error(
        self, tmp_path, raised, recorded
    ):
        client = SimpleNamespace(synthesize_speech=AsyncMock(side_effect=raised))
        voice = SimpleNamespace(name="en-US-x", language_codes=["en-US"])
        errors: list[str] = []
        with (
            patch("src.video.tts.GOOGLE_CLOUD_AVAILABLE", True),
            patch("src.video.tts.AIOFILES_AVAILABLE", True),
            patch("src.video.tts._global_google_cloud_client", client),
            patch(
                "src.video.tts._fetch_available_voices",
                new_callable=AsyncMock,
                return_value=[voice],
            ),
            patch("src.video.tts._filter_and_select_voice", return_value=voice),
        ):
            result = await tts_module._generate_google_cloud_speech(
                SCRIPT,
                tmp_path / "v.wav",
                GoogleCloudTTSSettings(
                    language_code="en-US",
                    voice_selection_criteria=[
                        GoogleCloudVoiceCriteria(language_code="en-US")
                    ],
                    api_max_retries=0,
                ),
                errors_out=errors,
            )
        assert result == (None, None)
        assert errors == [recorded]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "cause"),
        [("quota", "Quota exceeded"), ("timeout", "TimeoutError")],
    )
    async def test_a_pinned_gemini_profile_raises_with_the_cause(
        self, tmp_path, error, cause
    ):
        from google.api_core.exceptions import ResourceExhausted

        from src.video import tts as tts_module

        mgr = _manager(GEMINI_PROFILE)
        assert mgr.config.google_cloud is not None
        mgr.config.google_cloud.api_max_retries = 0
        client = AsyncMock()
        client.synthesize_speech.side_effect = (
            ResourceExhausted("Quota exceeded") if error == "quota" else TimeoutError()
        )
        with (
            patch.object(tts_module, "_global_google_cloud_client", client),
            patch.object(
                tts_module,
                "_fetch_available_voices",
                AsyncMock(
                    return_value=[
                        SimpleNamespace(name="Voice", language_codes=["en-US"])
                    ]
                ),
            ),
            patch.object(
                tts_module,
                "_filter_and_select_voice",
                lambda voices, *a, **k: voices[0],
            ),
            _cloud() as cloud,
            pytest.raises(PinnedVoiceError, match=cause),
        ):
            await mgr.generate_speech(SCRIPT, tmp_path / "v.wav")
        cloud.assert_not_awaited()
