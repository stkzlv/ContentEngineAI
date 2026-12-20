"""A `gemini_api` profile can voice through Vertex AI with a service account
(REQ-CNT-202).
"""

from __future__ import annotations

import base64
import io
import json
import wave
from unittest.mock import AsyncMock, patch

import pytest

from src.video import gemini_api_tts
from src.video.config.audio_models import (
    GeminiApiTTSSettings,
    GoogleCloudTTSSettings,
    GoogleCloudVoiceCriteria,
    PerformedDeliverySettings,
    TTSConfig,
    VoiceProfileConfig,
)
from src.video.delivery_plan import DeliverySegment
from src.video.gemini_api_tts import (
    GeminiApiTTSError,
    SpeechTarget,
    synthesize_segments,
    vertex_audio_of,
    vertex_request_body,
    vertex_target,
    vertex_url,
)
from src.video.tts import TTSManager

pytestmark = pytest.mark.req("REQ-CNT-202")


def _wav(frames: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x01\x00" * frames)
    return buf.getvalue()


def _reply(data: bytes, mime: str = "audio/wav") -> dict:
    inline = {"mimeType": mime, "data": base64.b64encode(data).decode()}
    return {"candidates": [{"content": {"parts": [{"inlineData": inline}]}}]}


class TestTheRequest:
    def test_the_style_rides_on_the_part_and_the_voice_in_the_config(self):
        body = vertex_request_body("Hi <short pause> there.", "dry", "Orus")
        part = body["contents"][0]["parts"][0]
        assert part == {
            "text": "Hi <short pause> there.",
            "speech_metadata": {"style": "dry"},
        }
        config = body["generationConfig"]
        assert config["responseModalities"] == ["AUDIO"]
        voice = config["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]
        assert voice == {"voiceName": "Orus"}

    def test_no_style_and_no_voice_send_neither(self):
        body = vertex_request_body("Hi.", "", None)
        assert body["contents"][0]["parts"][0] == {"text": "Hi."}
        assert "speechConfig" not in body["generationConfig"]

    @pytest.mark.parametrize(
        ("location", "host"),
        [
            ("global", "aiplatform.googleapis.com"),
            ("eu", "eu-aiplatform.googleapis.com"),
        ],
    )
    def test_the_url_names_project_location_and_model(self, location, host):
        assert vertex_url("proj", location, "gemini-3.8-flash-tts") == (
            f"https://{host}/v1/projects/proj/locations/{location}"
            "/publishers/google/models/gemini-3.8-flash-tts:generateContent"
        )


class TestTheReply:
    def test_a_wav_reply_is_returned_as_is(self):
        assert vertex_audio_of(_reply(_wav(5))) == _wav(5)

    def test_raw_pcm_is_wrapped_in_a_wav_at_its_rate(self):
        audio = vertex_audio_of(
            _reply(b"\x01\x00" * 8, "audio/L16;codec=pcm;rate=16000")
        )
        with wave.open(io.BytesIO(audio)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (
                1,
                2,
                16000,
            )
            assert w.getnframes() == 8

    def test_raw_pcm_without_a_rate_is_taken_as_24_khz(self):
        audio = vertex_audio_of(_reply(b"\x01\x00" * 8, "audio/L16;codec=pcm"))
        with wave.open(io.BytesIO(audio)) as w:
            assert w.getframerate() == 24000

    @pytest.mark.parametrize(
        "reply",
        [
            {},
            {"candidates": []},
            {"candidates": [{"finishReason": "SAFETY"}]},
            {"candidates": [{"content": {"parts": [{"text": "no audio"}]}}]},
            "not a mapping",
        ],
    )
    def test_a_reply_without_audio_is_a_voice_error(self, reply):
        with pytest.raises(GeminiApiTTSError, match="no audio"):
            vertex_audio_of(reply)

    def test_undecodable_audio_is_a_voice_error(self):
        reply = {
            "candidates": [{"content": {"parts": [{"inlineData": {"data": "@@"}}]}}]
        }
        with pytest.raises(GeminiApiTTSError, match="undecodable"):
            vertex_audio_of(reply)


class TestTheTarget:
    @pytest.mark.parametrize("content", [None, "{not json", json.dumps({"type": "x"})])
    def test_an_unusable_key_file_is_a_voice_error(self, tmp_path, content):
        path = tmp_path / "sa.json"
        if content is not None:
            path.write_text(content)
        with pytest.raises(GeminiApiTTSError, match="service account"):
            vertex_target(str(path), "global", "m", "Orus")

    async def test_the_token_is_refreshed_only_when_it_lapses(self, tmp_path):
        path = tmp_path / "sa.json"
        path.write_text(json.dumps({"project_id": "proj-x"}))

        class FakeCredentials:
            valid = False
            token = None
            refreshes = 0

            def refresh(self, request):
                self.refreshes += 1
                self.valid, self.token = True, f"tok{self.refreshes}"

        creds = FakeCredentials()
        with patch.object(
            gemini_api_tts.service_account.Credentials,
            "from_service_account_file",
            return_value=creds,
        ):
            target = vertex_target(str(path), "global", "m", "Orus")
        assert "/projects/proj-x/" in target.url
        assert await target.headers() == {"Authorization": "Bearer tok1"}
        assert await target.headers() == {"Authorization": "Bearer tok1"}
        creds.valid = False
        assert await target.headers() == {"Authorization": "Bearer tok2"}
        assert creds.refreshes == 2

    async def test_a_failed_refresh_is_a_voice_error(self, tmp_path):
        path = tmp_path / "sa.json"
        path.write_text(json.dumps({"project_id": "p"}))
        creds = type("C", (), {"valid": False, "token": None})()
        creds.refresh = lambda request: (_ for _ in ()).throw(OSError("offline"))
        with patch.object(
            gemini_api_tts.service_account.Credentials,
            "from_service_account_file",
            return_value=creds,
        ):
            target = vertex_target(str(path), "global", "m", None)
        with pytest.raises(GeminiApiTTSError, match="token refresh failed"):
            await target.headers()

    async def test_segments_go_to_the_target_with_its_headers(self, tmp_path):
        sent = []

        async def headers():
            return {"Authorization": "Bearer t"}

        target = SpeechTarget(
            url="https://example.invalid/m:generateContent",
            headers=headers,
            body=lambda text, style: vertex_request_body(text, style, "Orus"),
            audio=vertex_audio_of,
        )

        class _Resp:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def json(self):
                return _reply(_wav(10))

        class _Session:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def post(self, url, json, headers):
                sent.append((url, json, headers))
                return _Resp()

        segments = [
            DeliverySegment(text="One.", style="dry", gap_after_ms=100),
            DeliverySegment(text="Two."),
        ]
        with patch.object(gemini_api_tts.aiohttp, "ClientSession", _Session):
            out = await synthesize_segments(
                segments, tmp_path / "v.wav", model="m", voice="Orus", target=target
            )
        assert out.exists()
        assert [s[0] for s in sent] == [target.url] * 2
        assert all(s[2] == {"Authorization": "Bearer t"} for s in sent)
        assert sent[0][1]["contents"][0]["parts"][0]["speech_metadata"] == {
            "style": "dry"
        }


PROFILE = VoiceProfileConfig(
    provider="gemini_api",
    gemini_model_name="gemini-3.8-flash-tts",
    voice_name="Orus",
    style_prompt="wry",
)


def _manager(env_var: str) -> TTSManager:
    config = TTSConfig(
        provider_order=["google_cloud"],
        google_cloud=GoogleCloudTTSSettings(
            language_code="en-US",
            voice_selection_criteria=[GoogleCloudVoiceCriteria(language_code="en-US")],
        ),
        voice_profiles={"p": PROFILE},
        default_voice_profile="p",
        gemini_api=GeminiApiTTSSettings(
            backend="vertex", vertex_credentials_env_var=env_var, vertex_location="us"
        ),
        performed_delivery=PerformedDeliverySettings(style_suffix=""),
    )
    return TTSManager(config, secrets={})


class TestTheManager:
    async def test_the_vertex_backend_needs_no_api_key(self, tmp_path, caplog):
        caplog.set_level("INFO", logger="src.video.tts")
        out = tmp_path / "v.wav"
        fake_target = object()
        with (
            patch.dict("os.environ", {"MY_SA": "/keys/sa.json"}),
            patch("src.video.tts.vertex_target", return_value=fake_target) as make,
            patch("src.video.tts.synthesize_segments", new_callable=AsyncMock) as s,
        ):
            s.return_value = out
            assert await _manager("MY_SA").generate_speech("Hello there.", out) == out
        make.assert_called_once_with(
            "/keys/sa.json", "us", "gemini-3.8-flash-tts", "Orus"
        )
        assert s.call_args.kwargs["target"] is fake_target
        assert "Gemini voice backend: vertex (model gemini-3.8-flash-tts)" in (
            caplog.text
        )

    async def test_no_credentials_variable_stops_the_pinned_voice(self, tmp_path):
        from src.video.tts import PinnedVoiceError

        out = tmp_path / "v.wav"
        with (
            patch("src.video.tts.synthesize_segments", new_callable=AsyncMock) as s,
            pytest.raises(PinnedVoiceError, match="MY_MISSING_SA is not set"),
        ):
            await _manager("MY_MISSING_SA").generate_speech("Hello there.", out)
        s.assert_not_awaited()

    def test_the_backend_defaults_to_the_api_key_endpoint(self):
        assert GeminiApiTTSSettings().backend == "gemini_api"

    def test_an_unknown_backend_is_refused(self):
        with pytest.raises(ValueError):
            GeminiApiTTSSettings(backend="other")

    @pytest.mark.parametrize("location", ["Global", " us-central1", "", "eu/x"])
    def test_a_location_not_written_as_vertex_names_it_is_refused(self, location):
        with pytest.raises(ValueError):
            GeminiApiTTSSettings(vertex_location=location)

    def test_a_regional_location_is_accepted(self):
        assert GeminiApiTTSSettings(vertex_location="us-central1").vertex_location


def test_the_bundled_config_keeps_the_api_key_backend():
    from src.video.config import load_video_config_modular

    assert load_video_config_modular().tts_config.gemini_api.backend == "gemini_api"
