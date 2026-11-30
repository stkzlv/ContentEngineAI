"""The word check's transcription (REQ-CNT-197): Whisper without the script as
a prompt, and a failure that skips the check rather than the take.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.video import stt_functions
from src.video.config.core_models import WhisperSettings

RESULT = {"segments": [{"words": [{"word": " Hello", "start": 0.0, "end": 0.4}]}]}


@pytest.mark.req("REQ-CNT-197")
@pytest.mark.asyncio
class TestTranscribeWords:
    async def test_words_come_back_with_times_and_no_script_prompt(self, tmp_path):
        run = AsyncMock(return_value=RESULT)
        with (
            patch.object(stt_functions, "WHISPER_AVAILABLE", True),
            patch.object(stt_functions, "_get_audio_duration", return_value=2.0),
            patch.object(stt_functions, "_transcribe_with_monitoring", run),
        ):
            words = await stt_functions.transcribe_words(
                tmp_path / "v.wav", WhisperSettings()
            )
        assert words == [{"word": "Hello", "start_time": 0.0, "end_time": 0.4}]
        options = run.call_args.args[2]
        assert "initial_prompt" not in options and options["word_timestamps"]

    async def test_a_failure_returns_no_words(self, tmp_path):
        run = AsyncMock(side_effect=RuntimeError("broken pool"))
        with (
            patch.object(stt_functions, "WHISPER_AVAILABLE", True),
            patch.object(stt_functions, "_get_audio_duration", return_value=2.0),
            patch.object(stt_functions, "_transcribe_with_monitoring", run),
        ):
            assert (
                await stt_functions.transcribe_words(
                    tmp_path / "v.wav", WhisperSettings()
                )
                == []
            )
