"""Test suite for result types."""

from pathlib import Path

import pytest

from src.video.result_types import (
    SubtitleResult,
)


class TestSubtitleResult:
    """Test cases for SubtitleResult."""

    def test_subtitle_result_success(self):
        """Test successful subtitle result creation."""
        result = SubtitleResult(
            success=True,
            path=Path("/test/subtitles.srt"),
            format="srt",
            segments_created=10,
            generation_method="timing_based",
            timing_source="whisper",
        )

        assert result.success is True
        assert result.path == Path("/test/subtitles.srt")
        assert result.format == "srt"
        assert result.segments_created == 10
        assert result.generation_method == "timing_based"
        assert result.timing_source == "whisper"
        assert len(result.errors) == 0

    def test_subtitle_result_failure(self):
        """Test failed subtitle result creation."""
        result = SubtitleResult(
            success=False,
            path=None,
            format="srt",
            errors=["Failed to generate subtitles", "No audio found"],
        )

        assert result.success is False
        assert result.path is None
        assert result.format == "srt"
        assert len(result.errors) == 2
        assert "Failed to generate subtitles" in result.errors

    def test_subtitle_result_add_error(self):
        """Test adding errors to subtitle result."""
        result = SubtitleResult(success=True, path=None, format="srt")

        result.add_error("Test error message")

        assert len(result.errors) == 1
        assert result.errors[0] == "Test error message"

    def test_subtitle_result_add_multiple_errors(self):
        """Test adding multiple errors to subtitle result."""
        result = SubtitleResult(success=True, path=None, format="srt")

        result.add_error("Error 1")
        result.add_error("Error 2")

        assert len(result.errors) == 2
        assert "Error 1" in result.errors
        assert "Error 2" in result.errors
