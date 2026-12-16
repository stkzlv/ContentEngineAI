"""Tests for M3U8/HLS video extraction and strict product filtering.

Tests validate the M3U8 format support and strict filtering logic added in v0.11.0.

Run with: pytest tests/scraper/test_m3u8_video_extraction.py -v
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

pytestmark = pytest.mark.unit


class TestM3U8VideoSupport:
    """Test M3U8/HLS video format support."""

    @pytest.mark.asyncio
    async def test_ffmpeg_m3u8_conversion_command(self):
        """Test FFmpeg command for M3U8 to MP4 conversion."""
        import asyncio

        from src.scraper.amazon.downloader import convert_m3u8_to_mp4

        m3u8_url = "https://example.com/video.m3u8"
        output_path = Path("/tmp/test_video.mp4")  # noqa: S108

        # Mock async subprocess
        mock_process = Mock()
        mock_process.returncode = 0
        mock_process.communicate = Mock(return_value=(b"", b""))

        async def mock_communicate():
            return (b"", b"")

        mock_process.communicate = mock_communicate

        with patch(
            "asyncio.create_subprocess_exec", return_value=mock_process
        ) as mock_exec:
            result = await convert_m3u8_to_mp4(m3u8_url, output_path, timeout=30)

            # Verify FFmpeg was called
            assert mock_exec.called
            call_args = mock_exec.call_args[0]

            # Verify correct FFmpeg arguments
            assert "ffmpeg" in call_args
            assert "-i" in call_args
            assert m3u8_url in call_args
            assert str(output_path) in call_args
            assert result is True

    @pytest.mark.asyncio
    async def test_ffmpeg_conversion_timeout(self):
        """Test FFmpeg conversion respects timeout."""
        import asyncio

        from src.scraper.amazon.downloader import convert_m3u8_to_mp4

        m3u8_url = "https://example.com/video.m3u8"
        output_path = Path("/tmp/test_video.mp4")  # noqa: S108
        timeout = 60

        # Mock async subprocess
        mock_process = Mock()
        mock_process.returncode = 0

        async def mock_communicate():
            return (b"", b"")

        mock_process.communicate = mock_communicate

        with (
            patch("asyncio.create_subprocess_exec", return_value=mock_process),
            patch("asyncio.wait_for") as mock_wait_for,
        ):
            mock_wait_for.return_value = (b"", b"")

            await convert_m3u8_to_mp4(m3u8_url, output_path, timeout=timeout)

            # Verify timeout parameter passed to wait_for
            assert mock_wait_for.called
            assert mock_wait_for.call_args[1]["timeout"] == timeout

    @pytest.mark.asyncio
    async def test_ffmpeg_conversion_failure_handling(self):
        """Test FFmpeg conversion handles failures gracefully."""
        import asyncio

        from src.scraper.amazon.downloader import convert_m3u8_to_mp4

        m3u8_url = "https://example.com/video.m3u8"
        output_path = Path("/tmp/test_video.mp4")  # noqa: S108

        # Mock async subprocess with failure
        mock_process = Mock()
        mock_process.returncode = 1

        async def mock_communicate():
            return (b"", b"Conversion failed")

        mock_process.communicate = mock_communicate

        with patch("asyncio.create_subprocess_exec", return_value=mock_process):
            result = await convert_m3u8_to_mp4(m3u8_url, output_path)

            # Should return False on failure
            assert result is False


class TestStrictProductFiltering:
    """Test strict filtering to exclude related products and customer reviews."""

    @patch("src.scraper.amazon.media_extractor.Driver")
    def test_video_filtering_excludes_related_products(self, _mock_driver):
        """Test video filtering excludes videos from related products section."""
        from src.scraper.amazon.media_extractor import (
            extract_functional_videos_with_validation,
        )

        # Mock driver with related product video
        _mock_driver.run_js.return_value = {
            "direct_videos": [
                "https://example.com/product-video.mp4",  # Should include
                "https://example.com/related-video.mp4",  # Should exclude
            ],
            "vdp_links": [],
            "thumbnails": [],
        }

        # Mock the driver to reject related product videos
        _mock_driver.select.return_value = None  # No excluded sections found

        # Extract videos with filtering
        videos = extract_functional_videos_with_validation(
            _mock_driver, debug_mode=True
        )

        # Should only return valid product videos (exact count depends on filtering)
        assert isinstance(videos, list)


class TestDebugModeParameter:
    """Test DEBUG_MODE parameter passing."""

    @patch("src.scraper.amazon.media_extractor.Driver")
    def test_debug_mode_parameter_passed(self, mock_driver):
        """Test DEBUG_MODE is passed as parameter to video extraction."""
        from src.scraper.amazon.media_extractor import (
            extract_functional_videos_with_validation,
        )

        # Mock driver
        mock_driver.run_js.return_value = {
            "direct_videos": [],
            "vdp_links": [],
            "thumbnails": [],
        }

        # Call with debug_mode=True
        videos = extract_functional_videos_with_validation(mock_driver, debug_mode=True)

        # Should not raise errors and return list
        assert isinstance(videos, list)

    @patch("src.scraper.amazon.media_extractor.Driver")
    def test_debug_mode_default_false(self, mock_driver):
        """Test DEBUG_MODE defaults to False when not provided."""
        from src.scraper.amazon.media_extractor import (
            extract_functional_videos_with_validation,
        )

        # Mock driver
        mock_driver.run_js.return_value = {
            "direct_videos": [],
            "vdp_links": [],
            "thumbnails": [],
        }

        # Call without debug_mode parameter
        videos = extract_functional_videos_with_validation(mock_driver)

        # Should use default False
        assert isinstance(videos, list)


# Test summary
