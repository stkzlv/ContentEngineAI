"""Unit tests for outputs_paths.py utilities.

Tests path getters, validation logic, and cleanup utilities using
isolated temp directories.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.outputs_paths import (
    GLOBAL_DIR_NAMES,
    STATE_DIR_NAME,
    ensure_outputs_structure,
    get_botasaurus_cache_directory,
    get_cache_directory,
    get_global_directory,
    get_logs_directory,
    get_outputs_root,
    get_product_directory,
    get_product_images_directory,
    get_product_videos_directory,
    get_project_root,
    get_reports_directory,
    get_temp_directory,
    is_product_directory,
)


class TestGetProjectRoot:
    """Tests for get_project_root()."""

    @pytest.mark.unit
    def test_returns_path_object(self):
        """Test that get_project_root returns a Path object."""
        result = get_project_root()
        assert isinstance(result, Path)

    @pytest.mark.unit
    def test_returns_resolved_path(self):
        """Test that returned path is resolved (absolute)."""
        result = get_project_root()
        assert result.is_absolute()

    @pytest.mark.unit
    def test_path_exists(self):
        """Test that returned project root exists."""
        result = get_project_root()
        assert result.exists()


class TestGetOutputsRoot:
    """Tests for get_outputs_root()."""

    @pytest.mark.unit
    def test_default_outputs_dir(self):
        """Test default outputs directory name is 'outputs'."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_outputs_root()
            assert result.name == "outputs"
            assert result.exists()

    @pytest.mark.unit
    def test_custom_outputs_dir(self):
        """Test custom outputs directory name."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_outputs_root("custom_outputs")
            assert result.name == "custom_outputs"
            assert result.exists()

    @pytest.mark.unit
    def test_creates_directory_if_not_exists(self):
        """Test that directory is created if it doesn't exist."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            outputs_path = Path(tmp_dir) / "new_outputs"
            assert not outputs_path.exists()
            result = get_outputs_root("new_outputs")
            assert result.exists()


class TestGetProductDirectory:
    """Tests for get_product_directory()."""

    @pytest.mark.unit
    def test_creates_product_directory(self):
        """Test product directory is created."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_product_directory("B0TEST12345")
            assert result.name == "B0TEST12345"
            assert result.exists()
            assert result.parent.name == "outputs"

    @pytest.mark.unit
    def test_with_custom_outputs_dir(self):
        """Test product directory with custom outputs dir."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_product_directory("B0PROD123", "my_outputs")
            assert result.name == "B0PROD123"
            assert result.parent.name == "my_outputs"
            assert result.exists()


class TestGetGlobalDirectory:
    """Tests for get_global_directory()."""

    @pytest.mark.unit
    def test_creates_global_directory(self):
        """Test global directory is created."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_global_directory("mydir")
            assert result.name == "mydir"
            assert result.exists()


class TestGlobalDirectoryGetters:
    """Tests for cache, logs, reports, temp, and performance_history getters."""

    @pytest.mark.unit
    def test_get_cache_directory(self):
        """Test get_cache_directory returns correct path."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_cache_directory()
            assert result.name == "cache"
            assert result.exists()

    @pytest.mark.unit
    def test_get_logs_directory(self):
        """Test get_logs_directory returns correct path."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_logs_directory()
            assert result.name == "logs"
            assert result.exists()

    @pytest.mark.unit
    def test_get_reports_directory(self):
        """Test get_reports_directory returns correct path."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_reports_directory()
            assert result.name == "reports"
            assert result.exists()

    @pytest.mark.unit
    def test_get_temp_directory(self):
        """Test get_temp_directory returns correct path."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_temp_directory()
            assert result.name == "temp"
            assert result.exists()

    @pytest.mark.unit
    def test_get_botasaurus_cache_directory(self):
        """Test get_botasaurus_cache_directory returns correct nested path."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_botasaurus_cache_directory()
            assert result.name == "botasaurus"
            assert result.parent.name == "cache"
            assert result.exists()


class TestProductSubdirectoryGetters:
    """Tests for product-specific subdirectory getters."""

    @pytest.mark.unit
    def test_get_product_images_directory(self):
        """Test get_product_images_directory creates images subdir."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_product_images_directory("B0IMG12345")
            assert result.name == "images"
            assert result.parent.name == "B0IMG12345"
            assert result.exists()

    @pytest.mark.unit
    def test_get_product_videos_directory(self):
        """Test get_product_videos_directory creates videos subdir."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            result = get_product_videos_directory("B0VID12345")
            assert result.name == "videos"
            assert result.parent.name == "B0VID12345"
            assert result.exists()


class TestEnsureOutputsStructure:
    """Tests for ensure_outputs_structure()."""

    @pytest.mark.unit
    def test_creates_all_global_directories(self):
        """Test that all global directories are created."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            ensure_outputs_structure()

            outputs_root = Path(tmp_dir) / "outputs"
            assert (outputs_root / "cache").exists()
            assert (outputs_root / "logs").exists()
            assert (outputs_root / "reports").exists()
            assert (outputs_root / "cache" / "botasaurus").exists()


class TestCustomOutputsDirParameter:
    """Tests for custom_outputs_dir parameter across functions."""

    @pytest.mark.unit
    def test_all_functions_support_custom_dir(self):
        """Test that all path functions support custom_outputs_dir."""
        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            patch(
                "src.utils.outputs_paths.get_project_root", return_value=Path(tmp_dir)
            ),
        ):
            custom_name = "my_custom_outputs"

            # Test all functions with custom dir
            assert get_outputs_root(custom_name).name == custom_name
            assert get_cache_directory(custom_name).parent.name == custom_name
            assert get_logs_directory(custom_name).parent.name == custom_name
            assert get_reports_directory(custom_name).parent.name == custom_name
            assert get_temp_directory(custom_name).parent.name == custom_name

            # Product directories
            assert (
                get_product_directory("B0TEST", custom_name).parent.name == custom_name
            )
            assert (
                get_product_images_directory("B0TEST", custom_name).parent.parent.name
                == custom_name
            )


class TestTheGlobalDirectoriesAreNotProducts:
    """One list, shared by the three scans of the outputs root."""

    def test_the_durable_state_directory_is_in_it(self):
        assert STATE_DIR_NAME in GLOBAL_DIR_NAMES

    def test_the_names_every_scan_used_to_skip_are_in_it(self):
        assert {"cache", "logs", "reports", "temp", "performance_history"} <= (
            GLOBAL_DIR_NAMES
        )
        assert {"archive", "__pycache__", "unknown_product"} <= GLOBAL_DIR_NAMES

    @pytest.mark.parametrize("name", sorted(GLOBAL_DIR_NAMES))
    def test_a_global_directory_is_not_a_product(self, tmp_path, name):
        (tmp_path / name).mkdir()
        assert not is_product_directory(tmp_path / name)

    def test_a_hidden_directory_or_a_file_is_not_a_product(self, tmp_path):
        (tmp_path / ".hidden").mkdir()
        (tmp_path / "cleanup_audit.json").write_text("{}")
        assert not is_product_directory(tmp_path / ".hidden")
        assert not is_product_directory(tmp_path / "cleanup_audit.json")

    def test_a_product_and_a_topic_directory_are(self, tmp_path):
        (tmp_path / "B0TEST0001").mkdir()
        (tmp_path / "topic-why-wifi-drops-1a2b3c4d").mkdir()
        assert is_product_directory(tmp_path / "B0TEST0001")
        assert is_product_directory(tmp_path / "topic-why-wifi-drops-1a2b3c4d")
