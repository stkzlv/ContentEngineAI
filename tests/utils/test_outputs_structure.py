"""Tests for outputs directory structure consistency."""

import tempfile
from pathlib import Path

import pytest

from src.utils.outputs_paths import (
    ensure_outputs_structure,
    get_outputs_root,
    get_product_directory,
)


@pytest.fixture
def temp_outputs_dir():
    """Create a temporary outputs directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


def test_centralized_path_functions(monkeypatch, tmp_path):
    """Test that centralized path functions work correctly."""
    # Anchored on a temporary project root: the real one is the developer's
    # outputs tree, which the suite must not write.
    monkeypatch.setattr("src.utils.outputs_paths.get_project_root", lambda: tmp_path)
    outputs_root = get_outputs_root()
    assert outputs_root == tmp_path / "outputs"
    assert outputs_root.name == "outputs"

    # Test product directory creation
    product_dir = get_product_directory("TEST123")
    assert product_dir.name == "TEST123"
    assert product_dir.parent == outputs_root

    # Test structure creation
    ensure_outputs_structure()

    # Verify expected directories exist
    assert (outputs_root / "cache").exists()
    assert (outputs_root / "logs").exists()


def test_structure_consistency_between_modules(monkeypatch, tmp_path):
    """Test that both scraper and producer use the same structure."""
    from src.scraper.amazon.botasaurus_output import get_outputs_root as scraper_root
    from src.utils.outputs_paths import get_outputs_root as utils_root

    monkeypatch.setattr("src.utils.outputs_paths.get_project_root", lambda: tmp_path)

    # Both should return the same path
    assert scraper_root() == utils_root() == tmp_path / "outputs"

    ensure_outputs_structure()
    assert (utils_root() / "cache").exists()
