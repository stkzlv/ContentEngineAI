"""Unified result types for ContentEngineAI video module.

This module provides standardized result objects that replace
the inconsistent return patterns across subtitle and video generation functions.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class OperationResult:
    """Base result type for all video module operations."""

    success: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_error(self, error: str) -> None:
        """Add an error message to the result."""
        self.errors.append(error)
        self.success = False

    def add_warning(self, warning: str) -> None:
        """Add a warning message to the result."""
        self.warnings.append(warning)

    def add_metadata(self, key: str, value: Any) -> None:
        """Add metadata to the result."""
        self.metadata[key] = value

    @property
    def has_errors(self) -> bool:
        """Check if the result has any errors."""
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        """Check if the result has any warnings."""
        return len(self.warnings) > 0


@dataclass
class FileOperationResult(OperationResult):
    """Result type for operations that produce files."""

    path: Path | None = None
    file_size_bytes: int = 0

    def set_file(self, path: Path) -> None:
        """Set the result file path and update size."""
        self.path = path
        if path and path.exists():
            self.file_size_bytes = path.stat().st_size
            self.success = True
        else:
            self.add_error(f"Result file not found: {path}")


@dataclass
class SubtitleResult(FileOperationResult):
    """Result type for subtitle generation operations."""

    format: str = "srt"  # 'srt' or 'ass'
    segments_created: int = 0
    generation_method: str = ""
    timing_source: str = ""  # 'whisper', 'google_stt', 'script', etc.
    duration_ms: int = 0

    def set_segments(self, count: int, method: str = "", source: str = "") -> None:
        """Set segment information."""
        self.segments_created = count
        self.generation_method = method
        self.timing_source = source
        self.add_metadata("segments", count)


# Utility functions for backward compatibility


# Legacy result helper functions removed - use SubtitleResult and
# OperationResult directly
