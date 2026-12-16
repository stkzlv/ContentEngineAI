"""Centralized outputs path management for ContentEngineAI.

This module provides a single source of truth for all output directory paths,
ensuring consistency between scraper and producer modules.
"""

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Durable tracking state lives in its own directory under the outputs root,
# so the deletable/durable boundary is structural rather than maintained by
# a pattern list: everything else under outputs/ is a run artifact, a cache
# or a diagnostic, and can be rebuilt or re-scraped. These files cannot --
# the publish history backs the duplicate guard, the registry's rows for
# cleaned product dirs exist nowhere else, and day-N metrics age out of the
# provider's retention and are then unrecoverable at any price.
STATE_DIR_NAME = "state"
# Reply videos land here for review (REQ-CNT-176). Not a product directory, so
# no scan publishes, cleans or validates what sits under it.
DRAFTS_DIR_NAME = "drafts"

# Directories under the outputs root that are not products. The scans that
# kept their own lists (batch cleanup, the producer's batch discovery, the
# empty-directory sweep) disagreed: cleanup's was the shortest, so the state,
# log and cache directories went through per-product cleanup and warned for
# each on every platform.
GLOBAL_DIR_NAMES: frozenset[str] = frozenset(
    {
        "cache",
        "logs",
        "reports",
        "temp",
        "performance_history",
        STATE_DIR_NAME,
        DRAFTS_DIR_NAME,
        "data",
        "videos",
        "coverage",
        "error_logs",
        "output",
        "outputs",
        "archive",
        "unknown_product",
        "__pycache__",
    }
)


def is_product_directory(path: Path) -> bool:
    """A directory under the outputs root that a per-product scan should visit."""
    return (
        path.is_dir()
        and not path.name.startswith(".")
        and path.name not in GLOBAL_DIR_NAMES
    )


def durable_state_path(outputs_dir: Path, filename: str) -> Path:
    """The path of a durable tracking file, under ``outputs/state/``.

    Migrates eagerly: a legacy copy at the outputs root is moved into
    ``state/`` the first time the path is resolved, so every reader and
    writer converges on one location after the first touch -- a lazy
    migration would leave a writer on the new path while an unmigrated
    reader still read the stale root copy. ``os.replace`` keeps the move
    atomic; both paths share a filesystem by construction.

    The state directory is created only when something exists to migrate or
    the outputs root already exists, so resolving a path on a fresh clone
    (a dry run, a test collecting defaults) does not plant directories.
    """
    state_dir = outputs_dir / STATE_DIR_NAME
    target = state_dir / filename
    legacy = outputs_dir / filename
    try:
        if legacy.is_file() and not target.exists():
            state_dir.mkdir(parents=True, exist_ok=True)
            os.replace(legacy, target)
            logger.info("Migrated %s to %s", legacy, target)
        elif outputs_dir.exists():
            state_dir.mkdir(exist_ok=True)
    except OSError as exc:
        # Two bounded causes, neither of which may break a READ path:
        # a concurrent first touch (the analytics timer firing during a
        # batch publish) lost the os.replace race -- the winner moved the
        # file, so the target is the answer; or the tree is read-only (a
        # mounted backup snapshot inspected in place) -- migration is an
        # optimization for writers, not a precondition for reading, so
        # the legacy copy keeps serving reads unmigrated.
        if legacy.is_file() and not target.exists():
            logger.warning(
                "Could not migrate %s to %s (%s); reading the legacy copy",
                legacy,
                target,
                exc,
            )
            return legacy
        logger.debug("State-dir setup raced or was refused: %s", exc)
    return target


def get_project_root() -> Path:
    """Get the project root directory."""
    current_file = Path(__file__)
    project_root = current_file.parent.parent.parent
    return project_root.resolve()


# Machine settings that move the outputs root (decision 0003). The config
# manager applies OUTPUTS_DIR after CONTENT_ENGINE_OUTPUT, so it wins here too.
OUTPUTS_ENV_VARS: tuple[str, ...] = ("OUTPUTS_DIR", "CONTENT_ENGINE_OUTPUT")


def resolve_outputs_dir(
    cli_value: str | Path | None, configured: str | Path | None = None
) -> Path:
    """The outputs root: the CLI, then the machine environment, then config.

    The producer's rule, so the two agree: an empty variable is unset, a
    relative path is taken from the repository root, and `~` is not expanded.
    """
    env_value = next(
        (os.environ[n] for n in OUTPUTS_ENV_VARS if os.environ.get(n)), None
    )
    raw = cli_value or env_value or configured or "outputs"
    path = Path(raw)
    return path if path.is_absolute() else get_project_root() / path


def get_outputs_root(custom_dir: str | None = None) -> Path:
    """Get the root outputs directory for the project.

    Args:
    ----
        custom_dir: Custom outputs directory name (defaults to "outputs")

    Returns:
    -------
        Path to the outputs directory

    """
    project_root = get_project_root()
    outputs_dir_name = custom_dir or "outputs"
    outputs_dir = project_root / outputs_dir_name
    outputs_dir.mkdir(exist_ok=True)
    return outputs_dir


def get_product_directory(product_id: str, custom_dir: str | None = None) -> Path:
    """Get the directory for a specific product.

    Args:
    ----
        product_id: Product identifier (e.g., ASIN)
        custom_dir: Custom outputs directory name

    Returns:
    -------
        Path to the product directory

    """
    outputs_root = get_outputs_root(custom_dir)
    product_dir = outputs_root / product_id
    product_dir.mkdir(exist_ok=True)
    return product_dir


# The media files the scraper's own verification counts, and so every count.
MEDIA_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
MEDIA_VIDEO_SUFFIXES = (".mp4", ".mov")


def media_on_disk(product_id: str, custom_dir: object = None) -> tuple[int, int]:
    """The non-empty image and video files a product has on disk.

    The one count both summaries use: the URLs found on a page overstate it,
    and the files one download step reports understate it when earlier files
    were already there. It creates nothing, not even the outputs root.
    """
    # Anything but a path name is the default root: the callers pass a
    # scraper's `output_dir`, which is None unless a run set one.
    root = custom_dir if isinstance(custom_dir, str) else None
    product_dir = get_project_root() / (root or "outputs") / product_id

    def files(name: str, suffixes: tuple[str, ...]) -> int:
        folder = product_dir / name
        if not folder.is_dir():
            return 0
        return sum(
            1
            for entry in folder.iterdir()
            if entry.is_file()
            and entry.suffix.lower() in suffixes
            and entry.stat().st_size > 0
        )

    return (
        files("images", MEDIA_IMAGE_SUFFIXES),
        files("videos", MEDIA_VIDEO_SUFFIXES),
    )


def get_global_directory(dir_name: str, custom_outputs_dir: str | None = None) -> Path:
    """Get a global directory (cache, logs, reports, temp).

    Args:
    ----
        dir_name: Name of the global directory
        custom_outputs_dir: Custom outputs directory name

    Returns:
    -------
        Path to the global directory

    """
    outputs_root = get_outputs_root(custom_outputs_dir)
    global_dir = outputs_root / dir_name
    global_dir.mkdir(exist_ok=True)
    return global_dir


def get_cache_directory(custom_outputs_dir: str | None = None) -> Path:
    """Get the cache directory."""
    return get_global_directory("cache", custom_outputs_dir)


def get_logs_directory(custom_outputs_dir: str | None = None) -> Path:
    """Get the logs directory."""
    return get_global_directory("logs", custom_outputs_dir)


def get_reports_directory(custom_outputs_dir: str | None = None) -> Path:
    """Get the reports directory."""
    return get_global_directory("reports", custom_outputs_dir)


def get_temp_directory(custom_outputs_dir: str | None = None) -> Path:
    """Get the temp directory."""
    return get_global_directory("temp", custom_outputs_dir)


def get_botasaurus_cache_directory(custom_outputs_dir: str | None = None) -> Path:
    """Get the Botasaurus cache directory."""
    cache_dir = get_cache_directory(custom_outputs_dir)
    botasaurus_dir = cache_dir / "botasaurus"
    botasaurus_dir.mkdir(exist_ok=True)
    return botasaurus_dir


def get_product_images_directory(
    product_id: str, custom_outputs_dir: str | None = None
) -> Path:
    """Get the images directory for a product.

    Args:
    ----
        product_id: Product identifier
        custom_outputs_dir: Custom outputs directory name

    Returns:
    -------
        Path to the product's images directory

    """
    product_dir = get_product_directory(product_id, custom_outputs_dir)
    images_dir = product_dir / "images"
    images_dir.mkdir(exist_ok=True)
    return images_dir


def get_product_videos_directory(
    product_id: str, custom_outputs_dir: str | None = None
) -> Path:
    """Get the videos directory for a product.

    Args:
    ----
        product_id: Product identifier
        custom_outputs_dir: Custom outputs directory name

    Returns:
    -------
        Path to the product's videos directory

    """
    product_dir = get_product_directory(product_id, custom_outputs_dir)
    videos_dir = product_dir / "videos"
    videos_dir.mkdir(exist_ok=True)
    return videos_dir


def ensure_outputs_structure(custom_outputs_dir: str | None = None) -> None:
    """Ensure the basic outputs directory structure exists.

    Args:
    ----
        custom_outputs_dir: Custom outputs directory name

    """
    try:
        # Create root outputs directory
        outputs_root = get_outputs_root(custom_outputs_dir)

        # Create global directories
        get_cache_directory(custom_outputs_dir)
        get_logs_directory(custom_outputs_dir)
        get_reports_directory(custom_outputs_dir)

        # Create Botasaurus cache
        get_botasaurus_cache_directory(custom_outputs_dir)

        logger.debug("Outputs structure ensured at: %s", outputs_root)

    except Exception as e:
        logger.error("Failed to ensure outputs structure: %s", e)
        raise


def main() -> None:
    """Print the outputs root the publisher resolves when given no flag.

    For the shell tools that check the analytics timer: they cannot read
    `.env` the way the Python side does.
    """
    from dotenv import load_dotenv

    load_dotenv(get_project_root() / ".env")
    print(resolve_outputs_dir(None))


def with_outputs_root(
    overrides: dict[str, Any] | None, outputs_dir: str | Path | None
) -> dict[str, Any] | None:
    """Config overrides that also put the outputs root at `outputs_dir`.

    A run that names an outputs directory finds its products there; without
    this its renders, state and temp files still went to the configured
    root, so a scratch copy of a product overwrote the real one. A relative
    path is taken from the repository root, as everywhere else. Passed only
    to the config load: the dotted overrides handed to the per-render merge
    stay as they were.
    """
    if not outputs_dir:
        return overrides
    path = Path(outputs_dir)
    if not path.is_absolute():
        path = get_project_root() / path
    return {**(overrides or {}), "output_dir": str(path)}


if __name__ == "__main__":
    main()
