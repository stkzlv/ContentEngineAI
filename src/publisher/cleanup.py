"""Post-publication cleanup for product directories.

This module handles cleanup of product directories after successful publication,
with safety features including verification, archiving, and audit logging.
"""

import asyncio
import contextlib
import json
import logging
import shutil
from asyncio import Semaphore, gather
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.publisher.base import PublisherError
from src.publisher.constants import DEFAULT_OUTPUTS_DIR, MAX_CONCURRENT_CLEANUPS
from src.publisher.content_kind import content_kind_for
from src.publisher.models import CleanupConfig, Platform
from src.publisher.tracking import get_publish_record
from src.utils.logging_setup import log_context
from src.utils.outputs_paths import durable_state_path, is_product_directory
from src.utils.render_record import (
    copy_record,
    files_size,
    has_final_video,
    match_record_files,
    records_root,
)

logger = logging.getLogger(__name__)

# A platform in one of these states has not finished and has not failed. The
# scheduler takes roughly 30-90s even on an immediate publish, so a single
# check right after `posts.create` sees every leg here and reads it as a
# failure to publish.
# `publishing` is what the post-level status reports; `processing` and
# `pending` belong to the per-platform vocabulary and cannot reach this reader
# today. They are listed so the set stays right if the source of the status
# changes, and because treating either as final would be the original bug.
TRANSIENT_STATUSES = frozenset({"publishing", "processing", "pending"})

# `scheduled` counts: a scheduled post is accepted and its media lives on the
# scheduler's CDN, so the local directory is no longer the only copy.
VALID_FOR_CLEANUP = frozenset({"published", "scheduled"})


def get_schedule_entry(
    product_id: str,
    platform: str,
    outputs_dir: Path = DEFAULT_OUTPUTS_DIR,
) -> dict[str, Any] | None:
    """Get schedule entry for product/platform from schedule.json.

    Args:
    ----
        product_id: Product identifier
        platform: Platform name
        outputs_dir: Root directory containing schedule.json

    Returns:
    -------
        Schedule entry dict if found, None otherwise

    """
    schedule_path = durable_state_path(outputs_dir, "schedule.json")
    if not schedule_path.exists():
        return None

    try:
        data = json.loads(schedule_path.read_text())
        entries = data.get("entries", [])

        # Find entry matching product_id and platform
        for entry in entries:
            if entry.get("product_id") == product_id:
                platforms = entry.get("platforms", [])
                if platform in platforms:
                    # Cast to dict to satisfy type checker
                    return dict(entry) if isinstance(entry, dict) else None

        return None
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to load schedule.json: %s", e)
        return None


class CleanupManager:
    """Manages post-publication cleanup of product directories.

    Provides safe cleanup with optional verification, archiving, and comprehensive
    audit logging. Ensures data is only removed after confirming successful
    publication to all required platforms.

    Attributes:
    ----------
        outputs_dir: Root directory containing product outputs
        config: Cleanup configuration with safety rules
        publisher: Publisher instance for verification
        audit_log_path: Path to cleanup_audit.json file

    Example:
    -------
        >>> config = CleanupConfig(enabled=True, verify_before_delete=True)
        >>> manager = CleanupManager(outputs_dir, config, publisher)
        >>> result = await manager.cleanup("B0TEST001", [Platform.YOUTUBE])
        >>> print(f"Cleaned up {result['disk_freed']} bytes")

    """

    def __init__(
        self,
        outputs_dir: Path,
        config: CleanupConfig,
        publisher: Any,
    ):
        """Initialize cleanup manager.

        Args:
        ----
            outputs_dir: Root directory containing product outputs
            config: Cleanup configuration
            publisher: Publisher instance for status verification

        """
        self.outputs_dir = Path(outputs_dir)
        self.config = config
        self.publisher = publisher
        self.audit_log_path = self.outputs_dir / "cleanup_audit.json"

        logger.debug(
            "CleanupManager initialized with outputs_dir=%s, enabled=%s",
            outputs_dir,
            config.enabled,
        )

    def _calculate_dir_size(self, directory: Path) -> int:
        """Calculate total size of directory recursively.

        Computes the total disk space used by all files and subdirectories
        within the specified directory.

        Args:
        ----
            directory: Path to directory to measure

        Returns:
        -------
            Total size in bytes, including all files and subdirectories

        Example:
        -------
            >>> size = manager._calculate_dir_size(Path("outputs/B0TEST001"))
            >>> print(f"Directory uses {size / 1024 / 1024:.2f} MB")

        """
        total_size = 0
        try:
            for item in directory.rglob("*"):
                if item.is_file():
                    total_size += item.stat().st_size
        except OSError as e:
            logger.warning("Error calculating size for %s: %s", directory, e)
        return total_size

    def _log_cleanup(
        self,
        product_id: str,
        platforms: list[Platform],
        post_urls: list[str],
        disk_freed_bytes: int,
        archive_path: Path | None = None,
        record_path: Path | None = None,
    ) -> None:
        """Append cleanup record to audit log atomically.

        Uses atomic write pattern (temp file + rename) to safely append
        cleanup records without data corruption.

        Args:
        ----
            product_id: Product identifier that was cleaned
            platforms: List of platforms the product was published to
            post_urls: List of published post URLs
            disk_freed_bytes: Amount of disk space freed in bytes
            archive_path: Path to ZIP archive if created, None otherwise
            record_path: Path to the kept record if one was copied

        Raises:
        ------
            IOError: If audit log write fails

        Example:
        -------
            >>> manager._log_cleanup(
            ...     "B0TEST001",
            ...     [Platform.YOUTUBE, Platform.TIKTOK],
            ...     ["https://youtube.com/post123", "https://tiktok.com/post456"],
            ...     1024000,
            ...     Path("outputs/archive/B0TEST001_2025-01-20.zip")
            ... )

        """
        # Load existing audit log or create new one
        if self.audit_log_path.exists():
            try:
                data = json.loads(self.audit_log_path.read_text())
                if not isinstance(data, dict) or "cleanups" not in data:
                    data = {"cleanups": []}
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Failed to load audit log, creating new: %s", e)
                data = {"cleanups": []}
        else:
            data = {"cleanups": []}

        # Create new cleanup record
        record = {
            "product_id": product_id,
            "platforms": [p.value for p in platforms],
            "post_urls": post_urls,
            "cleaned_at": datetime.now(UTC).isoformat(),
            "disk_freed_bytes": disk_freed_bytes,
            "archive_path": str(archive_path) if archive_path else None,
            "record_path": str(record_path) if record_path else None,
        }

        # Append record
        data["cleanups"].append(record)

        # Atomic write using temp file + rename pattern
        temp_path = self.audit_log_path.with_suffix(".tmp")
        try:
            temp_path.write_text(json.dumps(data, indent=2))
            temp_path.replace(self.audit_log_path)
            logger.info(
                "Logged cleanup for %s: %.2f MB freed",
                product_id,
                disk_freed_bytes / 1024 / 1024,
            )
        except OSError as e:
            logger.error("Failed to write audit log: %s", e)
            if temp_path.exists():
                temp_path.unlink()
            raise OSError(f"Failed to save cleanup audit log: {e}") from e

    async def _collect_platform_statuses(
        self, product_id: str, platforms: list[Platform]
    ) -> dict[str, str]:
        """Read the current status of every platform, one pass, no waiting."""
        platform_statuses: dict[str, str] = {}
        # One post often carries several platforms; ask the provider once.
        fetched: dict[str, dict] = {}

        for platform in platforms:
            # Try loading publish record first (immediate publishing)
            record = get_publish_record(product_id, platform.value, self.outputs_dir)

            # If no publish record, check schedule entries (scheduled posts)
            if not record:
                schedule_entry = get_schedule_entry(
                    product_id, platform.value, self.outputs_dir
                )
                if schedule_entry:
                    record = {
                        "post_id": str(schedule_entry.get("post_id", "")),
                        "status": str(schedule_entry.get("status", "")),
                    }

            if not record:
                platform_statuses[platform.value] = "not_published"
                logger.warning(
                    "No publish or schedule record found for %s on %s",
                    product_id,
                    platform.value,
                )
                continue

            post_id = record.get("post_id")

            # Every status is the provider's, a local `scheduled` included: a
            # post the provider deleted, or whose upload failed, is still
            # `scheduled` locally (REQ-PUB-052).
            if not post_id:
                platform_statuses[platform.value] = "missing_post_id"
                logger.warning(
                    "Record missing post_id for %s on %s", product_id, platform.value
                )
                continue

            try:
                if post_id not in fetched:
                    fetched[post_id] = await self.publisher.get_status(post_id)
                status_info = fetched[post_id]
                status = status_info.get("status", "unknown")
                if status == "scheduled" and status_info.get("media_count") == 0:
                    # Accepted with no video: nothing on the provider's side
                    # replaces the local file.
                    status = "no_media"
                platform_statuses[platform.value] = status

                logger.debug(
                    "Platform %s status: %s (post_id: %s, from API)",
                    platform.value,
                    status,
                    post_id,
                )
            except Exception as e:  # Network/SDK errors
                # This error decides whether a directory is deleted, so the
                # traceback matters.
                logger.exception(
                    "Failed to get status for %s (post_id: %s): %s",
                    platform.value,
                    post_id,
                    e,
                )
                platform_statuses[platform.value] = "api_error"

        return platform_statuses

    def _settle_delays(self) -> list[float]:
        """Delays between status re-checks, summing to settle_timeout_sec.

        Starts at ``settle_initial_delay_sec`` and doubles, with the final delay
        trimmed so the schedule never waits longer than the configured budget.
        An empty list means the caller checks once and does not wait.

        A non-positive value in either field means "do not wait". The delay is
        checked here rather than rejected at construction: the cleanup parser
        falls back to a whole default config on a `ValueError`, so refusing one
        key would discard the operator's other cleanup settings with it. A zero
        delay must also be caught before the loop, which would otherwise never
        advance `spent`.
        """
        budget = float(self.config.settle_timeout_sec)
        delay = float(self.config.settle_initial_delay_sec)
        if budget <= 0 or delay <= 0:
            return []

        delays: list[float] = []
        spent = 0.0
        while spent < budget:
            step = min(delay, budget - spent)
            delays.append(step)
            spent += step
            delay *= 2

        return delays

    def _verdict(self, platform_statuses: dict[str, str]) -> bool:
        """Whether these statuses satisfy the configured cleanup requirement."""
        valid = VALID_FOR_CLEANUP
        if self.config.require_all_platforms:
            return all(s in valid for s in platform_statuses.values())
        return any(s in valid for s in platform_statuses.values())

    def _verdict_is_settled(self, platform_statuses: dict[str, str]) -> bool:
        """Whether waiting longer could still change the answer.

        Waiting for a transient leg is pointless once the verdict is fixed: one
        `failed` leg already sinks an all-platforms run, and one `published` leg
        already carries an any-platform run. Without this, a `cleanup --all`
        sweep over a product published to two of three platforms sat out the
        whole budget per product to reach a verdict it had on the first read.
        """
        valid = VALID_FOR_CLEANUP
        final = [s for s in platform_statuses.values() if s not in TRANSIENT_STATUSES]
        if self.config.require_all_platforms:
            return any(s not in valid for s in final)
        return any(s in valid for s in final)

    async def verify_publication(
        self, product_id: str, platforms: list[Platform], settle: bool = True
    ) -> tuple[bool, dict[str, str]]:
        """Verify all platforms successfully published via API.

        Checks publication status for each platform by querying the publisher's
        API. If require_all_platforms is True, verifies all platforms are published.

        A platform that is still working (``publishing``, ``processing``,
        ``pending``) has not failed yet, so the check is repeated on a widening
        delay until every platform reaches a final status or
        ``settle_timeout_sec`` is spent. Nothing transient means no waiting and
        no extra API calls.

        Args:
        ----
            product_id: Product identifier to verify
            platforms: List of platforms to check
            settle: Wait for a platform still publishing. False checks once,
                which is what a dry run wants: a preview that reports "still
                publishing" carries the same information as one that waited
                five minutes to say so.

        Returns:
        -------
            Tuple of (all_published, platform_statuses)
                - all_published: True if all required platforms published
                - platform_statuses: Dict mapping platform name to status

        Example:
        -------
            >>> success, statuses = await manager.verify_publication(
            ...     "B0TEST001", [Platform.YOUTUBE, Platform.TIKTOK]
            ... )
            >>> if success:
            ...     print("Ready for cleanup")
            >>> else:
            ...     print(f"Not published: {statuses}")

        """
        platform_statuses = await self._collect_platform_statuses(product_id, platforms)

        for delay in self._settle_delays() if settle else []:
            pending = sorted(
                p for p, s in platform_statuses.items() if s in TRANSIENT_STATUSES
            )
            if not pending or self._verdict_is_settled(platform_statuses):
                break

            logger.info(
                "Waiting %.0fs for %s to settle on %s",
                delay,
                product_id,
                ", ".join(pending),
            )
            await asyncio.sleep(delay)
            platform_statuses = await self._collect_platform_statuses(
                product_id, platforms
            )

        all_published = self._verdict(platform_statuses)

        if all_published:
            logger.info(
                "Verification passed for %s (require_all=%s)",
                product_id,
                self.config.require_all_platforms,
            )
        else:
            failed = [
                f"{p}={s}" for p, s in platform_statuses.items() if s != "published"
            ]
            logger.warning(
                "Verification failed for %s: %s", product_id, ", ".join(failed)
            )

        return all_published, platform_statuses

    def archive_directory(self, product_dir: Path) -> Path:
        """Create ZIP archive of directory before deletion.

        Creates a compressed ZIP archive of the entire product directory
        with timestamp in the filename for uniqueness.

        Args:
        ----
            product_dir: Path to product directory to archive

        Returns:
        -------
            Path to created ZIP archive file

        Raises:
        ------
            ValueError: If product_dir doesn't exist or isn't a directory
            IOError: If archive creation fails

        Example:
        -------
            >>> archive = manager.archive_directory(
            ...     Path("outputs/B0TEST001")
            ... )
            >>> print(f"Archived to {archive}")
            outputs/archive/B0TEST001_20250120T143000.zip

        """
        if not product_dir.exists():
            raise ValueError(f"Product directory does not exist: {product_dir}")
        if not product_dir.is_dir():
            raise ValueError(f"Path is not a directory: {product_dir}")

        # Create archive directory if it doesn't exist
        archive_dir = self.config.archive_dir
        archive_dir.mkdir(parents=True, exist_ok=True)

        # Generate archive filename with timestamp
        product_id = product_dir.name
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        archive_name = f"{product_id}_{timestamp}"
        archive_base = archive_dir / archive_name

        logger.info("Creating archive for %s...", product_id)

        try:
            # Create ZIP archive (shutil.make_archive adds .zip extension)
            archive_path = shutil.make_archive(
                str(archive_base), "zip", product_dir.parent, product_dir.name
            )
            archive_path_obj = Path(archive_path)

            archive_size = archive_path_obj.stat().st_size
            logger.info(
                "Archive created: %s (%.2f MB)",
                archive_path_obj.name,
                archive_size / 1024 / 1024,
            )

            return archive_path_obj
        except OSError as e:
            logger.error("Failed to create archive for %s: %s", product_dir, e)
            raise OSError(f"Archive creation failed: {e}") from e

    def _record_plan(
        self, product_id: str, product_dir: Path
    ) -> tuple[list[str], str | None] | None:
        """The files a kept record would hold and the kind, or None for no record.

        An unreadable kind keeps a record: a missing copy costs more than an
        extra one (REQ-PUB-212).
        """
        if not self.config.keep_record:
            return None
        kind = content_kind_for(product_id, self.outputs_dir)
        kinds = self.config.record_kinds
        if kinds and kind is not None and kind not in kinds:
            return None
        return match_record_files(product_dir, self.config.record_files), kind

    def _should_cleanup(self, product_id: str, published_at: datetime | None) -> bool:
        """Check if product should be cleaned up based on age.

        Applies keep_published_days rule to determine if enough time has
        passed since publication.

        Args:
        ----
            product_id: Product identifier
            published_at: When product was published (None = cleanup immediately)

        Returns:
        -------
            True if product should be cleaned up, False otherwise

        """
        if self.config.keep_published_days == 0:
            # Immediate cleanup
            return True

        if not published_at:
            logger.warning(
                "No published_at timestamp for %s, allowing cleanup", product_id
            )
            return True

        # Check if enough days have passed
        age = datetime.now(UTC) - published_at
        required_age = timedelta(days=self.config.keep_published_days)

        if age >= required_age:
            logger.debug(
                "%s is %d days old (>= %d), cleanup allowed",
                product_id,
                age.days,
                self.config.keep_published_days,
            )
            return True
        else:
            logger.info(
                "%s is only %d days old (< %d), skipping cleanup",
                product_id,
                age.days,
                self.config.keep_published_days,
            )
            return False

    async def cleanup(
        self, product_id: str, platforms: list[Platform], dry_run: bool = False
    ) -> dict[str, bool | str | int]:
        """Clean up one product, with its id on every log record."""
        with log_context(product_id=product_id):
            return await self._cleanup(product_id, platforms, dry_run)

    async def _cleanup(
        self, product_id: str, platforms: list[Platform], dry_run: bool = False
    ) -> dict[str, bool | str | int]:
        """Cleanup published product directory with safety checks.

        Executes cleanup workflow with optional verification and archiving
        based on configuration. Removes product directory and logs to audit.

        Args:
        ----
            product_id: Product identifier to cleanup
            platforms: List of platforms product was published to
            dry_run: If True, preview without actual deletion

        Returns:
        -------
            Dictionary with:
                - success: Whether cleanup succeeded
                - message: Human-readable result message
                - disk_freed: Bytes of disk space freed (0 if dry_run)

        Example:
        -------
            >>> result = await manager.cleanup(
            ...     "B0TEST001", [Platform.YOUTUBE], dry_run=True
            ... )
            >>> print(result['message'])
            [DRY RUN] Would cleanup B0TEST001 (150.5 MB)

        """
        if not self.config.enabled:
            return {
                "success": False,
                "message": f"Cleanup disabled in configuration for {product_id}",
                "disk_freed": 0,
            }

        product_dir = self.outputs_dir / product_id

        if not product_dir.exists():
            return {
                "success": False,
                "message": f"Product directory not found: {product_id}",
                "disk_freed": 0,
            }

        # Check age requirement
        # Try to get published_at from tracking
        if platforms:
            first_platform = platforms[0]
            record = get_publish_record(
                product_id, first_platform.value, self.outputs_dir
            )
            published_at_str = record.get("published_at") if record else None
            published_at = None
            if published_at_str:
                with contextlib.suppress(ValueError, TypeError):
                    published_at = datetime.fromisoformat(published_at_str)

            if not self._should_cleanup(product_id, published_at):
                return {
                    "success": False,
                    "message": (
                        f"Product {product_id} not old enough for cleanup "
                        f"(keep_published_days={self.config.keep_published_days})"
                    ),
                    "disk_freed": 0,
                }

        # Verify publication if configured
        if self.config.verify_before_delete:
            logger.info("Verifying publication status for %s...", product_id)
            # A preview must not sit out the settle budget. `cleanup --all
            # --dry-run` is step one of the documented pre-cleanup runbook, and
            # "would skip, still publishing" is the same answer five minutes
            # later.
            all_published, statuses = await self.verify_publication(
                product_id, platforms, settle=not dry_run
            )

            if not all_published:
                failed_platforms = [
                    f"{p}={s}" for p, s in statuses.items() if s != "published"
                ]
                return {
                    "success": False,
                    "message": (
                        f"Cannot cleanup {product_id}: not published to all "
                        f"platforms ({', '.join(failed_platforms)})"
                    ),
                    "disk_freed": 0,
                }

        # A record without the video is not worth deleting the original for.
        plan = self._record_plan(product_id, product_dir)
        if plan is not None and not has_final_video(plan[0]):
            return {
                "success": False,
                "message": (
                    f"Cannot cleanup {product_id}: its record would lack the "
                    "final video"
                ),
                "disk_freed": 0,
            }

        # Calculate disk space
        disk_freed = self._calculate_dir_size(product_dir)

        # Dry run mode
        if dry_run:
            kept = ""
            if plan is not None:
                files, _ = plan
                kept = (
                    f", keeping a record of {len(files)} files "
                    f"({files_size(product_dir, files) / 1024 / 1024:.2f} MB)"
                )
                logger.info("[DRY RUN] Record of %s: %s", product_id, ", ".join(files))
            logger.info(
                "[DRY RUN] Would cleanup %s (%.2f MB)%s",
                product_id,
                disk_freed / 1024 / 1024,
                kept,
            )
            return {
                "success": True,
                "message": (
                    f"[DRY RUN] Would cleanup {product_id} "
                    f"({disk_freed / 1024 / 1024:.2f} MB){kept}"
                ),
                "disk_freed": 0,
            }

        # Archive if configured
        archive_path = None
        if self.config.archive_before_delete:
            try:
                archive_path = self.archive_directory(product_dir)
            except OSError as e:
                logger.error("Archive failed for %s: %s", product_id, e)
                return {
                    "success": False,
                    "message": f"Archive creation failed: {e}",
                    "disk_freed": 0,
                }

        record_path = None
        if plan is not None:
            files, kind = plan
            dest = records_root(self.config.archive_dir) / product_id
            try:
                record_path = copy_record(product_dir, dest, files, kind)
            except OSError as e:
                logger.error("Record copy failed for %s: %s", product_id, e)
                return {
                    "success": False,
                    "message": f"Record copy failed: {e}",
                    "disk_freed": 0,
                }
            logger.info("Kept a record of %s in %s", product_id, record_path)

        # Get post URLs for audit log
        post_urls = []
        for platform in platforms:
            record = get_publish_record(product_id, platform.value, self.outputs_dir)
            if record and record.get("post_url"):
                post_urls.append(record["post_url"])

        # Remove directory
        try:
            shutil.rmtree(product_dir)
            logger.info(
                "Removed product directory: %s (%.2f MB freed)",
                product_id,
                disk_freed / 1024 / 1024,
            )
        except OSError as e:
            logger.error("Failed to remove directory %s: %s", product_dir, e)
            return {
                "success": False,
                "message": f"Directory removal failed: {e}",
                "disk_freed": 0,
            }

        # Log cleanup to audit
        try:
            self._log_cleanup(
                product_id, platforms, post_urls, disk_freed, archive_path, record_path
            )
        except OSError as e:
            logger.error("Failed to log cleanup for %s: %s", product_id, e)
            # Don't fail cleanup if logging fails

        return {
            "success": True,
            "message": (
                f"Successfully cleaned up {product_id} "
                f"({disk_freed / 1024 / 1024:.2f} MB freed)"
            ),
            "disk_freed": disk_freed,
        }

    async def cleanup_all(
        self, platforms: list[Platform], dry_run: bool = False
    ) -> dict[str, int]:
        """Cleanup all successfully published products in batch.

        Scans outputs directory for all product directories and cleans up
        those that have been published to all required platforms.

        Args:
        ----
            platforms: List of platforms to check for publication
            dry_run: If True, preview without actual deletion

        Returns:
        -------
            Dictionary with:
                - cleaned: Number of products cleaned
                - skipped: Number of products skipped
                - disk_freed: Total bytes of disk space freed

        Example:
        -------
            >>> summary = await manager.cleanup_all(
            ...     [Platform.YOUTUBE, Platform.TIKTOK], dry_run=False
            ... )
            >>> print(f"Cleaned {summary['cleaned']} products")
            >>> print(f"Freed {summary['disk_freed'] / 1024 / 1024:.2f} MB")

        """
        if not self.config.enabled:
            logger.info("Cleanup disabled in configuration")
            return {"cleaned": 0, "skipped": 0, "disk_freed": 0}

        # The global directories (state, logs, cache, ...) are not products.
        # A shorter local list here sent them through per-product cleanup,
        # which warned for each of them on every platform.
        product_dirs = [
            d for d in self.outputs_dir.iterdir() if is_product_directory(d)
        ]

        logger.info("Found %d product directories", len(product_dirs))

        cleaned = 0
        skipped = 0
        disk_freed = 0

        # Limit concurrent operations
        semaphore = Semaphore(MAX_CONCURRENT_CLEANUPS)

        async def cleanup_with_semaphore(product_id: str):
            async with semaphore:
                return await self.cleanup(product_id, platforms, dry_run)

        # Process each product
        results = await gather(
            *[cleanup_with_semaphore(d.name) for d in product_dirs],
            return_exceptions=True,
        )

        for result in results:
            if isinstance(result, Exception):
                logger.error("Cleanup failed: %s", result)
                skipped += 1
            elif isinstance(result, dict):
                if result.get("success"):
                    cleaned += 1
                    disk_freed += result.get("disk_freed", 0)
                else:
                    skipped += 1
            else:
                skipped += 1

        logger.info(
            "Cleanup complete: %d cleaned, %d skipped, %.2f MB freed",
            cleaned,
            skipped,
            disk_freed / 1024 / 1024,
        )

        return {"cleaned": cleaned, "skipped": skipped, "disk_freed": disk_freed}


async def cleanup_after_publish(
    outputs_dir: Path,
    product_id: str,
    platforms: list[Platform],
    config: CleanupConfig,
    publisher: Any,
) -> bool:
    """Run the manager's cleanup for one product a path has just published.

    One policy on every publish path: `CleanupManager.cleanup` checks the
    product's age against `keep_published_days` and, with
    `verify_before_delete`, that every leg is live or scheduled before the
    directory goes. The global batch used to remove the directory the moment
    every platform accepted the post; that was a second policy, and this
    wrapper is the decision to retire it (#491). A refusal or an error is
    logged and returned, never raised: the post exists either way.

    Returns True when the directory was removed.
    """
    if not config.enabled:
        logger.debug("Cleanup not configured; keeping %s", product_id)
        return False
    try:
        result = await CleanupManager(
            outputs_dir=outputs_dir, config=config, publisher=publisher
        ).cleanup(product_id=product_id, platforms=platforms, dry_run=False)
    except (OSError, ValueError, PublisherError) as e:
        logger.warning("Cleanup failed for %s: %s", product_id, e)
        return False
    if result.get("success"):
        logger.info("Cleaned up %s: %s", product_id, result.get("message", "success"))
        return True
    logger.warning(
        "Cleanup skipped for %s: %s", product_id, result.get("message", "unknown")
    )
    return False
