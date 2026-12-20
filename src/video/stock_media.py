"""Stock Media Fetcher Module

This module handles the fetching and management of stock media (images and videos) from
external providers like Pexels. It provides functionality for searching, downloading,
and tracking attribution information for media used in video production.

Key features:
- API integration with Pexels for high-quality stock media
- Query caching to reduce redundant API calls
- Concurrent download management with rate limiting
- Media metadata tracking for proper attribution
- Support for both images and videos with format validation

The module implements resilient error handling and fallback mechanisms to ensure
reliable media acquisition even when API issues occur.
"""

import asyncio
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
from pexelsapi.pexels import Pexels

from src.utils import download_file, ensure_dirs_exist, get_filename_from_url
from src.utils.circuit_breaker import pexels_circuit_breaker
from src.utils.retry import retry_network
from src.video.config import ApiSettings, MediaSettings, StockMediaSettings

# Configure module logger
logger = logging.getLogger(__name__)


def _within_duration(
    videos: list[dict[str, Any]], low: float, high: float
) -> list[dict[str, Any]]:
    """The search results whose length is within the configured bounds."""
    kept = []
    for video in videos:
        try:
            length = float(video.get("duration"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if low <= length <= high:
            kept.append(video)
    return kept


@dataclass
class StockMediaInfo:
    """Container for stock media metadata and attribution information.

    This class stores all the necessary information about a stock media item,
    including its source, type, author, and local path. It's used for both
    tracking downloaded media and generating proper attribution.

    Attributes
    ----------
        source: The provider name (e.g., "Pexels")
        type: Media type ("image" or "video")
        url: Original URL of the media
        author: Creator/photographer name for attribution
        path: Local filesystem path where the media is stored
        duration: Length in seconds (for videos only, None for images)
        relevance_score: The multimodal model's 0-3 judgement of the item
            against the script, when the judge ran (#341); None when it did
            not, or when this item's judgement failed and it was chosen as a
            last resort.
        query: The search phrase this item came back from, when the render
            searched several. A render whose footage does not match its
            narration has two possible causes needing opposite fixes -- the
            phrase named the wrong subject, or the library answered a good
            phrase loosely -- and without this the two are indistinguishable
            from the run directory.

    """

    source: str
    type: str
    url: str
    author: str
    path: Path
    duration: float | None = None
    query: str | None = None
    relevance_score: int | None = None
    # `<source>:<provider id>`, recorded per render for the reuse guard.
    stock_id: str | None = None


class StockMediaFetcher:
    """Fetches and manages stock media from external providers.

    This class handles the searching, downloading, and tracking of stock media
    (images and videos) from providers like Pexels. It implements caching to reduce
    API calls and manages concurrent downloads with rate limiting.

    The fetcher supports searching by keywords, downloading media to local storage,
    and tracking attribution information for proper crediting in videos.
    """

    def __init__(
        self,
        settings: StockMediaSettings,
        secrets: dict[str, str],
        media_settings: MediaSettings,
        api_settings=None,
        llm_settings: Any = None,
        recent_stock_ids: dict[str, int] | None = None,
    ):
        """Initialize the stock media fetcher with configuration and credentials.

        Args:
        ----
            settings: Configuration for stock media providers and search parameters
            secrets: Dictionary containing API keys and credentials
            media_settings: Media format and quality settings
            api_settings: API configuration for timeouts and concurrency limits
            llm_settings: The LLM settings, for the relevance judge and its API
                key name; None leaves selection as the random sample
            recent_stock_ids: Stock ids used in recent renders, each with how
                many renders ago; the reuse guard keeps them out of the pool

        """
        self.settings = settings
        self.secrets = secrets
        self.media_settings = media_settings
        self.api_settings = api_settings
        # Carries `stock_relevance` and the model's API key name; None means
        # the judge is off and selection is the random sample (#341).
        self.llm_settings = llm_settings
        self.recent_stock_ids = recent_stock_ids or {}
        self.api_key = secrets.get(settings.pexels_api_key_env_var)
        self.pexels_client = None
        # Cache for API query results
        self._query_cache: dict[
            tuple[str, str, int, str, str], list[dict[str, Any]]
        ] = {}

        # Use configurable concurrent download limit
        concurrent_downloads = (
            api_settings.stock_media_concurrent_downloads if api_settings else 5
        )
        self._semaphore = asyncio.Semaphore(concurrent_downloads)

        # Initialize Pexels client if API key is available
        if not self.api_key:
            logger.warning(
                "Pexels API key not found in %s. Stock media fetching disabled.",
                settings.pexels_api_key_env_var,
            )
        else:
            try:
                self.pexels_client = Pexels(self.api_key)
                logger.debug("Pexels API client initialized.")
            except Exception as e:
                logger.error("Failed to initialize Pexels API client: %s", e)
                self.pexels_client = None

    @retry_network()
    async def _search_and_select_pexels(
        self,
        search_query: str,
        item_type: str,
        count: int,
        orientation: str = "portrait",
        size: str = "large",
        script: str | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> list[dict[str, Any]]:
        if not self.pexels_client or count <= 0 or not search_query:
            return []

        cache_key = (search_query, item_type, count, orientation, size)
        if cache_key in self._query_cache:
            logger.debug("Using cached Pexels results for %s", cache_key)
            return self._query_cache[cache_key]

        # Use configurable search multiplier and max per page
        multiplier = (
            self.api_settings.stock_media_search_multiplier if self.api_settings else 2
        )
        max_per_page = (
            self.api_settings.stock_media_max_per_page if self.api_settings else 80
        )
        per_page = min(count * multiplier, max_per_page)
        relevance = self._relevance()
        if relevance and script and session:
            # The judge scores the whole page, not a slice sized for a random
            # sample: at twice the count it would see six thumbnails per
            # phrase, which by measurement hold about none of the fits, and
            # the selection would be the random sample it replaces. Never
            # smaller than the unjudged request, or a low cap would return
            # fewer items than the profile asked for and skip the render.
            per_page = min(
                max_per_page, max(count * multiplier, relevance[0].max_candidates)
            )
        logger.debug(
            "Searching Pexels for %s with query '%s' (per_page=%s)...",
            item_type,
            search_query,
            per_page,
        )

        fetched_items_raw: list[dict] = []
        try:
            if item_type == "photos":
                result = await asyncio.to_thread(
                    self.pexels_client.search_photos,
                    query=search_query,
                    per_page=per_page,
                    orientation=orientation,
                    size=size,
                )
                fetched_items_raw = (
                    result.get("photos", []) if isinstance(result, dict) else []
                )
            elif item_type == "videos":
                result = await asyncio.to_thread(
                    self.pexels_client.search_videos,
                    query=search_query,
                    per_page=per_page,
                    orientation=orientation,
                )
                # The client takes no duration bounds, so they apply here.
                fetched_items_raw = _within_duration(
                    result.get("videos", []) if isinstance(result, dict) else [],
                    self.media_settings.stock_video_min_duration_sec,
                    self.media_settings.stock_video_max_duration_sec,
                )

            logger.debug(
                "Found %s potential %s matching query '%s'.",
                len(fetched_items_raw),
                item_type,
                search_query,
            )

        except Exception as e:
            logger.exception(
                "Error searching Pexels API for %s with query '%s': %s",
                item_type,
                search_query,
                e,
            )
            return []

        processed_items: list[dict[str, Any]] = []
        if item_type == "photos":
            for photo in fetched_items_raw:
                original_url = photo.get("src", {}).get("original")
                if (
                    original_url
                    and isinstance(original_url, str)
                    and original_url.lower().startswith("http")
                ):
                    processed_items.append(
                        {
                            "id": photo.get("id"),
                            "url": original_url,
                            "thumbnail": photo.get("src", {}).get("tiny"),
                            "photographer": photo.get("photographer") or "Unknown",
                            "type": "image",
                            "duration": None,
                            "source": self.settings.source,
                        }
                    )
        elif item_type == "videos":
            for video in fetched_items_raw:
                best_file_url = None
                files = sorted(
                    video.get("video_files", []),
                    key=lambda x: x.get("width", 0) * x.get("height", 0),
                    reverse=True,
                )
                for vf in files:
                    if vf.get("link") and vf.get("file_type") == "video/mp4":
                        best_file_url = vf["link"]
                        break
                if (
                    best_file_url
                    and isinstance(best_file_url, str)
                    and best_file_url.lower().startswith("http")
                ):
                    processed_items.append(
                        {
                            "id": video.get("id"),
                            "url": best_file_url,
                            "thumbnail": video.get("image"),
                            "photographer": video.get("user", {}).get("name")
                            or "Unknown",
                            "type": "video",
                            "duration": video.get("duration"),
                            "source": self.settings.source,
                        }
                    )

        selected_items = await self._select(
            processed_items, count, search_query, script, session
        )
        self._query_cache[cache_key] = selected_items  # Cache results
        logger.debug("Selected %s %s for download.", len(selected_items), item_type)
        return selected_items

    def _stock_id(self, item: dict[str, Any]) -> str | None:
        item_id = item.get("id")
        if item_id is None:
            return None
        return f"{str(item.get('source') or self.settings.source).lower()}:{item_id}"

    def _guarding(self) -> bool:
        guard = getattr(self.settings, "stock_reuse_guard", None)
        return bool(guard is not None and guard.enabled and self.recent_stock_ids)

    def _select_judged_fresh_first(
        self,
        candidates: list[dict[str, Any]],
        scores: list[int | None],
        count: int,
        min_score: int,
    ) -> list[dict[str, Any]] | None:
        """The judge's pick with the reuse guard as a tie-break.

        The judge scores the whole page, so a fresh clip below `min_score`
        never displaces a reused one above it. Above the floor fresh clips
        come first, best score first, then reused ones least recently used
        first; below the floor only fills a shortfall, in the same order.
        None when nothing was scored, like `select_by_relevance`.
        """
        from src.video.stock_relevance import UNKNOWN

        if not any(s is not None for s in scores):
            return None
        recent = self.recent_stock_ids

        def rank(pair: tuple[dict[str, Any], int | None]) -> tuple:
            candidate, score = pair
            known = score if score is not None else UNKNOWN
            age = recent.get(self._stock_id(candidate) or "")
            fresh = age is None
            return (
                known < min_score,
                not fresh,
                -known if fresh else -(age or 0),
                random.random(),  # noqa: S311
            )

        ranked = sorted(zip(candidates, scores, strict=True), key=rank)[:count]
        reused = sum(1 for c, _ in ranked if self._stock_id(c) in recent)
        if reused:
            logger.info(
                "Stock reuse guard: reusing %d least recently used of %d judged",
                reused,
                len(candidates),
            )
        return [{**c, "score": s} for c, s in ranked]

    def _avoid_recent(
        self, candidates: list[dict[str, Any]], count: int, search_query: str
    ) -> list[dict[str, Any]]:
        """The candidates without those used in recent renders (design 0013).

        When fewer than `count` fresh ones remain, the least recently used
        fill the gap, so a render is never short of clips because of the guard.
        """
        if not self._guarding():
            return candidates
        recent = self.recent_stock_ids
        fresh = [c for c in candidates if self._stock_id(c) not in recent]
        if len(fresh) >= count:
            if len(fresh) < len(candidates):
                logger.info(
                    "Stock reuse guard: dropped %d recently used for '%s'",
                    len(candidates) - len(fresh),
                    search_query,
                )
            return fresh
        used = sorted(
            (c for c in candidates if self._stock_id(c) in recent),
            key=lambda c: recent[self._stock_id(c) or ""],
            reverse=True,
        )
        fill = used[: count - len(fresh)]
        logger.info(
            "Stock reuse guard: %d fresh for '%s'; reusing %d least recently used",
            len(fresh),
            search_query,
            len(fill),
        )
        return fresh + fill

    def _relevance(self) -> tuple[Any, str] | None:
        """The judge's settings and API key when it is on and reachable."""
        settings = self.llm_settings
        if settings is None:
            return None
        cfg = getattr(settings, "stock_relevance", None)
        if cfg is None or not cfg.enabled:
            return None
        api_key = self.secrets.get(settings.api_key_env_var) if self.secrets else None
        if not api_key:
            logger.debug(
                "Stock relevance judge skipped: no API key (%s)",
                settings.api_key_env_var,
            )
            return None
        return cfg, api_key

    async def _select(
        self,
        candidates: list[dict[str, Any]],
        count: int,
        search_query: str,
        script: str | None,
        session: aiohttp.ClientSession | None,
    ) -> list[dict[str, Any]]:
        """The judge's pick when it can run; the random sample otherwise."""
        relevance = self._relevance()
        if relevance and script and session and len(candidates) > count:
            from src.video.stock_relevance import (
                score_candidates,
                select_by_relevance,
            )

            cfg, api_key = relevance
            scores = await score_candidates(
                candidates,
                search_query,
                script,
                api_key=api_key,
                settings=cfg,
                session=session,
            )
            chosen = (
                self._select_judged_fresh_first(
                    candidates, scores, count, cfg.min_score
                )
                if self._guarding()
                else select_by_relevance(candidates, scores, count, cfg.min_score)
            )
            if chosen is not None:
                logger.info(
                    "Stock relevance for '%s': %d candidates judged, chose scores %s",
                    search_query,
                    sum(1 for s in scores if s is not None),
                    [item["score"] for item in chosen],
                )
                return chosen
            logger.warning(
                "Stock relevance judge returned no scores for '%s'; random sample",
                search_query,
            )
        candidates = self._avoid_recent(candidates, count, search_query)
        return random.sample(candidates, min(count, len(candidates)))  # noqa: S311

    @pexels_circuit_breaker
    async def fetch_and_download_stock(
        self,
        keywords: list[str],
        image_count: int,
        video_count: int,
        download_dir: Path,
        session: aiohttp.ClientSession,
        script: str | None = None,
    ) -> list[StockMediaInfo]:
        all_downloaded_info: list[StockMediaInfo] = []
        ensure_dirs_exist(download_dir)
        search_query = " ".join(keywords)
        download_tasks = []

        async def download_with_semaphore(url: str, save_path: Path) -> bool:
            async with self._semaphore:
                api = self.api_settings or ApiSettings.model_validate({})
                return await download_file(
                    url,
                    save_path,
                    session,
                    timeout_sec=api.download_timeout_sec,
                    retry_attempts=api.download_retry_attempts,
                    retry_min_wait_sec=api.download_retry_min_wait_sec,
                    retry_max_wait_sec=api.download_retry_max_wait_sec,
                )

        if image_count > 0 and self.pexels_client:
            selected_images = await self._search_and_select_pexels(
                search_query=search_query,
                item_type="photos",
                count=image_count,
                orientation="portrait",
                size="large",
                script=script,
                session=session,
            )
            logger.info("Queuing %s stock images for download.", len(selected_images))
            for i, item in enumerate(selected_images):
                img_url = item.get("url")
                author = item.get("photographer") or "Unknown"
                item_id = item.get("id")
                source = item.get("source", self.settings.source)
                if not img_url:
                    logger.warning(
                        "Skipping stock image %s due to missing URL.", item_id or i
                    )
                    continue
                save_filename = get_filename_from_url(
                    img_url, item_id or i, "image/jpeg"
                )
                save_path = download_dir / save_filename
                task = asyncio.create_task(download_with_semaphore(img_url, save_path))
                download_tasks.append(
                    (task, "image", img_url, author, save_path, source, None)
                    + (item.get("score"), self._stock_id(item))
                )

        if video_count > 0 and self.pexels_client:
            selected_videos = await self._search_and_select_pexels(
                search_query=search_query,
                item_type="videos",
                count=video_count,
                orientation="portrait",
                script=script,
                session=session,
            )
            logger.info("Queuing %s stock videos for download.", len(selected_videos))
            for i, item in enumerate(selected_videos):
                vid_url = item.get("url")
                author = item.get("photographer") or "Unknown"
                item_id = item.get("id")
                duration = item.get("duration")
                source = item.get("source", self.settings.source)
                if not vid_url:
                    logger.warning(
                        "Skipping stock video %s due to missing URL.", item_id or i
                    )
                    continue
                save_filename = get_filename_from_url(
                    vid_url, item_id or i, "video/mp4"
                )
                save_path = download_dir / save_filename
                task = asyncio.create_task(download_with_semaphore(vid_url, save_path))
                download_tasks.append(
                    (task, "video", vid_url, author, save_path, source, duration)
                    + (item.get("score"), self._stock_id(item))
                )

        if not download_tasks:
            logger.warning(
                "No stock media queued for download for keywords: %s.", search_query
            )
            return []

        logger.info("Starting %s stock media downloads...", len(download_tasks))
        download_results = await asyncio.gather(
            *[task for task, *_ in download_tasks], return_exceptions=True
        )

        for i, result in enumerate(download_results):
            task_info = download_tasks[i]
            (
                media_type,
                media_url,
                author,
                save_path,
                source,
                duration,
                score,
                stock_id,
            ) = task_info[1:]
            if isinstance(result, Exception):
                logger.error(
                    "Stock media download failed for %s from %s: %s",
                    media_type,
                    media_url,
                    result,
                )
            elif result is True:
                if save_path.exists() and save_path.stat().st_size > 0:
                    all_downloaded_info.append(
                        StockMediaInfo(
                            source=source,
                            type=media_type,
                            url=media_url,
                            author=author,
                            path=save_path,
                            duration=duration,
                            relevance_score=score,
                            stock_id=stock_id,
                        )
                    )
                else:
                    logger.error(
                        "Stock media download reported success but file missing/empty: "
                        "%s",
                        save_path,
                    )

        logger.info(
            "Successfully downloaded %s stock media items.", len(all_downloaded_info)
        )
        return all_downloaded_info
