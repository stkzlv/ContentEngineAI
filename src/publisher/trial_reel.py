"""Whether a post's Instagram leg goes out as a trial reel (REQ-PUB-174)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.publisher.models import InstagramTrialReelConfig

logger = logging.getLogger(__name__)

INSTAGRAM = "instagram"
# The key the Instagram entry of `platform_contents` carries the strategy in.
TRIAL_KEY = "trial_graduation"
OVERRIDE_FIELD = "instagram_trial_reel"


def trial_override(product_dir: Path) -> bool | None:
    """A post's own choice from its metadata.json, or None when it sets none.

    Only a JSON true or false counts; anything else is logged and ignored.
    """
    path = product_dir / "metadata.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or OVERRIDE_FIELD not in data:
        return None
    value = data[OVERRIDE_FIELD]
    if value is True or value is False:
        return value
    logger.warning("Ignoring %s in %s: not true or false", OVERRIDE_FIELD, path)
    return None


def trial_strategy(
    config: InstagramTrialReelConfig | None,
    product_id: str,
    outputs_dir: Path | None,
    platforms: list[str],
) -> str | None:
    """The graduation strategy for this post's trial reel, or None for no trial.

    The post's metadata.json wins over the configured switch, in either
    direction. A post with no Instagram leg is never a trial.
    """
    if INSTAGRAM not in {str(name).lower() for name in platforms}:
        return None
    if not isinstance(config, InstagramTrialReelConfig):
        config = InstagramTrialReelConfig()
    own = trial_override(outputs_dir / product_id) if outputs_dir else None
    enabled = config.enabled is True if own is None else own
    return config.graduation_strategy if enabled else None


def with_trial(
    platform_contents: dict[str, dict[str, Any]] | None, strategy: str | None
) -> dict[str, dict[str, Any]] | None:
    """`platform_contents` with the strategy named in the Instagram entry."""
    if not strategy:
        return platform_contents
    contents = dict(platform_contents or {})
    contents[INSTAGRAM] = {**contents.get(INSTAGRAM, {}), TRIAL_KEY: strategy}
    return contents
