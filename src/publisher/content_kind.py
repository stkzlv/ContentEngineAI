"""The content kind of a rendered record, for slots that name a kind."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

KIND_PRODUCT = "product"
KIND_TUTORIAL = "tutorial"
# The kinds the pipeline writes. A record can carry another, so a slot may
# name one too; the loader warns, because a misspelt kind matches no post.
KNOWN_KINDS = frozenset(
    {KIND_PRODUCT, KIND_TUTORIAL, "commentary", "correction", "reply"}
)


def content_kind(record: dict) -> str:
    """A topic's own kind, `tutorial` for a topic without one, else `product`."""
    topic_kind = record.get("topic_kind")
    if isinstance(topic_kind, str) and topic_kind.strip():
        return topic_kind.strip().lower()
    topic = record.get("topic")
    if isinstance(topic, str) and topic.strip():
        return KIND_TUTORIAL
    return KIND_PRODUCT


def content_kind_for(product_id: str, outputs_dir: Path) -> str | None:
    """The kind of a record on disk; None when it cannot be read.

    None places the post in any slot, as before slots named kinds.
    """
    data_path = outputs_dir / product_id / "data.json"
    try:
        raw = json.loads(data_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "No readable record for %s (%s): any slot accepts it", product_id, exc
        )
        return None
    record = raw[0] if isinstance(raw, list) and raw else raw
    if not isinstance(record, dict):
        logger.warning(
            "Record for %s is not a mapping: any slot accepts it", product_id
        )
        return None
    return content_kind(record)
