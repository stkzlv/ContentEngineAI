"""Build producer input records from a topic instead of a scraped product.

The producer normally starts from `outputs/<ASIN>/data.json`, written by the
scraper. Content that is about a problem rather than a product has nothing to
scrape, so this module builds the same record from a title and a description.

Nothing downstream changes: the record is the one the pipeline already consumes,
and the run lands in an outputs directory the same way a scraped product does,
because `orchestration.create_video_for_product` derives the directory from the
record's identifier.

Two fields exist on the record with nothing to put in them. `price` and `url`
describe a listing, and a topic has no listing, so both are left empty rather
than filled with a plausible-looking value. Removing them for topic records is
tracked separately.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.scraper.amazon.models import ProductData
from src.scraper.base.models import Platform
from src.video.beat_plan import (
    BeatPlanError,
    beats_from_records,
    check_beats,
    parse_beats,
)
from src.video.topic_sources import SourcesError, parse_sources

logger = logging.getLogger(__name__)

# Cap the slug well under the filesystem limit that `sanitize_filename` enforces.
# Long enough to stay readable in `outputs/`, short enough to keep paths workable.
MAX_SLUG_LENGTH = 60

# Prefix on the generated identifier. Makes topic directories obvious in
# `outputs/` at a glance, and greppable when they need migrating.
TOPIC_ID_PREFIX = "topic-"


TOPIC_KINDS = ("tutorial", "commentary", "correction")

# A reply video's identifier prefix (REQ-CNT-176). Under the topic prefix, so
# every check that keeps a topic's id out of hashtags and product-only lines
# covers a reply too.
REPLY_ID_PREFIX = f"{TOPIC_ID_PREFIX}reply-"
# Words of the comment that title a reply.
REPLY_TITLE_WORDS = 8


class TopicInputError(ValueError):
    """Raised when a topic file is malformed.

    Deliberately raised rather than skipping the offending entry: a topics file
    is written by hand, and silently dropping one line means a batch renders
    fewer videos than asked for without saying so.
    """


@dataclass
class TopicSpec:
    """A topic to render a video about.

    Attributes
    ----------
        title: The subject, used as the record title and to derive the slug.
        description: Source material for the script. The script generator reads
            only the title and the description, so this is what shapes the video.
        keywords: Optional stock-media search terms for this topic.
        search: Optional search the content research measures this topic
            by, where the title is too long for Google Trends. No render
            reads it.
        kind: "tutorial" (the default: a step list and a how-to script),
            "commentary" (an opinion take with no steps, REQ-CNT-166) or
            "correction" (a commentary that corrects a published record,
            REQ-CNT-175).
        corrects: The published record a correction corrects; set exactly
            when `kind` is "correction".
        script: A script supplied word for word (REQ-VID-172), from a topic
            entry's `script` or `script_file`, or `--script-file`. Empty means
            the producer writes the script.
        beats: A beat plan tied to the supplied script's words (REQ-VID-175),
            in the stored form of `Beat.to_dict`, file paths resolved.
        sources: Where the topic's facts come from (REQ-VID-198): `name`,
            `url` and the `values` taken from each.

    """

    title: str
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    search: str = ""
    kind: str = "tutorial"
    corrects: str = ""
    # A series episode (REQ-CNT-193); checked against the config's series
    # when the render's config is made.
    series: str = ""
    claim: str = ""
    verdict: str = ""
    credit: str = ""
    script: str = ""
    beats: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate here so `--topic` and a topics file behave identically.

        Constructing the spec inline for `--topic` would otherwise skip the
        checks the file loader applies, and a blank title renders into a
        directory named for nothing.
        """
        if not isinstance(self.title, str) or not self.title.strip():
            raise TopicInputError("Topic title is required and must not be blank")
        self.title = self.title.strip()
        if self.kind not in TOPIC_KINDS:
            raise TopicInputError(
                f"Topic kind must be one of {', '.join(TOPIC_KINDS)}, got {self.kind!r}"
            )
        self.corrects = (self.corrects or "").strip()
        if self.kind == "correction" and not self.corrects:
            raise TopicInputError("A correction names the record it corrects")
        if self.corrects and self.kind != "correction":
            raise TopicInputError("'corrects' applies to a topic of kind correction")
        for name in ("series", "claim", "verdict", "credit"):
            setattr(self, name, (getattr(self, name) or "").strip())
        if self.series and not (self.claim and self.verdict):
            raise TopicInputError("A series topic names its claim and verdict")
        if not self.series and (self.claim or self.verdict or self.credit):
            raise TopicInputError("'claim', 'verdict' and 'credit' need a series")
        if self.beats:
            # Checked here too, so every way a spec is made refuses the same
            # plans before any media is fetched (REQ-VID-176).
            if not self.script:
                raise TopicInputError("'beats' need a supplied script")
            try:
                # No row cap here: it is `charts.max_points`, which the
                # visuals step checks before voicing.
                check_beats(beats_from_records(self.beats), self.script, None)
            except BeatPlanError as exc:
                raise TopicInputError(str(exc)) from None
        if self.sources:
            try:
                self.sources = parse_sources(self.sources)
            except SourcesError as exc:
                raise TopicInputError(str(exc)) from None


def read_script_file(path: Path) -> str:
    """A supplied script's text; a missing or empty file is refused (REQ-VID-173)."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise TopicInputError(f"Could not read script file {path}: {e}") from e
    if not text:
        raise TopicInputError(f"Script file {path} is empty")
    return text


def _entry_script(entry: dict, source: str | Path) -> str:
    """The script a topic entry supplies through `script` or `script_file`.

    Decided by presence, not value: a bare `script:` (YAML null) is an empty
    text and refused, never read as "no script" (REQ-VID-173).
    """
    if "script" in entry and "script_file" in entry:
        raise TopicInputError("set 'script' or 'script_file', not both")
    if "script" in entry:
        inline = entry["script"]
        if not isinstance(inline, str) or not inline.strip():
            raise TopicInputError("'script' must be non-empty text")
        return inline.strip()
    if "script_file" in entry:
        file_name = entry["script_file"]
        if not isinstance(file_name, str) or not file_name.strip():
            raise TopicInputError("'script_file' must be a path")
        path = Path(file_name.strip()).expanduser()
        if not path.is_absolute():
            # Relative to the file that names it, so a topics file and its
            # scripts move together.
            path = Path(source).parent / path
        return read_script_file(path)
    return ""


def topic_slug(title: str) -> str:
    """Derive a filesystem-safe, deterministic slug from a topic title.

    Deterministic so that re-running the same topic resumes the existing run
    directory and its pipeline state rather than starting a second one beside it.

    Accents are folded and punctuation collapsed, so titles differing only in
    case or punctuation produce the same slug.
    """
    normalized = unicodedata.normalize("NFKD", title)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_only.lower()).strip("-")
    if not slug:
        # Titles that are entirely punctuation or non-Latin script leave nothing
        # behind. Fall back rather than produce a bare prefix or an empty path.
        return "untitled"
    return slug[:MAX_SLUG_LENGTH].strip("-")


def topic_product_id(title: str) -> str:
    """Identifier for a topic's run, which also names its outputs directory.

    The readable slug is suffixed with a digest of the full title because the
    slug alone is not unique: it truncates, and it drops every character outside
    the Latin alphabet, so two long titles sharing a prefix collide and any two
    non-Latin titles both reduce to "untitled". A collision is silent and
    expensive. The second run inherits the first's completed
    `pipeline_state.json`, skips every step, and reports success while handing
    back the first topic's video.

    Keyed on the exact title, so the same title resumes its own run.
    """
    digest = hashlib.md5(title.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return f"{TOPIC_ID_PREFIX}{topic_slug(title)}-{digest}"


def build_topic_product(spec: TopicSpec) -> ProductData:
    """Build the record the producer consumes from a topic.

    The identifier goes in `asin` because that is the field the producer reads
    first when choosing the run directory. It is the wrong name for a topic and
    is tracked for replacement; the alternative, leaving it unset, names the
    directory from a truncated title with no marker that it is a topic at all.
    """
    return ProductData(
        title=spec.title,
        price="",
        url="",
        # `platform` is a required field with no neutral value, and
        # `ProductData.__post_init__` would stamp AMAZON regardless. Set it
        # explicitly so the record is honest about what it says rather than
        # relying on a fallback. `topic` is what actually distinguishes it.
        platform=Platform.AMAZON,
        description=spec.description,
        # Comma-joined: `resolve_topic_keywords` splits on this, so phrases
        # like "wifi router" survive as one search term.
        keyword=", ".join(spec.keywords),
        asin=topic_product_id(spec.title),
        topic=spec.title,
        topic_kind=spec.kind if spec.kind in ("commentary", "correction") else None,
        corrects=spec.corrects or None,
        series=spec.series or None,
        claim=spec.claim or None,
        verdict=spec.verdict or None,
        credit=spec.credit or None,
        supplied_script=spec.script or None,
        beats=spec.beats or None,
        sources=spec.sources or None,
    )


def _spec_from_mapping(entry: Any, index: int, source: str | Path) -> TopicSpec:
    """Validate one entry of a topics file into a `TopicSpec`."""
    where = f"{source}, entry {index + 1}"
    if not isinstance(entry, dict):
        raise TopicInputError(
            f"{where}: expected a mapping, got {type(entry).__name__}"
        )

    title = entry.get("title")
    if not isinstance(title, str) or not title.strip():
        raise TopicInputError(
            f"{where}: 'title' is required and must be a non-empty string"
        )

    description = entry.get("description", "")
    if not isinstance(description, str):
        raise TopicInputError(f"{where}: 'description' must be a string")

    keywords = entry.get("keywords", []) or []
    if not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords):
        raise TopicInputError(f"{where}: 'keywords' must be a list of strings")

    search = entry.get("search", "")
    if not isinstance(search, str):
        raise TopicInputError(f"{where}: 'search' must be a string")

    kind = entry.get("kind", "tutorial")
    if not isinstance(kind, str):
        raise TopicInputError(f"{where}: 'kind' must be a string")

    corrects = entry.get("corrects", "")
    if not isinstance(corrects, str):
        raise TopicInputError(f"{where}: 'corrects' must be a string")

    series_fields = {}
    for name in ("series", "claim", "verdict", "credit"):
        value = entry.get(name, "")
        if isinstance(value, bool):
            raise TopicInputError(
                f"{where}: '{name}' was read as true/false: quote values such as "
                '"YES", "NO", "TRUE" and "FALSE" in YAML'
            )
        if not isinstance(value, str):
            raise TopicInputError(f"{where}: '{name}' must be a string")
        series_fields[name] = value

    allowed = {
        "title",
        "description",
        "keywords",
        "search",
        "kind",
        "corrects",
        "series",
        "claim",
        "verdict",
        "credit",
        "script",
        "script_file",
        "beats",
        "sources",
    }
    unknown = set(entry) - allowed
    if unknown:
        # Strict, because a typo in a hand-written file would otherwise cost a
        # render before anyone noticed the field never applied.
        raise TopicInputError(
            f"{where}: unknown key(s): {', '.join(sorted(map(str, unknown)))}"
        )

    try:
        beats = (
            [b.to_dict() for b in parse_beats(entry["beats"], Path(source).parent)]
            if "beats" in entry
            else []
        )
    except BeatPlanError as exc:
        raise TopicInputError(f"{where}: {exc}") from None

    try:
        sources = parse_sources(entry["sources"]) if "sources" in entry else []
    except SourcesError as exc:
        raise TopicInputError(f"{where}: {exc}") from None

    try:
        return TopicSpec(
            title=title.strip(),
            description=description,
            keywords=list(keywords),
            search=search.strip(),
            kind=kind.strip(),
            corrects=corrects,
            script=_entry_script(entry, source),
            beats=beats,
            sources=sources,
            **series_fields,
        )
    except TopicInputError as exc:
        raise TopicInputError(f"{where}: {exc}") from None


def specs_from_mappings(raw: Any, source: str | Path) -> list[TopicSpec]:
    """Validate a list of topic mappings, whatever file it came from.

    Shared by `--topics-file` and the `topics:` section of the batch config, so
    a config-file topic is validated exactly as a hand-written topics file is.
    `source` appears only in error messages.
    """
    if raw is None:
        raise TopicInputError(f"Topics in {source} are empty")
    if not isinstance(raw, list):
        raise TopicInputError(f"Topics in {source} must be a list of topics")

    specs = [_spec_from_mapping(entry, i, source) for i, entry in enumerate(raw)]

    seen: dict[str, str] = {}
    for spec in specs:
        pid = topic_product_id(spec.title)
        if pid in seen:
            # The identifier carries a digest of the title, so only an exact
            # duplicate reaches here. Two entries for one title would render
            # into a single directory, the second overwriting the first.
            raise TopicInputError(
                f"{source}: '{spec.title}' and '{seen[pid]}' both produce the "
                f"identifier '{pid}'; give them more distinct titles"
            )
        seen[pid] = spec.title
    return specs


def load_topics_file(path: Path) -> list[TopicSpec]:
    """Read a YAML list of topics.

    Expected shape::

        - title: "Why your wifi keeps dropping"
          description: "Router placement, channel congestion, 2.4 vs 5GHz."
          keywords: ["wifi router", "home network"]
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise TopicInputError(f"Could not read topics file {path}: {e}") from e
    except yaml.YAMLError as e:
        raise TopicInputError(f"Could not parse topics file {path}: {e}") from e

    return specs_from_mappings(raw, path)


def specs_from_args(
    *,
    topic: str | None,
    topic_description: str | None,
    topic_keywords: str | None,
    topics_file: Path | None,
    topic_kind: str | None = None,
    corrects: str | None = None,
    script_file: Path | None = None,
) -> list[TopicSpec]:
    """Resolve the topic CLI flags into specs.

    Shared so `--topic-keywords` splits the same way on both entry points. The
    producer and the batch declare the same four flags, and a comma-splitting
    rule restated in two places is one edit away from disagreeing about whether
    "wifi router, home network" is one search term or two.
    """
    if topics_file is not None and topic is not None:
        # The producer rejects this pair at the parser. Raising here as well
        # means the batch cannot quietly keep the file and drop the flag.
        raise TopicInputError("--topic and --topics-file cannot be used together")
    if topics_file is not None and topic_kind:
        # A file sets `kind` per entry; a flag that silently applied to none
        # of them would render tutorials the operator asked to be takes.
        raise TopicInputError(
            "--topic-kind applies to --topic; set 'kind' per entry in a topics file"
        )
    if corrects and topic_kind != "correction":
        raise TopicInputError("--corrects needs --topic-kind correction")
    if script_file is not None and topic is None:
        # A topics file names each entry's script itself.
        raise TopicInputError("--script-file applies to --topic")
    if topics_file is not None:
        return load_topics_file(topics_file)
    if topic is None:
        if topic_kind:
            raise TopicInputError("--topic-kind applies to --topic")
        return []
    return [
        TopicSpec(
            title=topic,
            description=topic_description or "",
            keywords=[
                k.strip() for k in (topic_keywords or "").split(",") if k.strip()
            ],
            kind=topic_kind or "tutorial",
            corrects=corrects or "",
            script=read_script_file(script_file) if script_file is not None else "",
        )
    ]


def reply_product_id(record_id: str, comment: str) -> str:
    """A reply's identifier, keyed on the record and the exact comment."""
    key = f"{record_id}\n{comment}".encode()
    digest = hashlib.md5(key, usedforsecurity=False).hexdigest()[:8]
    return f"{REPLY_ID_PREFIX}{topic_slug(_reply_title(comment))}-{digest}"


def _reply_title(comment: str) -> str:
    words = comment.split()
    title = " ".join(words[:REPLY_TITLE_WORDS])
    return f"{title}..." if len(words) > REPLY_TITLE_WORDS else title


def _record_dirs(record_id: str, outputs_dir: Path) -> list[Path]:
    """Where a published record's files are: its directory, then its kept record.

    Cleanup removes the directory; a kept record holds the same files
    (REQ-VID-199).
    """
    from src.utils.render_record import find_kept_record

    dirs = [outputs_dir / record_id]
    kept = find_kept_record(outputs_dir, record_id)
    if kept is not None:
        dirs.append(kept)
    return dirs


def _parent_title(record_id: str, outputs_dir: Path) -> str:
    """The published record's title: its data.json, else the product registry."""
    for directory in _record_dirs(record_id, outputs_dir):
        try:
            raw = json.loads((directory / "data.json").read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        record = raw[0] if isinstance(raw, list) and raw else raw
        if isinstance(record, dict) and record.get("title"):
            return str(record["title"])
    from src.publisher.product_registry import load_registry

    return next(
        (
            e.title
            for e in load_registry(outputs_dir)
            if e.product_id == record_id and e.title
        ),
        record_id,
    )


def build_reply_product(
    comment: str, record_id: str, outputs_dir: Path, author: str = ""
) -> ProductData:
    """The record a reply video renders from (REQ-CNT-176).

    Its detail carries the comment and what the parent video said, so the
    script can answer with a reason from it; the parent's title and script
    are read from its folder, else from the record cleanup kept of it.
    """
    from src.utils.script_signoff import read_script

    comment = comment.strip()
    if not comment:
        raise TopicInputError("A reply needs the comment's text")
    _require_published(record_id, outputs_dir, kind="reply")
    parent = _parent_title(record_id, outputs_dir)
    detail = [f"Viewer comment: {comment}", f"The video it was left on: {parent}"]
    kept = next(
        (
            script
            for directory in _record_dirs(record_id, outputs_dir)
            if (script := read_script(directory))
        ),
        None,
    )
    if kept:
        detail.append(f"What that video said: {kept[0]}")
    return ProductData(
        title=_reply_title(comment),
        price="",
        url="",
        platform=Platform.AMAZON,
        description="\n".join(detail),
        keyword="",
        asin=reply_product_id(record_id, comment),
        topic=_reply_title(comment),
        topic_kind="reply",
        reply_comment=comment,
        reply_author=author.strip() or None,
        reply_to=record_id,
    )


def materialise_reply(
    product: ProductData, config: Any, profile: str
) -> tuple[Path, ProductData]:
    """Write a reply's `data.json` where the producer reads it."""
    data_path = Path(config.get_product_paths(product.asin, profile)["scraped_data"])
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(
        json.dumps(product.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return data_path.parent, product


def move_reply_to_drafts(
    config: Any, product: ProductData, profile: str, result_path: str | Path
) -> str:
    """Move a rendered reply into `<outputs root>/drafts/` and return its video.

    Nothing scans `drafts/` for publishing, so a reply waits there for review;
    the operator moves it into the root to publish it. A re-render of the same
    comment replaces the earlier draft.
    """
    import shutil

    from src.utils.outputs_paths import DRAFTS_DIR_NAME

    product_root = Path(config.get_product_paths(product.asin, profile)["product_root"])
    target = config.global_output_root_path / DRAFTS_DIR_NAME / product_root.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(product_root), str(target))
    moved = target / Path(result_path).resolve().relative_to(product_root.resolve())
    logger.info("Reply %s is a draft for review: %s", product.asin, target)
    return str(moved)


def _require_published(
    record_id: str, outputs_dir: Path, kind: str = "correction"
) -> None:
    """Refuse a correction or reply naming a record with no publish-history row.

    A row, queued or published, is what a correction's first comment links
    back to (REQ-CNT-175) and what a reply's comment was left on (REQ-CNT-176).
    """
    from src.publisher.tracking import has_any_publish_record

    if not has_any_publish_record(record_id, outputs_dir):
        raise TopicInputError(
            f"A {kind} names {record_id!r}, which has no queued or published post"
        )


def materialise_topics(
    specs: list[TopicSpec],
    config: Any,
    profile: str,
    outputs_dir: Path | None = None,
) -> list[tuple[Path, ProductData]]:
    """Write each topic's `data.json` and return what the producer consumes.

    The record is built and written here rather than by the caller because the
    producer and the global batch both need it, and the batch's handoff phase
    reads the directory back off disk. A second copy of this loop is how the
    two paths end up disagreeing about the record they hand to the same
    pipeline.

    `scraped_data` is the path the producer reads, so the directory is taken
    from it rather than from a key that only happens to exist today.

    `outputs_dir` overrides where the directories land, for the global batch,
    which takes an `--outputs-dir` the video config knows nothing about. Its
    later phases scan that directory, so writing to the config's root instead
    would leave every topic prepared somewhere the run never looks. The file
    name still comes from the config, so only the root moves.
    """
    materialised: list[tuple[Path, ProductData]] = []
    for spec in specs:
        product = build_topic_product(spec)
        product_id = topic_product_id(spec.title)
        data_path = Path(config.get_product_paths(product_id, profile)["scraped_data"])
        if outputs_dir is not None:
            data_path = Path(outputs_dir) / product_id / data_path.name
        if spec.corrects:
            _require_published(
                spec.corrects, Path(outputs_dir or data_path.parent.parent)
            )
        topic_dir = data_path.parent
        topic_dir.mkdir(parents=True, exist_ok=True)
        data_path.write_text(
            json.dumps(product.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        materialised.append((topic_dir, product))
    return materialised
