"""What shaped each render, and how varied recent renders are.

Platforms demote templated output with little variation between posts, and a
daily automated pipeline is the profile those rules look for. Each finished
render appends one row to `state/render_choices.jsonl` under the outputs root:
the template, hook, voice, caption template, music, motion and transition it
used, and its script. The report reads the most recent rows and flags a
dimension where one value dominates, and pairs of scripts that read nearly the
same. It only measures; nothing here changes what a render chooses.

Usage:
  python -m src.video.render_choices [--last N] [--dominance 0.6]
      [--similarity 0.5] [--outputs-dir PATH]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.utils.outputs_paths import resolve_outputs_dir
from src.utils.render_choices_store import (
    choices_path,
    latest_per_product,
    load_recent,
)
from src.video.config.identity_models import content_kind

logger = logging.getLogger(__name__)


# The dimensions the report counts. `script` is compared, not counted.
DIMENSIONS = (
    "profile",
    "script_template",
    "script_model",
    "pillar",
    "cta",
    "voice_profile",
    "voice_name",
    "voice_chain",
    "caption_engine",
    "caption_template",
    "music",
    "cold_open_variant",
    # The script-shape variant drawn for the render (REQ-CNT-191).
    "structure_variant",
    "assembly_mode",
    "pre_motion",
    "transition_sec",
    "ending",
    "beat_snap_moved",
    "step_card_layout",
    # Lists, where each element counts on its own.
    "still_moves",
    "sound_effects",
)

DEFAULT_LAST = 14
DEFAULT_DOMINANCE = 0.6
DEFAULT_SIMILARITY = 0.5
# Character n-gram size for the script similarity check.
SHINGLE = 5
# Below this many renders a share means little: two of two is 100%.
MIN_RENDERS_FOR_DOMINANCE = 5


def _setting(profile: Any, global_settings: Any, name: str) -> Any:
    """A profile's value for a video setting, else the global one."""
    value = getattr(profile, name, None)
    return value if value is not None else getattr(global_settings, name, None)


def _stock_ids(gathered_visuals_file: Path | None) -> list[str]:
    """The stock ids this render gathered, for the reuse guard (design 0013)."""
    if gathered_visuals_file is None:
        return []
    try:
        data = json.loads(Path(gathered_visuals_file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = data.get("stock_media") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    return sorted(
        {i["stock_id"] for i in items if isinstance(i, dict) and i.get("stock_id")}
    )


def _voice_chain_on(config: Any) -> bool | None:
    """Whether the voice chain ran; None when the config carries no chain."""
    chain = getattr(getattr(config, "audio_settings", None), "voice_chain", None)
    return getattr(chain, "enabled", None)


def _music_name(music_info_file: Path | None) -> str | None:
    if music_info_file is None or not music_info_file.exists():
        return None
    try:
        info = json.loads(music_info_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = (info.get("name") or info.get("path")) if isinstance(info, dict) else None
    return str(name) if name else None


def _music_track(music_info_file: Path | None) -> str | None:
    """The library track's file, which the library's rotation reads back."""
    if music_info_file is None or not music_info_file.exists():
        return None
    try:
        info = json.loads(music_info_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    track = info.get("library_track") if isinstance(info, dict) else None
    return str(track) if track else None


def _search_phrase_placement(ctx: Any) -> dict[str, Any] | None:
    """Where the render's search phrase appears (design 0007)."""
    from src.video.producer.steps import _series_prefix
    from src.video.search_phrase import captions, placement, search_phrase
    from src.video.series import opening_line, series_for

    run_root = Path(ctx.run_paths["run_root"])
    product = getattr(ctx, "product", None)
    series = series_for(ctx.config, product)
    return placement(
        search_phrase(product),
        ctx.script,
        ctx.state.get("hook_headline"),
        captions(run_root),
        question=bool(getattr(product, "topic", None)),
        series_prefix=_series_prefix(ctx) if series else "",
        opening=opening_line(series, product) if series else "",
    )


def _pinned(ctx: Any) -> list[str]:
    """The dimensions the record's narrator identity fixes, if any."""
    identities = getattr(ctx.config, "narrator_identity", None)
    if identities is None:
        return []
    kind = content_kind(getattr(ctx, "product", None))
    pinned: list[str] = identities.for_kind(kind).pinned_dimensions()
    return pinned


def _script_state(state: dict[str, Any], key: str) -> Any:
    """A script-step value, top-level or kept in the step entry."""
    return state.get(key) or (state.get("generate_script") or {}).get(key)


def _structure(ctx: Any) -> dict[str, Any] | None:
    """The script-shape record with the beats measured from the voiceover's
    word timings (REQ-CNT-190), or None when the kind has no targets.
    """
    raw = _script_state(ctx.state, "structure")
    if not raw:
        return None
    try:
        loaded = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(loaded, dict):
        return None
    record: dict[str, Any] = loaded
    from src.utils.script_signoff import signature_in_script
    from src.video.config.structure_models import StructureTargets
    from src.video.producer.steps import script_digest
    from src.video.script_structure import (
        measure_starts,
        misses,
        sentences_of,
        signoff_length,
    )

    words = _transcript_words(ctx.run_paths.get("whisper_transcript_file"))
    labels = record.get("labels") or {}
    if record.get("script") and record["script"] != script_digest(ctx.script):
        # The script changed after it was labelled (an edit before a resume).
        record["stale"] = True
        words = []
    if words:
        sentences = sentences_of(ctx.script or "")
        record["measured"] = measure_starts(sentences, labels, words)
        # Only a sign-off the script says is timed; a drawn one the model left
        # out would time the end of a body sentence.
        signoff = _script_state(ctx.state, "signoff")
        if signoff and not signature_in_script(signoff, ctx.script or ""):
            signoff = None
        record["signoff_sec"] = signoff_length(
            words, signoff, _script_state(ctx.state, "cta")
        )
        targets = StructureTargets(**(record.get("targets") or {}))
        record["misses"] = misses(record["measured"], targets)
        limit = targets.signoff_max_sec
        if limit is not None and (record["signoff_sec"] or 0) > limit:
            record["misses"].append(f"signoff {record['signoff_sec']} s, max {limit} s")
    return record


def _transcript_words(path: Any) -> list[dict[str, Any]]:
    if not path or not Path(path).exists():
        return []
    try:
        from src.video.stt_functions import _extract_word_timings

        return _extract_word_timings(json.loads(Path(path).read_text("utf-8"))) or []
    except (OSError, ValueError):
        return []


def choices_from_context(ctx: Any) -> dict[str, Any]:
    """The row for one finished render, read off its pipeline context."""
    state = ctx.state
    tts = state.get("tts_metadata") or {}
    # Top-level after a fresh assembly, the step entry after a resume.
    assembly = (
        state.get("assembly_choices")
        or (state.get("assemble_video") or {}).get("assembly_choices")
        or {}
    )
    pycaps = state.get("pycaps_metadata") or {}
    settings = ctx.config.video_settings
    return {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        # The product directory's name: the id the run logs under, which falls
        # back to the title when a record has no ASIN.
        "product_id": Path(ctx.run_paths["run_root"]).name,
        "profile": ctx.profile_name,
        "script_template": state.get("script_template"),
        "script_model": state.get("script_model")
        or (state.get("generate_script") or {}).get("script_model"),
        "pillar": state.get("pillar"),
        "cta": state.get("cta"),
        "hook_headline": state.get("hook_headline"),
        "voice_profile": tts.get("voice_profile"),
        "voice_name": tts.get("voice_name"),
        "voice_chain": _voice_chain_on(ctx.config),
        "stock_ids": _stock_ids(ctx.run_paths.get("gathered_visuals_file")),
        "caption_engine": state.get("subtitle_engine_resolved"),
        "caption_template": pycaps.get("template"),
        "music": _music_name(ctx.run_paths.get("music_info_file")),
        # A library track by file, for its rotation (REQ-CNT-208).
        "music_track": _music_track(ctx.run_paths.get("music_info_file")),
        "cold_open_variant": state.get("cold_open_variant"),
        "assembly_mode": ctx.profile.video_assembly_mode,
        "pre_motion": _setting(ctx.profile, settings, "first_frame_pre_motion"),
        "transition_sec": _setting(ctx.profile, settings, "video_transition_duration"),
        "ending": _setting(ctx.profile, settings, "ending"),
        "still_moves": assembly.get("still_moves"),
        "beat_snap_moved": assembly.get("beat_snap_moved"),
        "sound_effects": assembly.get("sound_effects"),
        "motif_at": assembly.get("motif_at"),
        "step_card_layout": assembly.get("step_card_layout"),
        "step_visuals": assembly.get("step_visuals"),
        "listing_video_opens": assembly.get("listing_video_opens"),
        # The kind and what its narrator identity pins, so the report reads a
        # pinned dimension as a setting rather than drift (REQ-CNT-170).
        "content_kind": content_kind(getattr(ctx, "product", None)),
        "pinned": _pinned(ctx),
        # The running bit the script used, if any (REQ-CNT-188).
        "running_bit": state.get("running_bit")
        or (state.get("generate_script") or {}).get("running_bit"),
        "structure_variant": _script_state(state, "structure_variant") or None,
        "structure": _structure(ctx),
        "search_phrase": _search_phrase_placement(ctx),
        "video_duration_sec": state.get("video_duration_sec")
        or (state.get("assemble_video") or {}).get("video_duration_sec"),
        "script": ctx.script,
    }


def record_render_choices(outputs_dir: Path, row: dict[str, Any]) -> None:
    """Append one render's row. A failed write is logged, not raised: the
    video is already made, and a measurement must not undo it.
    """
    path = choices_path(outputs_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A write cut off before its newline would swallow the next row.
        lead = ""
        if path.exists() and path.stat().st_size:
            with path.open("rb") as fh:
                fh.seek(-1, 2)
                lead = "" if fh.read(1) == b"\n" else "\n"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(lead + json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Could not record render choices in %s: %s", path, exc)


def _values(value: Any) -> list[str]:
    """A row's value for a dimension as counted: each element of a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def distribution(
    rows: Sequence[dict[str, Any]], drop_pinned: bool = False
) -> dict[str, Counter]:
    """Each dimension's values; with `drop_pinned`, only from unpinned rows."""
    return {
        dim: Counter(
            v
            for row in rows
            if not (drop_pinned and dim in (row.get("pinned") or []))
            for v in _values(row.get(dim))
        )
        for dim in DIMENSIONS
    }


def pinned_counts(rows: Sequence[dict[str, Any]]) -> Counter:
    """How many rows pin each dimension (REQ-CNT-170)."""
    return Counter(dim for row in rows for dim in (row.get("pinned") or []))


def dominance_alerts(
    rows: Sequence[dict[str, Any]], threshold: float
) -> list[tuple[str, str, float]]:
    """(dimension, value, share) where one value holds more than `threshold`.

    A dimension with one value in the whole window is a fixed setting (a
    pinned voice, a single profile), not drift, so it is listed in the
    distribution but does not alert. A row whose narrator identity pins a
    dimension is left out of that dimension's count (REQ-CNT-170), so a pinned
    kind beside unpinned ones alerts only on what the unpinned ones drew.
    """
    if len(rows) < MIN_RENDERS_FOR_DOMINANCE:
        return []
    alerts = []
    for dim, counts in distribution(rows, drop_pinned=True).items():
        total = sum(counts.values())
        if total < MIN_RENDERS_FOR_DOMINANCE or len(counts) < 2:
            continue
        value, count = counts.most_common(1)[0]
        share = count / total
        if share > threshold:
            alerts.append((dim, value, share))
    return alerts


def _shingles(text: str) -> set[str]:
    norm = " ".join(text.lower().split())
    return {norm[i : i + SHINGLE] for i in range(max(len(norm) - SHINGLE + 1, 1))}


def script_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the two scripts' character 5-grams."""
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 0.0


def similar_scripts(
    rows: Sequence[dict[str, Any]], threshold: float
) -> list[tuple[str, str, float]]:
    """(product_id, product_id, similarity) for pairs at or above `threshold`."""
    scripts = [
        (str(row.get("product_id")), str(row["script"]))
        for row in rows
        if row.get("script")
    ]
    pairs = []
    for i, (id_a, text_a) in enumerate(scripts):
        for id_b, text_b in scripts[i + 1 :]:
            if id_a == id_b:
                continue
            ratio = script_similarity(text_a, text_b)
            if ratio >= threshold:
                pairs.append((id_a, id_b, ratio))
    return pairs


def warn_if_similar(
    outputs_dir: Path,
    product_id: str,
    script: str,
    last: int = DEFAULT_LAST,
    threshold: float = DEFAULT_SIMILARITY,
) -> list[tuple[str, float]]:
    """Log a warning for each recent script this one closely repeats.

    Warns only; the script is kept. Returns the matches for the caller.
    """
    matches = []
    for row in load_recent(outputs_dir, last):
        other = row.get("script")
        if not other or row.get("product_id") == product_id:
            continue
        ratio = script_similarity(script, str(other))
        if ratio >= threshold:
            matches.append((str(row.get("product_id")), ratio))
            logger.warning(
                "Script is %.0f%% alike the script of %s (variety check)",
                ratio * 100,
                row.get("product_id"),
            )
    return matches


def report(
    rows: Sequence[dict[str, Any]], dominance: float, similarity: float
) -> list[str]:
    rows = latest_per_product(rows)
    lines = [f"Render variety over the last {len(rows)} product(s)"]
    pinned = pinned_counts(rows)
    for dim, counts in distribution(rows).items():
        if not counts:
            continue
        shown = ", ".join(f"{value} {count}" for value, count in counts.most_common())
        if pinned[dim]:
            shown += f" (pinned in {pinned[dim]})"
        lines.append(f"  {dim}: {shown}")
    alerts = dominance_alerts(rows, dominance)
    pairs = similar_scripts(rows, similarity)
    for dim, value, share in alerts:
        lines.append(f"ALERT {dim}: {value} in {share:.0%} of renders")
    for id_a, id_b, ratio in pairs:
        lines.append(f"ALERT scripts {id_a} and {id_b} are {ratio:.0%} alike")
    if not alerts and not pairs:
        lines.append("No alerts.")
    from src.video.search_phrase import coverage_lines

    lines += coverage_lines(list(rows))
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--last", type=int, default=DEFAULT_LAST)
    parser.add_argument("--dominance", type=float, default=DEFAULT_DOMINANCE)
    parser.add_argument("--similarity", type=float, default=DEFAULT_SIMILARITY)
    parser.add_argument("--outputs-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    from dotenv import load_dotenv

    from src.utils.outputs_paths import get_project_root

    load_dotenv(get_project_root() / ".env")
    rows = load_recent(resolve_outputs_dir(args.outputs_dir), args.last)
    if not rows:
        print("No renders recorded yet.")
        return 0
    print("\n".join(report(rows, args.dominance, args.similarity)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
