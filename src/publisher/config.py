"""Configuration management for video publisher.

This module provides three-tier configuration precedence:
1. YAML file (config/publisher.yaml) - lowest precedence
2. Environment variables - medium precedence
3. CLI arguments - highest precedence
"""

import dataclasses
import logging
import os
from pathlib import Path
from typing import Any

import yaml

from src.publisher.constants import ANALYTICS_HORIZON_WEEKS, LATE_API_KEY_MIN_LENGTH
from src.publisher.content_kind import KNOWN_KINDS
from src.publisher.models import (
    DEFAULT_PLATFORMS,
    AccountConfig,
    AffiliateDisclosureConfig,
    AnalyticsConfig,
    BlobRetentionConfig,
    CleanupConfig,
    CoversConfig,
    DeliverySweepConfig,
    EngagementConfig,
    FirstCommentConfig,
    InstagramTrialReelConfig,
    LinkInBioConfig,
    LinkInBioLatestConfig,
    Platform,
    PublisherConfig,
    RecurringSlot,
    ScheduleConfig,
    TikTokContentSettings,
)
from src.utils.config_overlay import ConfigOverlayError, read_config_yaml
from src.utils.outputs_paths import get_project_root

logger = logging.getLogger(__name__)


class ConfigUnreadableError(ValueError):
    """The config file exists and could not be read or parsed.

    Distinct from an absent file, which is a supported state and yields an
    empty mapping. A parse failure used to yield the same empty mapping, and
    the defaults applied on top of it publish immediately -- so one
    mis-indented line published a batch on the spot rather than scheduling it.
    """


class MissingApiKeyError(ValueError):
    """No usable provider credential was supplied.

    Named apart from every other configuration error so a caller that needs
    only the settings can tell the two cases apart. The batch is that caller:
    it takes its credential from the environment at publish time and checks it
    before the run starts, so an absent key here says nothing about whether
    the rest of the file is usable. Every other error means the file itself
    cannot be trusted and must reach the operator.

    A subclass of `ValueError` so existing handlers keep working.
    """


# Anchored on the package rather than the working directory. A relative
# default made every caller outside the repository root fall through to the
# dataclass defaults in silence, which is how the batch ended up defaulting
# `immediate_publish` to True against a shipped `false`.
DEFAULT_PUBLISHER_CONFIG_PATH = get_project_root() / "config" / "publisher.yaml"


def load_publisher_config(
    config_path: Path | str | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> PublisherConfig:
    """Load publisher configuration with three-tier precedence.

    Precedence order (highest to lowest):
    1. CLI arguments (cli_overrides parameter)
    2. Environment variables (LATE_API_KEY, LATE_VERCEL_TOKEN, etc.)
    3. YAML config file (config/publisher.yaml)

    Args:
    ----
        config_path: Path to YAML config file (default: config/publisher.yaml)
        cli_overrides: CLI argument overrides (highest precedence)

    Returns:
    -------
        PublisherConfig instance with all precedence rules applied

    Raises:
    ------
        ConfigUnreadableError: If the file exists and cannot be parsed, or
            parses to something other than a mapping. An absent file is not
            an error; everything then comes from the environment.
        MissingApiKeyError: If no usable provider credential was supplied.
            A `ValueError`, so existing handlers keep working, and named
            apart so a caller needing only the settings can retry.
        ValueError: If any other required field is missing or refused.

    Example:
    -------
        >>> config = load_publisher_config(
        ...     cli_overrides={
        ...         "provider": "late",
        ...         "immediate_publish": True
        ...     }
        ... )
        >>> print(config.provider)
        late

    """
    # Determine config file path
    if config_path is None:
        config_path = DEFAULT_PUBLISHER_CONFIG_PATH
    elif isinstance(config_path, str):
        config_path = Path(config_path)

    logger.info("Loading publisher configuration from %s", config_path)

    # Load YAML config (lowest precedence)
    yaml_config = _load_yaml_config(config_path)
    # Before the section parsers: one that refuses a sibling key falls back
    # to its defaults and would drop a quoted switch unseen.
    _refuse_raw_non_booleans(yaml_config)
    # An empty section (`covers:` with nothing under it) parses as null:
    # treat it as absent, so it loads its defaults.
    for section in _raw_sections():
        if section in yaml_config and yaml_config[section] is None:
            del yaml_config[section]

    # Parse schedule and cleanup configurations from YAML
    yaml_config = _parse_schedule_and_cleanup_config(yaml_config)

    # Parse accounts (multi-account support)
    yaml_config = _parse_accounts(yaml_config)

    # Apply environment variable overrides (medium precedence)
    config_dict = _apply_env_overrides(yaml_config)

    # Apply CLI overrides (highest precedence)
    if cli_overrides:
        config_dict = _apply_cli_overrides(config_dict, cli_overrides)

    # Set defaults for missing optional fields
    config_dict = _apply_defaults(config_dict)

    # Validate required fields
    _validate_required_fields(config_dict)

    # Strip keys not accepted by PublisherConfig (keys since removed)
    _known = {f.name for f in dataclasses.fields(PublisherConfig)}
    config_dict = {k: v for k, v in config_dict.items() if k in _known}

    # Convert to PublisherConfig dataclass
    try:
        config = PublisherConfig(**config_dict)
        _refuse_non_booleans(config)
        logger.info(
            "Configuration loaded: provider=%s, immediate_publish=%s, max_retries=%d",
            config.provider,
            config.immediate_publish,
            config.max_retries,
        )
        return config
    except (ValueError, TypeError) as e:
        logger.error("Configuration validation failed: %s", e)
        raise ValueError(f"Invalid publisher configuration: {e}") from e


def _bool_fields(*classes: type) -> set[str]:
    return {
        f.name
        for cls in classes
        for f in dataclasses.fields(cls)
        if f.type in (bool, "bool")
    }


# Sections whose defaults are unsafe to fall into silently: an empty
# `recurring_schedule` would turn scheduling off and publish on the spot
# (REQ-PUB-012), and an empty `cleanup` would turn cleanup on. An overlay
# that blanks one is refused rather than loaded with defaults.
_NULL_REFUSED = frozenset({"recurring_schedule", "schedule_validation", "cleanup"})


def _raw_sections() -> dict[str, set[str]]:
    """Each YAML section and the switches the parser reads from it.

    The two schedule sections share `ScheduleConfig` but each is read for
    its own keys only, so a misplaced key that is never read is not named.
    """
    return {
        "recurring_schedule": {"enabled"},
        "schedule_validation": {"prevent_duplicates", "allow_past_schedules"},
        "cleanup": _bool_fields(CleanupConfig),
        "link_in_bio": _bool_fields(LinkInBioConfig),
        "tiktok_settings": _bool_fields(TikTokContentSettings),
        "first_comment": _bool_fields(FirstCommentConfig),
        "instagram_trial_reel": _bool_fields(InstagramTrialReelConfig),
        "blob_retention": _bool_fields(BlobRetentionConfig),
        "delivery_sweep": _bool_fields(DeliverySweepConfig),
        "covers": _bool_fields(CoversConfig),
        "affiliate_disclosure": _bool_fields(AffiliateDisclosureConfig),
        "analytics": _bool_fields(AnalyticsConfig),
    }


def _refuse_raw_non_booleans(yaml_config: dict[str, Any]) -> None:
    """Refuse a switch in the raw YAML that is not a boolean, and a section
    holding switches that is not a mapping (REQ-PUB-160).
    """
    checks: list[tuple[str, dict[str, Any], set[str]]] = [
        ("", yaml_config, _bool_fields(PublisherConfig))
    ]
    for section, switches in _raw_sections().items():
        raw = yaml_config.get(section)
        if isinstance(raw, dict):
            checks.append((f"{section}.", raw, switches))
        elif switches and (
            raw is not None or (section in yaml_config and section in _NULL_REFUSED)
        ):
            # `cleanup: "false"` reads no keys and loads the section's
            # defaults, cleanup on; a section without switches (analytics)
            # keeps its own lenient fallback.
            raise ValueError(
                f"Invalid publisher configuration: {section} must be a "
                f"mapping of settings, got {raw!r} ({type(raw).__name__})"
            )
    for prefix, raw, switches in checks:
        for key in switches & raw.keys():
            value = raw[key]
            if not isinstance(value, bool):
                raise ValueError(
                    f"Invalid publisher configuration: {prefix}{key} must be "
                    f"true or false, got {value!r} ({type(value).__name__})"
                )


def _refuse_non_booleans(obj: Any, path: str = "") -> None:
    """Refuse a switch whose value is not a YAML boolean.

    The dataclasses take values as written, so a quoted `"false"` was a
    non-empty string and read as on: `cleanup.enabled: "false"` deleted
    files. Walks every dataclass field typed `bool`, nested sections, lists
    and mappings of them included.
    """
    if isinstance(obj, list | tuple):
        for i, item in enumerate(obj):
            _refuse_non_booleans(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for key, item in obj.items():
            _refuse_non_booleans(item, f"{path}.{key}" if path else str(key))
        return
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        return
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name, None)
        name = f"{path}.{field.name}" if path else field.name
        if field.type in (bool, "bool"):
            if not isinstance(value, bool):
                raise ValueError(
                    f"{name} must be true or false, got {value!r} "
                    f"({type(value).__name__})"
                )
        else:
            _refuse_non_booleans(value, name)


def parse_tiktok_settings(section: Any) -> TikTokContentSettings:
    """Build TikTok content settings from a raw `publisher.yaml` section.

    The loader's parser for the section, and the only one. The batch used to
    read `publisher.yaml` itself and had no parse for this block at all, so a
    configured opt-out applied on the CLI path and silently did not on the
    batch (#255); it now reads the same loaded config, which is what #126
    changed.

    A section with an unknown key falls back to defaults with a warning rather
    than raising, because a publish run that has already rendered a video
    should not die on a typo in a block whose defaults are correct.
    """
    if not section:
        return TikTokContentSettings()
    try:
        settings = TikTokContentSettings(**section)
    except (ValueError, TypeError) as e:
        logger.warning("Failed to parse tiktok_settings: %s, using defaults", e)
        return TikTokContentSettings()
    logger.debug("Parsed tiktok_settings config: %s", section)
    return settings


def _load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load configuration from YAML file.

    Args:
    ----
        config_path: Path to YAML config file

    Returns:
    -------
        Configuration dictionary from YAML, or empty dict if file doesn't exist

    """
    if not config_path.exists():
        logger.warning(
            "Config file not found: %s, using defaults and env vars", config_path
        )
        return {}

    try:
        config = read_config_yaml(config_path)
        if not isinstance(config, dict):
            raise ConfigUnreadableError(
                f"{config_path} is not a mapping, got " f"{type(config).__name__}"
            )
        logger.debug("Loaded YAML config from %s", config_path)
        return config
    except yaml.YAMLError as e:
        # A file that exists and cannot be parsed is not an absent file.
        # Returning {} here sent the caller to `_apply_defaults`, whose
        # `immediate_publish` is True -- so one mis-indented line published
        # a whole batch on the spot, to the default platforms, with cleanup
        # on and every disclosure at its dataclass value.
        raise ConfigUnreadableError(f"Could not parse {config_path}: {e}") from e
    except OSError as e:
        raise ConfigUnreadableError(f"Could not read {config_path}: {e}") from e
    except ConfigOverlayError as e:
        raise ConfigUnreadableError(str(e)) from e


def _link_in_bio_latest(raw: Any) -> LinkInBioLatestConfig:
    """The `link_in_bio.latest` section; a bad one stops the load, naming it."""
    if raw is None:
        return LinkInBioLatestConfig()
    if not isinstance(raw, dict):
        raise ValueError("link_in_bio.latest must be a mapping")
    try:
        return LinkInBioLatestConfig(**raw)
    except TypeError as exc:
        raise ValueError(f"link_in_bio.latest: {exc}") from exc


def _parse_schedule_and_cleanup_config(config: dict[str, Any]) -> dict[str, Any]:
    """Parse schedule and cleanup configuration sections from YAML.

    Parses three sections:
    1. recurring_schedule: enabled, timezone, slots (list of RecurringSlot)
    2. schedule_validation: min_post_spacing_hours, prevent_duplicates, etc.
    3. cleanup: enabled, verify_before_delete, require_all_platforms, etc.

    Args:
    ----
        config: Raw YAML configuration dictionary

    Returns:
    -------
        Configuration with schedule_config and cleanup_config objects

    """
    result = config.copy()

    # Parse recurring_schedule section
    recurring_schedule = config.get("recurring_schedule", {})
    schedule_validation = config.get("schedule_validation", {})

    # Merge recurring_schedule and schedule_validation into ScheduleConfig
    schedule_config_dict = {}

    # From recurring_schedule section (enabled, timezone, slots)
    if "enabled" in recurring_schedule:
        schedule_config_dict["enabled"] = recurring_schedule["enabled"]
    if "timezone" in recurring_schedule:
        schedule_config_dict["timezone"] = recurring_schedule["timezone"]

    # Parse slots if present
    slots_data = recurring_schedule.get("slots", [])
    if slots_data and isinstance(slots_data, list):
        slots = []
        # Each parsed slot's position in the file, for messages after the loop.
        slot_numbers: list[int] = []
        for index, slot_dict in enumerate(slots_data, 1):
            default_tz = recurring_schedule.get("timezone", "UTC")
            try:
                # Per slot, not around the loop. One typo used to discard
                # every slot, and an empty list with `enabled: true` is read
                # downstream as "publish immediately" -- so a single bad
                # character turned a scheduled batch into a live one.
                #
                # `.get` rather than `[...]`: a KeyError escapes this handler,
                # which catches only ValueError and TypeError. RecurringSlot
                # refuses None with a message naming the field.
                slots.append(
                    RecurringSlot(
                        day_of_week=slot_dict.get("day_of_week"),
                        time=slot_dict.get("time"),
                        timezone=slot_dict.get("timezone", default_tz),
                        kinds=slot_dict.get("kinds") or (),
                        time_arms=slot_dict.get("time_arms") or (),
                    )
                )
                slot_numbers.append(index)
                unknown = sorted(set(slots[-1].kinds) - KNOWN_KINDS)
                if unknown:
                    logger.warning(
                        "Recurring slot %d of %d names a kind the pipeline "
                        "does not write (%s); known kinds: %s",
                        index,
                        len(slots_data),
                        ", ".join(unknown),
                        ", ".join(sorted(KNOWN_KINDS)),
                    )
            except (ValueError, TypeError, AttributeError) as e:
                logger.warning(
                    "Skipping recurring slot %d of %d: %s",
                    index,
                    len(slots_data),
                    e,
                )
        _warn_when_arms_share_a_time(slots, slot_numbers)
        schedule_config_dict["slots"] = slots
        logger.debug(
            "Parsed %d of %d recurring slots from config", len(slots), len(slots_data)
        )

    # From schedule_validation section
    if "min_post_spacing_hours" in schedule_validation:
        schedule_config_dict["min_post_spacing_hours"] = schedule_validation[
            "min_post_spacing_hours"
        ]
    if "prevent_duplicates" in schedule_validation:
        schedule_config_dict["prevent_duplicates"] = schedule_validation[
            "prevent_duplicates"
        ]
    if "allow_past_schedules" in schedule_validation:
        schedule_config_dict["allow_past_schedules"] = schedule_validation[
            "allow_past_schedules"
        ]
    if "max_posts_per_day" in schedule_validation:
        schedule_config_dict["max_posts_per_day"] = schedule_validation[
            "max_posts_per_day"
        ]

    # From top-level config (content strategy)
    if "use_platform_specific_content" in config:
        schedule_config_dict["use_platform_specific_content"] = config[
            "use_platform_specific_content"
        ]

    # Create ScheduleConfig if any config provided
    if schedule_config_dict:
        try:
            result["schedule_config"] = ScheduleConfig(**schedule_config_dict)
            logger.debug("Parsed schedule config: %s", schedule_config_dict)
        except (ValueError, TypeError) as e:
            logger.warning("Failed to parse schedule config: %s, using defaults", e)
            result["schedule_config"] = ScheduleConfig()
    else:
        result["schedule_config"] = ScheduleConfig()

    # Parse cleanup section
    cleanup_section = config.get("cleanup", {})
    cleanup_config_dict = {}

    for key in [
        "enabled",
        "verify_before_delete",
        "require_all_platforms",
        "archive_before_delete",
        "keep_published_days",
        "settle_timeout_sec",
        "settle_initial_delay_sec",
        "keep_record",
        "record_files",
        "record_kinds",
    ]:
        if key in cleanup_section:
            cleanup_config_dict[key] = cleanup_section[key]

    # Handle archive_dir specially (convert to Path)
    if "archive_dir" in cleanup_section:
        cleanup_config_dict["archive_dir"] = Path(cleanup_section["archive_dir"])

    # Create CleanupConfig if any config provided
    if cleanup_config_dict:
        try:
            result["cleanup_config"] = CleanupConfig(**cleanup_config_dict)
            logger.debug("Parsed cleanup config: %s", cleanup_config_dict)
        except (ValueError, TypeError) as e:
            # Rebuilt from the keys that decide whether files are destroyed
            # or kept, not from a bare default. A bare default turns
            # cleanup ON, so refusing an unrelated sibling value used to
            # delete the product directories of an install that had set
            # `enabled: false` -- and unarchived, since the archive flag went
            # with it. `keep_record` survives for the same reason.
            safe = {
                key: cleanup_config_dict[key]
                for key in ("enabled", "archive_before_delete", "keep_record")
                if isinstance(cleanup_config_dict.get(key), bool)
            }
            logger.warning(
                "Failed to parse cleanup config: %s. Falling back to "
                "defaults, keeping %s.",
                e,
                safe or "nothing",
            )
            try:
                result["cleanup_config"] = CleanupConfig(**safe)
            except (ValueError, TypeError):
                result["cleanup_config"] = CleanupConfig()
    else:
        result["cleanup_config"] = CleanupConfig()

    # Parse link_in_bio config
    link_in_bio_section = dict(result.get("link_in_bio") or {})
    # Parsed apart and never defaulted: a fallback would hide a bad switch and
    # reset the sibling settings with it (REQ-PUB-160).
    latest = _link_in_bio_latest(link_in_bio_section.pop("latest", None))
    if link_in_bio_section:
        try:
            result["link_in_bio_config"] = LinkInBioConfig(**link_in_bio_section)
            logger.debug("Parsed link_in_bio config: %s", link_in_bio_section)
        except (ValueError, TypeError) as e:
            logger.warning("Failed to parse link_in_bio config: %s, using defaults", e)
            result["link_in_bio_config"] = LinkInBioConfig()
    else:
        result["link_in_bio_config"] = LinkInBioConfig()
    result["link_in_bio_config"].latest = latest

    # Parse tiktok_settings config
    result["tiktok_settings"] = parse_tiktok_settings(result.get("tiktok_settings"))

    # Parse first_comment config
    first_comment_section = result.get("first_comment", {})
    if first_comment_section:
        try:
            result["first_comment_config"] = FirstCommentConfig(**first_comment_section)
            logger.debug("Parsed first_comment config: %s", first_comment_section)
        except (ValueError, TypeError) as e:
            logger.warning(
                "Failed to parse first_comment config: %s, using defaults", e
            )
            result["first_comment_config"] = FirstCommentConfig()
    else:
        result["first_comment_config"] = FirstCommentConfig()

    # Parse instagram_trial_reel config; a bare key reads as the defaults.
    trial_section = result.get("instagram_trial_reel") or {}
    try:
        result["instagram_trial_reel_config"] = InstagramTrialReelConfig(
            **trial_section
        )
    except (ValueError, TypeError) as e:
        logger.warning(
            "Failed to parse instagram_trial_reel config: %s, using defaults", e
        )
        result["instagram_trial_reel_config"] = InstagramTrialReelConfig()

    # Parse blob_retention config
    blob_retention_section = result.get("blob_retention", {})
    if blob_retention_section:
        try:
            result["blob_retention_config"] = BlobRetentionConfig(
                **blob_retention_section
            )
            logger.debug("Parsed blob_retention config: %s", blob_retention_section)
        except (ValueError, TypeError) as e:
            logger.warning(
                "Failed to parse blob_retention config: %s, using defaults", e
            )
            result["blob_retention_config"] = BlobRetentionConfig()
    else:
        result["blob_retention_config"] = BlobRetentionConfig()

    # Parse delivery_sweep config
    delivery_sweep_section = result.get("delivery_sweep", {})
    if delivery_sweep_section:
        try:
            result["delivery_sweep_config"] = DeliverySweepConfig(
                **delivery_sweep_section
            )
            logger.debug("Parsed delivery_sweep config: %s", delivery_sweep_section)
        except (ValueError, TypeError) as e:
            logger.warning(
                "Failed to parse delivery_sweep config: %s, using defaults", e
            )
            result["delivery_sweep_config"] = DeliverySweepConfig()
    else:
        result["delivery_sweep_config"] = DeliverySweepConfig()

    # Parse engagement config. A bad value fails the load: these are limits
    # on writes to live accounts, and a silent default would loosen them.
    engagement_section = result.get("engagement") or {}
    if not isinstance(engagement_section, dict):
        raise ValueError("engagement must be a mapping")
    result["engagement_config"] = EngagementConfig(**engagement_section)

    # Parse covers config
    covers_section = result.get("covers", {})
    if covers_section:
        try:
            result["covers_config"] = CoversConfig(**covers_section)
            logger.debug("Parsed covers config: %s", covers_section)
        except (ValueError, TypeError) as e:
            logger.warning("Failed to parse covers config: %s, using defaults", e)
            result["covers_config"] = CoversConfig()
    else:
        result["covers_config"] = CoversConfig()

    # Parse affiliate_disclosure config
    affiliate_disclosure_section = result.get("affiliate_disclosure", {})
    if affiliate_disclosure_section:
        try:
            result["affiliate_disclosure_config"] = AffiliateDisclosureConfig(
                **affiliate_disclosure_section
            )
            logger.debug(
                "Parsed affiliate_disclosure config: %s",
                affiliate_disclosure_section,
            )
        except (ValueError, TypeError) as e:
            logger.warning(
                "Failed to parse affiliate_disclosure config: %s, using defaults", e
            )
            result["affiliate_disclosure_config"] = AffiliateDisclosureConfig()
    else:
        result["affiliate_disclosure_config"] = AffiliateDisclosureConfig()

    # Parse analytics config
    analytics_section = result.get("analytics", {})
    # The isinstance guard is what keeps a malformed section from taking the
    # whole publisher down. `analytics: 50` is the shorthand a reader reaches
    # for when the key's only value is a number, and ** on a scalar raises
    # TypeError; without the guard the handler below then calls .get() on that
    # scalar and an AttributeError escapes load_publisher_config, which every
    # subcommand calls. Publishing would stop, not just the sweep.
    if isinstance(analytics_section, dict) and analytics_section:
        try:
            result["analytics_config"] = AnalyticsConfig(**analytics_section)
            logger.debug("Parsed analytics config: %s", analytics_section)
        except (ValueError, TypeError) as e:
            # A rejected value falls back to the dataclass default rather than
            # aborting the load, matching every other section here. The
            # warning names the rejected section because this runs unattended
            # on the scheduled sweep, where the journal line is the only
            # evidence that the configured size was not the one used.
            logger.warning(
                "Failed to parse analytics config (%s); using limit=%d instead of %s",
                e,
                AnalyticsConfig().limit,
                analytics_section,
            )
            result["analytics_config"] = AnalyticsConfig()
    else:
        if analytics_section:
            logger.warning(
                "analytics config must be a mapping, got %r; using limit=%d",
                analytics_section,
                AnalyticsConfig().limit,
            )
        result["analytics_config"] = AnalyticsConfig()

    _warn_when_sweep_is_short(result)

    # Remove raw YAML sections (already parsed into objects)
    result.pop("recurring_schedule", None)
    result.pop("schedule_validation", None)
    result.pop("cleanup", None)
    result.pop("link_in_bio", None)
    result.pop("first_comment", None)
    result.pop("affiliate_disclosure", None)
    result.pop("analytics", None)
    # Keep use_platform_specific_content and synthetic_media_disclosure for
    # PublisherConfig (don't pop)

    return result


def _warn_when_arms_share_a_time(
    slots: list[RecurringSlot], numbers: list[int]
) -> None:
    """Warn when a slot's arm sits at another slot's time on the same day.

    A post at that time fills both slots' dates, and the recorded arm is
    the first slot's (REQ-PUB-170). `numbers` holds each slot's position in
    the config file, which a skipped slot makes differ from its position
    here.
    """
    for index, slot in zip(numbers, slots, strict=True):
        if not slot.time_arms:
            continue
        own = slot.clock_times(arms_only=True)
        for other_index, other in zip(numbers, slots, strict=True):
            if other is slot or (other.day_of_week.lower(), other.timezone) != (
                slot.day_of_week.lower(),
                slot.timezone,
            ):
                continue
            shared = sorted(own & other.clock_times())
            if shared:
                logger.warning(
                    "Recurring slot %d has a time arm at a time of slot %d (%s): "
                    "a post there fills both slots' dates",
                    index,
                    other_index,
                    ", ".join(f"{hour:02d}:{minute:02d}" for hour, minute in shared),
                )


def _warn_when_sweep_is_short(result: dict[str, Any]) -> None:
    """Warn when the slots post more than the analytics sweep measures.

    A post past `analytics.limit` is never measured, and its day-2 and day-7
    figures cannot be read once the provider's timeline stops reaching it.
    """
    schedule = result.get("schedule_config")
    if schedule is None or not schedule.enabled:
        return
    scheduled = len(schedule.slots) * ANALYTICS_HORIZON_WEEKS
    limit = result["analytics_config"].limit
    if scheduled > limit:
        logger.warning(
            "analytics.limit is %d, but the %d recurring slots put %d posts "
            "inside the %d weeks the provider keeps: raise it to at least %d",
            limit,
            len(schedule.slots),
            scheduled,
            ANALYTICS_HORIZON_WEEKS,
            scheduled,
        )


def _parse_accounts(config: dict[str, Any]) -> dict[str, Any]:
    """Parse accounts section from YAML configuration.

    Supports both multi-account mode (accounts section) and single-account mode
    (api_key at root level) for backward compatibility.

    Multi-account YAML format:
        accounts:
          main:
            api_key: sk_live_...
            vercel_token: vercel_...
            description: "Main production account"
          secondary:
            api_key: sk_live_...
            description: "Overflow account"
        default_account: main

    Single-account (legacy) YAML format:
        api_key: sk_live_...
        vercel_token: vercel_...

    Args:
    ----
        config: Raw YAML configuration dictionary

    Returns:
    -------
        Configuration with parsed accounts dict

    """
    result = config.copy()
    accounts_dict: dict[str, AccountConfig] = {}

    # Check for multi-account configuration
    accounts_section = config.get("accounts", {})

    if accounts_section and isinstance(accounts_section, dict):
        # Multi-account mode
        for name, account_data in accounts_section.items():
            if not isinstance(account_data, dict):
                logger.warning("Invalid account config for '%s', skipping", name)
                continue

            # Get API key (supports env var reference)
            api_key = account_data.get("api_key")
            if not api_key:
                logger.warning("Account '%s' missing api_key, skipping", name)
                continue

            # Get vercel token
            vercel_token = account_data.get("vercel_token")

            # Get description
            description = account_data.get("description", "")

            try:
                accounts_dict[name] = AccountConfig(
                    name=name,
                    api_key=api_key,
                    vercel_token=vercel_token,
                    description=description,
                )
                logger.debug("Parsed account: %s", name)
            except ValueError as e:
                logger.warning("Failed to create account '%s': %s", name, e)

        if accounts_dict:
            result["accounts"] = accounts_dict
            logger.info("Loaded %d account(s) from config", len(accounts_dict))

            # Set default account if specified
            default_account = config.get("default_account")
            if default_account and default_account in accounts_dict:
                result["active_account"] = default_account
                # Set api_key and vercel_token from default account
                default_acc = accounts_dict[default_account]
                result["api_key"] = default_acc.api_key
                result["vercel_token"] = default_acc.vercel_token
                logger.info("Using default account: %s", default_account)
            elif accounts_dict:
                # Use first account if no default specified
                first_account = next(iter(accounts_dict.values()))
                result["active_account"] = first_account.name
                result["api_key"] = first_account.api_key
                result["vercel_token"] = first_account.vercel_token
                logger.info(
                    "No default_account specified, using first: %s", first_account.name
                )
    else:
        # Single-account mode (legacy) - create "default" account if api_key exists
        api_key = config.get("api_key")
        if api_key:
            vercel_token = config.get("vercel_token")
            try:
                accounts_dict["default"] = AccountConfig(
                    name="default",
                    api_key=api_key,
                    vercel_token=vercel_token,
                    description="Default account (legacy single-account mode)",
                )
                result["accounts"] = accounts_dict
                result["active_account"] = "default"
                logger.debug("Created default account from legacy config")
            except ValueError as e:
                logger.debug("Could not create default account: %s", e)

    # Remove raw accounts section (already parsed)
    result.pop("default_account", None)
    if "accounts" in result and not isinstance(result["accounts"], dict):
        result.pop("accounts", None)

    return result


def _apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides to configuration.

    Only the secrets come from the environment (decision 0003):
    - LATE_API_KEY / PUBLISHER_API_KEY
    - BLOB_READ_WRITE_TOKEN / LATE_VERCEL_TOKEN / PUBLISHER_VERCEL_TOKEN

    The provider, immediate mode, retries, timeout and default platforms are
    behaviour settings and live in `config/publisher.yaml`.

    Args:
    ----
        config: Base configuration from YAML

    Returns:
    -------
        Configuration with environment variable overrides applied

    """
    result = config.copy()

    # API Key (check multiple env vars for flexibility)
    api_key = (
        os.environ.get("LATE_API_KEY")
        or os.environ.get("PUBLISHER_API_KEY")
        or config.get("api_key")
    )
    if api_key:
        result["api_key"] = api_key

    # Vercel Token (supports official Vercel SDK naming: BLOB_READ_WRITE_TOKEN)
    vercel_token = (
        os.environ.get("BLOB_READ_WRITE_TOKEN")
        or os.environ.get("LATE_VERCEL_TOKEN")
        or os.environ.get("PUBLISHER_VERCEL_TOKEN")
        or config.get("vercel_token")
    )
    if vercel_token:
        result["vercel_token"] = vercel_token

    logger.debug("Applied environment variable overrides")
    return result


def _apply_cli_overrides(
    config: dict[str, Any], cli_overrides: dict[str, Any]
) -> dict[str, Any]:
    """Apply CLI argument overrides to configuration.

    CLI arguments have highest precedence and override both YAML and env vars.

    Common CLI override keys:
    - provider: Publishing service provider
    - api_key: API key for the provider
    - vercel_token: Vercel token for large uploads
    - platforms: List of platform names or Platform enums
    - immediate: Boolean for immediate publishing
    - max_retries: Integer for retry attempts
    - timeout: Float for request timeout
    - account: Name of account to use (multi-account support)

    Args:
    ----
        config: Configuration with YAML and env overrides
        cli_overrides: CLI argument overrides

    Returns:
    -------
        Configuration with CLI overrides applied

    """
    result = config.copy()

    for key, value in cli_overrides.items():
        if value is None:
            continue

        # Handle special cases
        if key == "platforms":
            # Convert platform strings to Platform enums
            if isinstance(value, list):
                try:
                    result["default_platforms"] = [
                        Platform(p) if isinstance(p, str) else p for p in value
                    ]
                except ValueError as e:
                    logger.warning("Invalid platform in CLI: %s", e)
            continue

        if key == "immediate":
            result["immediate_publish"] = value
            continue

        if key == "account":
            # Switch to specified account
            accounts = result.get("accounts", {})
            if value in accounts:
                account = accounts[value]
                result["active_account"] = value
                result["api_key"] = account.api_key
                result["vercel_token"] = account.vercel_token
                logger.info("Switched to account: %s", value)
            else:
                available = list(accounts.keys()) if accounts else []
                raise ValueError(
                    f"Account '{value}' not found. "
                    f"Available accounts: {available or 'none configured'}"
                )
            continue

        # Direct mapping for other keys
        result[key] = value

    logger.debug("Applied CLI overrides: %s", list(cli_overrides.keys()))
    return result


def _apply_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Apply sensible defaults for missing optional fields.

    Defaults:
    - provider: "late"
    - immediate_publish: True
    - max_retries: 3
    - timeout: 120.0 (matches YAML default, allows for slow video processing)
    - stagger_delay_min: 30
    - stagger_delay_max: 60
    - default_platforms: [youtube, tiktok, instagram]
    - accounts: {} (empty dict if no accounts configured)
    - active_account: None
    - schedule_config: ScheduleConfig() with defaults
    - cleanup_config: CleanupConfig() with defaults

    Args:
    ----
        config: Configuration with YAML/env/CLI overrides

    Returns:
    -------
        Configuration with defaults applied for missing fields

    """
    defaults = {
        "provider": "late",
        "immediate_publish": True,
        "max_retries": 3,
        "timeout": 120.0,  # TikTok video processing can take 60-120 seconds
        "stagger_delay_min": 30,
        "stagger_delay_max": 60,
        "default_platforms": list(DEFAULT_PLATFORMS),
        "accounts": {},
        "active_account": None,
        "schedule_config": ScheduleConfig(),
        "cleanup_config": CleanupConfig(),
        "link_in_bio_config": LinkInBioConfig(),
        "tiktok_settings": TikTokContentSettings(),
        "first_comment_config": FirstCommentConfig(),
        "instagram_trial_reel_config": InstagramTrialReelConfig(),
    }

    for key, default_value in defaults.items():
        if key not in config or config[key] is None:
            config[key] = default_value

    logger.debug("Applied default configuration values")
    return config


def _validate_required_fields(config: dict[str, Any]) -> None:
    """Validate that required configuration fields are present.

    Required fields:
    - provider: Publishing service provider
    - api_key: API key for authentication

    Args:
    ----
        config: Configuration dictionary to validate

    Raises:
    ------
        ValueError: If required fields are missing

    """
    # Validate provider
    if "provider" not in config or not config["provider"]:
        raise ValueError(
            "Missing required field: 'provider'. "
            "Set it in config/publisher.yaml (provider: late) "
            "or CLI argument (--provider late)"
        )

    # Validate API key
    if "api_key" not in config or not config["api_key"]:
        raise MissingApiKeyError(
            "Missing required field: 'api_key'. "
            "Set via YAML (api_key: sk_live_...), env var (LATE_API_KEY=sk_live_...), "
            "or CLI argument (--api-key sk_live_...)"
        )

    # Validate API key format (basic check)
    api_key = config["api_key"]
    if not isinstance(api_key, str) or len(api_key) < LATE_API_KEY_MIN_LENGTH:
        raise MissingApiKeyError(
            f"Invalid API key format: must be string with at least "
            f"{LATE_API_KEY_MIN_LENGTH} characters "
            f"(got {len(api_key) if isinstance(api_key, str) else 'non-string'})"
        )

    logger.debug("Required fields validated successfully")


def create_default_config_file(
    output_path: Path | str = Path("config/publisher.yaml"),
) -> None:
    """Create a default publisher.yaml configuration file.

    Args:
    ----
        output_path: Path where to create the config file

    Example:
    -------
        >>> create_default_config_file()
        Created default config: config/publisher.yaml

    """
    if isinstance(output_path, str):
        output_path = Path(output_path)

    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sep = "# " + "=" * 77
    template = f"""\
# Publisher Configuration

{sep}
# SINGLE ACCOUNT MODE (Legacy - use env vars for credentials)
{sep}
provider: late
api_key_env_var: "LATE_API_KEY"
vercel_token_env_var: "LATE_VERCEL_TOKEN"

{sep}
# MULTI-ACCOUNT MODE (uncomment to enable)
{sep}
# accounts:
#   main:
#     api_key: ${{LATE_API_KEY}}  # Use env var reference
#     vercel_token: ${{LATE_VERCEL_TOKEN}}
#     description: "Main production account"
#   secondary:
#     api_key: ${{LATE_API_KEY_2}}
#     vercel_token: ${{LATE_VERCEL_TOKEN_2}}
#     description: "Overflow account for high volume"
#     default_platforms:
#       - youtube
#       - tiktok
# default_account: main  # Which account to use by default

{sep}
# PUBLISHING BEHAVIOR
{sep}
immediate_publish: true
default_platforms:
  - youtube
  - tiktok
  - instagram

# Retry and timeout settings
max_retries: 3
timeout: 120.0

# Batch publishing delays (seconds)
stagger_delay_min: 30
stagger_delay_max: 60
"""
    output_path.write_text(template, encoding="utf-8")

    logger.info("Created default config file: %s", output_path)
    print(f"Created default publisher config: {output_path}")
