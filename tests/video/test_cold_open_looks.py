"""Each cold-open variant renders with its own look (REQ-VID-169).

Where `video_settings.cold_open_looks.enabled` is on, the variant drawn for a
record sets pre-motion for the render, over any profile, and a look with
`title_card: false` hides the hook title card. The switch ships off.
"""

from __future__ import annotations

import pytest

from src.video.cold_open_selector import select_cold_open_variant
from src.video.config import config
from src.video.config.visual_models import ColdOpenLook, VideoSettings
from src.video.producer.orchestration import config_for_record

PRE_MOTION_PROFILE = "slideshow_short_20s"


def _product(asin: str):
    from src.scraper.amazon.models import ProductData
    from src.scraper.base.models import Platform

    return ProductData(
        title="A Phone Stand",
        price="$20",
        url=f"https://www.amazon.com/dp/{asin}",
        platform=Platform.AMAZON,
        asin=asin,
        description="An adjustable aluminium phone stand for desks.",
    )


def _asin_for(variant: str) -> str:
    pool = config.video_settings.cold_open_variant_pool
    for i in range(500):
        asin = f"B0TEST{i:04d}"
        if select_cold_open_variant(asin, pool) == variant:
            return asin
    raise AssertionError(f"no test id draws {variant}")


def _on(cfg=config):
    on = cfg.model_copy(deep=True)
    on.video_settings.cold_open_looks.enabled = True
    return on


@pytest.mark.req("REQ-VID-169")
def test_the_looks_ship_off() -> None:
    assert not config.video_settings.cold_open_looks.enabled
    product = _product(_asin_for("pre_motion_only"))

    assert config_for_record(config, product) is config


@pytest.mark.req("REQ-VID-169")
@pytest.mark.parametrize(
    "variant", ["mid_zoom_title_card", "static_title_card", "pre_motion_only"]
)
def test_each_variant_renders_its_look(variant: str) -> None:
    cfg = _on()
    look = cfg.video_settings.cold_open_looks.looks[variant]

    record = config_for_record(cfg, _product(_asin_for(variant)))

    merged = record.get_profile_merged_settings(PRE_MOTION_PROFILE, {})
    assert merged.video_settings.first_frame_pre_motion is look.pre_motion
    assert merged.video_settings.first_image_static is not look.pre_motion
    assert record.video_settings.hook_overlay.enabled is look.title_card


@pytest.mark.req("REQ-VID-169")
def test_a_static_look_wins_over_the_profiles_pre_motion() -> None:
    assert config.get_profile_merged_settings(
        PRE_MOTION_PROFILE, {}
    ).video_settings.first_frame_pre_motion

    record = config_for_record(_on(), _product(_asin_for("static_title_card")))

    assert not record.get_profile(PRE_MOTION_PROFILE).first_frame_pre_motion
    assert not record.get_profile_merged_settings(
        PRE_MOTION_PROFILE, {}
    ).video_settings.first_frame_pre_motion


@pytest.mark.req("REQ-VID-169")
def test_a_title_card_look_never_shows_a_card_the_config_hid() -> None:
    cfg = _on()
    cfg.video_settings.hook_overlay.enabled = False

    record = config_for_record(cfg, _product(_asin_for("mid_zoom_title_card")))

    assert not record.video_settings.hook_overlay.enabled


@pytest.mark.req("REQ-VID-169")
def test_the_shared_config_is_untouched() -> None:
    cfg = _on()

    config_for_record(cfg, _product(_asin_for("pre_motion_only")))

    assert cfg.video_settings.hook_overlay.enabled


@pytest.mark.req("REQ-VID-169")
def test_an_empty_pool_applies_no_look() -> None:
    cfg = _on()
    cfg.video_settings.cold_open_variant_pool = []
    product = _product(_asin_for("pre_motion_only"))

    assert config_for_record(cfg, product) is cfg


@pytest.mark.req("REQ-VID-169")
def test_a_pool_variant_without_a_look_fails_to_load() -> None:
    data = config.video_settings.model_dump()
    data["cold_open_variant_pool"] = ["mid_zoom_title_card", "fast_cut"]
    data["cold_open_looks"]["enabled"] = True

    with pytest.raises(ValueError, match="fast_cut"):
        VideoSettings.model_validate(data)

    data["cold_open_looks"]["enabled"] = False
    VideoSettings.model_validate(data)


@pytest.mark.req("REQ-VID-169")
def test_a_look_is_strict() -> None:
    with pytest.raises(ValueError):
        ColdOpenLook.model_validate({"pre_motion": True})
