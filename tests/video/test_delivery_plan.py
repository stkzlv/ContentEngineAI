"""The delivery plan: written beside the script (REQ-CNT-179) and checked
against it before TTS (REQ-CNT-180).
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.video.config.audio_models import PERFORMED_TTS_TAGS
from src.video.delivery_plan import (
    PLAN_FILE,
    DeliveryEvent,
    DeliveryPlan,
    DeliverySegment,
    parse_plan,
    validate_plan,
)

SENTENCES = ["The clocks stop.", "On purpose.", "Here is the twist."]
SCRIPT = " ".join(SENTENCES)


def _good() -> DeliveryPlan:
    return DeliveryPlan(
        segments=[
            DeliverySegment(
                text="The clocks stop. On purpose.",
                style="dry, amused",
                events=[DeliveryEvent(tag="<sigh>", before_word=3)],
                gap_after_ms=300,
            ),
            DeliverySegment(text="Here is the twist.", style="leaning in"),
        ]
    )


def _check(plan: DeliveryPlan, max_events: int = 4) -> list[str]:
    return validate_plan(plan, SCRIPT, SENTENCES, PERFORMED_TTS_TAGS, max_events)


@pytest.mark.req("REQ-CNT-180")
class TestTheCheck:
    def test_a_good_plan_passes_and_joins_back_to_the_script(self):
        assert _check(_good()) == []
        assert " ".join(s.text for s in _good().segments) == SCRIPT

    def test_text_that_differs_from_the_script(self):
        plan = _good()
        plan.segments[1].text = "Here is a twist."
        assert "the joined segment text differs from the script" in _check(plan)

    def test_a_segment_that_splits_a_sentence(self):
        plan = DeliveryPlan(
            segments=[
                DeliverySegment(text="The clocks"),
                DeliverySegment(text="stop. On purpose. Here is the twist."),
            ]
        )
        assert "segment 1 ends inside a sentence" in _check(plan)

    def test_an_event_outside_its_segment(self):
        plan = _good()
        plan.segments[1].events = [DeliveryEvent(tag="<sigh>", before_word=4)]
        assert "segment 2 has an event outside its words" in _check(plan)

    def test_a_tag_off_the_allowlist(self):
        plan = _good()
        plan.segments[1].events = [DeliveryEvent(tag="<scream>", before_word=0)]
        assert any("not allowed" in f for f in _check(plan))

    def test_more_than_one_event_in_a_segment(self):
        plan = _good()
        plan.segments[0].events.append(DeliveryEvent(tag="<laugh>", after_last=True))
        assert "segment 1 has more than one event" in _check(plan)

    def test_more_events_than_the_cap(self):
        plan = _good()
        plan.segments[1].events = [DeliveryEvent(tag="<laugh>", after_last=True)]
        assert "2 events, more than 1" in _check(plan, max_events=1)

    @pytest.mark.parametrize(
        "style",
        [
            'read "on purpose" slowly',
            "read 'on purpose' slowly",
            "read \u2018on purpose\u2019 slowly",
            "\"say 'on purpose' slowly\"",
            "slow, stop on purpose here is the end",
        ],
    )
    def test_a_style_that_quotes_the_script(self, style):
        plan = _good()
        plan.segments[1].style = style
        assert "segment 2's style quotes the script" in _check(plan)

    @pytest.mark.parametrize(
        "style",
        [
            "read \u201cit\u2019s on purpose\u201d slowly",
            "warm '90s tone, read 'on purpose' slowly",
            "read 'it's on purpose' slowly",
            "read \u2018it\u2019s on purpose\u2019 slowly",
            "an \u201880s vibe, read \u2018it\u2019s on purpose\u2019 slowly",
            "('it's on purpose')",
            "read 'on purpose'-style",
            "slow down\u2014'on purpose'\u2014slowly",
            "read 'on purpose'\u2026 then stop",
        ],
    )
    def test_curly_apostrophes_and_elisions_still_match(self, style):
        script = "It's on purpose."
        plan = DeliveryPlan(segments=[DeliverySegment(text=script, style=style)])
        problems = validate_plan(plan, script, [script], PERFORMED_TTS_TAGS, 4)
        assert any("quotes the script" in p for p in problems)

    def test_a_digit_before_an_apostrophe_is_part_of_the_word(self):
        script = "It's a 90's classic."
        style = "read 'a 90's classic' slowly"
        plan = DeliveryPlan(segments=[DeliverySegment(text=script, style=style)])
        problems = validate_plan(plan, script, [script], PERFORMED_TTS_TAGS, 4)
        assert any("quotes the script" in p for p in problems)

    @pytest.mark.parametrize(
        ("style", "script"),
        [
            ("Deadpan, it's what's expected", "That is what you get for ten bucks."),
            ("Build up, one of the best moments", "This is one of the best mounts."),
            ("Slow down at the end of the line", "At the end of the day it holds."),
            ('read "is wh" slowly', "That is what you get."),
            ("Wry, it\u2019s the clock\u2019s fault", "It is the clock face."),
            ("'Easy,' match the brands' tone", "We match the brands on price."),
            ("Read 'calm,' like the kids' show", "Like the kids show, it sells."),
            ("rock 'n' roll, the boys' 'tick'", "The boys run along."),
            ("say 'x ' on purpose' now", "It's on purpose."),
        ],
    )
    def test_a_style_that_quotes_nothing_passes(self, style, script):
        sentences = [script]
        plan = DeliveryPlan(segments=[DeliverySegment(text=script, style=style)])
        assert validate_plan(plan, script, sentences, PERFORMED_TTS_TAGS, 4) == []


@pytest.mark.req("REQ-CNT-179")
class TestTheReply:
    def test_segments_take_the_scripts_own_sentences(self):
        reply = json.dumps(
            {
                "segments": [
                    {
                        "sentences": [1, 2],
                        "style": "dry, amused",
                        "event": {"tag": "<sigh>", "before_word": 3},
                        "gap_after_ms": 300,
                    },
                    {"sentences": [3], "style": "leaning in", "event": None},
                ]
            }
        )
        plan = parse_plan("Here you go:\n" + reply, SENTENCES)
        assert plan == _good()

    @pytest.mark.parametrize(
        "reply", ["no json", '{"segments": [{"sentences": [9]}]}', '{"x": 1}']
    )
    def test_an_unusable_reply_is_no_plan(self, reply):
        assert parse_plan(reply, SENTENCES) is None


GOOD_REPLY = json.dumps(
    {
        "segments": [
            {"sentences": [1, 2], "style": "dry", "event": None},
            {"sentences": [3], "style": "leaning in", "event": None},
        ]
    }
)
BAD_REPLY = json.dumps(
    {"segments": [{"sentences": [1], "style": "x"}, {"sentences": [3]}]}
)


@pytest.fixture
def ctx(tmp_path):
    from src.video.config import config
    from src.video.producer.context import PipelineContext
    from src.video.producer.state import get_video_run_paths

    cfg = config.model_copy(deep=True)
    cfg.global_output_root_path = tmp_path
    cfg.tts_config.performed_delivery.enabled = True
    paths = get_video_run_paths(cfg, "B0TEST0179", "slideshow_images1")
    paths["script_file"].parent.mkdir(parents=True, exist_ok=True)
    context = PipelineContext(
        product=MagicMock(asin="B0TEST0179", topic=None, title="A mount"),
        profile=cfg.video_profiles["slideshow_images1"],
        profile_name="slideshow_images1",
        config=cfg,
        secrets={cfg.llm_settings.api_key_env_var: "k"},
        session=MagicMock(),
        run_paths=paths,
        debug_mode=False,
    )
    context.script = SCRIPT
    return context


def _llm(*replies):
    from src.ai import script_generator

    return patch.object(
        script_generator, "_call_llm_api_with_retry", AsyncMock(side_effect=replies)
    )


def _plan_path(ctx):
    return ctx.run_paths["script_file"].with_name(PLAN_FILE)


@pytest.mark.req("REQ-CNT-179")
class TestWriting:
    async def test_a_plan_is_written_beside_the_script(self, ctx):
        from src.video.producer import steps

        with _llm(GOOD_REPLY):
            plan = await steps._write_delivery_plan(ctx)
        assert plan is not None and _plan_path(ctx).exists()
        assert ctx.state["delivery_plan"] == steps._plan_digest(
            _plan_path(ctx).read_text()
        )

    async def test_a_rejected_plan_is_retried_once_then_dropped(self, ctx):
        from src.video.producer import steps

        with _llm(BAD_REPLY, GOOD_REPLY) as call:
            assert await steps._write_delivery_plan(ctx) is not None
        assert call.await_count == 2
        _plan_path(ctx).unlink()
        with _llm(BAD_REPLY, BAD_REPLY, GOOD_REPLY) as call:
            assert await steps._write_delivery_plan(ctx) is None
        assert call.await_count == 2 and not _plan_path(ctx).exists()

    async def test_the_script_step_writes_it_only_when_enabled(self, ctx):
        from src.video.producer import steps

        async def fake(*a, **k):
            return SCRIPT, "classic_promo", ""

        for enabled, written in ((False, False), (True, True)):
            ctx.config.tts_config.performed_delivery.enabled = enabled
            ctx.run_paths["script_file"].unlink(missing_ok=True)
            _plan_path(ctx).unlink(missing_ok=True)
            with (
                patch.object(steps, "generate_ai_script", fake),
                patch.object(steps, "_ensure_fact_checked", AsyncMock()),
                patch.object(steps, "_ensure_hook_headline", AsyncMock()),
                _llm(GOOD_REPLY, GOOD_REPLY),
            ):
                await steps.step_generate_script(ctx)
            assert _plan_path(ctx).exists() is written


@pytest.mark.req("REQ-CNT-180")
class TestTheVoiceGetsACheckedPlan:
    async def test_off_means_no_plan(self, ctx):
        from src.video.producer import steps

        ctx.config.tts_config.performed_delivery.enabled = False
        assert await steps._delivery_plan_for_voice(ctx) is None

    async def test_a_generated_plan_that_passes_is_voiced(self, ctx):
        from src.video.producer import steps

        with _llm(GOOD_REPLY):
            written = await steps._write_delivery_plan(ctx)
        assert await steps._delivery_plan_for_voice(ctx) == written

    async def test_a_stale_generated_plan_is_written_again(self, ctx):
        from src.video.producer import steps

        with _llm(GOOD_REPLY):
            await steps._write_delivery_plan(ctx)
        ctx.script = "The clocks stop. On purpose. Here is a twist."
        new = json.dumps(
            {"segments": [{"sentences": [1, 2, 3], "style": "dry", "event": None}]}
        )
        with _llm(new):
            plan = await steps._delivery_plan_for_voice(ctx)
        assert plan is not None and plan.segments[0].text == ctx.script

    async def test_an_edited_plan_that_fails_stops_naming_the_check(self, ctx):
        from src.video.producer import steps
        from src.video.producer.context import PipelineError

        with _llm(GOOD_REPLY):
            await steps._write_delivery_plan(ctx)
        plan = json.loads(_plan_path(ctx).read_text())
        plan["segments"][1]["events"] = [{"tag": "<scream>", "before_word": 0}]
        _plan_path(ctx).write_text(json.dumps(plan))
        with pytest.raises(PipelineError, match="not allowed"):
            await steps._delivery_plan_for_voice(ctx)

    async def test_the_plan_reaches_the_voice(self, ctx):
        from src.video.producer import steps

        with _llm(GOOD_REPLY):
            written = await steps._write_delivery_plan(ctx)
        ctx.run_paths["script_file"].write_text(SCRIPT)
        voice = AsyncMock(return_value=None)
        with (
            patch.object(steps.TTSManager, "generate_speech", voice),
            pytest.raises(steps.PipelineError),
        ):
            await steps.step_create_voiceover(ctx)
        assert voice.call_args.args[2] == written


@pytest.mark.req("REQ-CNT-179")
async def test_the_digest_survives_a_truncating_resume(ctx):
    from src.video.producer.state import STEP_GENERATE_SCRIPT, _update_state_after_step

    ctx.run_paths["script_file"].write_text(SCRIPT)
    ctx.state["delivery_plan"] = "abc"
    await _update_state_after_step(ctx, STEP_GENERATE_SCRIPT)
    assert ctx.state[STEP_GENERATE_SCRIPT]["delivery_plan"] == "abc"


@pytest.mark.req("REQ-CNT-180")
async def test_a_stale_generated_plan_after_a_truncating_resume_is_rewritten(ctx):
    from src.video.producer import steps
    from src.video.producer.state import STEP_GENERATE_SCRIPT

    with _llm(GOOD_REPLY):
        await steps._write_delivery_plan(ctx)
    # A truncating resume keeps only step entries.
    ctx.state = {STEP_GENERATE_SCRIPT: {"delivery_plan": ctx.state["delivery_plan"]}}
    ctx.script = "The clocks stop. On purpose. Here is a twist."
    new = json.dumps({"segments": [{"sentences": [1, 2, 3], "style": "dry"}]})
    with _llm(new):
        plan = await steps._delivery_plan_for_voice(ctx)
    assert plan is not None and plan.segments[0].text == ctx.script
    # The rewritten plan is recorded in the entry that survives the next cut.
    assert ctx.state[STEP_GENERATE_SCRIPT]["delivery_plan"] == steps._plan_digest(
        _plan_path(ctx).read_text()
    )


@pytest.mark.req("REQ-CNT-180")
async def test_a_failed_write_leaves_no_old_plan_behind(ctx):
    from src.video.producer import steps

    with _llm(GOOD_REPLY):
        await steps._write_delivery_plan(ctx)
    ctx.state = {}
    ctx.script = "The clocks stop. On purpose. Here is a twist."
    with _llm(BAD_REPLY, BAD_REPLY):
        assert await steps._write_delivery_plan(ctx) is None
    assert not _plan_path(ctx).exists()
    with _llm(BAD_REPLY, BAD_REPLY):
        assert await steps._delivery_plan_for_voice(ctx) is None


@pytest.mark.req("REQ-CNT-180")
async def test_a_plan_whose_state_was_never_saved_is_still_known_as_generated(ctx):
    """A run that fails after the plan is written saves no state; the next
    run must still rewrite a stale generated plan, not stop on it.
    """
    from src.video.producer import steps

    with _llm(GOOD_REPLY):
        await steps._write_delivery_plan(ctx)
    ctx.state = {}
    ctx.script = "The clocks stop. On purpose. Here is a twist."
    new = json.dumps({"segments": [{"sentences": [1, 2, 3], "style": "dry"}]})
    with _llm(new):
        plan = await steps._delivery_plan_for_voice(ctx)
    assert plan is not None and plan.segments[0].text == ctx.script


# Placement rules (REQ-CNT-196): a hook, a number, a resigned take and a
# question, one sentence each.
P_SENTENCES = [
    "Your phone keeps a list.",
    "It holds forty thousand entries.",
    "Nobody reads it, of course.",
    "Should it exist at all?",
]
P_SCRIPT = " ".join(P_SENTENCES)


def _placed(*events: tuple[int, DeliveryEvent]) -> DeliveryPlan:
    segments = [DeliverySegment(text=s) for s in P_SENTENCES]
    for index, event in events:
        segments[index].events.append(event)
    return DeliveryPlan(segments=segments)


def _place(plan: DeliveryPlan) -> list[str]:
    return validate_plan(
        plan, P_SCRIPT, P_SENTENCES, PERFORMED_TTS_TAGS, 4, placement_rules=True
    )


@pytest.mark.req("REQ-CNT-196")
class TestPlacement:
    def test_a_plan_that_follows_the_rules_passes(self):
        plan = _placed(
            (0, DeliveryEvent(tag="<short pause>", after_last=True)),
            (1, DeliveryEvent(tag="<short pause>", before_word=3)),
            (2, DeliveryEvent(tag="<laugh>", after_last=True)),
            (3, DeliveryEvent(tag="<breath>", before_word=0)),
        )
        assert _place(plan) == []

    def test_an_event_inside_the_first_sentence(self):
        plan = _placed((0, DeliveryEvent(tag="<short pause>", before_word=2)))
        assert "an event before or inside the first sentence" in _place(plan)

    def test_a_laugh_or_sigh_in_a_sentence_with_a_number(self):
        for tag in ("<laugh>", "<sigh>"):
            plan = _placed((1, DeliveryEvent(tag=tag, before_word=0)))
            assert f"segment 2: {tag} in a sentence with a number" in _place(plan)

    def test_more_than_one_laugh(self):
        plan = _placed(
            (2, DeliveryEvent(tag="<laugh>", after_last=True)),
            (3, DeliveryEvent(tag="<laugh>", before_word=0)),
        )
        assert "2 laughs, more than one" in _place(plan)

    def test_a_breath_inside_a_sentence_and_two_in_a_row(self):
        inside = _placed((2, DeliveryEvent(tag="<breath>", before_word=2)))
        assert "segment 3: a breath inside a sentence" in _place(inside)
        twice = _placed(
            (2, DeliveryEvent(tag="<breath>", before_word=0)),
            (3, DeliveryEvent(tag="<breath>", before_word=0)),
        )
        assert "segment 4: two breaths in a row" in _place(twice)

    def test_an_event_after_the_last_sentence(self):
        plan = _placed((3, DeliveryEvent(tag="<long pause>", after_last=True)))
        assert "an event after the last sentence" in _place(plan)

    def test_the_rules_are_off_unless_asked_for(self):
        plan = _placed((0, DeliveryEvent(tag="<laugh>", before_word=1)))
        assert validate_plan(plan, P_SCRIPT, P_SENTENCES, PERFORMED_TTS_TAGS, 4) == []

    def test_the_prompt_carries_the_rules_before_the_sentences(self):
        from src.video.delivery_plan import plan_prompt

        prompt = plan_prompt(P_SENTENCES, ["<sigh>"], 4, placement_rules=True)
        assert RULES_HEAD in prompt
        assert prompt.index(RULES_HEAD) < prompt.index("1. Your phone")
        assert RULES_HEAD not in plan_prompt(P_SENTENCES, ["<sigh>"], 4)

    def test_forbidden_tags_leave_the_allowed_set(self):
        from src.video.config.audio_models import PerformedDeliverySettings

        allowed = PerformedDeliverySettings().allowed_tags()
        assert "<cough>" not in allowed and "<laugh>" in allowed
        plan = _placed((2, DeliveryEvent(tag="<cough>", before_word=0)))
        failures = validate_plan(plan, P_SCRIPT, P_SENTENCES, allowed, 4)
        assert "segment 3 uses '<cough>', not allowed" in failures

    def test_an_unknown_forbidden_tag_is_a_config_error(self):
        from pydantic import ValidationError

        from src.video.config.audio_models import PerformedDeliverySettings

        with pytest.raises(ValidationError):
            PerformedDeliverySettings(forbidden_tags=["<yawn>"])


@pytest.mark.req("REQ-CNT-197")
class TestChangedWords:
    def test_a_replaced_or_dropped_word_is_reported(self):
        from src.video.delivery_plan import changed_words

        heard = ["Most", "TVs", "asked", "during", "setup."]
        assert changed_words("Most TVs ask during setup.", heard) == ["ask"]
        assert changed_words("Most TVs ask during setup.", heard[:2]) == [
            "ask",
            "during",
            "setup",
        ]

    def test_added_sounds_and_numbers_are_not_changes(self):
        from src.video.delivery_plan import changed_words

        heard = ["Ha,", "it", "holds", "40,000", "entries."]
        assert changed_words("It holds forty thousand entries.", heard) == []

    def test_a_changed_word_is_reported_in_its_segment(self):
        from src.video.delivery_plan import segment_changes

        segments = [
            DeliverySegment(text="The clocks stop.", gap_after_ms=500),
            DeliverySegment(text="Here is the twist."),
        ]
        words = [
            {"word": w, "start_time": s, "end_time": s + 0.2}
            for w, s in [
                ("The", 0.0),
                ("clocks", 0.3),
                ("stop.", 0.6),
                ("Here", 1.6),
                ("was", 1.9),
                ("the", 2.2),
                ("twist.", 2.5),
            ]
        ]
        assert segment_changes(segments, [1.0, 1.2], words) == {1: ["is"]}


@pytest.mark.req("REQ-CNT-196")
async def test_the_producer_prompt_carries_the_rules_and_no_forbidden_tag(ctx):
    from src.video.producer import steps

    with _llm(GOOD_REPLY) as call:
        await steps._write_delivery_plan(ctx)
    prompt = call.call_args.args[0]
    assert RULES_HEAD in prompt and "<cough>" not in prompt
    ctx.config.tts_config.performed_delivery.placement_rules = False
    _plan_path(ctx).unlink()
    with _llm(GOOD_REPLY) as call:
        await steps._write_delivery_plan(ctx)
    assert RULES_HEAD not in call.call_args.args[0]


RULES_HEAD = "Place events the way a speaker would:"


@pytest.mark.req("REQ-CNT-200")
def test_a_forbidden_tag_is_never_in_the_plan_prompt():
    from src.video.config.audio_models import PerformedDeliverySettings
    from src.video.delivery_plan import plan_prompt

    allowed = PerformedDeliverySettings(
        forbidden_tags=["<cough>", "<throat-clearing>", "<gasp>", "<sigh>"]
    ).allowed_tags()
    prompt = plan_prompt(P_SENTENCES, sorted(allowed), 4, placement_rules=True)
    assert "<sigh>" not in prompt and "A sigh only" not in prompt
    assert '{"tag": "<short pause>", "after_last": true} or null' in prompt
    assert "A breath only" in prompt


@pytest.mark.req("REQ-CNT-200")
def test_the_example_event_with_no_allowed_tag_is_null():
    from src.video.delivery_plan import example_event, plan_prompt

    assert example_event([]) == "null"
    assert example_event(["<laugh>", "<breath>"]) == (
        '{"tag": "<breath>", "after_last": true}'
    )
    assert '"event": null or null' in plan_prompt(P_SENTENCES, [], 0)


@pytest.mark.req("REQ-CNT-200")
def test_the_style_suffix_follows_every_segment_style():
    from src.video.delivery_plan import with_style_suffix

    segments = [
        DeliverySegment(text="One.", style="Calm."),
        DeliverySegment(text="Two.", style=""),
    ]
    out = with_style_suffix(segments, " No coughs. ")
    assert [s.style for s in out] == ["Calm. No coughs.", "No coughs."]
    assert [s.text for s in out] == ["One.", "Two."]
    assert segments[0].style == "Calm."
    assert with_style_suffix(segments, "  ") is segments


@pytest.mark.req("REQ-CNT-201")
def test_the_example_event_sits_at_the_segment_end():
    from src.video.delivery_plan import plan_prompt

    prompt = plan_prompt(P_SENTENCES, ["<short pause>"], 4, placement_rules=True)
    assert '"before_word": 0' not in prompt
    assert '{"tag": "<short pause>", "after_last": true}' in prompt


@pytest.mark.req("REQ-CNT-201")
def test_the_number_rule_names_only_allowed_sounds():
    from src.video.delivery_plan import placement_rules_text

    pauses = placement_rules_text(["<long pause>", "<short pause>"])
    assert "- A short pause may go just before a key number.\n" in pauses
    assert "never a" not in pauses and "sigh" not in pauses
    assert "never a laugh or breath in a sentence" in placement_rules_text(
        ["<breath>", "<laugh>", "<short pause>"]
    )
    assert "never a laugh, sigh or breath in" in placement_rules_text(
        ["<breath>", "<laugh>", "<sigh>"]
    )


@pytest.mark.req("REQ-CNT-201")
def test_the_base_style_is_in_the_plan_prompt_only_when_set():
    from src.video.delivery_plan import plan_prompt

    prompt = plan_prompt(P_SENTENCES, ["<short pause>"], 4, base_style="Calm.")
    assert "The narrator keeps one voice throughout: Calm. Each" in prompt
    for base, shown in (("Calm", "Calm."), ("Calm!", "Calm!")):
        prompt = plan_prompt(P_SENTENCES, [], 4, base_style=base)
        assert f"throughout: {shown} Each" in prompt


@pytest.mark.req("REQ-CNT-201")
def test_the_base_style_goes_before_every_segment_style():
    from src.video.delivery_plan import with_base_style

    segments = [
        DeliverySegment(text="One.", style="Slower."),
        DeliverySegment(text="Two.", style=""),
    ]
    out = with_base_style(segments, " Calm and warm ")
    assert [s.style for s in out] == ["Calm and warm. Slower.", "Calm and warm."]
    assert segments[0].style == "Slower."
    assert with_base_style(segments, "") is segments


@pytest.mark.req("REQ-CNT-201")
async def test_the_producer_gives_the_plan_prompt_the_voice_base_style(ctx):
    from src.video.config.audio_models import VoiceProfileConfig
    from src.video.producer import steps

    tts = ctx.config.tts_config
    tts.voice_profiles["narrator"] = VoiceProfileConfig(
        provider="gemini_api", base_style="Dry and unhurried"
    )
    tts.default_voice_profile = "narrator"
    tts.voice_profile_pool = []
    with _llm(GOOD_REPLY) as call:
        await steps._write_delivery_plan(ctx)
    assert "one voice throughout: Dry and unhurried." in call.call_args.args[0]


@pytest.mark.req("REQ-CNT-201")
def test_events_at_the_script_edges_are_dropped():
    from src.video.delivery_plan import trim_edge_events

    plan = DeliveryPlan(
        segments=[
            DeliverySegment(
                text=" ".join(P_SENTENCES[:2]),
                events=[DeliveryEvent(tag="<short pause>", before_word=2)],
            ),
            DeliverySegment(
                text=P_SENTENCES[2],
                events=[DeliveryEvent(tag="<short pause>", after_last=True)],
            ),
            DeliverySegment(
                text=P_SENTENCES[3],
                events=[DeliveryEvent(tag="<long pause>", after_last=True)],
            ),
        ]
    )
    assert trim_edge_events(plan, P_SENTENCES) == 2
    assert [len(s.events) for s in plan.segments] == [0, 1, 0]
    tags = frozenset({"<short pause>", "<long pause>"})
    assert validate_plan(plan, P_SCRIPT, P_SENTENCES, tags, 4, True) == []
    # A pause right after the first sentence stays.
    kept = DeliveryPlan(
        segments=[
            DeliverySegment(
                text=" ".join(P_SENTENCES),
                events=[DeliveryEvent(tag="<short pause>", before_word=5)],
            )
        ]
    )
    assert trim_edge_events(kept, P_SENTENCES) == 0


@pytest.mark.req("REQ-CNT-201")
async def test_a_generated_plan_is_trimmed_not_rejected(ctx):
    from src.video.producer import steps

    reply = json.dumps(
        {
            "segments": [
                {"sentences": [1, 2], "style": "dry", "event": None},
                {
                    "sentences": [3],
                    "style": "leaning in",
                    "event": {"tag": "<long pause>", "after_last": True},
                },
            ]
        }
    )
    with _llm(reply) as call:
        plan = await steps._write_delivery_plan(ctx)
    assert call.call_count == 1
    assert plan is not None and plan.segments[-1].events == []
    # Without placement rules nothing is trimmed.
    ctx.config.tts_config.performed_delivery.placement_rules = False
    _plan_path(ctx).unlink()
    with _llm(reply):
        plan = await steps._write_delivery_plan(ctx)
    assert plan is not None and plan.segments[-1].events[0].after_last


@pytest.mark.req("REQ-CNT-197")
async def test_the_voice_step_passes_whisper_for_the_word_check(ctx):
    from src.video.producer import steps

    ctx.run_paths["script_file"].write_text(SCRIPT)
    voice = AsyncMock(return_value=None)
    for on in (True, False):
        ctx.config.tts_config.performed_delivery.word_check = on
        with (
            _llm(GOOD_REPLY),
            patch.object(steps.TTSManager, "generate_speech", voice),
            pytest.raises(steps.PipelineError),
        ):
            await steps.step_create_voiceover(ctx)
        assert (voice.call_args.kwargs["transcribe"] is not None) is on


@pytest.mark.req("REQ-CNT-197")
class TestWordCheckEdges:
    def test_no_transcript_changes_nothing(self):
        from src.video.delivery_plan import segment_changes

        segments = [DeliverySegment(text="Phones track you.")]
        assert segment_changes(segments, [1.0], []) == {}

    def test_accents_and_apostrophes_are_not_changes(self):
        from src.video.delivery_plan import changed_words

        heard = ["The", "Cafe", "shops", "opened."]
        assert changed_words("The Café shop's opened.", heard) == []

    def test_a_word_heard_across_a_segment_edge_is_not_a_change(self):
        from src.video.delivery_plan import segment_changes

        segments = [
            DeliverySegment(text="The clocks stop.", gap_after_ms=500),
            DeliverySegment(text="Here is the twist."),
        ]
        # "Here" is spoken early, so its midpoint falls in the first
        # segment's gap; the take still says every scripted word.
        words = [
            {"word": w, "start_time": s, "end_time": s + 0.2}
            for w, s in [
                ("The", 0.0),
                ("clocks", 0.3),
                ("stop.", 0.6),
                ("Here", 1.2),
                ("is", 1.9),
                ("the", 2.2),
                ("twist.", 2.5),
            ]
        ]
        assert segment_changes(segments, [1.0, 1.2], words) == {}

    def test_a_changed_word_still_goes_to_its_segment(self):
        from src.video.delivery_plan import segment_changes

        segments = [
            DeliverySegment(text="Sorting files is slow.", gap_after_ms=300),
            DeliverySegment(text="Then it froze."),
        ]
        words = [
            {"word": w, "start_time": s, "end_time": s + 0.2}
            for w, s in [
                ("Shorting", 0.0),
                ("files", 0.3),
                ("is", 0.6),
                ("slow.", 0.9),
                ("Then", 1.5),
                ("it", 1.8),
                ("froze.", 2.1),
            ]
        ]
        assert segment_changes(segments, [1.2, 0.9], words) == {0: ["sorting"]}

    def test_a_slip_beside_a_neighbours_number_is_found(self):
        from src.video.delivery_plan import segment_changes

        segments = [
            DeliverySegment(text="It holds forty thousand."),
            DeliverySegment(text="Sorting files is slow."),
        ]
        heard = "It holds 40,000. Shorting files is slow.".split()
        words = [
            {"word": w, "start_time": i * 0.3, "end_time": i * 0.3 + 0.2}
            for i, w in enumerate(heard)
        ]
        assert segment_changes(segments, [1.0, 1.0], words) == {1: ["sorting"]}

    def test_a_slip_before_a_number_is_found(self):
        from src.video.delivery_plan import segment_changes

        segments = [
            DeliverySegment(text="Files are slow."),
            DeliverySegment(text="Forty thousand of them."),
        ]
        heard = "Files are snow. 40,000 of them.".split()
        words = [
            {"word": w, "start_time": i * 0.3, "end_time": i * 0.3 + 0.2}
            for i, w in enumerate(heard)
        ]
        assert segment_changes(segments, [1.0, 1.0], words) == {0: ["slow"]}

    @pytest.mark.xfail(reason="#947: a slip between two numbers", strict=True)
    def test_a_slip_between_two_numbers_is_found(self):
        from src.video.delivery_plan import changed_words

        heard = "Between 10 in 20 units.".split()
        assert changed_words("Between ten and twenty units.", heard) == ["and"]

    @pytest.mark.parametrize(
        ("script", "heard"),
        [
            ("Back in the eighties it sold.", "Back in the 80s it sold."),
            ("We sold thousands of them.", "We sold 1000s of them."),
            ("Buy a dozen eggs.", "Buy 12 eggs."),
            ("The first one wins.", "The 1st one wins."),
            ("Came in second place.", "Came in 2nd place."),
            ("Turn on Wi-Fi six now.", "Turn on WiFi 6 now."),
            ("Six Wi-Fi plugs.", "6 WiFi plugs."),
            ("It holds forty thousand.", "It holds 40,000."),
            ("From two to three days.", "From 2-3 days."),
            ("It made two hundred and fifty six.", "It made 256."),
            ("It made one hundred and five.", "It made 100 and 5."),
            (
                "It holds a hundred and twenty in one and a thousand in the other.",
                "It holds 120 in 1 and 1,000 in the other.",
            ),
        ],
    )
    def test_numerals_for_number_words_are_not_changes(self, script, heard):
        from src.video.delivery_plan import changed_words

        assert changed_words(script, heard.split()) == []

    @pytest.mark.parametrize(
        ("script", "heard", "changed"),
        [
            ("The first one wins.", "The fist one wins.", ["first"]),
            ("Came in second place.", "Came in seconds place.", ["second"]),
            ("Ten files, sorting slow.", "10 files, shorting slow.", ["sorting"]),
            ("Sorting ten files.", "Shorting 10 files.", ["sorting"]),
            ("Ten big files.", "10 bag files.", ["big"]),
        ],
    )
    def test_a_slip_beside_a_number_is_still_found(self, script, heard, changed):
        from src.video.delivery_plan import changed_words

        assert changed_words(script, heard.split()) == changed

    def test_spelling_variants_are_not_changes(self):
        from src.video.delivery_plan import changed_words

        assert changed_words("Turn on Wi-Fi now.", ["Turn", "on", "WiFi", "now."]) == []
        assert changed_words("The U.S. bans it.", ["The", "US", "bans", "it."]) == []
        assert changed_words("A smart-home hub.", ["A", "smart", "home", "hub."]) == []
        assert changed_words("Wait… no.", ["Wait...", "no."]) == []
        quoted = ["The", "smart", "TV."]
        assert changed_words("The \u2018smart\u2019 TV.", quoted) == []
        owned = ["Read", "the", "users", "terms."]
        assert changed_words("Read the users\u2019 terms.", owned) == []
        said = ["It", "said", "no", "twice."]
        assert changed_words("It said 'no' twice.", said) == []


@pytest.mark.req("REQ-CNT-196")
def test_one_and_half_are_not_numbers_for_placement():
    sentences = ["Your phone keeps a list.", "No one reads it, half asleep."]
    plan = DeliveryPlan(
        segments=[
            DeliverySegment(text=sentences[0]),
            DeliverySegment(
                text=sentences[1], events=[DeliveryEvent(tag="<sigh>", before_word=0)]
            ),
        ]
    )
    assert (
        validate_plan(
            plan,
            " ".join(sentences),
            sentences,
            PERFORMED_TTS_TAGS,
            4,
            placement_rules=True,
        )
        == []
    )


SUFFIX = "No coughs, sighs, throat-clearing or other sounds the text doesn't contain."


def test_defaults_forbid_sighs_and_ask_for_a_clean_read():
    """REQ-CNT-196, REQ-CNT-200: the shipped defaults keep sighs out of plans
    and ask the voice for no untagged noises.
    """
    from src.video.config.audio_models import PerformedDeliverySettings

    settings = PerformedDeliverySettings()
    assert "<sigh>" in settings.forbidden_tags
    assert "<sigh>" not in settings.allowed_tags()
    assert settings.style_suffix == SUFFIX


def test_bundled_config_matches_the_defaults(monkeypatch):
    """REQ-CNT-196, REQ-CNT-200: the bundled YAML ships the same values."""
    monkeypatch.setenv("CONFIG_OVERLAYS", "off")
    from src.video.config import load_video_config_modular

    delivery = load_video_config_modular().tts_config.performed_delivery
    assert delivery.forbidden_tags == [
        "<cough>",
        "<throat-clearing>",
        "<gasp>",
        "<sigh>",
    ]
    assert delivery.style_suffix == SUFFIX
