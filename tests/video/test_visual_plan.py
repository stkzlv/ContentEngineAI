"""A beat plan written by a model from the script (design 0046)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.video.visual_plan import (
    DECISION,
    VisualPlanError,
    check_model_plan,
    read_decisions,
    stored_plan,
    visual_plan_prompt,
    write_decision,
)

SCRIPT = (
    "Three weeks ago the garden was dry. Then the tomatoes fell by half, "
    "to 1,200 kilos. So what happened? A heat wave arrived the same week in "
    "Valencia. Now the plants get water at night."
)
GOOD = {
    "beats": [
        {"at": "Three weeks ago the", "stock": "cracked dry soil at noon"},
        {"at": "Then the tomatoes fell", "stock": "empty crates at a stall"},
        {"at": "1,200 kilos", "card": "1,200 kilos"},
        {"at": "So what happened", "stock": "sun over a dry field"},
        {"at": "Now the plants get", "stock": "drip hose watering at night"},
    ]
}


class TestTheChecks:
    @pytest.mark.req("REQ-VID-180")
    def test_a_plan_that_passes_becomes_beats(self) -> None:
        beats = check_model_plan(json.dumps(GOOD), SCRIPT)
        assert [b.kind for b in beats] == ["stock", "stock", "card", "stock", "stock"]
        assert beats[2].value == "1,200 kilos"

    @pytest.mark.req("REQ-VID-180")
    def test_a_fenced_answer_is_read(self) -> None:
        assert check_model_plan(f"```json\n{json.dumps(GOOD)}\n```", SCRIPT)

    @pytest.mark.req("REQ-VID-180")
    @pytest.mark.parametrize(
        ("answer", "reason"),
        [
            ("Here is a plan: ...", "not JSON"),
            ('{"plan": []}', "no 'beats' list"),
            (
                json.dumps({"beats": [{"at": "Three weeks ago", "file": "a.mp4"}]}),
                "only 'at' and one of",
            ),
            (
                json.dumps({"beats": [{"at": "the garden was dry", "stock": "soil"}]}),
                "first beat must start at the first word",
            ),
            (
                json.dumps(
                    {
                        "beats": [
                            {"at": "Three weeks ago", "stock": "soil"},
                            {"at": "rain came back", "stock": "rain"},
                        ]
                    }
                ),
                "not in the script",
            ),
        ],
    )
    def test_a_plan_the_checks_refuse_says_why(self, answer: str, reason: str) -> None:
        with pytest.raises(VisualPlanError, match=reason):
            check_model_plan(answer, SCRIPT)

    @pytest.mark.req("REQ-VID-181")
    def test_a_number_shown_before_it_is_said_is_refused(self) -> None:
        early = {
            "beats": [
                {"at": "Three weeks ago the", "card": "Down to 1,200 kilos"},
                {"at": "So what happened", "stock": "sun over a field"},
            ]
        }
        with pytest.raises(VisualPlanError, match="shows '1,200' before"):
            check_model_plan(json.dumps(early), SCRIPT)

    @pytest.mark.req("REQ-VID-181")
    def test_a_beat_that_comes_in_on_the_words_saying_its_number_passes(
        self,
    ) -> None:
        plan = {
            "beats": [
                {"at": "Three weeks ago the", "stock": "dry soil"},
                {"at": "to 1,200 kilos", "card": "1,200 kilos"},
            ]
        }
        assert check_model_plan(json.dumps(plan), SCRIPT)[1].value == "1,200 kilos"

    @pytest.mark.req("REQ-VID-181")
    def test_a_name_shown_before_it_is_said_is_refused(self) -> None:
        early = {
            "beats": [
                {"at": "Three weeks ago the", "card": "Valencia heat"},
            ]
        }
        with pytest.raises(VisualPlanError, match="shows 'Valencia' before"):
            check_model_plan(json.dumps(early), SCRIPT)

    @pytest.mark.req("REQ-VID-181")
    @pytest.mark.parametrize(
        "card",
        [
            "The Harvest Came Back",  # title case: 'The' and 'Harvest' aren't names
            "Garden Was Dry",  # the script writes 'garden' in lower case
            "What I Saw",
        ],
    )
    def test_a_title_case_card_is_not_read_as_names(self, card: str) -> None:
        plan = {"beats": [{"at": "Three weeks ago the", "card": card}]}
        assert check_model_plan(json.dumps(plan), SCRIPT)

    @pytest.mark.req("REQ-VID-181")
    def test_a_name_that_opens_a_card_is_checked(self) -> None:
        plan = {"beats": [{"at": "Three weeks ago the", "card": "Valencia, again"}]}
        with pytest.raises(VisualPlanError, match="shows 'Valencia' before"):
            check_model_plan(json.dumps(plan), SCRIPT)

    @pytest.mark.req("REQ-VID-181")
    def test_a_stock_phrase_is_a_search_not_shown(self) -> None:
        plan = {
            "beats": [
                {"at": "Three weeks ago the", "stock": "two farmers near Valencia"}
            ]
        }
        assert check_model_plan(json.dumps(plan), SCRIPT)

    @pytest.mark.req("REQ-VID-181")
    def test_a_number_is_matched_by_value(self) -> None:
        script = SCRIPT.replace("fell by half,", "fell by half, down twelve percent,")
        plan = {
            "beats": [
                {"at": "Three weeks ago the", "stock": "soil"},
                {"at": "down twelve percent", "card": "-12%"},
            ]
        }
        assert check_model_plan(json.dumps(plan), script)[1].value == "-12%"

    @pytest.mark.req("REQ-VID-181")
    def test_a_number_the_script_never_says_is_refused(self) -> None:
        invented = {
            "beats": [
                {"at": "Three weeks ago the", "stock": "soil"},
                {"at": "Then the tomatoes fell", "card": "Down 60%"},
            ]
        }
        with pytest.raises(VisualPlanError, match="never says"):
            check_model_plan(json.dumps(invented), SCRIPT)

    @pytest.mark.req("REQ-VID-180")
    def test_the_refusal_goes_back_into_the_prompt(self) -> None:
        prompt = visual_plan_prompt(SCRIPT, "beat 2: 'at' is not in the script")
        assert SCRIPT in prompt
        assert prompt.rstrip().endswith("Write the whole plan again with that fixed.")
        assert "beat 2: 'at' is not in the script" in prompt


class TestTheRecord:
    @pytest.mark.req("REQ-VID-183")
    def test_a_decision_keeps_the_others(self, tmp_path: Path) -> None:
        path = tmp_path / "model_decisions.json"
        write_decision(path, "other", {"x": 1})
        write_decision(path, DECISION, {"script": "abc", "plan": GOOD["beats"]})
        assert set(read_decisions(path)) == {"other", DECISION}

    @pytest.mark.req("REQ-VID-180")
    def test_a_stored_plan_is_for_its_own_script_only(self, tmp_path: Path) -> None:
        path = tmp_path / "model_decisions.json"
        write_decision(path, DECISION, {"script": "abc", "plan": GOOD["beats"]})
        assert stored_plan(path, "abc")
        assert stored_plan(path, "xyz") is None
        assert stored_plan(tmp_path / "absent.json", "abc") is None


def _ctx(tmp_path: Path, *, enabled: bool = True, key: str | None = "k") -> Any:
    temp = tmp_path / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    llm = SimpleNamespace(
        visual_plan=SimpleNamespace(enabled=enabled, model="", attempts=2),
        models=["plan-model"],
        api_key_env_var="GEMINI_API_KEY",
    )
    return SimpleNamespace(
        product=SimpleNamespace(topic="Garden", beats=None, supplied_script=None),
        script=SCRIPT,
        config=SimpleNamespace(llm_settings=llm),
        secrets={"GEMINI_API_KEY": key} if key else {},
        session=None,
        run_paths={
            "intermediate_base": temp,
            "script_file": temp / "script.txt",
        },
    )


def _plan(ctx: Any, answers: list[Any]) -> list:
    from src.video.producer import steps

    call = AsyncMock(side_effect=answers)
    with patch("src.ai.llm_client.call_llm", call):
        beats = asyncio.run(steps._model_beat_plan(ctx))
    return beats


class TestTheStep:
    @pytest.mark.req("REQ-VID-180")
    @pytest.mark.req("REQ-VID-183")
    def test_a_refused_plan_is_asked_for_again_and_recorded(
        self, tmp_path: Path
    ) -> None:
        ctx = _ctx(tmp_path)
        bad = json.dumps({"beats": [{"at": "rain came back", "stock": "rain"}]})
        beats = _plan(ctx, [bad, json.dumps(GOOD)])
        assert len(beats) == 5
        decision = read_decisions(tmp_path / "temp" / "model_decisions.json")[DECISION]
        assert decision["model"] == "plan-model"
        assert "refused" in decision["attempts"][0]
        assert "refused" not in decision["attempts"][1]
        assert decision["plan"] == [b.to_dict() for b in beats]
        assert decision["fallback"] is None

    @pytest.mark.req("REQ-VID-180")
    @pytest.mark.req("REQ-VID-183")
    def test_after_the_last_attempt_the_render_falls_back(self, tmp_path: Path) -> None:
        ctx = _ctx(tmp_path)
        bad = "not a plan"
        assert _plan(ctx, [bad, bad]) == []
        decision = read_decisions(tmp_path / "temp" / "model_decisions.json")[DECISION]
        assert len(decision["attempts"]) == 2
        assert "2 attempt(s)" in decision["fallback"]
        assert decision["plan"] is None

    @pytest.mark.req("REQ-VID-180")
    def test_without_a_key_the_render_falls_back_and_says_so(
        self, tmp_path: Path
    ) -> None:
        ctx = _ctx(tmp_path, key=None)
        assert _plan(ctx, []) == []
        decision = read_decisions(tmp_path / "temp" / "model_decisions.json")[DECISION]
        assert decision["fallback"] == "no API key"

    @pytest.mark.req("REQ-VID-180")
    def test_the_accepted_plan_is_the_render_s_plan_until_the_script_changes(
        self, tmp_path: Path
    ) -> None:
        from src.video.producer import steps

        ctx = _ctx(tmp_path)
        beats = _plan(ctx, [json.dumps(GOOD)])
        assert steps._render_beats(ctx) == beats
        ctx.script = SCRIPT.replace("by half", "by a third")
        assert steps._render_beats(ctx) == []

    @pytest.mark.req("REQ-VID-180")
    def test_switched_off_or_with_its_own_beats_no_model_is_asked(
        self, tmp_path: Path
    ) -> None:
        from src.video.producer import steps

        assert not steps._visual_plan_on(_ctx(tmp_path, enabled=False))
        ctx = _ctx(tmp_path)
        ctx.product.beats = [{"at": "Three weeks ago", "stock": "soil"}]
        assert not steps._visual_plan_on(ctx)
        ctx = _ctx(tmp_path)
        ctx.product.topic = None
        assert not steps._visual_plan_on(ctx)

    @pytest.mark.req("REQ-VID-180")
    def test_the_visuals_step_gathers_the_model_s_plan(self, tmp_path: Path) -> None:
        from src.video.producer import steps

        ctx = _ctx(tmp_path)
        ctx.performance = SimpleNamespace(measure_step=_NoMeasure)
        ctx.profile = SimpleNamespace(
            description="",
            use_scraped_images=False,
            use_scraped_videos=False,
            stock_image_count=0,
            stock_video_count=1,
        )
        gather = AsyncMock()
        with (
            patch(
                "src.ai.llm_client.call_llm", AsyncMock(return_value=json.dumps(GOOD))
            ),
            patch.object(steps, "_gather_beat_visuals", gather),
        ):
            asyncio.run(steps.step_gather_visuals(ctx))
        assert gather.await_args is not None
        gathered = gather.await_args.args[1]
        assert [b.kind for b in gathered] == [
            "stock",
            "stock",
            "card",
            "stock",
            "stock",
        ]


@pytest.mark.req("REQ-VID-180")
def test_assembly_refuses_a_plan_written_for_an_earlier_script(tmp_path: Path) -> None:
    from src.video.producer import steps
    from src.video.producer.context import PipelineError

    ctx = _ctx(tmp_path)
    ctx.run_paths["beat_plan_file"] = tmp_path / "temp" / "beat_plan.json"
    _plan(ctx, [json.dumps(GOOD)])
    ctx.run_paths["beat_plan_file"].write_text("{}")
    steps._refuse_an_outdated_model_plan(ctx)
    # A resume over an edited script skips the visuals step.
    ctx.script = SCRIPT.replace("by half", "by a third")
    with pytest.raises(PipelineError, match="run gather_visuals again"):
        steps._refuse_an_outdated_model_plan(ctx)


@pytest.mark.req("REQ-VID-180")
def test_every_plan_reader_takes_the_render_s_plan() -> None:
    """A reader left on the topic's own beats would miss a model's plan."""
    import inspect

    from src.video.producer import steps

    for reader in (
        steps.step_gather_visuals,
        steps.beat_plan_is_stale,
        steps.step_assemble_video,
        steps.chart_cover_at,
        steps._planned_holds,
    ):
        source = inspect.getsource(reader)
        assert "_render_beats(ctx)" in source, reader.__name__
        assert "_product_beats(" not in source, reader.__name__


class _NoMeasure:
    def __init__(self, *_a: Any, **_k: Any) -> None:
        pass

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_a: Any) -> None:
        return None
