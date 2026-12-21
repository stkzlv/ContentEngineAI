"""A topic's supplied script (REQ-VID-172 to REQ-VID-174, REQ-CNT-203).

Parsing is checked where the topic is read, before any model or voice call.
The step is checked for what it skips (the script model, the sign-off, any
rewrite) as much as for what it writes.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from src.scraper.amazon.models import ProductData
from src.scraper.base.models import Platform
from src.video.producer.topic_input import (
    TopicInputError,
    TopicSpec,
    build_topic_product,
    load_topics_file,
    specs_from_args,
)

SCRIPT = (
    "Your laptop charges slower on one port because the ports are not the same. "
    "One of them carries the higher wattage and the others do not. "
    "Look along the edge for a small lightning bolt printed beside a port."
)
FLAGGED = (
    "VERDICT: FLAGGED\n"
    "CLAIM: Look along the edge for a small lightning bolt printed beside a port.\n"
    "REASON: Vendors mark the port with a battery icon as often as a bolt.\n"
    "FIX: The marking is a battery or a bolt depending on the vendor."
)


def write_topics(tmp_path: Path, entry: dict) -> Path:
    path = tmp_path / "topics.yaml"
    path.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    return path


class TestParsing:
    """REQ-VID-173: a bad script is refused when the topic is read."""

    def test_an_inline_script_is_kept_word_for_word(self, tmp_path):
        path = write_topics(tmp_path, {"title": "Why ports differ", "script": SCRIPT})
        assert load_topics_file(path)[0].script == SCRIPT

    def test_a_script_file_resolves_against_the_topics_file(self, tmp_path):
        (tmp_path / "scripts").mkdir()
        (tmp_path / "scripts" / "ports.txt").write_text(SCRIPT + "\n", "utf-8")
        path = write_topics(
            tmp_path, {"title": "Why ports differ", "script_file": "scripts/ports.txt"}
        )
        assert load_topics_file(path)[0].script == SCRIPT

    @pytest.mark.parametrize(
        ("extra", "reason"),
        [
            ({"script": SCRIPT, "script_file": "a.txt"}, "not both"),
            ({"script": "   "}, "non-empty"),
            ({"script_file": "missing.txt"}, "Could not read"),
        ],
    )
    def test_a_bad_script_is_refused(self, tmp_path, extra, reason):
        path = write_topics(tmp_path, {"title": "Why ports differ", **extra})
        with pytest.raises(TopicInputError, match=reason):
            load_topics_file(path)

    @pytest.mark.parametrize("key", ["script", "script_file"])
    def test_a_bare_key_is_refused_not_read_as_absent(self, tmp_path, key):
        """A `script:` line with nothing pasted in is YAML null; read as
        absent, the topic would render a written script instead.
        """
        path = tmp_path / "topics.yaml"
        path.write_text(f"- title: Why ports differ\n  {key}:\n", encoding="utf-8")
        with pytest.raises(TopicInputError) as exc:
            load_topics_file(path)
        assert str(exc.value).count("entry 1") == 1

    def test_an_empty_script_file_is_refused(self, tmp_path):
        (tmp_path / "empty.txt").write_text("\n", encoding="utf-8")
        path = write_topics(
            tmp_path, {"title": "Why ports differ", "script_file": "empty.txt"}
        )
        with pytest.raises(TopicInputError, match="empty"):
            load_topics_file(path)


class TestTheFlag:
    """REQ-VID-174: `--script-file` is valid only beside `--topic`."""

    def test_it_supplies_the_topic_script(self, tmp_path):
        script = tmp_path / "s.txt"
        script.write_text(SCRIPT, encoding="utf-8")
        specs = specs_from_args(
            topic="Why ports differ",
            topic_description=None,
            topic_keywords=None,
            topics_file=None,
            script_file=script,
        )
        assert specs[0].script == SCRIPT

    def test_it_is_refused_without_a_topic(self, tmp_path):
        script = tmp_path / "s.txt"
        script.write_text(SCRIPT, encoding="utf-8")
        topics = write_topics(tmp_path, {"title": "Why ports differ"})
        with pytest.raises(TopicInputError, match="applies to --topic"):
            specs_from_args(
                topic=None,
                topic_description=None,
                topic_keywords=None,
                topics_file=topics,
                script_file=script,
            )

    def test_the_producer_cli_takes_it(self, tmp_path):
        from src.video.producer.cli import create_argument_parser

        args = create_argument_parser().parse_args(
            ["--script-file", str(tmp_path / "s.txt")]
        )
        assert args.script_file == tmp_path / "s.txt"

    def test_the_batch_cli_takes_it(self, tmp_path):
        from src.pipeline.cli import create_argument_parser

        args = create_argument_parser().parse_args(
            ["--topic", "Why ports differ", "--script-file", str(tmp_path / "s.txt")]
        )
        assert args.script_file == tmp_path / "s.txt"


class TestTheRecord:
    def test_the_script_survives_data_json(self):
        """A resume rebuilds the product with `ProductData(**data)`."""
        product = build_topic_product(
            TopicSpec(title="Why ports differ", script=SCRIPT)
        )
        payload = product.to_dict()
        payload["platform"] = Platform.AMAZON
        payload.pop("status", None)
        assert ProductData(**payload).supplied_script == SCRIPT

    def test_a_topic_without_one_carries_none(self):
        product = build_topic_product(TopicSpec(title="Why ports differ"))
        assert product.supplied_script is None


def genai_client(text: str) -> MagicMock:
    client = MagicMock()
    client.aio.models.generate_content = AsyncMock(return_value=MagicMock(text=text))
    client.aio.aclose = AsyncMock()
    return client


@pytest.fixture
def ctx(tmp_path):
    from src.video.config import config
    from src.video.producer.context import PipelineContext
    from src.video.producer.state import get_video_run_paths

    cfg = config.model_copy(deep=True)
    cfg.global_output_root_path = tmp_path
    cfg.llm_settings.script_fact_check.enabled = True
    product = build_topic_product(TopicSpec(title="Why ports differ", script=SCRIPT))
    paths = get_video_run_paths(cfg, product.asin, "slideshow_stock")
    return PipelineContext(
        product=product,
        profile=cfg.video_profiles["slideshow_stock"],
        profile_name="slideshow_stock",
        config=cfg,
        secrets={"GEMINI_API_KEY": "k"},
        session=MagicMock(),
        run_paths=paths,
        debug_mode=False,
    )


BOLT = "Look along the edge for a small lightning bolt printed beside a port."


def with_sources(ctx) -> None:
    ctx.product.sources = [
        {"name": "Port Guide", "url": "https://example.org/ports", "values": []}
    ]


def graded(grade: str, source: str, fix: str) -> str:
    entry = {"claim": BOLT, "grade": grade, "source": source, "reason": "r"}
    return json.dumps({"claims": [{**entry, "fix": fix}]})


async def run_step(ctx, checker_answer: str) -> AsyncMock:
    from src.video.producer import steps

    model = AsyncMock(side_effect=AssertionError("the script model was called"))
    revise = AsyncMock(side_effect=AssertionError("a revision was asked for"))
    with (
        patch.object(steps, "generate_ai_script", model),
        patch("src.ai.platform_metadata.utilities.generate_with_llm", revise),
        patch("google.genai.Client", return_value=genai_client(checker_answer)),
        patch.object(steps, "_after_script_written", AsyncMock()) as after,
        patch.object(steps, "_ensure_hook_headline", AsyncMock()),
    ):
        await steps.step_generate_script(ctx)
    return after


class TestTheStep:
    """REQ-VID-172 and REQ-CNT-203: voiced word for word, checked, not revised."""

    async def test_the_script_is_written_as_given(self, ctx):
        after = await run_step(ctx, "VERDICT: OK")

        assert ctx.script == SCRIPT
        assert ctx.run_paths["script_file"].read_text(encoding="utf-8") == SCRIPT
        assert ctx.state["script_source"] == "supplied"
        after.assert_awaited_once()

    async def test_the_source_survives_a_truncating_resume(self, ctx):
        from src.video.producer.state import (
            STEP_GENERATE_SCRIPT,
            _update_state_after_step,
        )

        await run_step(ctx, "VERDICT: OK")
        await _update_state_after_step(ctx, STEP_GENERATE_SCRIPT)
        assert ctx.state[STEP_GENERATE_SCRIPT]["script_source"] == "supplied"

    async def test_a_flagged_claim_is_reported_and_not_revised(self, ctx, caplog):
        await run_step(ctx, FLAGGED)

        assert "flagged 1 claim(s) in the supplied script" in caplog.text

        assert ctx.run_paths["script_file"].read_text(encoding="utf-8") == SCRIPT
        record = json.loads(
            ctx.run_paths["script_fact_check"].read_text(encoding="utf-8")
        )
        assert len(record["flagged"]) == 1
        assert record["revision"]["reason"] == "report only: supplied script"

    async def test_stop_ends_the_run_on_a_flagged_claim(self, ctx):
        from src.video.producer.steps import PipelineError

        ctx.config.llm_settings.script_fact_check.supplied_script_action = "stop"
        with pytest.raises(PipelineError, match="1 unsupported or wrong claim"):
            await run_step(ctx, FLAGGED)

    async def test_stop_holds_when_the_topic_is_run_again(self, ctx):
        """A stopped run leaves no script.txt for the next run to voice."""
        from src.video.producer.steps import PipelineError

        ctx.config.llm_settings.script_fact_check.supplied_script_action = "stop"
        for _ in range(2):
            with pytest.raises(PipelineError):
                await run_step(ctx, FLAGGED)
        assert not ctx.run_paths["script_file"].exists()

    async def test_stop_lets_a_clean_script_through(self, ctx):
        ctx.config.llm_settings.script_fact_check.supplied_script_action = "stop"
        await run_step(ctx, "VERDICT: OK")
        assert ctx.script == SCRIPT

    async def test_stop_lets_an_overstated_claim_through(self, ctx, caplog):
        """REQ-CNT-203, REQ-CNT-205: only an unsupported claim stops; an
        overstated one is voiced and its cautious wording reported.
        """
        with_sources(ctx)
        ctx.config.llm_settings.script_fact_check.supplied_script_action = "stop"
        await run_step(ctx, graded("overstated", "Port Guide", "A bolt may mark it."))

        assert ctx.run_paths["script_file"].read_text(encoding="utf-8") == SCRIPT
        assert "the source supports: 'A bolt may mark it.'" in caplog.text
        record = json.loads(
            ctx.run_paths["script_fact_check"].read_text(encoding="utf-8")
        )
        assert record["arm"] == "sources"
        assert record["flagged"][0]["grade"] == "overstated"

    async def test_stop_ends_the_run_on_an_unsupported_claim(self, ctx):
        from src.video.producer.steps import PipelineError

        with_sources(ctx)
        ctx.config.llm_settings.script_fact_check.supplied_script_action = "stop"
        with pytest.raises(PipelineError, match="1 unsupported or wrong claim"):
            await run_step(ctx, graded("unsupported", "", ""))
        assert not ctx.run_paths["script_file"].exists()

    async def test_an_existing_script_wins_on_resume(self, ctx, caplog):
        """A hand edit of `temp/script.txt` after the first run is kept."""
        ctx.run_paths["script_file"].parent.mkdir(parents=True, exist_ok=True)
        ctx.run_paths["script_file"].write_text("Edited by hand.", encoding="utf-8")

        await run_step(ctx, "VERDICT: OK")
        assert ctx.script == "Edited by hand."
        assert "supplied script differs" in caplog.text
