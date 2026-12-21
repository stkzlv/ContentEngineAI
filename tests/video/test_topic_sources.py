"""A topic's sources: the number check and the description line (#953).

REQ-VID-198 (the `sources` list, stored with the render), REQ-CNT-204 (every
number in the script looked up in the sources' values before voicing) and
REQ-CNT-206 (the description ends with a sources line).
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from src.publisher.metadata import load_platform_metadata
from src.publisher.models import Platform, PublishMetadata
from src.publisher.schedule import metadata_from_file
from src.video.producer.context import PipelineError
from src.video.producer.topic_input import (
    TopicInputError,
    build_topic_product,
    load_topics_file,
    specs_from_mappings,
)
from src.video.topic_sources import (
    SourcesError,
    numbers_in,
    parse_sources,
    sources_line,
    unsourced_numbers,
)

SCRIPT = (
    "Three weeks ago the garden was dry. Then the tomatoes fell by 40% to "
    "1,200 kilos. A heat wave arrived in 2024."
)
GARDEN = {
    "name": "Garden Survey",
    "url": "https://www.example.org/survey",
    "values": ["3 weeks", "40%", "1200 kilos"],
}
WEATHER = {
    "name": "Weather Office",
    "url": "https://weather.example.com/2024",
    "values": ["heat wave in 2024"],
}


def _values(text: str) -> list[tuple[str, Decimal]]:
    return [(n.text, n.value) for n in numbers_in(text)]


@pytest.mark.req("REQ-CNT-204")
class TestNumbers:
    def test_numerals_with_separators_decimals_and_scales(self):
        assert _values("1,200 units, 2.4 GHz and 1.5 million people") == [
            ("1,200", Decimal(1200)),
            ("2.4", Decimal("2.4")),
            ("1.5 million", Decimal(1500000)),
        ]

    def test_a_percent_sign_or_an_ordinal_keeps_the_value(self):
        assert [v for _, v in _values("40% on the 3rd")] == [40, 3]

    def test_spelled_out_numbers_read_as_numerals(self):
        assert _values("Two hundred and fifty thousand, twenty-five, three") == [
            ("Two hundred and fifty thousand", Decimal(250000)),
            ("twenty-five", Decimal(25)),
            ("three", Decimal(3)),
        ]

    def test_punctuation_ends_a_spelled_run(self):
        assert [v for _, v in _values("one hundred, two")] == [100, 2]

    def test_a_lone_one_is_a_word_not_a_figure(self):
        assert _values("One port on your laptop") == []

    def test_an_identifier_holds_no_number(self):
        assert _values("Model B0TEST0001 ships") == []

    def test_a_short_scale_letter_scales_the_number(self):
        assert [v for _, v in _values("$1.2B, 1.5M views, 5k users")] == [
            Decimal("1.2E9"),
            Decimal("1.5E6"),
            Decimal(5000),
        ]

    def test_a_unit_letter_is_no_scale(self):
        assert [v for _, v in _values("5m away, a 5MB file")] == [5, 5]

    def test_a_thousand_and_one_reads_from_its_first_number_word(self):
        # "a" before a scale word is not read (#972).
        assert _values("a thousand and one nights") == []
        assert _values("one thousand and one nights") == [
            ("one thousand and one", Decimal(1001))
        ]

    def test_a_range_is_two_numbers(self):
        assert [v for _, v in _values("between five and ten percent")] == [5, 10]

    def test_a_year_in_words_is_two_numbers_not_their_sum(self):
        assert [v for _, v in _values("nineteen eighty-four")] == [19, 84]


@pytest.mark.req("REQ-CNT-204")
class TestUnsourced:
    def test_numbers_match_by_value(self):
        assert unsourced_numbers(SCRIPT, [GARDEN, WEATHER]) == []

    def test_a_number_that_differs_from_its_source_is_reported(self):
        script = SCRIPT.replace("40%", "45%")
        assert unsourced_numbers(script, [GARDEN, WEATHER]) == ["45"]

    def test_a_spelled_value_matches_a_numeral(self):
        source = {**GARDEN, "values": ["one million five hundred thousand"]}
        assert unsourced_numbers("1.5 million", [source]) == []

    def test_a_source_without_values_gives_nothing(self):
        source = {**WEATHER, "values": []}
        assert unsourced_numbers("in 2024", [source]) == ["2024"]


@pytest.mark.req("REQ-VID-198")
class TestParse:
    def test_values_are_text_and_whitespace_collapses(self):
        (source,) = parse_sources(
            [{"name": " Garden  Survey ", "url": GARDEN["url"], "values": [3, "a  b"]}]
        )
        assert source == {
            "name": "Garden Survey",
            "url": GARDEN["url"],
            "values": ["3", "a b"],
        }

    def test_an_unquoted_yaml_date_is_kept_as_written(self):
        import yaml

        (entry,) = yaml.safe_load(
            "- {name: N, url: 'https://e.org', values: [2024-05-03]}"
        )
        assert parse_sources([entry])[0]["values"] == ["2024-05-03"]

    def test_values_are_optional(self):
        (source,) = parse_sources([{"name": "N", "url": "https://example.org"}])
        assert source["values"] == []

    @pytest.mark.parametrize(
        ("entry", "message"),
        [
            ({"url": "https://example.org"}, "'name'"),
            ({"name": "N", "url": "example.org"}, "http"),
            ({"name": "N", "url": "https://"}, "no host"),
            ({"name": "N", "url": "https://e.org", "values": "3"}, "list of text"),
            ({"name": "N", "url": "https://e.org", "values": [True]}, "list of text"),
            ({"name": "N", "url": "https://e.org", "link": "x"}, "unknown key"),
        ],
    )
    def test_a_malformed_source_is_refused(self, entry, message):
        with pytest.raises(SourcesError, match=message):
            parse_sources([entry])

    def test_an_empty_list_is_refused(self):
        with pytest.raises(SourcesError, match="non-empty"):
            parse_sources([])


@pytest.mark.req("REQ-VID-198")
class TestTopicFile:
    def test_sources_reach_the_stored_record(self, tmp_path):
        path = tmp_path / "topics.yaml"
        path.write_text(
            "- title: Garden dry\n"
            "  sources:\n"
            "    - name: Garden Survey\n"
            "      url: https://www.example.org/survey\n"
            "      values: [3 weeks, 1200]\n",
            encoding="utf-8",
        )
        (spec,) = load_topics_file(path)
        stored = build_topic_product(spec).to_dict()["sources"]
        assert stored == [
            {
                "name": "Garden Survey",
                "url": "https://www.example.org/survey",
                "values": ["3 weeks", "1200"],
            }
        ]

    def test_a_bad_source_names_the_entry(self):
        with pytest.raises(TopicInputError, match="entry 1: source 1"):
            specs_from_mappings(
                [{"title": "T", "sources": [{"name": "N", "url": "ftp://x"}]}],
                "t.yaml",
            )

    def test_a_topic_without_sources_has_none(self):
        (spec,) = specs_from_mappings([{"title": "T"}], "t.yaml")
        assert build_topic_product(spec).sources is None


@pytest.mark.req("REQ-CNT-206")
class TestTheLine:
    def test_two_sources_are_both_named_with_their_hosts(self):
        assert sources_line([GARDEN, WEATHER]) == (
            "Sources: Garden Survey (example.org), Weather Office "
            "(weather.example.com)"
        )

    def test_a_name_that_holds_its_host_names_it_once(self):
        source = {"name": "Survey (example.org)", "url": "https://example.org/a"}
        assert sources_line([source]) == "Sources: Survey (example.org)"

    def test_the_same_source_twice_is_named_once(self):
        tables = [
            {"name": "Labour Office", "url": "https://example.gov/a"},
            {"name": "Labour Office", "url": "https://www.example.gov/b"},
        ]
        assert sources_line(tables) == "Sources: Labour Office (example.gov)"

    def test_a_name_that_is_its_host_is_named_once(self):
        source = {"name": "example.org", "url": "https://www.example.org/a"}
        assert sources_line([source]) == "Sources: example.org"

    def test_no_sources_no_line(self):
        assert sources_line([]) == ""


def _ctx(
    tmp_path: Path, sources: list | None, action: str = "report", line: bool = True
) -> Any:
    root = tmp_path / "topic-garden"
    root.mkdir()
    return SimpleNamespace(
        script=SCRIPT,
        product=SimpleNamespace(sources=sources, title="Garden dry", asin="t"),
        config=SimpleNamespace(
            topic_sources=SimpleNamespace(unsourced_numbers=action),
            description_settings=SimpleNamespace(
                enabled=True,
                music_credit=True,
                sources_line=line,
                target_platforms=[],
            ),
        ),
        run_paths={
            "run_root": root,
            "music_info_file": root / "temp" / "music_choice.json",
        },
    )


@pytest.mark.req("REQ-CNT-204")
class TestTheScriptStep:
    def test_a_differing_number_stops_the_run_before_voicing(self, tmp_path):
        from src.video.producer import steps

        ctx = _ctx(tmp_path, [GARDEN, WEATHER], action="stop")
        ctx.script = SCRIPT.replace("2024", "2023")
        with pytest.raises(PipelineError, match="'2023'"):
            steps._check_sourced_numbers(ctx)

    def test_report_logs_and_carries_on(self, tmp_path, caplog):
        from src.video.producer import steps

        ctx = _ctx(tmp_path, [GARDEN])
        steps._check_sourced_numbers(ctx)
        assert "'2024'" in caplog.text

    def test_a_topic_without_sources_is_not_checked(self, tmp_path):
        from src.video.producer import steps

        ctx = _ctx(tmp_path, None, action="stop")
        steps._check_sourced_numbers(ctx)

    def test_the_check_runs_on_a_loaded_script(self, tmp_path):
        # A run stopped here stops again on the next run, which loads the
        # script.txt the first one wrote.
        from src.video.producer import steps

        source = Path(steps.__file__).read_text(encoding="utf-8")
        body = source[source.index("async def step_generate_script(") :]
        body = body[: body.index("\nasync def ", 1)]
        assert body.rindex("_check_sourced_numbers(ctx)") > body.rindex(
            "await _after_script_written(ctx, structure)"
        )


def _records(ctx: Any) -> dict[str, dict[str, Any]]:
    root = ctx.run_paths["run_root"]
    return {
        p.name: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(root.glob("metadata*.json"))
    }


@pytest.mark.req("REQ-CNT-206")
class TestTheDescriptionStep:
    def _run(self, ctx: Any) -> None:
        from src.video.producer import steps

        with patch.object(steps, "_check_existing_metadata", return_value=True):
            asyncio.run(steps.step_generate_description(ctx))

    def _seed(self, ctx: Any) -> None:
        root = ctx.run_paths["run_root"]
        for name in ("metadata.json", "metadata_youtube.json"):
            (root / name).write_text(json.dumps({"description": "d"}), "utf-8")

    def test_every_metadata_file_names_both_sources(self, tmp_path):
        ctx = _ctx(tmp_path, [GARDEN, WEATHER])
        ctx.performance = SimpleNamespace(measure_step=_no_measure)
        self._seed(ctx)
        self._run(ctx)
        for record in _records(ctx).values():
            assert record["sources_line"] == sources_line([GARDEN, WEATHER])

    def test_the_switch_turns_the_line_off(self, tmp_path):
        ctx = _ctx(tmp_path, [GARDEN, WEATHER], line=False)
        ctx.performance = SimpleNamespace(measure_step=_no_measure)
        self._seed(ctx)
        self._run(ctx)
        for record in _records(ctx).values():
            assert "sources_line" not in record

    def test_a_topic_without_sources_clears_the_last_line(self, tmp_path):
        ctx = _ctx(tmp_path, None)
        ctx.performance = SimpleNamespace(measure_step=_no_measure)
        root = ctx.run_paths["run_root"]
        (root / "metadata.json").write_text(
            json.dumps({"description": "d", "sources_line": "Sources: old"}), "utf-8"
        )
        self._run(ctx)
        assert "sources_line" not in _records(ctx)["metadata.json"]


def _no_measure(*_a: Any, **_k: Any) -> Any:
    import contextlib

    @contextlib.asynccontextmanager
    async def measure():
        yield

    return measure()


@pytest.mark.req("REQ-CNT-206")
class TestThePublisher:
    LINE = "Sources: Garden Survey (example.org)"

    def _meta(self, **kw: Any) -> PublishMetadata:
        return PublishMetadata(
            platform=Platform.TIKTOK,
            title=None,
            description="A short description.",
            hashtags=["tech"],
            **kw,
        )

    def test_the_line_follows_the_description_and_precedes_the_credit(self):
        content = self._meta(
            sources_line=self.LINE, music_credit="Music: credit"
        ).format_content()
        assert content.split("\n\n")[-4:] == [
            "A short description.",
            self.LINE,
            "Music: credit",
            "#tech",
        ]

    def test_the_clamp_trims_the_description_not_the_line(self):
        meta = self._meta(sources_line=self.LINE)
        meta.description = "word " * 600
        content = meta.clamped_for([Platform.TIKTOK]).format_content()
        assert self.LINE in content
        assert len(content) <= 2200

    def test_the_loader_and_the_schedule_paths_read_it(self, tmp_path):
        record = {"title": "T", "description": "d", "sources_line": self.LINE}
        (tmp_path / "topic-garden").mkdir()
        (tmp_path / "topic-garden" / "metadata.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
        loaded = load_platform_metadata("topic-garden", Platform.YOUTUBE, tmp_path)
        assert loaded is not None
        assert loaded.sources_line == self.LINE
        assert metadata_from_file(record, "t", Platform.TIKTOK).sources_line == (
            self.LINE
        )
        broken = {**record, "title": ""}
        assert metadata_from_file(broken, "t", Platform.YOUTUBE).sources_line == (
            self.LINE
        )
