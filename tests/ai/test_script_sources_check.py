"""The fact check grades a topic's claims against its sources (REQ-CNT-205).

A topic with `sources` is checked against them, ungrounded: each claim is
marked supported, overstated or unsupported, with the source it used. Code
holds each mark to what it can read: the three labels, the listed source
names and the script's own sentences. Every test here is offline.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ai.script_fact_check import (
    DENIAL_REMOVAL,
    OVERSTATED,
    SUPPORTED,
    UNSUPPORTED,
    WRONG,
    check_sources,
    fact_check_and_revise,
    parse_sources_answer,
    sources_evidence,
    stops_a_supplied_script,
)
from tests.ai.test_script_fact_check import GOOD, checker_settings, pipeline_settings

pytestmark = pytest.mark.req("REQ-CNT-205")

SOURCES = [
    {
        "name": "Port Guide",
        "url": "https://example.org/ports",
        "values": ["one port carries the higher wattage", "lightning bolt"],
    },
    {"name": "Charger Notes", "url": "https://notes.example.com/a", "values": []},
]
NAMES = [s["name"] for s in SOURCES]
FIRST = "Your laptop charges slower on one port because the ports differ."
BOLT = "Look for the lightning bolt symbol next to the port."
NONE = "If no port has one, the laptop may not support fast charging at all."


def answer(*claims: dict) -> str:
    return json.dumps({"claims": list(claims)})


def claim(text: str, grade: str, source: str = "", fix: str = "") -> dict:
    return {
        "claim": text,
        "grade": grade,
        "source": source,
        "reason": "r",
        "fix": fix,
    }


def parse(*claims: dict):
    return parse_sources_answer(answer(*claims), GOOD, NAMES)


class TestTheMarks:
    def test_each_mark_is_kept_with_its_source(self) -> None:
        result = parse(
            claim(FIRST, "supported", "Port Guide"),
            claim(BOLT, "overstated", "Port Guide", fix="A bolt may mark it."),
            claim(NONE, "unsupported", fix="Remove the claim."),
        )

        assert [(c.grade, c.source) for c in result.graded] == [
            (SUPPORTED, "Port Guide"),
            (OVERSTATED, "Port Guide"),
            (UNSUPPORTED, ""),
        ]
        assert [c.claim for c in result.flagged] == [BOLT, NONE]
        assert result.flagged[0].fix == "A bolt may mark it."

    def test_a_mark_outside_the_three_counts_as_unsupported(self) -> None:
        result = parse(claim(FIRST, "mostly true", "Port Guide"))
        assert result.graded[0].grade == UNSUPPORTED
        assert "mostly true" in result.graded[0].reason

    def test_a_supported_mark_naming_no_listed_source_is_unsupported(self) -> None:
        result = parse(claim(FIRST, "supported", "Some Blog"))
        assert result.graded[0].grade == UNSUPPORTED
        assert result.flagged

    def test_the_source_name_matches_regardless_of_case(self) -> None:
        result = parse(claim(FIRST, "Supported", "port guide"))
        assert result.graded[0].grade == SUPPORTED
        assert result.graded[0].source == "Port Guide"
        assert not result.flagged

    def test_a_claim_quoting_no_sentence_of_the_script_is_dropped(self) -> None:
        """An invented quote must not stop a supplied script."""
        result = parse(claim("Every port charges at 240 watts.", "unsupported"))
        assert result.graded == [] and result.flagged == []

    def test_a_flagged_claim_with_no_fix_is_a_removal(self) -> None:
        result = parse(claim(BOLT, "overstated", "Port Guide", fix=""))
        assert result.flagged[0].fix == DENIAL_REMOVAL

    def test_an_answer_that_is_not_the_json_shape_is_recorded_unparsed(self) -> None:
        for text in ("VERDICT: OK", json.dumps({"verdict": "ok"}), '"ok"'):
            result = parse_sources_answer(text, GOOD, NAMES)
            assert result.ran and result.error == "unparsed" and not result.flagged

    def test_a_bare_list_is_read_as_the_claims(self) -> None:
        text = json.dumps([claim(FIRST, "supported", "Port Guide")])
        result = parse_sources_answer(text, GOOD, NAMES)
        assert [c.grade for c in result.graded] == [SUPPORTED]

    def test_an_empty_answer_is_recorded(self) -> None:
        result = parse_sources_answer("", GOOD, NAMES)
        assert result.ran and result.error == "empty answer"

    def test_only_an_overstated_claim_lets_a_supplied_script_through(self) -> None:
        assert not stops_a_supplied_script(OVERSTATED)
        assert stops_a_supplied_script(UNSUPPORTED)
        assert stops_a_supplied_script(WRONG)


class TestTheCall:
    def test_the_evidence_names_every_source_and_its_values(self) -> None:
        text = sources_evidence(SOURCES)
        assert "NAME: Port Guide" in text and "https://example.org/ports" in text
        assert "one port carries the higher wattage; lightning bolt" in text
        assert "NAME: Charger Notes" in text and "(none listed)" in text

    async def test_it_asks_for_json_without_a_search(self) -> None:
        client = MagicMock()
        client.aio.models.generate_content = AsyncMock(
            return_value=MagicMock(text=answer(claim(FIRST, "supported", "Port Guide")))
        )
        client.aio.aclose = AsyncMock()
        with patch("google.genai.Client", return_value=client):
            result = await check_sources(
                GOOD, SOURCES, api_key="k", settings=checker_settings()
            )

        call = client.aio.models.generate_content.await_args
        assert call.kwargs["config"].response_mime_type == "application/json"
        assert not call.kwargs["config"].tools
        assert call.kwargs["config"].thinking_config.thinking_level == "LOW"
        assert "NAME: Port Guide" in call.kwargs["contents"]
        assert GOOD in call.kwargs["contents"]
        assert result.graded[0].grade == SUPPORTED

    async def test_a_dead_call_is_not_run(self) -> None:
        with patch("google.genai.Client", side_effect=ImportError("gone")):
            result = await check_sources(
                GOOD, SOURCES, api_key="k", settings=checker_settings()
            )
        assert result.ran is False


def topic(sources=SOURCES) -> MagicMock:
    return MagicMock(topic="Why one port charges faster", sources=sources)


async def run(product, revise=True, **over):
    return await fact_check_and_revise(
        GOOD,
        "usb charging",
        product,
        pipeline_settings(**over),
        {"GEMINI_API_KEY": "k"},
        MagicMock(),
        revise=revise,
    )


class TestTheRouting:
    async def test_a_topic_with_sources_takes_the_sources_arm(self) -> None:
        graded = parse(
            claim(FIRST, "supported", "Port Guide"),
            claim(NONE, "unsupported"),
        )
        searched = AsyncMock()
        with (
            patch(
                "src.ai.script_fact_check.check_sources", AsyncMock(return_value=graded)
            ),
            patch("src.ai.script_fact_check.check_script", searched),
        ):
            out = await run(topic(), revise=False)

        searched.assert_not_awaited()
        assert out.record["arm"] == "sources"
        assert [c["grade"] for c in out.record["claims"]] == [SUPPORTED, UNSUPPORTED]
        assert out.record["claims"][0]["source"] == "Port Guide"
        assert out.record["flagged"] == [
            {"claim": NONE, "reason": "r", "fix": DENIAL_REMOVAL, "grade": UNSUPPORTED}
        ]
        assert out.script == GOOD

    async def test_switched_off_it_takes_the_grounded_check(self) -> None:
        searched = AsyncMock(
            return_value=MagicMock(ran=True, flagged=[], raw="", error=None)
        )
        graded = AsyncMock()
        with (
            patch("src.ai.script_fact_check.check_sources", graded),
            patch("src.ai.script_fact_check.check_script", searched),
        ):
            out = await run(topic(), use_sources=False)
        graded.assert_not_awaited()
        searched.assert_awaited_once()
        assert out.record["arm"] == "topic" and "claims" not in out.record

    async def test_a_topic_without_sources_takes_the_grounded_check(self) -> None:
        searched = AsyncMock(
            return_value=MagicMock(ran=True, flagged=[], raw="", error=None)
        )
        with patch("src.ai.script_fact_check.check_script", searched):
            out = await run(topic(sources=None))
        searched.assert_awaited_once()
        assert out.record["arm"] == "topic"

    async def test_an_unsupported_claim_in_a_written_script_is_reported(self) -> None:
        """A written script's own reasoning is unsourced; it stays."""
        graded = parse(claim(NONE, "unsupported"))
        with patch(
            "src.ai.script_fact_check.check_sources", AsyncMock(return_value=graded)
        ):
            out = await run(topic())
        assert out.script == GOOD
        assert out.record["revision"]["reason"] == "nothing to reword"
        assert out.record["revision"]["reported_only"] == 1

    async def test_an_overstated_claim_without_wording_is_not_removed(self) -> None:
        graded = parse(claim(BOLT, "overstated", "Port Guide", fix=""))
        with patch(
            "src.ai.script_fact_check.check_sources", AsyncMock(return_value=graded)
        ):
            out = await run(topic())
        assert out.script == GOOD
        assert out.record["revision"]["reason"] == "nothing to reword"

    async def test_an_overstated_claim_takes_its_cautious_wording(self) -> None:
        cautious = "A bolt symbol may mark the faster port."
        graded = parse(
            claim(BOLT, "overstated", "Port Guide", fix=cautious),
            claim(NONE, "unsupported"),
        )
        revised = GOOD.replace(BOLT, cautious)
        reviser = AsyncMock(return_value=revised)
        with (
            patch(
                "src.ai.script_fact_check.check_sources",
                AsyncMock(return_value=graded),
            ),
            patch("src.ai.script_fact_check.revise_script", reviser),
        ):
            out = await run(topic())
        call = reviser.await_args
        assert call is not None and [c.claim for c in call.args[1]] == [BOLT]
        assert out.script == revised and NONE in out.script
        assert out.record["revision"]["accepted"] is True
