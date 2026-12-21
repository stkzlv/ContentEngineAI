"""A beat plan written by a model from the script (design 0046, REQ-VID-180).

Where a topic carries no `beats` and `visual_plan.enabled` is on, a model
returns a plan as JSON: one beat per sentence or clause, each an `at` copied
from the script and one `stock` search phrase or `card` text. Code checks it
the way a supplied plan is checked (REQ-VID-176), plus one rule a hand plan
doesn't need: a beat that shows a number or a name starts no earlier than the
word that says it (REQ-VID-181). A refused plan is asked for again with the
reason; after the last attempt the render uses the profile's strategy order.
Each attempt, the plan and any fallback go into the render's decision record
(REQ-VID-183).
"""

from __future__ import annotations

import bisect
import json
import logging
import re
from pathlib import Path
from typing import Any

from src.utils.outputs_paths import get_project_root
from src.video.beat_plan import Beat, BeatPlanError, check_beats, parse_beats
from src.video.chart_beats import word_spans
from src.video.delivery_plan import check_words
from src.video.topic_sources import number_spans, numbers_in

logger = logging.getLogger(__name__)

DECISION = "visual_plan"
# The render's decision record, in `temp/`, kept with the render (design 0050).
DECISIONS_FILE = "model_decisions.json"
# A model plan shows stock footage or a drawn line of text; files and charts
# are the author's.
MODEL_SOURCES = ("stock", "card")
_PROMPT = get_project_root() / "src" / "ai" / "prompts" / "visual_plan.md"
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
# Words that open a sentence capitalised without being names.
_FUNCTION_WORDS = frozenset(
    "a an and as at but by for from how i if in into is it its my no not of "
    "on or our so that the their then there these they this those to up we "
    "what when where which who why with you your".split()
)


class VisualPlanError(ValueError):
    """A model's plan refused, with the reason given back to it."""


def visual_plan_prompt(script: str, refusal: str | None = None) -> str:
    """The prompt for one attempt, with the last refusal when there was one."""
    template = _PROMPT.read_text(encoding="utf-8")
    prompt = template.replace("{SCRIPT}", script)
    if refusal:
        prompt += (
            "\n\nYour last plan was refused: "
            f"{refusal}\nWrite the whole plan again with that fixed."
        )
    return prompt


def _parse_answer(text: str) -> list[dict[str, Any]]:
    cleaned = _FENCE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except ValueError as exc:
        raise VisualPlanError(f"the answer is not JSON ({exc})") from None
    if isinstance(data, dict):
        data = data.get("beats")
    if not isinstance(data, list) or not data:
        raise VisualPlanError("the answer has no 'beats' list")
    for i, entry in enumerate(data):
        if isinstance(entry, dict):
            other = set(entry) - {"at", *MODEL_SOURCES}
            if other:
                raise VisualPlanError(
                    f"beat {i + 1}: only 'at' and one of 'stock' or 'card', "
                    f"got {', '.join(sorted(map(str, other)))}"
                )
    return data


def _bare(token: str) -> str:
    """A card token without punctuation, and a hyphenated one's first part."""
    return token.strip(".,;:!?\"'()").split("-")[0]


def _shown_terms(beat: Beat, script: str) -> list[tuple[str, list[str]]]:
    """The names a card puts on screen, which the script must say first.

    Numbers are checked by value apart. A name is judged from the script, not the card's
    capitals, since a card may be in title case: a card word the script
    writes capitalised and never in lower case ("Nestle", "Kenya"), other
    than a function word that opens a sentence ("The") and a lone "I".
    """
    terms: list[tuple[str, list[str]]] = []
    spoken = re.findall(r"[\w']+", script)
    capital = {w.lower() for w in spoken if w[:1].isupper()}
    lower = {w.lower() for w in spoken if w[:1].islower()}
    for token in beat.value.split():
        word = _bare(token).lower()
        if (
            word in capital
            and word not in lower
            and word not in _FUNCTION_WORDS
            and not numbers_in(word)
        ):
            words = check_words(word)
            if words:
                terms.append((_bare(token), words))
    return terms


def _number_positions(script: str) -> dict[Any, int]:
    """Each number's value -> the index of the first script word saying it.

    By value, so a card's "12%" is said by the script's "twelve percent".
    """
    spans = word_spans(script)
    starts = [a for a, _b in spans]
    found: dict[Any, int] = {}
    for s, _e, number in number_spans(script):
        found.setdefault(number.value, bisect.bisect_right(starts, s) - 1)
    return found


def _check_shown_terms(beats: list[Beat], starts: list[int], script: str) -> None:
    """A card that shows a number or a name starts no earlier than its words.

    The words may be in the beat's own `at` ("to 1,200 kilos" for a card of
    "1,200 kilos"): the beat comes in on that phrase, as the number is said.
    A stock phrase is a search, never drawn, so it is not held to this.
    """
    words = check_words(script)
    said = _number_positions(script)
    for k, (beat, start) in enumerate(zip(beats, starts, strict=True)):
        if beat.kind != "card":
            continue
        last = start + len(check_words(beat.at)) - 1
        for number in numbers_in(beat.value):
            if number.value not in said:
                raise VisualPlanError(
                    f"beat {k + 1} shows {number.text!r}, which the script never says"
                )
            if said[number.value] > last:
                raise VisualPlanError(
                    f"beat {k + 1} shows {number.text!r} before the script says it: "
                    f"start that beat on the words that say {number.text!r}"
                )
        for text, key in _shown_terms(beat, script):
            first = next(
                (
                    i
                    for i in range(len(words) - len(key) + 1)
                    if words[i : i + len(key)] == key
                ),
                None,
            )
            if first is None:
                raise VisualPlanError(
                    f"beat {k + 1} shows {text!r}, which the script never says"
                )
            if first > last:
                raise VisualPlanError(
                    f"beat {k + 1} shows {text!r} before the script says it: "
                    f"start that beat on the words that say {text!r}"
                )


def check_model_plan(text: str, script: str) -> list[Beat]:
    """The beats of a model's answer, or the reason they are refused."""
    raw = _parse_answer(text)
    try:
        beats = parse_beats(raw, Path("/"))
        starts = check_beats(beats, script)
    except BeatPlanError as exc:
        raise VisualPlanError(str(exc)) from None
    _check_shown_terms(beats, starts, script)
    return beats


def read_decisions(path: Path) -> dict[str, Any]:
    """The render's decision record; empty when there is none or it is unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_decision(path: Path, name: str, decision: dict[str, Any]) -> None:
    """Store one decision in the record, keeping the others."""
    record = read_decisions(path)
    record[name] = decision
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def stored_plan(path: Path, script_digest: str) -> list[Beat] | None:
    """An accepted plan for this script from the record, or None."""
    decision = read_decisions(path).get(DECISION)
    if not isinstance(decision, dict) or decision.get("script") != script_digest:
        return None
    plan = decision.get("plan")
    if not plan:
        return None
    try:
        return parse_beats(plan, Path("/"))
    except BeatPlanError:
        return None
