"""Text repairs for a Whisper transcript, before either caption engine reads it.

Whisper writes what it hears in its own conventions, and three of them put a
wrong caption on screen (REQ-VID-170):

- a currency amount with the unit twice: a spoken "two hundred fifty
  billion dollars" arrives as ``$250 billion dollars``;
- a percent sign as its own word: ``20`` + ``%`` burns as ``20 %``;
- a question mark on a label the script ends with a colon: ``Result:`` read
  with rising pitch arrives as ``Result?``.

The repairs run on the nested dict, like the continuation join, so the flat
list extracted from it and the transcript pycaps reads agree.
"""

from __future__ import annotations

import copy
import logging
import re
from difflib import SequenceMatcher
from typing import Any

logger = logging.getLogger(__name__)

_AMOUNT = re.compile(r"^[$€£]\d[\d,.]*[kKmMbB]?$")
_MAGNITUDES = frozenset({"hundred", "thousand", "million", "billion", "trillion"})
_UNITS = {
    "$": frozenset({"dollar", "dollars", "bucks"}),
    "€": frozenset({"euro", "euros"}),
    "£": frozenset({"pound", "pounds"}),
}
_TRAILING = ".,;:!?"
_CLOSERS = "\"')]}*_\u201d\u2019"


def _core(word: str) -> str:
    """The word without its spacing and trailing punctuation."""
    return word.strip().rstrip(_TRAILING)


def _tail(word: str) -> str:
    """The trailing punctuation of a word."""
    stripped = word.strip()
    return stripped[len(stripped.rstrip(_TRAILING)) :]


def _join_percents(words: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Fold a lone percent sign into the number before it."""
    out: list[dict[str, Any]] = []
    joined = 0
    for word in words:
        text = str(word.get("word", ""))
        previous = out[-1] if out else None
        if (
            previous is not None
            and _core(text) == "%"
            and _core(str(previous.get("word", "")))[-1:].isdigit()
            and not _tail(str(previous.get("word", "")))
        ):
            previous["word"] = str(previous["word"]).rstrip() + text.strip()
            previous["end"] = word.get("end", previous.get("end"))
            joined += 1
            continue
        out.append(dict(word))
    return out, joined


def _drop_doubled_units(
    words: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Drop a spoken currency unit after an amount that carries its sign."""
    out: list[dict[str, Any]] = []
    dropped = 0
    amount_sign: str | None = None
    for word in words:
        text = str(word.get("word", ""))
        core = _core(text)
        if amount_sign and core.lower() in _UNITS[amount_sign] and out:
            previous = out[-1]
            previous["word"] = str(previous["word"]).rstrip() + _tail(text)
            previous["end"] = word.get("end", previous.get("end"))
            dropped += 1
            amount_sign = None
            continue
        out.append(dict(word))
        if _AMOUNT.match(core) and not _tail(text):
            amount_sign = core[0]
        elif not (amount_sign and core.lower() in _MAGNITUDES and not _tail(text)):
            amount_sign = None
    return out, dropped


def _script_tokens(script: str) -> list[str]:
    return [token for token in script.split() if _key(token)]


def _key(word: str) -> str:
    """What two spellings of one word share: letters and digits, lowercased."""
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _restore_colons(words: list[dict[str, Any]], script: str) -> int:
    """Give a word its script punctuation where Whisper heard a question.

    Only a "?" is touched, and only on a word matched together with a
    neighbour: the script is the authority for a label's colon, not for every
    comma Whisper placed differently, and a lone match can be a coincidence.
    """
    tokens = _script_tokens(script)
    heard = [(i, _key(str(w.get("word", "")))) for i, w in enumerate(words)]
    heard = [(i, key) for i, key in heard if key]
    matcher = SequenceMatcher(
        None, [key for _, key in heard], [_key(t) for t in tokens], autojunk=False
    )
    restored = 0
    for block in matcher.get_matching_blocks():
        if block.size == 1 and len(tokens) > 1:
            continue
        for offset in range(block.size):
            word = words[heard[block.a + offset][0]]
            text = str(word.get("word", ""))
            script_tail = _tail(tokens[block.b + offset].rstrip(_CLOSERS))
            if _tail(text) == "?" and script_tail and "?" not in script_tail:
                word["word"] = text.rstrip()[:-1] + script_tail
                restored += 1
    return restored


def repair_result(result: dict[str, Any], script: str | None = None) -> dict[str, Any]:
    """Return a repaired copy of a Whisper result dict; the input is not mutated."""
    if not result.get("segments"):
        return result
    out = copy.deepcopy(result)
    percents = units = 0
    for segment in out["segments"]:
        words = segment.get("words")
        if not words:
            continue
        words, joined = _join_percents(words)
        words, dropped = _drop_doubled_units(words)
        segment["words"] = words
        percents += joined
        units += dropped

    colons = 0
    if script:
        flat = [w for s in out["segments"] for w in (s.get("words") or [])]
        colons = _restore_colons(flat, script)

    if percents or units or colons:
        logger.info(
            "Caption transcript repaired: %d percent sign(s) joined, "
            "%d doubled currency unit(s) dropped, %d question mark(s) "
            "restored from the script",
            percents,
            units,
            colons,
        )
    return out
