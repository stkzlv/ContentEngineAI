"""Text repairs for a Whisper transcript, before either caption engine reads it.

Whisper writes what it hears in its own conventions, and these put a wrong
caption on screen (REQ-VID-170, REQ-VID-204):

- a currency amount with the unit twice: a spoken "two hundred fifty
  billion dollars" arrives as ``$250 billion dollars``;
- a percent sign as its own word: ``20`` + ``%`` burns as ``20 %``;
- a question mark on a label the script ends with a colon: ``Result:`` read
  with rising pitch arrives as ``Result?``;
- two spoken numbers merged into one numeral: "300 in 2021" arrives as
  ``321``, a figure the script never says (REQ-VID-204).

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

    Only a "?" is touched, and only on a word the alignment matched: the
    script is the authority for a label's colon, not for every comma Whisper
    placed differently.
    """
    tokens = _script_tokens(script)
    heard = [(i, _key(str(w.get("word", "")))) for i, w in enumerate(words)]
    heard = [(i, key) for i, key in heard if key]
    matcher = SequenceMatcher(
        None, [key for _, key in heard], [_key(t) for t in tokens], autojunk=False
    )
    restored = 0
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            word = words[heard[block.a + offset][0]]
            text = str(word.get("word", ""))
            token = tokens[block.b + offset]
            closing = token[len(token.rstrip(_TRAILING + _CLOSERS)) :]
            mark = re.search(r"[.,;:!?]+", closing)
            if _tail(text) == "?" and mark and "?" not in closing:
                word["word"] = text.rstrip()[:-1] + mark.group()
                restored += 1
    return restored


# The most words either side of a number repair may span: a merge takes two
# or three spoken words, and a longer span is a different sentence.
_MAX_NUMBER_SPAN = 4


def _number_values(text: str) -> list[Any]:
    from src.video.topic_sources import numbers_in

    return [n.value for n in numbers_in(text)]


def _restore_numbers(segments: list[dict[str, Any]], script: str) -> int:
    """Caption the script's words where the transcript changed its numbers.

    The heard words are aligned with the script's; where a short heard span
    and the script's span both hold numbers, and the values differ, the heard
    words are replaced by the script's, sharing the heard span's time evenly.
    Only spans with numbers on both sides are touched: the script is the
    authority for a figure, not for every word Whisper heard differently.
    """
    tokens = _script_tokens(script)
    places = [
        (si, wi)
        for si, segment in enumerate(segments)
        for wi, word in enumerate(segment.get("words") or [])
        if _key(str(word.get("word", "")))
    ]
    heard = [_key(str(segments[si]["words"][wi].get("word", ""))) for si, wi in places]
    matcher = SequenceMatcher(None, heard, [_key(t) for t in tokens], autojunk=False)
    edits: list[tuple[int, int, list[str]]] = []
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op != "replace" or a1 - a0 > _MAX_NUMBER_SPAN or b1 - b0 > _MAX_NUMBER_SPAN:
            continue
        # One segment only: a span across a segment break moves a caption.
        if len({places[k][0] for k in range(a0, a1)}) != 1:
            continue
        said = " ".join(
            str(segments[places[k][0]]["words"][places[k][1]].get("word", ""))
            for k in range(a0, a1)
        )
        wanted = tokens[b0:b1]
        got, want = _number_values(said), _number_values(" ".join(wanted))
        if got and want and got != want:
            edits.append((a0, a1, wanted))
            # One line per repair: the script wins over the ear, so a voice
            # that really said another number is captioned with the script's,
            # and this line is how that is found.
            logger.info(
                "Caption number from the script at %.2fs: heard %r, shown %r",
                float(segments[places[a0][0]]["words"][places[a0][1]].get("start", 0)),
                said.strip(),
                " ".join(wanted),
            )
    for a0, a1, wanted in reversed(edits):
        si, first = places[a0]
        last = places[a1 - 1][1]
        words = segments[si]["words"]
        start = float(words[first].get("start", 0.0))
        end = float(words[last].get("end", start))
        step = (end - start) / len(wanted)
        new = []
        for n, token in enumerate(wanted):
            word = dict(words[first])
            word["word"] = f" {token}"
            word["start"] = round(start + n * step, 3)
            word["end"] = round(start + (n + 1) * step, 3)
            new.append(word)
        words[first : last + 1] = new
        segment = segments[si]
        if isinstance(segment.get("text"), str):
            segment["text"] = "".join(str(w.get("word", "")) for w in words)
    return len(edits)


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

    colons = numbers = 0
    if script:
        numbers = _restore_numbers(out["segments"], script)
        flat = [w for s in out["segments"] for w in (s.get("words") or [])]
        colons = _restore_colons(flat, script)

    if percents or units or colons or numbers:
        logger.info(
            "Caption transcript repaired: %d percent sign(s) joined, "
            "%d doubled currency unit(s) dropped, %d question mark(s) "
            "restored from the script, %d number(s) restored from the script",
            percents,
            units,
            colons,
            numbers,
        )
    return out
