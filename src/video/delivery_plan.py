"""A delivery plan: the script in segments, each with a style and events.

Design 0040. The plan adds delivery only: its segments' text is the script,
and its tags exist only in the text sent to the Gemini API speech model
(REQ-CNT-184), never in the script file, the captions or the metadata.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata

from pydantic import BaseModel, Field, ValidationError


class DeliveryEvent(BaseModel):
    """A vocal event placed before a word of its segment, or at its end."""

    tag: str
    before_word: int | None = Field(default=None, ge=0)
    after_last: bool = False


class DeliverySegment(BaseModel):
    """Whole sentences of the script, voiced in one request."""

    text: str
    style: str = ""
    events: list[DeliveryEvent] = Field(default_factory=list)
    gap_after_ms: int = Field(default=0, ge=0, le=5000)


class DeliveryPlan(BaseModel):
    version: int = 1
    segments: list[DeliverySegment] = Field(default_factory=list)


def text_with_tags(segment: DeliverySegment) -> str:
    """The segment's text with its events inserted as inline tags.

    The text's own whitespace is kept, paragraph breaks included.
    """
    before: dict[int, list[str]] = {}
    tail: list[str] = []
    for event in segment.events:
        if event.after_last or event.before_word is None:
            tail.append(event.tag)
        else:
            before.setdefault(event.before_word, []).append(event.tag)
    out: list[str] = []
    index = 0
    for token in re.split(r"(\s+)", segment.text.strip()):
        if not token or token.isspace():
            out.append(token)
            continue
        out.extend(tag + " " for tag in before.get(index, []))
        out.append(token)
        index += 1
    text = "".join(out)
    return " ".join([text, *tail]) if tail else text


PLAN_FILE = "delivery_plan.json"

PLAN_PROMPT = (
    "Below is a short video script, one numbered sentence per line. Plan how "
    "to perform it.{voice} Group consecutive whole sentences into segments, starting "
    "a new segment only where the meaning or mood changes. For each segment "
    "write a short style describing how to read those lines (pace, mood, "
    "energy), never quoting or restating them. Add a vocal event only where a "
    "line earns one (an absurd number, a turn, an aside): at most one per "
    "segment and at most {max_events} in all, most segments none. Events must "
    "be one of: {tags}. Reply with JSON only:\n"
    '{{"segments": [{{"sentences": [1, 2], "style": "...", "event": '
    '{example} or null, "gap_after_ms": 300}}]}}\n'
    "`sentences` lists the sentence numbers in order; every sentence appears "
    "exactly once. `before_word` is the 0-based index of a word in the "
    'segment\'s text; use "after_last": true instead to place the event at the '
    "segment's end. `gap_after_ms` is the silence before the next segment, "
    "0 to 1200.\n\n{sentences}"
)


# Where people produce each sound in speech (REQ-CNT-196, design 0040). A
# rule tied to a tag goes in the prompt only while the tag is allowed
# (REQ-CNT-200), so the prompt never suggests a forbidden sound.
PLACEMENT_RULES: tuple[tuple[str | None, str], ...] = (
    (None, "- Nothing before or inside the first sentence.\n"),
    # The number rule is built from the allowed sounds: see _number_rule.
    (None, ""),
    (
        "<long pause>",
        "- A long pause goes after a turning line or just before the closing "
        "question, never before a punchline.\n",
    ),
    (
        "<laugh>",
        "- At most one laugh, at the end of a phrase right after the speaker's "
        "own ironic remark; at most two laughs and sighs in all.\n",
    ),
    ("<sigh>", "- A sigh only before a resigned or frustrated opinion line.\n"),
    (
        "<breath>",
        "- A breath only between sentences, before a long one; never two in a "
        "row.\n",
    ),
    (None, "- Nothing after the last sentence.\n"),
)


_NUMBER_SOUNDS = ("<laugh>", "<sigh>", "<breath>")


def _number_rule(tags: list[str]) -> str:
    """The number rule, naming only the allowed sounds (REQ-CNT-201)."""
    sounds = [t.strip("<>") for t in _NUMBER_SOUNDS if t in tags]
    rule = "- A short pause may go just before a key number"
    if not sounds:
        return rule + ".\n"
    names = sounds[0] if len(sounds) == 1 else ", ".join(sounds[:-1])
    if len(sounds) > 1:
        names += " or " + sounds[-1]
    return f"{rule}; never a {names} in a sentence that states a number.\n"


def placement_rules_text(tags: list[str]) -> str:
    """The placement rules for the allowed `tags`."""
    lines = [
        line or _number_rule(tags)
        for tag, line in PLACEMENT_RULES
        if tag is None or tag in tags
    ]
    return "Place events the way a speaker would:\n" + "".join(lines)


def example_event(tags: list[str]) -> str:
    """The event in the prompt's JSON example, built from an allowed tag.

    At the segment's end, where the first rule allows it: an example at
    word 0 drew events into the first sentence (REQ-CNT-201).
    """
    if not tags:
        return "null"
    tag = "<short pause>" if "<short pause>" in tags else sorted(tags)[0]
    return json.dumps({"tag": tag, "after_last": True})


def plan_prompt(
    sentences: list[str],
    tags: list[str],
    max_events: int,
    placement_rules: bool = False,
    base_style: str = "",
) -> str:
    """The plan prompt; `base_style` is the narrator's register, which every
    segment style varies within (REQ-CNT-201).
    """
    base_style = base_style.strip()
    if base_style and base_style[-1] not in ".!?":
        base_style += "."
    voice = (
        f" The narrator keeps one voice throughout: {base_style} Each "
        "segment's style varies pace, mood and energy within that voice."
        if base_style
        else ""
    )
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    prompt = PLAN_PROMPT.format(
        sentences=numbered,
        tags=", ".join(sorted(tags)),
        max_events=max_events,
        example=example_event(tags),
        voice=voice,
    )
    if not placement_rules:
        return prompt
    head, _, body = prompt.rpartition("\n\n")
    return f"{head}\n{placement_rules_text(tags)}\n{body}"


def with_base_style(
    segments: list[DeliverySegment], base: str
) -> list[DeliverySegment]:
    """Copies of `segments` with the narrator's `base` style before each
    segment's own style (REQ-CNT-201).
    """
    base = base.strip()
    if not base:
        return segments
    if base[-1] not in ".!?":
        base += "."
    return [
        s.model_copy(update={"style": f"{base} {s.style.strip()}".strip()})
        for s in segments
    ]


def with_style_suffix(
    segments: list[DeliverySegment], suffix: str
) -> list[DeliverySegment]:
    """Copies of `segments` with `suffix` after each style (REQ-CNT-200)."""
    suffix = suffix.strip()
    if not suffix:
        return segments
    return [
        s.model_copy(update={"style": f"{s.style.strip()} {suffix}".strip()})
        for s in segments
    ]


def parse_plan(reply: str, sentences: list[str]) -> DeliveryPlan | None:
    """The plan in a model reply, its segments' text taken from the script's
    own sentences; None when the reply holds no usable plan.
    """
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        segments = []
        for raw in data["segments"]:
            numbers = [int(n) for n in raw["sentences"]]
            if not numbers or any(n < 1 or n > len(sentences) for n in numbers):
                return None
            event = raw.get("event")
            segments.append(
                DeliverySegment(
                    text=" ".join(sentences[n - 1] for n in numbers),
                    style=str(raw.get("style") or ""),
                    events=[DeliveryEvent.model_validate(event)] if event else [],
                    gap_after_ms=int(raw.get("gap_after_ms") or 0),
                )
            )
    except (ValueError, KeyError, TypeError, ValidationError):
        return None
    return DeliveryPlan(segments=segments)


def _norm(text: str) -> str:
    return " ".join(text.split())


_CURLY = str.maketrans("‘’“”", "''\"\"")


def _words(text: str) -> list[str]:
    folded = text.translate(_CURLY)
    return [w.lower().strip(".,!?;:\"'()") for w in folded.split()]


def validate_plan(
    plan: DeliveryPlan,
    script: str,
    sentences: list[str],
    allowed_tags: frozenset[str],
    max_events: int,
    placement_rules: bool = False,
) -> list[str]:
    """Each check the plan fails (REQ-CNT-180, and REQ-CNT-196 with
    `placement_rules`); empty when it passes.
    """
    failures: list[str] = []
    if not plan.segments:
        return ["the plan has no segments"]
    if _norm(" ".join(s.text for s in plan.segments)) != _norm(script):
        failures.append("the joined segment text differs from the script")
    # Word counts at sentence ends; every segment must end on one.
    ends, count = set(), 0
    for sentence in sentences:
        count += len(sentence.split())
        ends.add(count)
    count = 0
    for i, segment in enumerate(plan.segments):
        count += len(segment.text.split())
        if count not in ends:
            failures.append(f"segment {i + 1} ends inside a sentence")
    total = 0
    script_words = _words(script)
    for i, segment in enumerate(plan.segments):
        n_words = len(segment.text.split())
        if len(segment.events) > 1:
            failures.append(f"segment {i + 1} has more than one event")
        total += len(segment.events)
        for event in segment.events:
            if event.tag not in allowed_tags:
                failures.append(f"segment {i + 1} uses {event.tag!r}, not allowed")
            if not event.after_last and (
                event.before_word is None or event.before_word >= n_words
            ):
                failures.append(f"segment {i + 1} has an event outside its words")
        if _quotes_script(segment.style, script, script_words):
            failures.append(f"segment {i + 1}'s style quotes the script")
    if total > max_events:
        failures.append(f"{total} events, more than {max_events}")
    if placement_rules:
        failures += placement_failures(plan, sentences)
    return failures


EXPRESSIVE_TAGS = frozenset({"<laugh>", "<sigh>"})
MAX_EXPRESSIVE = 2
_NUMBER = re.compile(
    r"\d|\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred"
    r"|thousand|million|billion|trillion|percent)\b",
    re.IGNORECASE,
)
# The word check also skips words a transcript may write as digits or that
# are rarely a count ("no one"); a placement check must not reject them.
_NUMBER_SPAN = re.compile(_NUMBER.pattern + r"|\b(one|half|double)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?][\"')\u201d\u2019]*$")


def _sentence_at(words: list[str], index: int) -> str:
    """The sentence holding word `index` of a segment's words."""
    start = index
    while start > 0 and not _SENTENCE_END.search(words[start - 1]):
        start -= 1
    end = index
    while end < len(words) - 1 and not _SENTENCE_END.search(words[end]):
        end += 1
    return " ".join(words[start : end + 1])


def placement_failures(plan: DeliveryPlan, sentences: list[str]) -> list[str]:
    """The placement rules a plan breaks that a check can see (REQ-CNT-196).

    An event before a word belongs to that word's sentence; one after the
    last word, to the segment's last sentence.
    """
    failures: list[str] = []
    hook_words = len(sentences[0].split()) if sentences else 0
    expressive = laughs = 0
    previous_breath = False
    for i, segment in enumerate(plan.segments):
        words = segment.text.split()
        for event in segment.events:
            at = len(words) - 1 if event.after_last else event.before_word or 0
            if not words or at >= len(words):
                continue  # validate_plan reports an event outside its words
            # A pause right after the first sentence is fine; inside it is not.
            if i == 0 and not event.after_last and at < hook_words:
                failures.append("an event before or inside the first sentence")
            if event.tag in EXPRESSIVE_TAGS:
                expressive += 1
                laughs += event.tag == "<laugh>"
                if _NUMBER.search(_sentence_at(words, at)):
                    failures.append(
                        f"segment {i + 1}: {event.tag} in a sentence with a number"
                    )
            breath = event.tag == "<breath>"
            inside = at > 0 and not _SENTENCE_END.search(words[at - 1])
            if breath and not event.after_last and inside:
                failures.append(f"segment {i + 1}: a breath inside a sentence")
            if breath and previous_breath:
                failures.append(f"segment {i + 1}: two breaths in a row")
            previous_breath = breath
        if not segment.events:
            previous_breath = False
    if laughs > 1:
        failures.append(f"{laughs} laughs, more than one")
    if expressive > MAX_EXPRESSIVE:
        failures.append(f"{expressive} laughs and sighs, more than {MAX_EXPRESSIVE}")
    last = plan.segments[-1] if plan.segments else None
    if last and any(e.after_last for e in last.events):
        failures.append("an event after the last sentence")
    return failures


def trim_edge_events(plan: DeliveryPlan, sentences: list[str]) -> int:
    """Drop events a generated plan puts after the last sentence or before or
    inside the first, which the rules forbid; returns how many (REQ-CNT-201).

    Generated plans broke these two rules more than any other, and a
    rejected plan costs a retry or the whole plan; a hand-written plan is
    still checked as written.
    """
    if not plan.segments:
        return 0
    dropped = 0
    hook_words = len(sentences[0].split()) if sentences else 0
    first, last = plan.segments[0], plan.segments[-1]
    kept = [
        e for e in first.events if e.after_last or (e.before_word or 0) >= hook_words
    ]
    dropped += len(first.events) - len(kept)
    first.events = kept
    kept = [e for e in last.events if not e.after_last]
    dropped += len(last.events) - len(kept)
    last.events = kept
    return dropped


def changed_words(expected: str, heard: list[str]) -> list[str]:
    """The script words a transcript of the voice replaced or dropped
    (REQ-CNT-197). Words the voice added (a laugh heard as "ha") don't
    count, nor the number in a span that holds one (the transcript writes
    numerals the script spells out; a word dropped next to it too),
    nor the same letters split differently ("Wi-Fi" heard as "WiFi").
    """
    want = _check_words(expected)
    return [want[i] for i in _changed_at(want, _check_words(" ".join(heard)))]


def _changed_at(want: list[str], got: list[str]) -> list[int]:
    """Positions in `want` that `got` replaced or dropped, by the rules of
    `changed_words`.
    """
    changed: list[int] = []
    matcher = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op not in ("replace", "delete"):
            continue
        span = " ".join(want[a0:a1] + got[b0:b1])
        if _NUMBER_SPAN.search(span):
            changed += _peeled_from_number_span(want, a0, a1, got[b0:b1])
            continue
        # The same letters split differently: "wi fi" heard as "wifi".
        if "".join(want[a0:a1]) == "".join(got[b0:b1]):
            continue
        changed += range(a0, a1)
    return changed


_JOIN_LIMIT = 3


def _numeric(word: str) -> bool:
    """A word a numeral may stand in for, or a numeral ("80s", "1st")."""
    return bool(_NUMBER_SPAN.fullmatch(word) or re.search(r"\d", word))


def _peeled_from_number_span(
    want: list[str], a0: int, a1: int, got: list[str]
) -> list[int]:
    """The changed positions in a span that holds a number (REQ-CNT-197).

    Words are compared pairwise from each end, inwards, until one side is
    numeric, so a slip beside a number, even in the next segment, is found.
    In the middle, the words between numbers are compared run by run when
    both sides have as many runs ("ten and twenty" heard as "10 in 20");
    otherwise the middle is exempt ("a dozen" heard as "12").
    """
    changed, a0, a1, b0, b1 = _peel(want, a0, a1, got, 0, len(got))
    want_runs = _word_runs(want, a0, a1)
    got_runs = _word_runs(got, b0, b1)
    if want_runs and len(want_runs) == len(got_runs):
        for (w0, w1), (g0, g1) in zip(want_runs, got_runs, strict=True):
            changed += _peel(want, w0, w1, got, g0, g1)[0]
    return sorted(changed)


def _word_runs(words: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """The runs of non-numeric words in words[start:end], as index ranges."""
    runs: list[tuple[int, int]] = []
    run_start = None
    for i in range(start, end):
        if _numeric(words[i]):
            if run_start is not None:
                runs.append((run_start, i))
                run_start = None
        elif run_start is None:
            run_start = i
    if run_start is not None:
        runs.append((run_start, end))
    return runs


def _peel(
    want: list[str], a0: int, a1: int, got: list[str], b0: int, b1: int
) -> tuple[list[int], int, int, int, int]:
    """Compare from both ends inwards until a side is numeric or empty; the
    changed positions and what is left of each side.
    """
    changed: list[int] = []
    for from_end in (True, False):
        while a0 < a1 and b0 < b1:
            w = want[a1 - 1] if from_end else want[a0]
            g = got[b1 - 1] if from_end else got[b0]
            if _numeric(w) or _numeric(g):
                break
            taken = _joined_match(want, a0, a1, got, b0, b1, from_end)
            if taken is None:
                changed.append(a1 - 1 if from_end else a0)
                taken = (1, 1)
            if from_end:
                a1, b1 = a1 - taken[0], b1 - taken[1]
            else:
                a0, b0 = a0 + taken[0], b0 + taken[1]
    return changed, a0, a1, b0, b1


def _joined_match(
    want: list[str],
    a0: int,
    a1: int,
    got: list[str],
    b0: int,
    b1: int,
    from_end: bool,
) -> tuple[int, int] | None:
    """How many words of each side match at this end when the same letters
    are split differently ("wi fi" heard as "wifi"), or None.
    """
    for n_want in range(1, min(_JOIN_LIMIT, a1 - a0) + 1):
        for n_got in range(1, min(_JOIN_LIMIT, b1 - b0) + 1):
            if n_want > 1 and n_got > 1:
                continue
            w = want[a1 - n_want : a1] if from_end else want[a0 : a0 + n_want]
            g = got[b1 - n_got : b1] if from_end else got[b0 : b0 + n_got]
            if any(_numeric(x) for x in w + g):
                continue
            if "".join(w) == "".join(g):
                return n_want, n_got
    return None


_CHECK_WORD = re.compile(r"[a-z0-9]+")


def _check_words(text: str) -> list[str]:
    """Words for the word check: split at hyphens, accents folded to ASCII
    ("Café" is "cafe"), letters and digits only ("U.S." is "us", "shop's"
    is "shops", which sound the same), empty tokens dropped.
    """
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    folded = ascii_text.lower().replace("-", " ")
    words = ("".join(_CHECK_WORD.findall(w)) for w in folded.split())
    return [w for w in words if w]


def segment_changes(
    segments: list[DeliverySegment],
    durations_sec: list[float],
    words: list[dict[str, object]],
) -> dict[int, list[str]]:
    """Per segment index, the words its voicing changed (REQ-CNT-197).

    `words` are transcript words with `word`, `start_time` and `end_time`
    in the joined audio. The whole take is aligned with the whole script
    once, and each changed script word goes to the segment that holds it:
    a word spoken early or late falls in a neighbour's time span, so
    splitting the transcript by segment time counted it lost.
    `durations_sec` only confirms the take has one length per segment.
    """
    # No words means no transcript (Whisper failed), not a silent take.
    if len(durations_sec) != len(segments) or not words:
        return {}
    timed: list[tuple[float, str]] = []
    for w in words:
        try:
            start = float(w["start_time"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            continue
        timed.append((start, str(w.get("word", ""))))
    timed.sort(key=lambda t: t[0])
    want: list[str] = []
    owner: list[int] = []
    for i, segment in enumerate(segments):
        seg_words = _check_words(segment.text)
        want += seg_words
        owner += [i] * len(seg_words)
    got = _check_words(" ".join(word for _, word in timed))
    changes: dict[int, list[str]] = {}
    for k in _changed_at(want, got):
        changes.setdefault(owner[k], []).append(want[k])
    return changes


QUOTE_RUN = 6
_DOUBLE_QUOTED = re.compile('["\u201c]([^"\u201c\u201d]+)["\u201d]')


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _single_quoted(style: str) -> list[str]:
    """The single-quoted spans of a style, straight or curly, paired by
    position: a quote not preceded by a word character opens, one not
    followed by a word character closes (closing wins), and each closing
    quote takes the latest unmatched opening. An apostrophe inside a word
    ("it's") is neither, so a stray "'90s" before a real quote doesn't
    swallow it; a stray opening and a later stray closing ("'90s ...
    brands'") still pair, as a pattern would.
    """
    spans: list[str] = []
    openings: list[int] = []
    for i, ch in enumerate(style):
        if ch not in "'\u2018\u2019":
            continue
        after = style[i + 1] if i + 1 < len(style) else " "
        before = style[i - 1] if i else " "
        if ch in "'\u2019" and not _is_word_char(after) and openings:
            start = openings.pop()
            if i > start + 1:
                spans.append(style[start + 1 : i])
        elif ch in "'\u2018" and not _is_word_char(before):
            openings.append(i)
    return spans


def _has_run(words: list[str], script_words: list[str], size: int) -> bool:
    """Whether `words` holds `size` consecutive words of the script."""
    if size < 1 or len(words) < size:
        return False
    runs = {
        tuple(script_words[i : i + size]) for i in range(len(script_words) - size + 1)
    }
    return any(tuple(words[i : i + size]) in runs for i in range(len(words) - size + 1))


def _quotes_script(style: str, script: str, script_words: list[str]) -> bool:
    """Whether a style quotes the script: a quoted span (double quotes, or
    straight or curly single quotes not inside a word, nested ones included)
    that is a run of its words, or
    `QUOTE_RUN` of its words in a row.
    """
    # Searched separately, so a single-quoted phrase inside a double-quoted
    # span is tested on its own.
    spans = _DOUBLE_QUOTED.findall(style) + _single_quoted(style)
    for span in spans:
        span_words = [w for w in _words(span) if w]
        if _has_run(span_words, script_words, len(span_words)):
            return True
    return _has_run(_words(style), script_words, QUOTE_RUN)
