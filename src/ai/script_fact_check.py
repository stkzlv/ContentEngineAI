"""Check a tutorial script's falsifiable claims, and repair only what is wrong.

A shipped render told viewers to open Windows System Information, go to
Components then Power, and read the USB controllers. No such node exists.
Measured on 17 topic scripts (#380): 83 falsifiable claims, 16 flagged, 14 of
the 16 correct on hand review, four distinct invented methods.

The prompt fix in 0.103.1 removed the demand that produced most of them. What
it cannot reach is a value that is simply wrong: "go to Devices, then Power &
battery" names its platform, satisfies every prompt rule, and is still the
wrong page. Only a grounded lookup catches that.

**Nothing here can lose a render.** That is the same rule the stock judge
follows, and it is enforced by the type rather than by discipline:
`FactCheckOutcome.script` is not optional, so "the checker ate the script" is
unrepresentable. A dead API, an unparseable answer, a missing key, a revision
that fails validation -- every one of them ships the original.

Two calls of two different kinds. The check is grounded and builds its own
client, because `call_llm` carries no tools and should not grow them for this.
The revision is *not* grounded: the research already happened, rewriting a
sentence is not a search problem, and holding it to one grounded query per
script is what holds the bill down.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.ai.llm_settings import ScriptFactCheckConfig

from src.utils.script_sanitizer import split_sentences

logger = logging.getLogger(__name__)

_CLAIM_BLOCK = re.compile(
    r"CLAIM:\s*(?P<claim>.+?)\s*"
    r"(?:RULING:\s*(?P<ruling>.+?)\s*)?"
    r"REASON:\s*(?P<reason>.+?)\s*"
    # The FIX runs to the next separator, the next claim, a repeated verdict
    # header, or the end. The verdict alternative is not decoration: a real
    # answer repeated its whole block set with the second `VERDICT: FLAGGED`
    # running on from the previous `FIX:` with no newline, so without it the
    # first copy's fix absorbed the header and that contaminated string was
    # handed to the reviser as the correct fact. Anchored on the header's own
    # grammar rather than on the bare word, and on the whole of it: the word,
    # a verdict value, and then the end of the line. Matching less than that
    # truncates a correction that merely quotes one -- "the scanner writes
    # verdict: flagged into the log" ends at "writes", and the fragment goes
    # to the reviser as the fact, which is the defect the anchor exists to
    # stop, reached from the other side. Every run-on header observed ends
    # its line, so requiring it costs nothing.
    r"FIX:\s*(?P<fix>.+?)\s*(?=(?:\n\s*-{3,})|(?:\n\s*CLAIM:)"
    r"|(?:\s*VERDICT:[ \t]*(?:FLAGGED|OK)[ \t]*(?:\n|\Z))|\Z)",
    re.S | re.I,
)

# A ruling of "correct" arriving in the shape of a fix. Measured live, twice:
# asked for wrong claims only, the checker listed a sentence, explained in
# REASON that it was right, and wrote `FIX: Correct.` and then `FIX: This
# claim is correct.` -- which the reviser reads as an instruction to rewrite a
# good sentence, spending one of the `max_flags_to_revise` slots on it and
# pushing the whole revision past the drift guard, so the genuinely wrong
# sentences ship unrepaired. The prompt forbids it in two places; a prompt
# rule is not a guard, which is why the per-claim RULING line exists and why
# this second net does too.
_AFFIRMATIONS = frozenset(
    {"correct", "accurate", "true", "right", "fine", "none", "na", "change"}
)
_FILLER = frozenset(
    {
        "this",
        "that",
        "the",
        "claim",
        "statement",
        "sentence",
        "is",
        "was",
        "are",
        "were",
        "it",
        "as",
        "written",
        "a",
        "an",
        "and",
        "no",
        "not",
        "needed",
        "required",
        "fix",
        "already",
    }
)


def _is_not_a_fix(fix: str) -> bool:
    """Whether a FIX is a ruling of "correct" wearing a fix's clothes.

    Filler is stripped before the test because the shape varies: "Correct.",
    "This claim is correct.", "The statement as written is accurate." all say
    the same nothing, and matching on the first word alone caught only the
    first of them.
    """
    words = [w for w in _normalise(fix).split() if w not in _FILLER]
    return not words or (len(words) <= 2 and set(words) <= _AFFIRMATIONS)


# The sources checker's marks (REQ-CNT-205). The grounded and listing arms
# list only claims they rule wrong, carried as `WRONG`.
SUPPORTED, OVERSTATED, UNSUPPORTED = "supported", "overstated", "unsupported"
GRADES = (SUPPORTED, OVERSTATED, UNSUPPORTED)
WRONG = "wrong"


@dataclass(frozen=True)
class FactCheckClaim:
    """One claim the checker ruled on, with its correction.

    `grade` is `WRONG` from the grounded and listing arms, one of `GRADES`
    from the sources arm, which also names the `source` it used.
    """

    claim: str
    reason: str
    fix: str
    grade: str = WRONG
    source: str = ""


def stops_a_supplied_script(grade: str) -> bool:
    """Whether a claim of this grade stops a supplied script under `stop`.

    An overstated claim is reported with its cautious wording and voiced; an
    unsupported one, or one a search ruled wrong, stops (REQ-CNT-203).
    """
    return grade != OVERSTATED


@dataclass(frozen=True)
class FactCheckResult:
    """What the checker said, or why it said nothing.

    `ran` is False when the checker could not be reached at all. An answer that
    arrived but could not be parsed is `ran=True` with no flags and an `error`,
    because the script was checked and nothing actionable came back -- the
    caller treats both as "ship it".
    """

    ran: bool
    flagged: list[FactCheckClaim] = field(default_factory=list)
    # Every claim the sources arm graded, supported ones included.
    graded: list[FactCheckClaim] = field(default_factory=list)
    raw: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class FactCheckOutcome:
    """The script to ship, and what happened on the way to it.

    `script` is never None and never empty. The whole safety property of this
    module is that the caller cannot end up holding nothing.
    """

    script: str
    record: dict[str, Any]


_REMOVAL_VERBS = frozenset({"remove", "delete", "drop", "omit", "cut"})
# A removal fix points at the script ("remove the battery claim", "remove
# this"). A fix that only starts with the verb is usually a corrected step:
# "Delete the cached files in Settings" is an instruction, not a removal.
_REMOVAL_POINTERS = frozenset(
    "reference references mention mentions claim claims sentence statement "
    "line phrase detail details figure figures part".split()
)
_BARE_POINTERS = frozenset({"this", "that", "it"})
_BARE_TAILS = frozenset({"entirely", "completely", "altogether"})
# Words that are never a claim's subject, even when the claim uses them.
_FILLER_WORDS = frozenset(
    "that this these those with from about entire entirely part into than "
    "they them their there".split()
)
# A fix that answers a claimed limit with a universal ("works regardless of
# how many emails you have") is as unsupported as the limit it denies: nothing
# documents either. The claim is removed instead of replaced.
_DENIAL_MARKERS = (
    "regardless of",
    "no matter how",
    "no matter what",
    "any number of",
    "unlimited",
    "no limit",
)
# A claimed limit: the word itself, or a number after a bound. A bare number
# is not one: "iPhone 15" and "20W" are in half the steps of a phone tutorial.
_LIMIT = re.compile(
    r"\blimit(?:s|ed)?\b"
    r"|\b(?:up to|at most|more than|over|fewer than|less than|maximum of)"
    r"\s+\$?\d",
    re.I,
)
# A fix's own voice, which a narrator never uses: it points at the wrong item
# ("instead of Optimized Battery Charging") or at where a setting sits.
_FIX_VOICE = (
    "instead of",
    "is located under",
    "is located in",
    "can be found under",
    "is found under",
)
# Sentence openers that lean on the sentence before them.
_ANAPHORA = frozenset("that this these those it its they so which then also".split())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def is_removal(fix: str) -> bool:
    """Whether a fix asks to remove the claim rather than correct it."""
    words = _words(fix)
    if not words or words[0] not in _REMOVAL_VERBS:
        return False
    if (
        len(words) >= 2
        and words[1] in _BARE_POINTERS
        and all(w in _BARE_TAILS for w in words[2:])
    ):
        return True
    return any(w in _REMOVAL_POINTERS for w in words[1:6])


def is_denial(fix: str) -> bool:
    """Whether a fix's text carries a universal ("regardless of", "no limit")."""
    text = f" {_normalise(fix)} "
    return any(f" {marker} " in text for marker in _DENIAL_MARKERS)


def states_a_limit(claim: str) -> bool:
    """Whether a claim states a limit ("a limit on bulk actions", "up to 50")."""
    return bool(_LIMIT.search(claim))


# A removal fix that names none of the claim's words, so the guard against
# restating a removed subject does not refuse another flag's repair.
DENIAL_REMOVAL = "Remove the claim."


def as_removal(claim: FactCheckClaim) -> FactCheckClaim:
    """A claimed limit answered with a universal, as a removal of the claim.

    Only for a claim that states a limit: a corrected step whose fix happens
    to say "no matter what charger you use" is a repair, not a denial.
    """
    if not (is_denial(claim.fix) and states_a_limit(claim.claim)):
        return claim
    return replace(claim, fix=DENIAL_REMOVAL)


def removal_terms(claim: FactCheckClaim) -> set[str] | None:
    """The claim's own words a removal fix names, else None.

    "Remove the reference to a steel clamp-style mount" on the claim "steel
    beats plastic for any clamp-style mount" names steel, clamp, style and
    mount; the fix's own filler ("the listing does not say") is not the
    claim's subject.
    """
    if not is_removal(claim.fix):
        return None
    claim_words = {w for w in _words(claim.claim) if len(w) >= 4}
    return (
        {w for w in _words(claim.fix) if w in claim_words}
        - _REMOVAL_POINTERS
        - _FILLER_WORDS
    )


def remove_flagged(original: str, flagged: list[FactCheckClaim]) -> str | None:
    """The script without the flagged sentences, when every fix is a removal.

    A rewrite of a sentence the checker said to remove invented a new detail
    in its place ("The mount is a simple clip" for a watch), so a removal is
    carried out here, with no model in the loop. None, leaving it to the
    reviser, when any fix is not a removal, when the sentences to delete are
    not exactly the claim (an unflagged sentence repeating the claim's words
    would go with it), or when the sentence after a deleted one leans on it
    ("That's why...").
    """
    if not flagged or not all(is_removal(c.fix) for c in flagged):
        return None
    old = sentences(original)
    drop: set[int] = set()
    for claim in flagged:
        target = _normalise(claim.claim)
        exact = [i for i, s in enumerate(old) if _normalise(s) == target]
        covered = [i for i, s in enumerate(old) if _covers(claim.claim, s)]
        if len(exact) == 1:
            drop.add(exact[0])
        elif (
            covered
            and covered == list(range(covered[0], covered[-1] + 1))
            and _normalise(" ".join(old[i] for i in covered)) == target
        ):
            # A claim the splitter cut in two: the run is exactly the claim.
            drop.update(covered)
        else:
            return None
    for i in drop:
        follower = i + 1
        if follower < len(old) and follower not in drop:
            first = _words(old[follower])[:1]
            if first and first[0] in _ANAPHORA:
                return None
    return " ".join(s for i, s in enumerate(old) if i not in drop)


def _normalise(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]+", "", text.lower()).split())


def sentences(text: str) -> list[str]:
    """The shared splitter, named here for this module's readers.

    It has to be the one `validate_script_completeness` uses, or a repair
    confined correctly here is refused there for not ending on a CTA.
    """
    return split_sentences(text)


def _ruling_is_wrong(ruling: str | None) -> bool:
    """Whether a per-claim ruling says the claim is wrong."""
    if ruling is None:
        return True
    return "wrong" in ruling.strip().lower()


# How many split sentences one flagged claim may cover. The prompt asks for
# one; the allowance absorbs the residual mismatch between the checker's copy
# and how the text splits. Beyond that the claim is quoting the script rather
# than naming a sentence in it, and the survivor floor below is the backstop
# for a quote wide enough to still get through.
#
# Three, not two, because the splitter over-splits at every mid-sentence
# terminator followed by a lowercase word, and one spoken sentence can carry
# two of them: `Check the 5 p.m. reading, and then... nothing happens.` is
# three fragments. At two, the checker quoting that sentence exactly as the
# prompt demands lost the whole call's repairs to a reason that blamed it for
# quoting too much.
_MAX_SPAN_PER_CLAIM = 3


def _covers(claim: str, sentence: str) -> bool:
    """Whether a flagged claim and a split sentence are the same material.

    Not equality. `sentences()` deliberately over-splits: it breaks at a
    mid-sentence ellipsis or abbreviation followed by a word, because the
    alternative -- demanding a capital -- merges two real sentences before
    `iPhone` or `iOS`, and an under-split has no recovery while an over-split
    has this one. The checker meanwhile copies the whole sentence, as the
    prompt demands. Equality then matched neither
    fragment, nothing was marked touchable, and a revision that changed only
    the flagged sentence was refused for altering sentences it was not asked
    to: the repair thrown away and the wrong claim published, with the record
    blaming the reviser for it.

    Containment either way covers both that case and a checker that quoted
    only part of a sentence. Padded, so the match is on whole words and a
    short sentence cannot match mid-word inside an unrelated claim.
    """
    a, b = _normalise(claim), _normalise(sentence)
    if not a or not b:
        return False
    return f" {b} " in f" {a} " or f" {a} " in f" {b} "


def _dedupe_claims(claims: list[FactCheckClaim]) -> list[FactCheckClaim]:
    """One entry per (sentence, correction) pair, keeping the first.

    Observed on a real topic render: the checker returned four claims that
    were two, each listed twice, so `max_flags_to_revise` spent one of its
    three slots on a sentence already named. The repair was still good there,
    but on a script with three genuinely wrong claims a duplicate pushes a
    real one out of the window silently.

    Keyed on the claim *and* its fix, both normalised. The claim alone reads
    as the obvious key -- it is what the containment guard matches on -- but
    the prompt asks for one block per claim, and the checker does decompose a
    sentence into independent parts: the one real answer available rules a
    single sentence in three, on dust, indexing and paste. Two blocks naming
    that sentence with different corrections are two errors in it, and keying
    on the claim alone would drop the second fix before the reviser saw it.
    Adding the fix costs nothing on the case this exists for, where the
    repeated blocks are identical.

    The normalisation is the guard's own, so two spellings differing only in
    case or punctuation collapse. The *relation* is not shared: the guard
    matches by containment either way, this by equality, so a partial quote
    of the same sentence is not collapsed and still takes a slot. Narrower is
    the safe direction -- it never merges what the guard treats as distinct.

    Runs after the discard filters, not before: a first copy that the
    filters drop would otherwise take the key and shadow a genuine later
    correction, so the sentence would ship unrepaired with "nothing flagged"
    recorded. The filter that can actually do this is the `c.claim`
    truthiness check, because the key normalises the claim and the check
    reads it raw -- an empty claim and one that normalises to empty share a
    key, and only the second survives. `_is_not_a_fix` cannot, being a pure
    function of the normalised fix, which is half the key: equal keys always
    get the same answer from it. Nor can the verdict check on the JSON path,
    which sits inside the comprehension that builds the list and so is not
    reorderable against this at all.
    """
    seen: set[tuple[str, str]] = set()
    unique: list[FactCheckClaim] = []
    for claim in claims:
        key = (_normalise(claim.claim), _normalise(claim.fix))
        if key in seen:
            continue
        seen.add(key)
        unique.append(claim)
    return unique


def parse_check_answer(text: str | None) -> FactCheckResult:
    """Read the checker's answer, in either shape it may arrive in.

    JSON first, then the labelled-line format the prompt asks for. The labels
    exist because grounding and a response schema cannot combine on the 2.5
    tier -- verified, the API returns 400 `Tool use with a response mime type:
    'application/json' is unsupported` -- so the answer is free text and the
    parser has to be the guarantee. Trying JSON first means a later move to a
    tier that supports both is a config edit rather than a code change.

    An answer that parses to nothing actionable is not an error worth failing
    on: the script ships as it would have anyway.
    """
    if not text or not text.strip():
        return FactCheckResult(ran=True, raw=text, error="empty answer")

    body = text.strip().strip("`").removeprefix("json").strip()
    try:
        loaded = json.loads(body)
    except (ValueError, TypeError):
        loaded = None
    if isinstance(loaded, dict):
        claims = [
            FactCheckClaim(
                claim=str(c.get("claim", "")).strip(),
                reason=str(c.get("reason", "")).strip(),
                fix=str(c.get("fix", "")).strip(),
            )
            for c in loaded.get("claims", [])
            if isinstance(c, dict) and str(c.get("verdict", "wrong")).lower() == "wrong"
        ]
        return FactCheckResult(
            ran=True,
            flagged=_dedupe_claims(
                [c for c in claims if c.claim and not _is_not_a_fix(c.fix)]
            ),
            raw=text,
        )

    flagged = [
        FactCheckClaim(
            claim=m.group("claim").strip().strip('"'),
            reason=m.group("reason").strip(),
            fix=m.group("fix").strip(),
        )
        for m in _CLAIM_BLOCK.finditer(body)
        # The per-claim ruling is what makes "list only what you rule wrong"
        # enforceable rather than requested. Absent, the block is kept: it was
        # listed under a FLAGGED verdict, and dropping it would lose a real
        # flag to a formatting slip.
        if _ruling_is_wrong(m.group("ruling"))
    ]
    # A block missing its FIX is dropped rather than half-used: the revision
    # prompt is built from the fix, and a claim without one asks the model to
    # invent the correction, which is the failure this module exists to catch.
    # A fix that only says the claim was right is dropped for the same reason.
    flagged = _dedupe_claims(
        [c for c in flagged if c.claim and not _is_not_a_fix(c.fix)]
    )
    if not flagged and "VERDICT" not in body.upper():
        return FactCheckResult(ran=True, raw=text, error="unparsed")
    return FactCheckResult(ran=True, flagged=flagged, raw=text)


def accept_revision(
    original: str,
    revised: str | None,
    flagged: list[FactCheckClaim],
    *,
    cta_options: list[str],
    min_chars: int,
    min_words: int,
    max_length_drift: float,
    claim_patterns: list[re.Pattern[str]] | None = None,
) -> tuple[str | None, str]:
    """Whether a revision is safe to ship, and why not when it is not.

    Pure, so every guard is testable without a network. Returns the accepted
    script or None with a reason; the caller ships the original on None.

    The containment guard is the important one. Measured precision is 14 in 16,
    so roughly one flag in eight is wrong, and without containment a bad
    correction could rewrite a script that was fine. With it, a false positive
    can damage the sentences it named and the one following each, and nothing
    beyond that.
    """
    from src.ai.script_generator import validate_script_completeness
    from src.utils.script_sanitizer import sanitize_script

    # First, because this judges the checker's answer rather than the
    # revision, so it must be the reason recorded when it is the cause. A
    # claim quoting more of the script than one sentence turns containment
    # off: every sentence it spans becomes rewritable, and a claim quoting the
    # whole script leaves nothing protected. The prompt asks for one sentence,
    # and `_covers` exists only to absorb a residual mismatch between that
    # sentence and how the text splits, so a span this wide means the answer
    # is unusable rather than that the whole script was flagged. Refusing
    # loses one repair; accepting hands a one-in-eight false positive the run
    # of the script.
    old_sentences = sentences(original)
    spans = [
        [i for i, s in enumerate(old_sentences) if _covers(c.claim, s)] for c in flagged
    ]
    for spanned in spans:
        if len(spanned) > _MAX_SPAN_PER_CLAIM:
            return (
                None,
                f"a flagged claim spans {len(spanned)} sentences of the script",
            )

    if revised is None or not revised.strip():
        return None, "the reviser returned nothing"

    # Sanitised first, because the sanitised form is what ships; validating the
    # raw form would check text nobody sees.
    candidate = sanitize_script(revised)
    if not candidate.strip():
        return None, "the revision was empty after sanitising"
    if _normalise(candidate) == _normalise(original):
        return None, "the revision changed nothing"

    ok, reason = validate_script_completeness(
        candidate, min_chars, min_words, cta_options
    )
    if not ok:
        return None, f"the revision failed validation: {reason}"

    original_words = len(original.split())
    if original_words:
        drift = abs(len(candidate.split()) - original_words) / original_words
        if drift > max_length_drift:
            return None, f"the revision changed length by {drift:.0%}"

    # Containment: a sentence the checker did not name, and which does not
    # immediately follow one it named, must come back unchanged. The successor
    # is allowed because a fix often has to carry into the step that referenced
    # the wrong thing.
    new_sentences = sentences(candidate)
    touchable: set[int] = set()
    for spanned in spans:
        touchable.update(spanned)
        # One successor for the claim, not one per sentence it spans.
        if spanned:
            touchable.add(spanned[-1] + 1)
    kept_old = [(i, s) for i, s in enumerate(old_sentences) if i not in touchable]
    new_norm = [_normalise(s) for s in new_sentences]

    # The per-claim bound is not an aggregate one: a few claims naming
    # alternate sentences, each within its own span, between them make every
    # sentence of a short script touchable -- and then the checks below have
    # nothing left to compare and a wholly fabricated rewrite is accepted.
    #
    # Measured on what came back, not on what the claims permitted. Counting
    # permission refused a correct repair of the first three sentences of
    # five, because the fourth was touchable merely for following a flagged
    # one and the fifth was the CTA, and the recorded reason then said the
    # claims covered the script when they covered three of five. That is also
    # why this sits here rather than beside the span check it otherwise
    # belongs with: survival cannot be read before the revision is split.
    #
    # A script with no body sentence left standing is the checker rejecting
    # it wholesale, and an ungrounded sentence-by-sentence patch is not the
    # instrument for that. Refusing ships the original with its wrong claims,
    # which is the worse-looking half of a real trade: the alternative is a
    # rewrite bounded by nothing but its length.
    survivors = [
        i
        for i, sentence in enumerate(old_sentences)
        if i != len(old_sentences) - 1 and _normalise(sentence) in new_norm
    ]
    if not survivors:
        return (
            None,
            "the revision left no sentence of the original but its closing line",
        )

    missing = [s for _, s in kept_old if _normalise(s) not in new_norm]
    if missing:
        return (
            None,
            f"the revision altered {len(missing)} sentence(s) it was not asked to",
        )

    # The survivors must also come back in the order they went out. Membership
    # alone let a pure reordering through: every sentence "unchanged", nothing
    # added, length identical, and the steps of a how-to swapped. The revise
    # prompt forbids re-ordering, but this module's own position is that a
    # prompt rule is not a guard -- which is why `RULING:` and `_is_not_a_fix`
    # exist.
    #
    # A forward cursor rather than `list.index`, which returns the *first*
    # occurrence: a script that says the same line twice, or twice after
    # normalising away case and punctuation, then reads as re-ordered when
    # nothing moved, and the repair is thrown away.
    cursor = -1
    for _, kept in kept_old:
        try:
            cursor = new_norm.index(_normalise(kept), cursor + 1)
        except ValueError:
            return None, "the revision re-ordered sentences it was not asked to"

    # Containment has a second half. Keeping every unflagged sentence still
    # allows the model to *insert* one, which is the shape a helpful rewrite
    # takes when it adds context nobody checked -- an unchecked new claim, in
    # a module whose entire purpose is that claims get checked. Length drift
    # does not catch it: one extra sentence in six is well inside 25%. A fix
    # may legitimately split a sentence in two, so the allowance is one per
    # claim rather than none.
    allowed = len(old_sentences) + len(flagged)
    if len(new_sentences) > allowed:
        return (
            None,
            f"the revision added {len(new_sentences) - len(old_sentences)} "
            "sentence(s) beyond the repair",
        )

    # A sentence said twice where the original said it once is the reviser
    # pasting a fix in beside the sentence it already repaired.
    old_list = [_normalise(s) for s in old_sentences]
    for sentence in set(new_norm):
        said = new_norm.count(sentence)
        if said > 1 and said > old_list.count(sentence):
            return None, "the revision repeats a sentence"

    # A removed limit must not come back as the universal that denied it; a
    # universal another flag's own fix uses is that repair, not the denial.
    denied = any(c.fix == DENIAL_REMOVAL for c in flagged)
    repairing = {
        m
        for c in flagged
        if c.fix != DENIAL_REMOVAL
        for m in _DENIAL_MARKERS
        if f" {m} " in f" {_normalise(c.fix)} "
    }
    # A fix is written as the fact, and sometimes in the checker's voice; a
    # new sentence that carries that voice was pasted, not narrated.
    old_norm = {_normalise(s) for s in old_sentences}
    fixes = [f" {_normalise(c.fix)} " for c in flagged]
    for sentence in new_sentences:
        if _normalise(sentence) in old_norm:
            continue
        if denied and any(
            f" {m} " in f" {_normalise(sentence)} "
            for m in set(_DENIAL_MARKERS) - repairing
        ):
            return None, "the revision answers a removed limit with a universal"
        text = f" {_normalise(sentence)} "
        for phrase in _FIX_VOICE:
            if f" {phrase} " in text and any(f" {phrase} " in f for f in fixes):
                return None, f"the revision copies the fix's wording: {phrase}"

    # A fix that says to remove a claim is not satisfied by a sentence that
    # restates its subject: a rewrite turned an invented "steel beats plastic
    # for any clamp-style mount" into an invented "the mount is a simple clip".
    added = [s for s in new_sentences if _normalise(s) not in old_norm]
    # Words another flag's correction brings in are that repair, not a
    # restatement of the removed claim.
    corrected = {w for c in flagged if not is_removal(c.fix) for w in _words(c.fix)}
    for claim in flagged:
        terms = (removal_terms(claim) or set()) - corrected
        if not terms:
            continue
        for sentence in added:
            restated = terms & set(re.findall(r"[a-z0-9]+", sentence.lower()))
            if restated:
                return (
                    None,
                    "the revision kept what a fix asked to remove: "
                    + ", ".join(sorted(restated)),
                )

    # A virtual narrator's revision is held to the script step's rule: the
    # reviser must not bring back a physical-act claim (REQ-CNT-173).
    if claim_patterns:
        from src.ai.physical_claims import physical_claim

        act = physical_claim(added, claim_patterns)
        if act:
            return None, f"the revision claims a physical act: {act!r}"

    return candidate, "accepted"


async def _ask(
    prompt: str,
    *,
    api_key: str,
    settings: ScriptFactCheckConfig,
    label: str,
    grounded: bool = False,
    json_answer: bool = False,
    thinking_level: str | None = None,
) -> str | None:
    """One checker call: the answer text, or None on any failure.

    Builds its own client, the way the stock judge does, because `call_llm`
    carries no tools. Never raises. `grounded` adds Google Search; the 2.5
    tier refuses it beside a JSON response type, so the two are exclusive.
    """
    import asyncio

    try:
        from google import genai
        from google.genai import errors as genai_errors

        client = genai.Client(api_key=api_key)
        options: dict[str, Any] = {"temperature": 0.0}
        if grounded:
            options["tools"] = [
                genai.types.Tool(google_search=genai.types.GoogleSearch())
            ]
        elif json_answer:
            options["response_mime_type"] = "application/json"
        if thinking_level:
            options["thinking_config"] = genai.types.ThinkingConfig(
                thinking_level=genai.types.ThinkingLevel(thinking_level.upper())
            )
        config = genai.types.GenerateContentConfig(**options)
    except (ImportError, ValueError, OSError, RuntimeError) as e:
        # A SOCKS proxy without socksio raises from the constructor alone.
        logger.warning("%s unavailable: %s", label, e)
        return None

    try:
        async with asyncio.timeout(settings.timeout_seconds):
            answer = await client.aio.models.generate_content(
                model=settings.model, contents=prompt, config=config
            )
    except (
        TimeoutError,
        OSError,
        ValueError,
        RuntimeError,
        genai_errors.APIError,
    ) as e:
        # A timeout's message is empty; its repr names it.
        logger.warning("%s call failed: %r", label, e)
        return None
    finally:
        aclose = getattr(client.aio, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except (OSError, RuntimeError) as e:  # closing is best effort
                logger.debug("Closing the fact-check client failed: %s", e)
    # An empty answer is an answer: the parsers record it as one.
    return answer.text or ""


def _prompt(name: str, label: str, **fields: str) -> str | None:
    """A prompt template filled in, or None when it can't be read or filled."""
    from pathlib import Path

    template = Path(__file__).parent / "prompts" / name
    try:
        return template.read_text(encoding="utf-8").format(**fields)
    except (OSError, KeyError, IndexError) as e:
        logger.warning("%s prompt unusable: %s", label, e)
        return None


async def check_script(
    script: str,
    subject: str,
    *,
    api_key: str,
    settings: ScriptFactCheckConfig,
) -> FactCheckResult:
    """Ask a grounded model which falsifiable claims in the script are wrong.

    Never raises: every failure is `ran=False`, which the caller reads as
    "ship the original".
    """
    prompt = _prompt(
        "script_fact_check.md", "Fact check", SUBJECT=subject, SCRIPT=script
    )
    if prompt is None:
        return FactCheckResult(ran=False)
    answer = await _ask(
        prompt, api_key=api_key, settings=settings, label="Fact check", grounded=True
    )
    if answer is None:
        return FactCheckResult(ran=False)
    return parse_check_answer(answer)


def listing_evidence(product: Any) -> str:
    """The listing text the product checker rules against.

    Title and description are what the scraper persisted; price is excluded
    deliberately (it moves after scraping, so ruling on it flags correct
    copy). Kept as one function so the prompt and any test agree on what
    the evidence is.
    """
    parts = []
    title = getattr(product, "title", "") or ""
    if title:
        parts.append(f"TITLE: {title}")
    description = getattr(product, "description", "") or ""
    if description:
        parts.append(f"DESCRIPTION: {description}")
    return "\n".join(parts)


async def check_product_script(
    script: str,
    product: Any,
    *,
    api_key: str,
    settings: ScriptFactCheckConfig,
) -> FactCheckResult:
    """Rule the script's spec claims against the scraped listing, ungrounded.

    A web search is the wrong instrument for a product claim: its ground
    truth is the listing already in hand, and a search resolves to a
    different SKU, a review or a successor model (#383). Same never-raise
    contract and answer format as the grounded topic checker, so the parser,
    the reviser and the acceptance guard are shared unchanged.
    """
    evidence = listing_evidence(product)
    if not evidence:
        logger.debug("Product fact check skipped: no listing text on the record")
        return FactCheckResult(ran=False)
    label = "Product fact check"
    prompt = _prompt("product_fact_check.md", label, LISTING=evidence, SCRIPT=script)
    if prompt is None:
        return FactCheckResult(ran=False)
    answer = await _ask(prompt, api_key=api_key, settings=settings, label=label)
    if answer is None:
        return FactCheckResult(ran=False)
    return parse_check_answer(answer)


def sources_evidence(sources: list[dict[str, Any]]) -> str:
    """A topic's sources as the sources checker reads them (REQ-CNT-205)."""
    blocks = []
    for source in sources:
        values = "; ".join(str(v) for v in source.get("values", []))
        blocks.append(
            f"- NAME: {source.get('name', '')}\n"
            f"  URL: {source.get('url', '')}\n"
            f"  VALUES: {values or '(none listed)'}"
        )
    return "\n".join(blocks)


def parse_sources_answer(
    text: str | None, script: str, names: list[str]
) -> FactCheckResult:
    """Read the sources checker's JSON, holding each mark to what code can see.

    A mark outside the three is `unsupported`, and so is a `supported` or
    `overstated` mark naming no listed source: the mark is only as good as
    the source behind it. A claim that quotes no sentence of the script is
    dropped, so an invented quote can't stop a run. A flagged claim with no
    usable fix is carried as a removal.
    """
    if not text or not text.strip():
        return FactCheckResult(ran=True, raw=text, error="empty answer")
    body = text.strip().strip("`").removeprefix("json").strip()
    try:
        loaded = json.loads(body)
    except (ValueError, TypeError):
        loaded = None
    # A bare list is the claims: a 2.5 model answered that way, unasked.
    entries = loaded.get("claims") if isinstance(loaded, dict) else loaded
    if not isinstance(entries, list):
        return FactCheckResult(ran=True, raw=text, error="unparsed")

    known = {name.strip().lower(): name for name in names}
    split = sentences(script)
    graded: list[FactCheckClaim] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        claim = str(entry.get("claim") or "").strip().strip('"')
        if not claim or not any(_covers(claim, s) for s in split):
            continue
        grade = str(entry.get("grade") or "").strip().lower()
        source = known.get(str(entry.get("source") or "").strip().lower(), "")
        reason = str(entry.get("reason") or "").strip()
        if grade not in GRADES:
            grade, reason = UNSUPPORTED, f"unknown mark {grade!r}; {reason}"
        elif grade != UNSUPPORTED and not source:
            grade, reason = UNSUPPORTED, f"no listed source named; {reason}"
        fix = str(entry.get("fix") or "").strip()
        if grade != SUPPORTED and _is_not_a_fix(fix):
            fix = DENIAL_REMOVAL
        graded.append(FactCheckClaim(claim, reason, fix, grade=grade, source=source))
    flagged = _dedupe_claims([c for c in graded if c.grade != SUPPORTED])
    return FactCheckResult(ran=True, flagged=flagged, graded=graded, raw=text)


async def check_sources(
    script: str,
    sources: list[dict[str, Any]],
    *,
    api_key: str,
    settings: ScriptFactCheckConfig,
) -> FactCheckResult:
    """Grade each claim against the topic's sources, ungrounded (REQ-CNT-205).

    The sources are the evidence, as the listing is for a product, so no
    search runs and the answer can be asked for as JSON.
    """
    label = "Sources fact check"
    prompt = _prompt(
        "script_sources_check.md",
        label,
        SOURCES=sources_evidence(sources),
        SCRIPT=script,
    )
    if prompt is None:
        return FactCheckResult(ran=False)
    answer = await _ask(
        prompt,
        api_key=api_key,
        settings=settings,
        label=label,
        json_answer=True,
        thinking_level=settings.sources_thinking_level,
    )
    if answer is None:
        return FactCheckResult(ran=False)
    return parse_sources_answer(
        answer, script, [str(s.get("name", "")) for s in sources]
    )


async def revise_script(
    script: str,
    flagged: list[FactCheckClaim],
    product: Any,
    settings: Any,
    api_key: str,
    session: Any,
    api_settings: Any = None,
    *,
    secrets: dict[str, str] | None = None,
    narrator_profile: str = "",
    pillar: str | None = None,
    pillar_preambles: dict[str, str] | None = None,
    debug_mode: bool = False,
) -> str | None:
    """Rewrite only the flagged sentences. Not grounded, by design.

    The research already happened in `check_script`; rewriting a sentence
    around a fact you have been handed is not a search problem, and keeping
    this call ungrounded is what holds the bill at one grounded query per
    script. Routed through `generate_with_llm`, which applies the narrator
    profile so the correction does not drift in voice, and returns None rather
    than raising.
    """
    from pathlib import Path

    from src.ai.platform_metadata.utilities import generate_with_llm

    listing = "\n".join(
        f"- SENTENCE: {c.claim}\n  WRONG BECAUSE: {c.reason}\n  CORRECT FACT: {c.fix}"
        for c in flagged
    )
    return await generate_with_llm(
        Path(__file__).parent / "prompts" / "script_revise.md",
        product,
        settings,
        api_key,
        session,
        api_settings,
        debug_mode,
        # Without this the configured fallback provider is unreachable: it
        # looks its key up in `secrets`, which defaults to empty, so a
        # rate-limited primary loses the repair and ships the wrong claim
        # while a funded fallback sits unused.
        secrets=secrets,
        video_script=script,
        narrator_profile=narrator_profile,
        pillar=pillar,
        pillar_preambles=pillar_preambles,
        extra_placeholders={"FLAGGED_CLAIMS": listing},
    )


def _entry(claim: FactCheckClaim) -> dict[str, str]:
    """A claim as the record stores it."""
    entry = {"claim": claim.claim, "reason": claim.reason, "fix": claim.fix}
    entry["grade"] = claim.grade
    if claim.source:
        entry["source"] = claim.source
    return entry


async def fact_check_and_revise(
    script: str,
    subject: str,
    product: Any,
    settings: Any,
    secrets: dict[str, str],
    session: Any,
    api_settings: Any = None,
    *,
    narrator_profile: str = "",
    pillar: str | None = None,
    pillar_preambles: dict[str, str] | None = None,
    debug_mode: bool = False,
    revise: bool = True,
) -> FactCheckOutcome:
    """Check the script, repair what is wrong, and return what should ship.

    With `revise` off (a supplied script, REQ-CNT-203) the claims are
    recorded and the script is returned unchanged.

    Never raises, and never returns an empty script. Every path that fails
    returns the original with the reason recorded, because a fabricated
    sentence is a worse outcome than a lost render only if the render still
    happens -- and a check that can lose one is the worse trade.
    """
    cfg = settings.script_fact_check
    is_topic = bool(getattr(product, "topic", None))
    # Only a real list: a test double's attribute is a truthy mock.
    found = getattr(product, "sources", None) if is_topic else None
    sources: list[dict[str, Any]] = found if isinstance(found, list) else []
    by_sources = bool(sources) and cfg.use_sources
    record: dict[str, Any] = {
        "ran": False,
        "model": cfg.model,
        "subject": subject,
        "arm": "sources" if by_sources else "topic" if is_topic else "product",
        "flagged": [],
        "revision": {"attempted": False, "accepted": False, "reason": "not reached"},
    }
    if not cfg.enabled:
        record["revision"]["reason"] = "disabled"
        return FactCheckOutcome(script=script, record=record)
    if not is_topic and not cfg.products:
        record["revision"]["reason"] = "product arm disabled"
        return FactCheckOutcome(script=script, record=record)

    api_key = secrets.get(settings.api_key_env_var) if secrets else None
    if not api_key:
        logger.debug("Fact check skipped: no API key (%s)", settings.api_key_env_var)
        record["revision"]["reason"] = "no api key"
        return FactCheckOutcome(script=script, record=record)

    try:
        if by_sources:
            result = await check_sources(script, sources, api_key=api_key, settings=cfg)
        elif is_topic:
            result = await check_script(script, subject, api_key=api_key, settings=cfg)
        else:
            result = await check_product_script(
                script, product, api_key=api_key, settings=cfg
            )
    except Exception as e:  # noqa: BLE001 -- the render must survive anything
        logger.warning("Fact check raised unexpectedly: %s", e)
        record["revision"]["reason"] = f"checker raised: {e}"
        return FactCheckOutcome(script=script, record=record)

    record["ran"] = result.ran
    record["raw_answer"] = result.raw
    record["error"] = result.error
    record["flagged"] = [_entry(c) for c in result.flagged]
    if by_sources:
        record["claims"] = [_entry(c) for c in result.graded]
    if not result.ran or not result.flagged:
        record["revision"]["reason"] = (
            "nothing flagged" if result.ran else "checker unavailable"
        )
        return FactCheckOutcome(script=script, record=record)
    if not revise:
        record["revision"]["reason"] = "report only: supplied script"
        return FactCheckOutcome(script=script, record=record)

    to_revise = result.flagged
    if by_sources:
        # A written script argues past its sources: removing every unsupported
        # claim cut a verification script's reasoning and left a sentence
        # promising a fix with nothing after it. Only an overstated claim's
        # cautious wording applies; one with no wording is reported too.
        def reworded(c: FactCheckClaim) -> bool:
            return c.grade == OVERSTATED and c.fix != DENIAL_REMOVAL

        reported = sum(not reworded(c) for c in to_revise)
        to_revise = [c for c in to_revise if reworded(c)]
        if reported:
            record["revision"]["reported_only"] = reported
            logger.warning(
                "Fact check: %d claim(s) with no source wording, reported only",
                reported,
            )
        if not to_revise:
            record["revision"]["reason"] = "nothing to reword"
            return FactCheckOutcome(script=script, record=record)

    # A denial is carried out as a removal, by the code path removals take.
    flagged = [as_removal(c) for c in to_revise[: cfg.max_flags_to_revise]]
    denials = sum(c.fix != f.fix for c, f in zip(to_revise, flagged, strict=False))
    if denials:
        record["revision"]["denials_removed"] = denials
    record["revision"]["attempted"] = True
    sv = settings.script_validation
    cta_options = settings.script_templates.cta_options_for(is_topic)
    from src.ai.physical_claims import compile_patterns

    claim_patterns = (
        compile_patterns(sv.physical_claims)
        if settings.script_templates.virtual_narrator
        else None
    )

    # Every fix a removal: drop the sentences without asking a model, which
    # has replaced a removed claim with a new invented one.
    removed = remove_flagged(script, flagged)
    if removed is not None:
        # No drift bound: a deletion shrinks by exactly the flagged sentences,
        # which containment already confines; the floors still apply.
        accepted, reason = accept_revision(
            script,
            removed,
            flagged,
            cta_options=cta_options,
            min_chars=sv.min_chars,
            min_words=sv.min_words,
            max_length_drift=1.0,
            claim_patterns=claim_patterns,
        )
        if accepted is not None:
            record["revision"]["reason"] = "removed the flagged sentence(s)"
            record["revision"]["accepted"] = True
            record["revision"]["removed"] = True
            logger.info("Fact check: removed %d flagged claim(s)", len(flagged))
            return FactCheckOutcome(script=accepted, record=record)
        logger.info("Fact check: removal refused (%s); asking for a rewrite", reason)

    try:
        revised = await revise_script(
            script,
            flagged,
            product,
            settings,
            api_key,
            session,
            api_settings,
            secrets=secrets,
            narrator_profile=narrator_profile,
            pillar=pillar,
            pillar_preambles=pillar_preambles,
            debug_mode=debug_mode,
        )
    except Exception as e:  # noqa: BLE001 -- same rule
        logger.warning("Script revision raised unexpectedly: %s", e)
        record["revision"]["reason"] = f"reviser raised: {e}"
        return FactCheckOutcome(script=script, record=record)

    accepted, reason = accept_revision(
        script,
        revised,
        flagged,
        cta_options=cta_options,
        min_chars=sv.min_chars,
        min_words=sv.min_words,
        max_length_drift=cfg.max_length_drift,
        claim_patterns=claim_patterns,
    )
    record["revision"]["reason"] = reason
    if accepted is None:
        logger.warning(
            "Fact check flagged %d claim(s); keeping the original because %s",
            len(flagged),
            reason,
        )
        return FactCheckOutcome(script=script, record=record)

    record["revision"]["accepted"] = True
    logger.info("Fact check revised %d claim(s) in the script", len(flagged))
    return FactCheckOutcome(script=accepted, record=record)
