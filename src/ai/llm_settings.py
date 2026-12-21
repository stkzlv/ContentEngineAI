# src/ai/llm_settings.py
"""LLM configuration settings.

Lives beside the generators that read it rather than under the video config
package: ten `src/ai` modules and the pipeline import it, none of them for a
video setting, and importing it from there ran that package's `__init__` and
everything it reaches. The old import path under `src/video/config` is gone;
a test in `tests/publisher/test_config_boundary.py` fails on any module that
spells it.
"""

from __future__ import annotations

import atexit
import logging
import re
import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# Shortest acceptable stock-search phrase, in words. Below this a phrase is an
# object with no place and no actor, which the library answers with a
# catalogue page. Lives here so the config bound, the sanitizer and the prompt
# all read one number: stated separately, the instruction and the filter drift
# and the rule holds only for as long as the model chooses to follow it.
MIN_PHRASE_WORDS = 3


# An opener runs straight into the first sentence, so a long one pushes the
# search phrase later in the first spoken sentence and caption (design 0022).
MAX_OPENER_WORDS = 5


class SignaturePools(BaseModel):
    """One arm's signature lines: the product videos' or the topic videos'.

    Each pool is drawn per render at `use_rate`, independently, so the
    signature recurs without appearing in every render, which would read as
    the templated sameness the platforms throttle.
    """

    model_config = ConfigDict(extra="forbid")

    use_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    # Words the first sentence starts with and runs on from, with no comma
    # ("Here's how to"): a comma lets the voice pause and the transcript
    # split the opener into a sentence of its own.
    openers: list[str] = Field(default_factory=list)
    # The script templates that may draw an opener; empty means every one.
    # An opener turns the first sentence into a task ("Here's how to ..."),
    # which overrides a template that opens on the symptom or the mistake.
    opener_templates: list[str] = Field(default_factory=list)
    # A short sentence used once where the script turns from problem to fix.
    transitions: list[str] = Field(default_factory=list)
    # A full sentence spoken immediately before the call to action.
    signoffs: list[str] = Field(default_factory=list)
    # Spoken on every render of the arm, whatever `use_rate` and `enabled`
    # say, and inserted before the CTA when the model leaves it out
    # (REQ-CNT-169). Set from a narrator identity's `signoff`.
    pinned_signoff: str = ""

    @field_validator("openers", "transitions", "signoffs")
    @classmethod
    def _each_entry_carries_words(cls, entries: list[str]) -> list[str]:
        for entry in entries:
            if not re.sub(r"[^a-z0-9]", "", entry.lower()):
                raise ValueError(f"Signature entry carries no words: {entry!r}")
        return entries

    @field_validator("openers")
    @classmethod
    def _openers_are_short(cls, entries: list[str]) -> list[str]:
        for entry in entries:
            if len(entry.split()) > MAX_OPENER_WORDS:
                raise ValueError(
                    f"Signature opener {entry!r} runs over {MAX_OPENER_WORDS} words"
                )
        return entries

    @property
    def configured(self) -> bool:
        return self.use_rate > 0 and bool(
            self.openers or self.transitions or self.signoffs
        )


class SignatureConfig(BaseModel):
    """Recurring verbal elements a viewer recognises the channel by.

    Off unless `enabled`, so the lines can be written into the config before
    the switch is turned on (design 0022). A product render draws from
    `product`, a topic render from `topic`: a how-to has no opinion to sign
    off with, and a product video does not open on a task.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    product: SignaturePools = Field(default_factory=SignaturePools)
    topic: SignaturePools = Field(default_factory=SignaturePools)

    def pools(self, is_topic: bool) -> SignaturePools:
        return self.topic if is_topic else self.product

    @property
    def configured(self) -> bool:
        """Whether any render can draw a signature line."""
        return self.enabled and (self.product.configured or self.topic.configured)


class NaturalismConfig(BaseModel):
    """How conversational the spoken script is asked to sound.

    0 leaves the prompt exactly as it was. 1 asks for contractions, one or
    two spoken fillers and one emotional beat; 2 adds a second filler and one
    self-correction. Everything lands in the spoken script, so the captions,
    which are transcribed from the audio, carry it without any caption-side
    change.
    """

    intensity: int = Field(default=0, ge=0, le=2)


class CommentaryDevicesConfig(BaseModel):
    """Ask a commentary script for a comparison and a contrast (REQ-CNT-174).

    Off by default, and the prompt is byte-identical when off: whether the
    two devices help is read from sampled scripts first (design 0034).
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False


class TopicRoutingConfig(BaseModel):
    """Route a task topic to the templates written for a task (REQ-CNT-161).

    Off by default: the symptom-first and mistake-first templates invent a
    problem for a plain task ("you're probably backing up the wrong way"), but
    turning this on changes which template a topic draws, so it waits for the
    reach-test readout.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # Templates a topic whose title starts "How to" may draw.
    task_templates: list[str] = Field(
        default_factory=lambda: ["topic_answer_first"], min_length=1
    )


def is_task_title(title: str | None) -> bool:
    """Whether a topic's title asks how to do something."""
    return bool(title) and str(title).strip().lower().startswith("how to ")


class HookRulesConfig(BaseModel):
    """Hook and search-phrase prompt rules (design 0007), off by default.

    On, the script prompt asks for a concrete hook and sentences linked by
    cause or complication, and the hook headline, the description and every
    platform caption prompt ask to lead with the search phrase. Off, every
    prompt is exactly as it was.
    """

    enabled: bool = False


class TargetLength(BaseModel):
    """A spoken-length target: seconds and words, each as a low-high range.

    Rendered into the narrator profiles' `{TARGET_SECONDS}` and
    `{TARGET_WORDS}` placeholders as "30-40" and "75-100" (REQ-CNT-163).
    """

    model_config = ConfigDict(extra="forbid")

    seconds: tuple[int, int] = (30, 40)
    words: tuple[int, int] = (75, 100)

    @field_validator("seconds", "words")
    @classmethod
    def _a_rising_positive_range(cls, value: tuple[int, int]) -> tuple[int, int]:
        low, high = value
        if low <= 0 or high < low:
            raise ValueError(f"a length range runs low-high above 0, got {value!r}")
        return value

    def fill(self, text: str) -> str:
        """Put this target into a narrator profile's placeholders."""
        return text.replace(
            "{TARGET_SECONDS}", f"{self.seconds[0]}-{self.seconds[1]}"
        ).replace("{TARGET_WORDS}", f"{self.words[0]}-{self.words[1]}")


class TargetLengths(BaseModel):
    """The spoken-length target per content type."""

    model_config = ConfigDict(extra="forbid")

    product: TargetLength = Field(default_factory=TargetLength)
    topic: TargetLength = Field(default_factory=TargetLength)
    # A commentary topic (REQ-CNT-166) replaces `topic` with this one.
    commentary: TargetLength = Field(default_factory=TargetLength)


LENGTH_PLACEHOLDERS = ("{TARGET_SECONDS}", "{TARGET_WORDS}")

# Narrator warnings raised before logging is set up (the config loads at
# import), held once each and logged by `log_held_warnings` after setup, as
# the overlay lines are; with no handler yet they would reach stderr only.
_held_warnings: list[tuple[str, tuple[str, ...]]] = []


def _warn(message: str, *args: str) -> None:
    if logger.isEnabledFor(logging.WARNING) and logger.hasHandlers():
        logger.warning(message, *args)
    elif (message, args) not in _held_warnings:
        _held_warnings.append((message, args))


@atexit.register
def _flush_held_warnings() -> None:
    # A tool that never sets up logging still shows the warning, on stderr.
    for message, args in _held_warnings:
        print(f"WARNING: {message % args}", file=sys.stderr)
    _held_warnings.clear()


def log_held_warnings() -> None:
    """Log the narrator warnings held from before logging was set up."""
    if not logger.hasHandlers():
        return
    held = list(_held_warnings)
    _held_warnings.clear()
    for message, args in held:
        logger.warning(message, *args)


def reusable_examples(text: str) -> list[str]:
    """Quoted whole sentences or questions a script could reuse (REQ-CNT-159).

    A quote of four words or more that starts with a letter and ends on a full
    stop, a question mark or an exclamation mark, with no bracketed slot, is a
    line a model can speak verbatim; a shape keeps a slot ("[figure]").
    """
    found = []
    for example in re.findall(r'["\u201c]([^"\u201d]{12,})["\u201d]', text):
        sentence = example[:1].isalpha() and example.rstrip()[-1:] in ".?!"
        if sentence and example.count(" ") >= 3 and "[" not in example:
            found.append(example)
    return found


class ScriptTemplateConfig(BaseModel):
    """Config for multi-template script generation."""

    enabled: bool = False
    templates_dir: str = "src/ai/prompts/scripts"
    template_pool: list[str] = Field(default_factory=list)
    fixed_template: str | None = None
    fixed_cta: str | None = None
    # Pillar -> list of template names. A template may appear under more
    # than one pillar. When a pillar is selected at runtime, deterministic
    # MD5 selection picks from the matching list instead of the full pool.
    # Empty dict disables pillar filtering (legacy behavior).
    pillars: dict[str, list[str]] = Field(default_factory=dict)
    # Pillar -> preamble string. When a pillar is set at runtime and the map
    # has an entry for it, the preamble is prepended to the LLM prompt so the
    # model leans into that pillar's framing angle. Templates themselves stay
    # pillar-agnostic. Empty dict disables preamble injection.
    pillar_preambles: dict[str, str] = Field(default_factory=dict)
    # Channel-wide voice direction. When non-empty, prepended to every script
    # prompt above any pillar preamble. Carries the rules every template
    # would otherwise duplicate (banned words, word target, narrator persona,
    # anti-AI-tells). Empty string disables narrator profile injection.
    narrator_profile: str = ""
    # The rules every script of a kind follows (the call-to-action rule, the
    # phrases that read as machine-written, the length target and, for topics,
    # the no-invention rule), appended after the narrator profile so an
    # overlay that sets only a profile keeps them (design 0032). An empty
    # topic or commentary key falls back like its profile does.
    narrator_rules: str = ""
    narrator_rules_topic: str = ""
    narrator_rules_commentary: str = ""
    # Set from a narrator identity's `virtual` flag on a record's config copy
    # (REQ-CNT-173): the narrator text gains VIRTUAL_NARRATOR_RULE, and the
    # script step refuses a first-person claim of a physical act.
    virtual_narrator: bool = False
    # Set from a narrator identity's `opening: claim_first` (REQ-CNT-186): the
    # narrator text gains CLAIM_FIRST_RULE.
    claim_first_opening: bool = False
    # The running bit the script step offers this render (REQ-CNT-188), set
    # on the record's config copy; empty: none is offered.
    running_bit_hint: str = ""
    # Script-shape rules (REQ-CNT-189), set on a per-call copy; empty: none.
    structure_rules: str = ""
    # From a narrator identity's `self_intro_patterns` (REQ-CNT-187): a first
    # sentence matching one fails as a soft check, kept after the lint.
    self_intro_patterns: list[str] = Field(default_factory=list)

    @field_validator("self_intro_patterns")
    @classmethod
    def _patterns_compile(cls, value: list[str]) -> list[str]:
        for pattern in value:
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as e:
                raise ValueError(
                    f"self_intro_patterns entry {pattern!r} is not a regex: {e}"
                ) from e
        return value

    # Templates used when the record came from a topic rather than a scraped
    # product. Selected instead of the pillar pool, because a pillar narrows
    # which product angle to take while this decides whether the script is
    # about a product at all. Empty list falls back to the normal pool, which
    # produces a product pitch about a subject.
    topic_templates: list[str] = Field(default_factory=list)
    # Narrator direction for topic scripts. The default profile is written for
    # someone describing a thing they bought, down to the CTA options, so a
    # topic script inherits an affiliate call to action it has no basis for.
    # Empty string falls back to narrator_profile.
    narrator_profile_topic: str = ""
    # The spoken-length target the narrator profiles' {TARGET_SECONDS} and
    # {TARGET_WORDS} placeholders carry, per content type; a video profile's
    # `target_length` overrides it (REQ-CNT-163).
    target_length: TargetLengths = Field(default_factory=TargetLengths)
    # The closing calls to action, one of which every script must end on.
    # Structured rather than prose inside the narrator profile, because prose
    # forty lines from the task did not bind: five of five scheduled renders
    # ended on the template's closing beat and never reached a CTA. These are
    # rendered into `{CTA_RULE}` inside each template's Rules, adjacent to the
    # closing-beat rule, and the validator refuses a script that does not end
    # on one of them. The topic list exists because the product list implies
    # something to buy.
    cta_options: list[str] = Field(default_factory=list)
    cta_options_topic: list[str] = Field(default_factory=list)
    # The commentary family (REQ-CNT-166): a topic record marked commentary
    # renders with these in place of the topic templates, narrator and CTAs.
    # Empty narrator or CTA lists keep the topic ones; empty templates refuse
    # the render, since a tutorial template would write a how-to.
    commentary_templates: list[str] = Field(default_factory=list)
    # Templates a correction topic draws (REQ-CNT-175), in the commentary
    # narrator and length. Its CTAs ask nothing, since it closes on what
    # changes; empty keeps the commentary ones.
    correction_templates: list[str] = Field(default_factory=list)
    narrator_profile_commentary: str = ""
    cta_options_commentary: list[str] = Field(default_factory=list)
    cta_options_correction: list[str] = Field(default_factory=list)
    # Templates and CTAs a reply video draws (REQ-CNT-176), in the commentary
    # narrator and length. Empty CTAs keep the commentary ones.
    reply_templates: list[str] = Field(default_factory=list)
    cta_options_reply: list[str] = Field(default_factory=list)
    # Conversational delivery written into the script. Off (intensity 0)
    # by default, which renders the prompt unchanged.
    naturalism: NaturalismConfig = Field(default_factory=NaturalismConfig)
    # Recurring opener, transition and sign-off, per video type. Off unless
    # `enabled`, whatever the pools hold.
    signature: SignatureConfig = Field(default_factory=SignatureConfig)
    # Concrete hook, "but/therefore" chain and search-phrase lead. Off.
    hook_rules: HookRulesConfig = Field(default_factory=HookRulesConfig)
    topic_routing: TopicRoutingConfig = Field(default_factory=TopicRoutingConfig)
    commentary_devices: CommentaryDevicesConfig = Field(
        default_factory=CommentaryDevicesConfig
    )

    @field_validator(
        "cta_options",
        "cta_options_topic",
        "cta_options_commentary",
        "cta_options_correction",
        "cta_options_reply",
    )
    @classmethod
    def _each_option_carries_words(cls, options: list[str]) -> list[str]:
        """Refuse an option the ending check could never match sensibly.

        An empty or punctuation-only entry would match every script tail or
        none of them; either way the tenth paid render is the wrong place to
        find out. Fail at load.
        """
        for option in options:
            if not re.sub(r"[^a-z0-9]", "", option.lower()):
                raise ValueError(f"CTA option carries no words: {option!r}")
        return options

    def cta_options_for(self, is_topic: bool) -> list[str]:
        """The CTA lines a render may close on, by the same rule as the voice."""
        if is_topic and self.cta_options_topic:
            return self.cta_options_topic
        return self.cta_options

    def narrator_for(self, is_topic: bool, target: TargetLength | None = None) -> str:
        """The narrator profile a render should use.

        Every consumer of the profile has to make this choice, not just the
        script generator: the hook overlay and the per-platform caption prompts
        take it too, and the hook overlay is on by default. Resolving it at each
        call site meant a topic render's burned-in headline kept the purchase
        voice while only the spoken script changed.

        Falls back to the product profile when no topic one is configured, which
        is the pre-existing behaviour for anyone who has not set one.

        The length placeholders are filled from `target`, a video profile's
        override, else from `target_length` for the content type.
        """
        if target is None:
            target = (
                self.target_length.topic if is_topic else self.target_length.product
            )
        if not is_topic:
            text = _join(self.narrator_profile, self.narrator_rules)
        else:
            text = self._topic_text(
                self.narrator_profile_topic, self.narrator_rules_topic
            )
        if self.virtual_narrator:
            text = _join(text, VIRTUAL_NARRATOR_RULE)
        if self.claim_first_opening:
            text = _join(text, CLAIM_FIRST_RULE)
        return target.fill(text)

    def _topic_text(self, profile_topic: str, rules_topic: str) -> str:
        """A topic narrator's text: its own profile and rules, else the product's."""
        if not profile_topic:
            return _join(self.narrator_profile, self.narrator_rules)
        return _join(profile_topic, rules_topic or self.narrator_rules)

    @model_validator(mode="after")
    def _warn_on_incomplete_narrators(self) -> ScriptTemplateConfig:
        """Name a kind whose narrator text lost its length or quotes a line.

        Runs on the merged config, so an overlay's narrator is checked. Warns
        rather than refuses: a narrator without a length target is allowed.
        """
        # Commentary swaps its own profile and rules in for the topic ones,
        # as `config_for_record` does for a commentary record.
        kinds = {
            "product": _join(self.narrator_profile, self.narrator_rules),
            "topic": self._topic_text(
                self.narrator_profile_topic, self.narrator_rules_topic
            ),
            "commentary": self._topic_text(
                self.narrator_profile_commentary or self.narrator_profile_topic,
                self.narrator_rules_commentary or self.narrator_rules_topic,
            ),
        }
        for kind, text in kinds.items():
            if not text:
                continue
            if not any(p in text for p in LENGTH_PLACEHOLDERS):
                _warn(
                    "The %s narrator carries no length target "
                    "({TARGET_SECONDS} or {TARGET_WORDS})",
                    kind,
                )
            for example in reusable_examples(text):
                _warn(
                    "The %s narrator quotes a line a script could reuse: %r",
                    kind,
                    example,
                )
        return self

    # Pillar -> target-audience override. When a pillar is set at runtime and
    # the map has an entry for it, the {AUDIENCE} placeholder uses this value
    # instead of LLMSettings.target_audience. Lets each pillar speak to the
    # buyer it's actually written for. Empty dict falls back to the global
    # target_audience.
    pillar_audiences: dict[str, str] = Field(default_factory=dict)
    # Topic counterparts to the two maps above. The product versions are
    # written about a thing being shown -- "the product fixes a specific
    # annoyance", "practical buyers" -- so pairing one with a topic template
    # gives the model a prompt that argues with itself: the template says
    # never invent a product, the preamble assumes one exists. Same keys, so
    # --pillar takes the same values on both families and a later taxonomy
    # change moves one key list rather than two vocabularies. Empty falls back
    # to the product map, which is the pre-existing behaviour.
    pillar_preambles_topic: dict[str, str] = Field(default_factory=dict)
    pillar_audiences_topic: dict[str, str] = Field(default_factory=dict)

    def preambles_for(self, is_topic: bool) -> dict[str, str]:
        """The pillar preamble map a render should use."""
        if is_topic and self.pillar_preambles_topic:
            return self.pillar_preambles_topic
        return self.pillar_preambles

    def audiences_for(self, is_topic: bool) -> dict[str, str]:
        """The pillar audience map a render should use."""
        if is_topic and self.pillar_audiences_topic:
            return self.pillar_audiences_topic
        return self.pillar_audiences


# Machine-writing tells (design 0007): "it's not X, it's Y" and the stock
# words and openers that mark a script as generated.
DEFAULT_BANNED_PHRASES = [
    r"\bit'?s not (?:just )?(?:\w+\s){0,3}\w+[,;]? it'?s\b",
    r"\bgame[- ]changer\b",
    r"\bsay goodbye to\b",
    r"\belevates? (?:your|the)\b",
    r"\bseamless(?:ly)?\b",
    r"\bdelve[sd]?\b",
    r"\bwhether you'?re\b",
    r"\bin today'?s video\b",
    r"\byou won'?t believe\b",
]


class ScriptLintConfig(BaseModel):
    """The script lint (design 0007), off until the reach-test readout."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # Regular expressions, matched case-insensitively.
    banned_phrases: list[str] = Field(
        default_factory=lambda: list(DEFAULT_BANNED_PHRASES)
    )
    max_sentence_words: int = Field(default=16, ge=4)
    # 2.8 words a second is about 170 a minute, the top of common practice.
    max_words_per_sec: float = Field(default=2.8, gt=0)
    # The narrator profiles ask for 30-40 seconds of speech (REQ-CNT-142).
    target_duration_sec: float = Field(default=40.0, gt=0)

    @field_validator("banned_phrases")
    @classmethod
    def _patterns_compile(cls, value: list[str]) -> list[str]:
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"banned phrase {pattern!r}: {e}") from e
        return value


def _default_physical_claims() -> tuple[str, ...]:
    from src.ai.physical_claims import DEFAULT_PATTERNS

    return DEFAULT_PATTERNS


class ScriptValidationConfig(BaseModel):
    """Thresholds for script completeness validation."""

    min_chars: int = Field(200)
    min_words: int = Field(50)
    lint: ScriptLintConfig = Field(default_factory=ScriptLintConfig)
    # Retry a script that borrows a quoted example from its prompt (#672).
    # It changes scripts, so it stays off until the reach-test readout.
    reject_copied_examples: bool = False
    # For a commentary topic, retry a script that speaks a figure its detail
    # doesn't carry or has no closing question (#810).
    check_commentary_facts: bool = False
    # First-person claims of a physical act, refused for a virtual narrator
    # whatever the lint setting (REQ-CNT-173). Case-insensitive patterns.
    physical_claims: list[str] = Field(
        default_factory=lambda: list(_default_physical_claims())
    )

    @field_validator("physical_claims")
    @classmethod
    def _patterns_compile(cls, value: list[str]) -> list[str]:
        from src.ai.physical_claims import compile_patterns

        compile_patterns(value)
        return value


class DescriptionValidationConfig(BaseModel):
    """Thresholds for description completeness validation (#404).

    ``max_chars`` is the one that separates a description from a reasoning
    model's monologue about writing one, and it is measured rather than
    guessed: real generated descriptions on this pipeline ran 244-430
    characters against a prompt asking for 150-300, while the chain-of-thought
    outputs that reached publishing ran 1346-2686. 900 sits above twice the
    largest real one and well below the smallest bad one.
    """

    min_chars: int = 50
    min_words: int = 10
    max_chars: int = 900


class VisualSearchTermsConfig(BaseModel):
    """Deriving stock search phrases from the script that will be narrated.

    Only consulted when the profile draws every visual from stock, because
    that is the case where the search terms are the whole visual layer. A
    profile showing product photography ignores this.
    """

    enabled: bool = True
    # One Pexels search per phrase, so this is how many different shots the
    # render can draw on. The provider joins a multi-term list into a single
    # query string, which the library answers with results skewed toward
    # whichever phrase dominates, leaving the others unrepresented, so phrases
    # are searched separately rather than concatenated.
    max_phrases: int = Field(3, ge=1, le=6)
    # Words per phrase. A long phrase is matched only in part, so the extra
    # words narrow nothing and the result drifts from what was asked for.
    #
    # Floored at the minimum rather than at a number of its own: a maximum
    # below it renders a prompt asking for "3 to 2 words" and drops every
    # phrase that obeys it, falling the render back to a title-only search
    # with nothing logged. Equal to it is coherent -- exactly-three-word
    # phrases -- so the bound is `ge`, not `gt`.
    max_words_per_phrase: int = Field(5, ge=MIN_PHRASE_WORDS, le=8)


class VisualPlanConfig(BaseModel):
    """A beat plan written by a model where a topic has none (REQ-VID-180).

    Off: a topic without `beats` uses the profile's strategy order, as it
    always has.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # Empty: the first of `llm_settings.models`.
    model: str = ""
    # Tries in all, each after the first told why the last plan was refused.
    attempts: int = Field(2, ge=1, le=5)


class StockRelevanceConfig(BaseModel):
    """Score every stock candidate the library returns against the script.

    The judgement is of the thumbnail, by the multimodal model, because every
    text signal was measured and refuted on #307 and the whole pool is scored
    because provider rank was measured to be noise on #341. `min_score` is a
    floor a candidate is used below only when there are not enough above it:
    a stock shortfall skips the render, which is the worse loss.
    """

    enabled: bool = False
    model: str = Field("gemini-2.5-flash-lite")
    min_score: int = Field(2, ge=0, le=3)
    max_candidates: int = Field(80, ge=1, le=80)
    concurrency: int = Field(6, ge=1, le=16)
    timeout_seconds: int = Field(20, ge=1)


class ScriptFactCheckConfig(BaseModel):
    """Check a tutorial script's falsifiable claims against grounded search.

    A shipped render sent viewers to a Windows menu node that does not exist.
    Measured on 17 topic scripts (#380): 83 falsifiable claims, 16 flagged, 14
    of the 16 correct on hand review, four distinct invented methods. The
    prompt fix in 0.103.1 removed the demand that caused most of them; this
    catches what a prompt rule cannot, a value that is simply wrong.

    `model` is a flash tier rather than the lite one the rest of the pipeline
    uses, and `LLMSettings.thinking_budget` is deliberately not applied to it.
    The repo turns thinking off everywhere on the grounds that nothing it asks
    for is a reasoning problem; this call is the one exception.

    `timeout_seconds` is generous against a measured 10.6s because a grounded
    call makes a search round trip inside the request, so it is not comparable
    to the thumbnail judge's budget.

    There is no round count to configure. The module makes exactly one
    grounded call per script because it contains no loop, so the revised
    sentence is never re-checked -- a real gap, stated rather than hidden. A
    `max_rounds` field existed here briefly and was removed: it could not
    raise the query count above what the code does, so it promised a second
    round that never happened while duplicating `enabled` at zero.
    """

    enabled: bool = False
    model: str = Field("gemini-2.5-flash")
    # The product arm rules spec claims against the scraped listing,
    # ungrounded (#383): a web search is the wrong instrument there, so
    # there is no knob that grounds product checks -- the two arms are
    # different instruments, chosen by the record's kind, and this only
    # switches the product one on. Replaces `topics_only`, which had
    # become a no-op once the routing moved into the code.
    products: bool = False
    max_flags_to_revise: int = Field(3, ge=1, le=10)
    max_length_drift: float = Field(0.25, ge=0.0, le=1.0)
    timeout_seconds: int = Field(45, ge=1)
    # A supplied script is checked and never revised (REQ-CNT-203): "report"
    # writes the findings and voices it, "stop" ends the run on a flagged claim.
    supplied_script_action: Literal["report", "stop"] = "report"
    # A topic with `sources` is graded against them, ungrounded, rather than
    # searched (REQ-CNT-205); off, it takes the grounded check like any topic.
    use_sources: bool = True
    # The sources arm's thinking level, a Gemini 3 setting (null for a 2.5
    # model). Measured on a four-claim script: 25k thinking tokens and 169 s,
    # past the timeout, by default; "low" took 3-15 s with the same marks.
    sources_thinking_level: Literal["low", "high"] | None = "low"


class StepListConfig(BaseModel):
    """Write a topic script from a sourced step list (design 0017).

    One grounded call returns the steps (action, exact UI path, expected
    result, source URL each); a step without a source is refused and its
    topic dropped, and a topic that forks by device or needs more
    than `max_steps` is set aside for a series. The script's length then
    follows the step count. A grounded call measured 45-55 s.
    """

    enabled: bool = False
    model: str = Field("gemini-2.5-flash")
    max_steps: int = Field(6, ge=1, le=12)
    timeout_seconds: int = Field(120, ge=1)
    # Calls per topic when one times out or the connection or server fails.
    attempts: int = Field(2, ge=1, le=5)


class TopicScriptsConfig(BaseModel):
    step_list: StepListConfig = Field(
        default_factory=StepListConfig  # type: ignore[arg-type]
    )


class ScriptModelConfig(BaseModel):
    """The model the script call uses, apart from the other text calls.

    A thinking model counts its thinking against `max_tokens`, so a script
    model needs its own budget and limit: at the shared 600 tokens a thinking
    model's scripts end mid-sentence (REQ-CNT-162).
    """

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model: str = Field(..., min_length=1)
    thinking_budget: int | None = None
    max_tokens: int = Field(default=600, gt=0)


class LLMSettings(BaseModel):
    model_config = {"protected_namespaces": ()}

    provider: Literal["openrouter", "gemini"]
    api_key_env_var: str
    models: list[str] = Field(..., min_length=1)
    prompt_template_path: str
    target_audience: str = Field("General audience")
    base_url: str | None = Field(None)
    auto_select_free_model: bool = Field(True)
    random_model_selection: bool = Field(False)  # False = try models in order
    fallback_discover_any_free: bool = Field(True)  # Try any free model as fallback
    max_tokens: int = Field(600)  # Matches ai_services.yaml default
    temperature: float = Field(0.7)  # Sensible default, configurable via YAML
    timeout_seconds: int = Field(60)  # Sensible default, configurable via YAML
    # Gemini only. `0` disables the model's internal reasoning pass; `None`
    # leaves the model's own default in place.
    #
    # The flash tier spends around a thousand thinking tokens on a task whose
    # visible output is sixteen, which is where the fortyfold gap between the
    # lite and flash tiers comes from -- not the headline rate. Every
    # generation this project asks for is short and structured: a script of
    # about a hundred and twenty words, a caption, a handful of search
    # phrases. None of them are reasoning problems.
    #
    # Applied to the script path as well, deliberately. It is the longest
    # output here and still not a reasoning task, and leaving it out would
    # mean a future switch to a flash model quietly costing forty times more
    # on the one call that runs on every render. That protection holds on the
    # 2.5 flash tier only; the 3.x flash models ignore the budget and their
    # lowest thinking level still bills.
    thinking_budget: int | None = Field(None)
    # Retry settings (used by tenacity in generators)
    retry_attempts: int = Field(3)
    retry_min_wait_sec: int = Field(1)
    retry_max_wait_sec: int = Field(30)
    # OpenRouter model discovery filters
    model_blocklist: list[str] = Field(
        default_factory=lambda: [
            "liquid/lfm-2.5-1.2b-instruct:free",
            "liquid/lfm-2.5-1.2b-instruct",
        ]
    )
    min_context_length: int = Field(8000)  # Filter out tiny models
    # Script validation thresholds
    script_validation: ScriptValidationConfig = Field(
        default_factory=ScriptValidationConfig  # type: ignore[arg-type]
    )
    description_validation: DescriptionValidationConfig = Field(
        default_factory=DescriptionValidationConfig
    )
    script_templates: ScriptTemplateConfig = Field(default_factory=ScriptTemplateConfig)
    script_fact_check: ScriptFactCheckConfig = Field(
        default_factory=ScriptFactCheckConfig  # type: ignore[arg-type]
    )
    stock_relevance: StockRelevanceConfig = Field(
        default_factory=StockRelevanceConfig  # type: ignore[arg-type]
    )
    visual_search_terms: VisualSearchTermsConfig = Field(
        default_factory=VisualSearchTermsConfig  # type: ignore[arg-type]
    )
    visual_plan: VisualPlanConfig = Field(
        default_factory=VisualPlanConfig  # type: ignore[arg-type]
    )
    topic_scripts: TopicScriptsConfig = Field(default_factory=TopicScriptsConfig)
    fallback_provider: LLMSettings | None = Field(None)
    # When set, script generation uses this model, thinking budget and token
    # limit instead of `models`, `thinking_budget` and `max_tokens`, which the
    # other text calls keep. Unset, the script call shares them (REQ-CNT-162).
    script_model: ScriptModelConfig | None = Field(None)

    def for_scripts(self) -> LLMSettings:
        """These settings as the script call uses them."""
        if self.script_model is None:
            return self
        return self.model_copy(
            update={
                "models": [self.script_model.model],
                "thinking_budget": self.script_model.thinking_budget,
                "max_tokens": self.script_model.max_tokens,
                # Discovered free models would otherwise be tried first.
                "auto_select_free_model": False,
            }
        )


LLMSettings.model_rebuild()


CLAIM_FIRST_RULE = (
    "Open with the take's claim as the first sentence, with one concrete number "
    "or name from the detail where it has one. No greeting, no introduction of "
    "yourself, and no setup before it."
)

VIRTUAL_NARRATOR_RULE = (
    "You are a synthetic narrator. Never say you bought, ordered, held, tried, "
    "tested, unboxed, wore or used something, or went somewhere with it. "
    "Opinions, and what you read, compared or checked, are fine in the first "
    "person."
)


def _join(profile: str, rules: str) -> str:
    """A narrator profile followed by its rules, a blank line apart."""
    return f"{profile}\n\n{rules}" if profile and rules else profile or rules
