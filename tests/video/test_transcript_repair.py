"""Whisper's own conventions put three wrong captions on screen (REQ-VID-170).

    ' $250' + ' billion' + ' dollars.'  -> burned as `$250 billion dollars.`
    ' 20'   + ' %'                      -> burned as `20 %`
    ' Result?' for a script `Result:` -> burned as a question

The repair runs on the nested dict before the flat list is extracted, so both
caption engines read the same words.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.video import stt_functions as stt
from src.video.config import config
from src.video.config.core_models import WhisperSettings
from src.video.transcript_repair import repair_result

pytestmark = pytest.mark.req("REQ-VID-170")


def _result(*words: str) -> dict:
    return {
        "segments": [
            {
                "words": [
                    {"word": w, "start": float(i), "end": i + 0.5}
                    for i, w in enumerate(words)
                ]
            }
        ]
    }


def _words(result: dict) -> list[str]:
    return [w["word"].strip() for s in result["segments"] for w in s["words"]]


class TestThePercentSign:
    def test_a_lone_sign_joins_the_number_and_takes_its_end(self):
        repaired = repair_result(_result(" up", " 20", " %", " today"))
        assert _words(repaired) == ["up", "20%", "today"]
        assert repaired["segments"][0]["words"][1]["end"] == pytest.approx(2.5)

    def test_the_sign_keeps_its_punctuation(self):
        assert _words(repair_result(_result(" 20", " %,", " then"))) == [
            "20%,",
            "then",
        ]

    def test_a_sign_after_a_word_or_a_closed_number_stays(self):
        for words in ((" the", " %", " sign"), (" 20,", " %")):
            assert _words(repair_result(_result(*words))) == [w.strip() for w in words]


class TestTheDoubledCurrencyUnit:
    @pytest.mark.parametrize(
        ("heard", "shown"),
        [
            ((" $250", " billion", " dollars."), ["$250", "billion."]),
            ((" $5", " dollars", " more"), ["$5", "more"]),
            ((" €20", " euros,", " so"), ["€20,", "so"]),
            ((" £3.50", " pounds"), ["£3.50"]),
        ],
    )
    def test_the_unit_goes_and_its_punctuation_stays(self, heard, shown):
        repaired = repair_result(_result(*heard))
        assert _words(repaired) == shown
        assert repaired["segments"][0]["words"][-1]["end"] >= len(heard) - 1

    @pytest.mark.parametrize(
        "heard",
        [
            (" 250", " billion", " dollars"),  # no sign: the unit is the only one
            (" $5", " and", " dollars"),  # not the amount's own unit
            (" $5.", " Dollars", " fell"),  # the amount closed a sentence
            (" $5", " pounds"),  # another currency's word
        ],
    )
    def test_a_unit_that_is_not_a_repeat_stays(self, heard):
        assert _words(repair_result(_result(*heard))) == [w.strip() for w in heard]


class TestTheQuestionMarkOnALabel:
    def test_the_script_colon_replaces_a_heard_question(self):
        repaired = repair_result(
            _result(" Result?", " Skip", " it."), "Result: skip it."
        )
        assert _words(repaired) == ["Result:", "Skip", "it."]

    @pytest.mark.parametrize("label", ['"Result:"', "(Result:)", "**Result:**"])
    def test_a_wrapped_label_still_gives_its_colon(self, label):
        repaired = repair_result(
            _result(" Result?", " Skip", " it."), f"{label} skip it."
        )
        assert _words(repaired)[0] == "Result:"

    def test_a_script_word_with_no_punctuation_leaves_the_question(self):
        repaired = repair_result(
            _result(" Result?", " Skip", " it."), "Result skip it."
        )
        assert _words(repaired)[0] == "Result?"

    def test_a_label_before_words_heard_differently_is_repaired(self):
        repaired = repair_result(
            _result(" Result?", " 3", " hours."), "Result: three hours."
        )
        assert _words(repaired)[0] == "Result:"

    @pytest.mark.parametrize(
        "script",
        ['"Worth it?", he asked.', "(Worth it?). No.", "**Worth it?**: yes."],
    )
    def test_a_script_question_behind_other_marks_stays(self, script):
        repaired = repair_result(_result(" Worth", " it?", " No."), script)
        assert _words(repaired)[1] == "it?"

    def test_a_real_question_and_an_unmatched_word_stay(self):
        script = "Is it worth it? Result: skip it."
        repaired = repair_result(
            _result(" Is", " it", " worth", " it?", " Honestly?", " Skip", " it."),
            script,
        )
        assert _words(repaired)[3:5] == ["it?", "Honestly?"]

    def test_a_real_question_is_not_counted_as_a_repair(self, caplog):
        with caplog.at_level("INFO", logger="src.video.transcript_repair"):
            repair_result(_result(" Worth", " it?"), "Worth it?")
        assert "repaired" not in caplog.text

    def test_other_punctuation_is_left_as_heard(self):
        repaired = repair_result(_result(" Fine,", " skip", " it"), "Fine. Skip it.")
        assert _words(repaired) == ["Fine,", "skip", "it"]

    def test_no_script_restores_nothing(self):
        assert _words(repair_result(_result(" Result?"))) == ["Result?"]


@pytest.mark.req("REQ-VID-204")
class TestMergedNumbers:
    SCRIPT = "Then the count fell to 300 in 2021, and to just 90 by 2024."

    def test_a_merged_numeral_takes_the_script_s_words(self):
        heard = _result(" fell", " to", " 321", " and", " to", " 90")
        out = repair_result(heard, self.SCRIPT)
        assert _words(out) == ["fell", "to", "300", "in", "2021,", "and", "to", "90"]
        words = out["segments"][0]["words"]
        # The three words share the heard word's time, 2.0 s to 2.5 s.
        assert [(w["start"], w["end"]) for w in words[2:5]] == [
            (2.0, 2.167),
            (2.167, 2.333),
            (2.333, 2.5),
        ]
        assert words[5]["start"] == 3.0

    def test_a_number_written_another_way_stays_as_heard(self):
        heard = _result(" fell", " to", " three", " hundred", " in", " 2021,")
        assert _words(repair_result(heard, self.SCRIPT))[2:4] == ["three", "hundred"]

    def test_words_heard_differently_without_numbers_stay(self):
        heard = _result(" fell", " to", " 300", " in", " 2021,", " and", " so", " 90")
        assert _words(repair_result(heard, self.SCRIPT))[5:7] == ["and", "so"]

    def test_a_long_span_is_not_rewritten(self):
        script = "We sold 5 units on Monday and 7 units on Tuesday."
        heard = _result(" We", " sold", " 12", " things", " across", " the", " week.")
        assert _words(repair_result(heard, script)) == [
            "We",
            "sold",
            "12",
            "things",
            "across",
            "the",
            "week.",
        ]

    def test_the_segment_text_follows_the_words(self):
        heard = _result(" fell", " to", " 321", " and")
        heard["segments"][0]["text"] = " fell to 321 and"
        out = repair_result(heard, self.SCRIPT)
        assert out["segments"][0]["text"] == " fell to 300 in 2021, and"

    def test_no_script_restores_nothing(self):
        heard = _result(" fell", " to", " 321")
        assert _words(repair_result(heard)) == ["fell", "to", "321"]

    def test_a_span_across_a_segment_break_stays_as_heard(self):
        heard = {
            "segments": [
                {
                    "words": [
                        {"word": " fell", "start": 0.0, "end": 0.5},
                        {"word": " to", "start": 0.5, "end": 1.0},
                        {"word": " 3", "start": 1.0, "end": 1.5},
                    ]
                },
                {
                    "words": [
                        {"word": " 21", "start": 1.5, "end": 2.0},
                        {"word": " and", "start": 2.0, "end": 2.5},
                    ]
                },
            ]
        }
        out = repair_result(heard, "fell to 300 in 2021, and")
        assert out == heard

    def test_each_repair_is_logged_with_its_time(self, caplog):
        heard = _result(" fell", " to", " 321", " and")
        with caplog.at_level("INFO"):
            repair_result(heard, self.SCRIPT)
        assert "at 2.00s: heard '321', shown '300 in 2021,'" in caplog.text


def test_the_input_is_not_mutated():
    result = _result(" 20", " %")
    before = json.dumps(result)
    repair_result(result)
    assert json.dumps(result) == before


class TestTheWhisperStep:
    """The repair reaches both the flat list and the saved transcript."""

    RESULT = {
        "text": " Result? Up 20 % for $5 dollars.",
        "segments": [
            {
                "text": " Result? Up 20 % for $5 dollars.",
                "start": 0.0,
                "end": 4.0,
                "words": [
                    {"word": " Result?", "start": 0.0, "end": 0.5},
                    {"word": " Up", "start": 0.6, "end": 0.9},
                    {"word": " 20", "start": 1.0, "end": 1.4},
                    {"word": " %", "start": 1.4, "end": 1.8},
                    {"word": " for", "start": 1.9, "end": 2.2},
                    {"word": " $5", "start": 2.3, "end": 2.8},
                    {"word": " dollars.", "start": 2.8, "end": 3.4},
                ],
            }
        ],
    }

    async def _run(self, tmp_path: Path, **kwargs) -> tuple[list[str], str]:
        audio = tmp_path / "voice.wav"
        audio.write_bytes(b"RIFF")
        transcript = tmp_path / "whisper.json"
        settings = WhisperSettings(
            enable_resource_monitoring=False, enable_resource_cleanup=False
        )
        with (
            patch.object(stt, "WHISPER_AVAILABLE", True),
            patch.object(stt, "_load_whisper_model", return_value=object()),
            patch.object(stt, "_prepare_transcription_options", return_value={}),
            patch.object(stt, "_log_audio_file_info", return_value=None),
            patch.object(stt, "_get_audio_duration", return_value=10.0),
            patch.object(
                stt,
                "_transcribe_with_monitoring",
                AsyncMock(return_value=self.RESULT),
            ),
        ):
            timings = await stt.generate_subtitles_with_whisper(
                audio,
                tmp_path,
                settings,
                "Result: up 20% for $5.",
                transcript_out_path=transcript,
                timing_smoothing_config={"enabled": False},
                **kwargs,
            )
        saved = json.loads(transcript.read_text())
        return [t["word"] for t in timings or []], " ".join(_words(saved))

    async def test_both_outputs_carry_the_repairs(self, tmp_path):
        flat, saved = await self._run(tmp_path)
        assert flat == ["Result:", "Up", "20%", "for", "$5."]
        assert saved == "Result: Up 20% for $5."

    async def test_the_switch_leaves_the_transcript_as_heard(self, tmp_path):
        flat, saved = await self._run(tmp_path, repair_transcript=False)
        assert flat == ["Result?", "Up", "20", "%", "for", "$5", "dollars."]
        assert saved == "Result? Up 20 % for $5 dollars."


class TestTheSwitchReachesTheCall:
    def test_the_bundled_setting_is_on_and_survives_the_merge(self):
        merged = config.get_profile_merged_settings("slideshow_stock", {})
        assert merged.subtitle_settings.repair_transcript is True

    def test_the_base_builder_names_it(self):
        """The builder enumerates keys, so a `false` it does not name is lost."""
        source = Path("src/video/config/core_models.py").read_text()
        assert '"repair_transcript": ss.get("repair_transcript"' in source

    def test_the_call_site_reads_it(self):
        source = Path("src/video/subtitle_utils.py").read_text()
        assert 'repair_transcript=subtitle_settings.get("repair_transcript"' in source
