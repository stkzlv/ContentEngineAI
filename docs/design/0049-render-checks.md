# 0049. Checks on the finished render

- **Status:** Accepted
- **Issue:** #954
- **Requirements:** REQ-VID-190 to REQ-VID-197

## Context

After assembly the producer probes the file: it exists, it has a duration, and the subtitle step ran. A render that is quiet, holds a frozen frame, plays black for two seconds, draws two caption groups at once, or drops a word in the final mix passes, and the defect is found by watching the video.

Each of these can be measured from the file with FFmpeg filters and the transcription the producer already runs.

## Goals

- One step that measures the finished file and writes what it measured.
- Defects a filter can find are reported with their times.
- Two defects are corrected without a re-render: loudness and the streaming layout.
- A model looks at frames only for what a filter can't see, and its findings never fail a run.

## Non-goals

- Judging whether the video is good.
- Re-rendering. A check reports, or corrects with the video stream copied.
- Checks on the published post; the publisher verifies those.

## Design

### The step

`check_render` is a pipeline step after the captions are burned, in `VALID_STEPS` and runnable alone with `--step check_render`. It writes `render_checks.json` beside the final file: one entry per check with the measured value, the limit, `pass`, `fail` or `corrected`, and the times of each finding. `render_checks.enabled` turns the step on.

### Code

| Check | How it is measured | Finding |
|---|---|---|
| `loudness` | `ebur128`, integrated loudness and true peak | Outside the mix target by more than `loudness_tolerance_lu` (default 1.0) |
| `black` | `blackdetect` | Any black stretch of 0.5 s or more, with its start and length |
| `freeze` | `freezedetect` | A frozen stretch longer than `max_freeze_sec`, outside planned holds |
| `faststart` | the position of the `moov` atom | The index is after the media data |
| `caption_overlap` | the caption segments as burned (open question) | Two caption groups on screen at once |
| `words` | the final mix transcribed, against the script | A changed or missing word, with its time |
| `length` | the container duration | Outside the content kind's target length |

- **Planned holds.** A still image, a text card and a chart's held frame freeze on purpose. The step reads their times from the stored timeline (`temp/beat_plan.json` where a plan exists, the assembly's input list otherwise) and ignores freezes inside them.
- **Corrections.** With `render_checks.correct` on, a loudness finding is corrected by a gain change with the video stream copied, and the file is measured again; the report holds both values. A file without the index first is remuxed. Neither re-encodes video.
- **Caption overlap.** The check reports caption groups on screen at once. It fixes nothing, since this step re-renders nothing; which file it reads is an open question.
- **Words.** The final mix is transcribed with the model the caption step uses and compared with the script by the comparison the performed-voice word check uses, so numerals written for spelled-out numbers and segment edges are not findings.
- **Failing.** `render_checks.fail_on` lists the checks whose `fail` ends the run with an error (default: none). Every other finding is logged and reported, and the run continues.

### Model

With `render_checks.frame_review` on, the step builds a contact sheet of evenly spaced frames and a vision model returns findings from a fixed list: text cut off at the frame edge, a caption over a title, a clip that contradicts its line, an empty frame. Each finding names a frame. A finding outside the list is dropped. Findings are written to the report under `frame_review` and never fail a run, whatever `fail_on` says. The call follows the contract in design 0046.

### Tests

- A fixture 3 LU under target is corrected, and the report shows both measurements.
- A fixture with a two-second black stretch is reported with its time.
- A freeze inside a planned hold is not a finding; the same freeze outside one is.
- A file with the index last is remuxed and its video stream is byte-identical.
- `fail_on: [black]` fails the run on the black fixture; an empty list does not.
- A model finding outside the fixed list is dropped.

## Alternatives considered

- **Run the checks inside the assembly step.** A check that fails would lose the assembled file, and the checks could not be rerun alone.
- **Normalise loudness for every render.** The mix already targets a level. Correcting only a miss leaves the mix as built and records that it missed.
- **A vision model as the only check.** It can't measure loudness, and it costs a call for what `blackdetect` answers exactly.

## Rollout

The step ships on with `correct` on: it adds a report and changes a file only when the file misses its own target. `frame_review` ships off. Turn `frame_review` on after its findings on a sample of renders are read against the videos. Add a check to `fail_on` once it has produced no false finding over a sample.

Remove the switch when: `render_checks.enabled` and `correct` stay as options, since a run on a slow machine may skip the second transcription.

## Open questions

- Which file the caption-overlap check reads. The pycaps engine separates overlapping segments in memory (REQ-VID-171) and writes no timings; the Whisper file on disk is the input before separation. The burn step likely has to write the segments as burned, for every engine.
- Whether `words` reuses the caption step's transcription when the final mix differs from the voiceover only by the bed.

## As built

The first release builds the step, `loudness`, `black`, `freeze`, `faststart`, `length` and `fail_on` (REQ-VID-190 to 193, 196, and the length half of 195). `caption_overlap`, `words` and `frame_review` (REQ-VID-194, the word half of 195, 197) are still to build, under #954.

- **The report** is `temp/render_report.json`, not a file beside the video: the other step records are in `temp/`, and the render record already keeps that name from there (design 0050).
- **Loudness** is measured with `loudnorm`'s analysis rather than `ebur128`. Both are EBU R128 measurements; `loudnorm` also returns the values its second pass needs. The correction is that second pass, linear where the true-peak limit allows, so a render whose mix already sits at the peak limit still reaches the target. A plain gain can't: the mix's single pass ends at the peak limit and short of the target.
- **Planned holds** come from `temp/visual_timeline.json`, which the assembler writes from its segment list and crossfade offsets, not from the beat plan: every render has a timeline and most have no plan. Stills, drawn cards among them, and step screens are holds, and so is each chart beat's span from `temp/beat_plan.json`, since its values hold still between reveals. A black stretch is a hold for the freeze check, so a black stretch is reported once.
- **Length** is judged against the spoken target (`target_length`, or the profile's override) widened by `length_tolerance_sec` each side, since the video runs past the voice by the outro.
- **The burn marker** is moved onto a corrected file, or `--step burn_pycaps_subtitles` would burn the captions again.

Measured on a stock render of a three-sentence commentary topic, 10.7 s long. The step took 2.1 s. The mix came out at -15.07 LUFS with a true peak of -1.47 dB. The correction brought it to -14.64 LUFS, inside the tolerance, with the peak unchanged, and the video stream was copied. The assembled file had its index last (the assembler sets no `movflags`), and the loudness pass wrote it first. The timeline gave eight stills as holds. Analysed again without holds, the file showed no freeze: still motion moves every still on this profile. The length check reported 10.7 s against an accepted 32-48 s, a true finding for a script that short. A later `--step burn_pycaps_subtitles` found the moved marker and skipped the burn.

