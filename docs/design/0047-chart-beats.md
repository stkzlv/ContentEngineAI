# 0047. Chart beats drawn from a data file

- **Status:** Accepted
- **Issue:** #951
- **Requirements:** REQ-VID-184 to REQ-VID-189

## Context

A commentary video built on a count over time, or on one number against another, has nothing to show but stock footage. The producer already draws full frames of its own for tutorial steps (the step screens, drawn with PIL and timed from the word timings). A chart is the same route with data in place of a step list.

Design 0046 adds beat plans, where each beat is tied to the script's words and has one source. This design adds the `chart` source.

## Goals

- A beat can be a chart drawn from a CSV file, in the render's frame size and fonts.
- Each value appears on the word that says it.
- No number reaches the screen that the file does not hold.
- A number the script says under the chart is compared with the file before voicing.

## Non-goals

- A general plotting layer: no axes options, legends, stacked or grouped series, or more than one `y` column.
- Charts on product or tutorial videos.
- Fetching data. The file is supplied with the topic.

## Design

### The beat

```yaml
- at: "fell by half"
  chart:
    data: counts.csv        # path relative to the topics file
    x: year
    y: questions
    form: bars              # bars | line | count
    title: "Questions per year"
    highlight: ["2021", "2024"]
    cover: true             # this chart's last frame is the cover
```

`form: count` shows one value counting up from zero; it takes one `highlight` row, or the last row.

### Code

- **Loading.** The file is read with the `csv` module. A missing file or column, a `y` value that is not a number, more rows than the form holds (`chart.max_points`, default 12), or a `highlight` value absent from the `x` column is refused when the plan is validated, before any voice call.
- **Drawing.** A chart module draws frames with PIL from a small spec (points, labels, highlight, palette), beside the step-screen drawing and sharing its fonts and safe areas. The chart sits above the caption block. Labels are direct (on the bar or the point), and the palette has at most three colours from the render's style: one for the series, one for the highlight, one for text.
- **Reveal.** Values are revealed in `x` order across the beat. Where the script under the beat names a value, that value's reveal ends before the word that says it ends, read from the word timings. A count-up finishes before its word. Where no value is named, the reveal is spread evenly and ends at two thirds of the beat.
- **Number check.** Each number in the script between the beat's `at` and the next beat's `at` is compared with the file's `y` values and the `x` labels. A number the file lacks is reported before voicing, through the same report as unsourced numbers (design 0046), under the same `report` or `stop` setting.
- **Cover and closing card.** With `cover: true`, the chart's last frame is written as the render's cover frame; it wins over a cover beat chosen from script options (design 0046), since it is the author's explicit choice. The last chart's last frame holds to the end of its beat, so a plan can end on it.
- **Storage.** The beat's entry in `temp/beat_plan.json` holds the data file's hash, the points drawn and each value's reveal time.

### Model

Where a beat gives `data` and no `x`, `y` or `form`, and `charts.propose_spec` is on (its own switch and model key, per the contract in design 0046), a model proposes the form, the columns, a title and the rows to highlight. It sees the beat's line, the file's header and its first rows, never the full file. Code checks the proposal against the file with the loading rules above. A refused proposal falls back to `bars` over the first numeric column, with the topic's title, and the decision file records it. With the switch off, a chart beat without a spec is refused.

### Tests

- A ten-row CSV draws a bar chart whose frames differ across the reveal and whose last frame shows every value.
- A highlighted value named in the script is on screen before its word ends, against fixed word timings.
- A missing column, a text value in `y` and an unknown highlight row are each refused with the reason.
- A script number that differs from the file is reported.
- A model proposal naming a column the file lacks falls back to `bars`.

## Alternatives considered

- **matplotlib.** A new heavy dependency whose default look does not match the render's fonts and caption block, and whose animation writes through its own encoder.
- **HTML rendered in Chromium.** The caption engine already starts a browser, but a second browser pass per chart adds memory to a render that peaks near the cap.
- **A model that writes the chart from the script.** It could draw a number no source holds. The file is the only source of numbers.

## Rollout

A chart is drawn only where a plan names one, so the source needs no switch. The model proposal sits behind `charts.propose_spec`, which ships off.

Depends on #949.

Remove the switch when: no switch of its own.

## Open questions

- Whether `line` needs a different reveal (drawn left to right) from `bars` (one bar at a time).

## As built

The first release builds the `chart` source with its three forms, the loading rules, the reveal, the number check, the cover and the stored record (REQ-VID-184 to 187, 189). The model proposal (REQ-VID-188, `charts.propose_spec`) is still to build, under #951.

- **Two drawings.** The visuals step draws the finished chart as the plan's still (`temp/beat_chart_N.png`, with the file's hash in the record), since the reveal needs the beat's time on screen and the word timings, which exist only after transcription. Assembly then draws `temp/beat_chart_N.mp4` at 30 fps, one transition longer than the beat like every planned segment, and the record gets each point's `shown_at` and the rows the script names. A rerun compares the file's hash with the record's and draws the chart again when the file changed; assembly refuses a clip from a file that changed after gathering. The topic loader checks everything but the row cap, which is `charts.max_points` and is checked before voicing.
- **Named values are read from the script, not the transcript.** The numbers in the script's words under the beat are matched by value to the drawn rows, and each one's time is the start of its first word, through the same script-to-transcript alignment that places the beats. A value is in 0.05 s before its word starts, which is earlier than the design's "before the word ends". The first build read numbers from the transcript, and on a verification render Whisper heard "300 in 2021" as "321", so the 2021 bar came in after its words.
- **A scale word changes the value.** Numbers match by value, so "300 thousand" is 300000 and names no row of 300. A file in thousands is said as "300", or the file holds the full values.
- **`line` has the same reveal as `bars`**: each segment grows toward its point, and the point and its label appear when it lands. This settles the open question.
- **Placement.** The chart is a frame-sized drawing placed like any media of the profile, as a card beat is, so on a profile that insets visuals it is shown inset over the fill.
- **The freeze check** takes each chart beat's span from the plan as a planned hold (design 0049).
- **Settings.** `charts.max_points` (default 12) and `charts.reveal_sec` (default 0.5).

Measured on a stock render of a three-beat commentary topic with a ten-row file: the chart beat ran 7.84 s; the 2021 bar was in 0.05 s before "300 in 2021" began and the 2024 bar before "90"; the cover was written at the chart's last frame (12.3 s); the freeze check passed with the chart's span as a hold. Timing the beats and drawing and encoding the 7.84 s clip at 1080x1920 took 3 s.

