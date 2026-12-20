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

<!-- When the feature is built, append an "As built" section: what differs from the design, and the measurements taken. -->
