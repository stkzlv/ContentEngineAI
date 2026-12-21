# Video requirements

Ids use the prefix `REQ-VID`. The format and the statuses are described in [the requirements index](README.md).

## Video assembly

- **REQ-VID-001** `shipped` The producer sets a render's duration from the voiceover length.
- **REQ-VID-002** `shipped` After assembly, the producer logs a warning when the final video's duration differs from the voiceover by more than `video_duration_tolerance_sec` (default 1 second); the check never fails the render.
- **REQ-VID-159** `shipped` The producer records the final video's duration in seconds in the run state and in the render's row of the render-choices record, which the analytics report reads.
- **REQ-VID-160** `shipped` When a render carries background music and its duration exceeds `video_settings.music_claim_ceiling_sec` (default 60, 0 turns the check off), the producer logs a warning naming the duration, the ceiling and the music source and records it in the run state; the check never fails the render.
- **REQ-VID-003** `shipped` When a render shows still images, it divides the voiceover duration evenly across them, so each image's time on screen follows the image count rather than a fixed length.
- **REQ-VID-004** `shipped` When the visuals are shorter than the voiceover, the render stretches the images and loops the videos; it never repeats an image.
- **REQ-VID-005** `shipped` The render joins consecutive media elements with a crossfade.
- **REQ-VID-006** `shipped` When an image doesn't fill the 9:16 frame, the render surrounds it with a blurred, darkened copy of the same image by default (`image_background_fill: blur`); a profile can select a solid colour instead.
- **REQ-VID-007** `shipped` When an input image or video is larger than `max_image_input_edge` on its longest edge (default 2560 px, 0 disables the bound), the render downscales it before assembly.
  - Why: a full-resolution photo can exceed the render's memory cap in decoding alone.
- **REQ-VID-008** `shipped` If a render exceeds its total time budget (`pipeline_timeout_sec`), the producer stops it and reports the product as timed out.
- **REQ-VID-009** `shipped` Final assembly has its own timeout (`final_assembly_timeout_sec`), which sits inside the render's total time budget.
- **REQ-VID-010** `shipped` Where still motion is on, every still image carries slow, jitter-free motion whose direction varies per image and per product, so no render contains a static still.
- **REQ-VID-011** `shipped` Where a profile's ending is `peak`, a render ends on its last spoken word with no silent or fading tail; with `loop`, an image-only render's last frame also matches its first.
- **REQ-VID-012** `shipped` Where sound effects are on, sparse effects mark three beats (the hook on the first frame, the reveal, the call to action), drawn per product from a pool, capped per 10 seconds and mastered with the rest of the mix.
- **REQ-VID-013** `shipped` Where beat snapping is on, visual cuts move to the nearest music beat within a small window without changing caption timing.
- **REQ-VID-014** `partial` Every render produces a cover image, a JPEG at the video's resolution (1080x1920 bundled) beside it, showing the video's opening visual with the hook headline inside the centred 3:4 area, and records the cover's time in the video.
  - Why: the publisher is to send it to Instagram and TikTok, and YouTube Shorts none (REQ-PUB-154 to REQ-PUB-159), and a profile grid crops a cover to its centred 3:4 area (Instagram's since January 2025).
  - Gap: with the hook overlay off the cover is a plain frame with no headline. Accepted: every bundled profile has the hook overlay on (only the held `pre_motion_only` cold-open look turns it off, REQ-VID-169), and a headline drawn only on the cover image would reach Instagram but not TikTok, which takes a frame time.
- **REQ-VID-015** `shipped` Where image curation is on, a product render prefers clean product images over text-heavy seller infographics, using text-heavy ones only when too few clean images exist.
- **REQ-VID-016** `shipped` Where `video_settings.lead_with_listing_video` is on, a product render with a scraped clip opens on the listing's own video: the first scraped clip, which is the listing's when the page lists one and `image_config.use_image_data` is on (REQ-SCR-086), moves to the start of the timeline the assembly mode built, with every segment's length kept. A timeline the assembly mode built without that clip is unchanged, and the render records whether the clip opened it.
- **REQ-VID-127** `shipped` The final video is a 1080x1920 H.264 MP4 in yuv420p at 30 fps, with AAC audio at 192 kbps and 48 kHz.
- **REQ-VID-128** `shipped` Where a profile's `enable_format_normalization` is on (the default), the producer converts each input video clip to H.264, 30 fps and yuv420p before assembly.
- **REQ-VID-129** `shipped` After assembly, the producer probes the final video and logs a warning when the video or audio stream is missing or the captions match the script below `subtitle_similarity_threshold`; the check never fails the render.
- **REQ-VID-146** `shipped` A render applies no colour grade or stylistic filter to product or stock visuals; the only colour change darkens the blurred backdrop behind a visual that doesn't fill the frame.
- **REQ-VID-166** `shipped` Where a narrator identity sets `title_card: false`, renders of its kind have no hook title card, whatever `video_settings.hook_overlay` sets.
- **REQ-VID-167** `shipped` Where a series sets `verdict_beat.enabled`, the render shows a stamp card with the topic's verdict label from the first word of the sentence the script step names as the verdict, or the label's first spoken mention after the opening line, and never before the hook overlay ends; with neither, or with no word timings, the card is skipped and the skip is logged.
- **REQ-VID-168** `shipped` Where a series sets `credit_commenter` and the topic names a `credit`, the render shows a lower-third line naming the commenter while the claim is spoken; with no word timings, or an opening line with no `{claim}` slot, the line is skipped and the skip is logged.

## Image positioning

- **REQ-VID-017** `shipped` The render scales each image to a configurable share of the frame width (`image_width_percent`, default 100%).
- **REQ-VID-018** `shipped` The render centres each image horizontally.
- **REQ-VID-019** `shipped` The render centres each image vertically by default; a profile can align it to the top with a configurable offset.
- **REQ-VID-020** `shipped` The render preserves each image's aspect ratio by default.
- **REQ-VID-021** `shipped` The render places a product image so it never overlaps the caption block, wherever the caption engine puts the block.

## Video positioning

- **REQ-VID-022** `shipped` The render centres video content vertically by default; a profile can align it to the top with an offset (default 10%).
- **REQ-VID-023** `shipped` Video content takes a configurable share of the frame height (`video_content_height_percent`, default 75%).
- **REQ-VID-024** `shipped` A profile selects how a video whose aspect differs from the frame is fitted: letterbox, crop-to-fit, blur-fill, or smart-scale (crop when the aspect ratios are within 10%, blur-fill otherwise).
- **REQ-VID-025** `shipped` A profile selects the assembly mode: sequential, single-best, mixed-media or video-first-fallback.

## Render audio

- **REQ-VID-026** `shipped` The render drops the source videos' audio; the mix is the voiceover and the background music.
- **REQ-VID-027** `held` Where a signature sting is configured, the render plays it at the start or the end of the video, mastered with the rest of the mix.
  - On when: `audio_settings.signature_sting` is set to a local file in an installation's config overlay. The shipped config carries none (decision 0017).

## Caption step

- **REQ-VID-028** `shipped` If the subtitle step leaves no caption source, the render fails and the error names each path it looked for.
- **REQ-VID-029** `shipped` On the pycaps engine, the subtitle step accepts a transcript only when the current run wrote it.
  - Why: the transcript path is the same across runs, so a leftover file would caption a script that is no longer being narrated.
- **REQ-VID-130** `shipped` The producer takes caption word timings from a local Whisper transcription of the voiceover.
- **REQ-VID-131** `shipped` The Whisper time limit is `whisper_settings.base_timeout_sec` plus the audio length times `duration_multiplier`, capped at `max_timeout_sec` and at what remains of the render's time budget (`pipeline_timeout_sec`).
  - Why: without the outer cap a long transcription spends the render's budget and the timeout is reported against a later step.
- **REQ-VID-132** `shipped` If Whisper times out, the producer retries it with the limit widened by `timeout_retry_multiplier`, at most `timeout_retry_attempts` times, and stops retrying once the cap keeps the limit from widening.
- **REQ-VID-133** `shipped` Where Google Cloud STT is enabled with valid credentials, it supplies the word timings when Whisper is unavailable or returns none.
- **REQ-VID-163** `shipped` When no word timings are available, FFmpeg-engine captions are timed from the script text, and every word of the script appears in a caption: when the captions' durations, each at least `min_duration`, add up past the audio, all of them shrink by the same factor so the last one ends with the audio.
- **REQ-VID-030** `shipped` When a run produces no captions on purpose (captions disabled, or the engine unavailable under a skip policy), the subtitle step records why, so a resume can tell it from a step that produced nothing by accident.

## Caption engines

- **REQ-VID-031** `shipped` The pycaps engine is the bundled default caption engine.
- **REQ-VID-032** `shipped` A profile, or a run through `--subtitle-engine`, selects the caption engine (`pycaps` or `ffmpeg`).
- **REQ-VID-033** `shipped` If pycaps is not installed and the fallback policy is `fallback_ffmpeg` (the bundled policy), the render uses the FFmpeg engine without manual intervention, detected before assembly.
- **REQ-VID-034** `shipped` The producer records the caption engine a run resolved in the run state.
- **REQ-VID-035** `shipped` The pycaps engine burns word-by-word karaoke captions after assembly, with per-word CSS animation and template-driven styling.
- **REQ-VID-036** `shipped` Where AI word tagging is on, the pycaps engine highlights the words a language model picks per segment.
- **REQ-VID-150** `shipped` Where AI word tagging is on and `pycaps.ai_tag_prompt_override` is set (the bundled value), the tagger is asked for about 15% of the words, chosen from prices, numbers, product nouns, outcome verbs and factual superlatives, and never articles, prepositions, auxiliaries, absolute praise words or a whole sentence.
- **REQ-VID-134** `shipped` If AI word tagging fails for a segment, `pycaps.ai_tagging_on_error: skip` (the bundled value) burns that segment without highlights, and `raise` hands the failure to the caption fallback policy.
- **REQ-VID-135** `shipped` If AI word tagging is on and the Gemini key is missing, the producer logs a warning and burns the captions without AI highlights.
- **REQ-VID-037** `shipped` The pycaps engine renders one caption track of up to two lines and has no two-part mode.
- **REQ-VID-038** `shipped` The FFmpeg engine burns SRT or ASS captions during assembly and supports two-part mode, karaoke and every positioning anchor.
- **REQ-VID-039** `shipped` If a pycaps burn fails under the `raise` fallback policy, the render aborts.
- **REQ-VID-040** `shipped` If a pycaps burn fails under the `warn_and_skip` policy, the render keeps the video without captions; no other policy produces a caption-less video.
- **REQ-VID-041** `shipped` If a pycaps burn fails under `fallback_ffmpeg` with a transcript and a video on disk, the render burns the captions with the FFmpeg engine; a missing transcript or video still aborts.
- **REQ-VID-042** `shipped` The pycaps engine renders with the CSS renderer by default; the pictex renderer is selectable for runs without a browser.
  - Why: pictex renders glows and soft shadows differently, so the bundled templates look as designed only on the CSS renderer ([decision 0011](../decisions/0011-pictex-renders-word-gaps.md)).
- **REQ-VID-043** `shipped` The pycaps engine picks one template per product, the same on every run, from a configurable pool (bundled: `explosive`, `word-focus`).
- **REQ-VID-044** `shipped` Where `force_sentence_case` is on (the bundled default), pycaps captions keep the transcript's casing whatever the template sets.
- **REQ-VID-045** `shipped` Where `mute_template_sound_effects` is on (the bundled default), caption templates add no sound to the render.

## Caption positioning

- **REQ-VID-046** `shipped` Captions anchor to the top, centre or bottom of the frame, or above or below the content.
- **REQ-VID-047** `shipped` Captions sit a configurable margin from their anchor edge (default 4%).
- **REQ-VID-048** `shipped` Captions align left, centre (default) or right.
- **REQ-VID-049** `shipped` The render positions captions relative to the actual bounds of the media on screen.
- **REQ-VID-050** `shipped` Caption boundaries avoid the TikTok, YouTube Shorts and Instagram Reels interface overlays (see [platform safe zones](../explanation/platform-safe-zones.md)); the zone is set globally and per profile, where a profile sets only the boundaries that differ.
- **REQ-VID-051** `shipped` The FFmpeg engine clamps caption position to the safe zone, keeping a caption's lowest pixel above the bottom boundary, and honours per-profile safe-zone overrides.
- **REQ-VID-052** `shipped` The pycaps engine limits caption width so centred text stays clear of the right-side boundary; it doesn't enforce the vertical boundaries.
- **REQ-VID-053** `shipped` The pycaps engine places the caption block as a lower third by default, its bottom at 75% of the frame height, below the safe-zone bottom of 65%.
  - Why: the centred source video on the product-video profiles ends near 66% of the frame ([decision 0010](../decisions/0010-pycaps-captions-sit-low.md)).
- **REQ-VID-054** `shipped` The pycaps engine keeps the template's own alignment unless the profile overrides it.

## Caption text

- **REQ-VID-055** `shipped` Captions use a bold sans-serif font of weight 700 or more.
- **REQ-VID-056** `shipped` The caption font size follows the caption engine: SRT captions are `font_size_percent` of the frame height (bundled 7.5%, about 144 px on 1920) times `font_size_scale` (0.5 to 2.0, default 1.0, `--font-size-scale`); ASS captions are 4% of the frame height times `font_size_scale`, at most 100 px; pycaps captions take their template's size.
- **REQ-VID-057** `shipped` Caption colours follow the caption engine and template, with no background box behind a whole caption: the FFmpeg style presets draw a white fill (or one drawn from `color_pool` where `randomize_colors` is on) with an opaque black outline of 2-4 px by preset, and where the karaoke effect is on, black text with a white outline fills yellow as each word is spoken; pycaps templates keep their own looks (`explosive` a yellow fill with an orange glow, `word-focus` a white fill with a black shadow and an orange box behind the active word), with the outline of REQ-VID-158 where it is on.
- **REQ-VID-158** `shipped` Where the caption outline is on, the pycaps engine draws an opaque black outline of the configured width round each caption word, in place of the template's text shadow.
- **REQ-VID-058** `shipped` A caption holds at most 2 lines, each at most 80% of the frame width; on the FFmpeg engine a line also holds at most `max_words_per_line` words (bundled 3), while the pycaps engine splits lines by the template's character count.
- **REQ-VID-136** `shipped` On the FFmpeg engine, a caption line also holds at most `max_line_length` characters (bundled 30, `--max-line-length`).
- **REQ-VID-059** `shipped` A caption segment lasts between 0.6 s and 2.5 s.
- **REQ-VID-060** `shipped` Each narration word appears slightly before its audio onset, by a configurable lead.
- **REQ-VID-061** `shipped` The first few words of the opening hook get an extra lead on top of the base lead; the lead and the number of words are configurable per render.
- **REQ-VID-062** `shipped` Captions never split or alter a number: thousands separators, decimals and hyphenated tokens stay whole and keep their punctuation.
- **REQ-VID-170** `shipped` Where `subtitle_settings.repair_transcript` is on (the bundled default), captions join a percent sign to its number, drop a spoken currency unit after an amount that already carries its sign, and show the script's punctuation on a word the transcription ended with a question mark where the script ends that word in other punctuation; a render that repairs anything logs the count of each repair.
- **REQ-VID-204** `shipped` Where `subtitle_settings.repair_transcript` is on and the render has a script, if a short run of heard words and the script's words at the same place both hold numbers and the values differ ("300 in 2021" heard as "321"), the captions show the script's words, sharing the heard words' time.
- **REQ-VID-171** `shipped` Where `subtitle_settings.pycaps.separate_segments` is on (the bundled default), two pycaps caption segments that overlap in time are cut at one point, the next segment's start, but not before the outgoing segment has been on screen 0.2 s and its last word 0.1 s, and no later than the outgoing segment's end: the outgoing segment ends there and the incoming one, with any of its words that started earlier, starts there. A cut at the incoming segment's own start stands whatever that segment's length. Where a later cut would leave the incoming segment under 0.1 s, the cut moves earlier, to no less than 0.1 s into the outgoing segment's last word; a pair that cannot give both segments 0.1 s is left alone, and the outgoing segment is then cut against the segment after it. A render that moves a break logs how many.
- **REQ-VID-063** `shipped` Where timing smoothing is on (the bundled default), caption word timings get a minimum time on screen per word (default 0.12 s), gaps shorter than a threshold merge into the preceding word (default 0.08 s), and the last word of a segment is held (default 0.2 s).
- **REQ-VID-147** `shipped` Captions carry no emoji: they come from the transcription of a voiceover whose script has its emojis removed, and no bundled caption template or style preset adds one.
- **REQ-VID-156** `deprecated` A caption segment's reading rate stays at or below a configured characters-per-second cap, and a segment over the cap merges into its neighbour.
  - Why: karaoke captions are on screen for as long as the voice takes to say them, so their rate is the voice's ([decision 0015](../decisions/0015-karaoke-captions-follow-the-voice.md)).
- **REQ-VID-157** `shipped` Captions and their lines prefer to break at phrase boundaries rather than inside a noun phrase or a product name. With `pycaps.phrase_breaks` on (the bundled default), pycaps caption segments prefer to end after punctuation or before a word that opens a phrase, and avoid ending after an article, preposition or auxiliary or inside a name, within the template's character limits; when every break that fits is one to avoid, the segment ends where the limit falls. With `subtitle_settings.phrase_breaks` on (the bundled default), the FFmpeg engine's Whisper-timed and script-timed captions end the same way when a word, character, width or duration limit stops them, keeping at least two words per caption. With `pycaps.phrase_line_breaks` on (the bundled default), a line inside a pycaps segment prefers the same breaks and avoids the same words, choosing among ends no later than where it would wrap by width, and only when the words it moves down still fit in the same number of lines.

## Two-part captions

- **REQ-VID-064** `shipped` Where two-part mode is on (FFmpeg engine only), the upper line shows a static link above the content.
- **REQ-VID-065** `shipped` Where two-part mode is on, the lower line shows the voiceover-synced transcription below the content.
- **REQ-VID-066** `shipped` Where two-part mode is on, both lines reposition for each visual segment.
- **REQ-VID-067** `shipped` Where two-part mode is on, the upper line shows only during detected call-to-action windows, or for the whole video when `use_full_duration` is set.

## Link line

- **REQ-VID-068** `shipped` Where `video_settings.upper_line.enabled` is set, the render draws a static line (the affiliate link, the link-in-bio address, or custom text) above the visual for the whole video, under either caption engine.
- **REQ-VID-069** `shipped` If the link line resolves to nothing or is estimated wider than the frame allows, the render skips it and logs why.

## Style presets

- **REQ-VID-070** `shipped` The FFmpeg engine offers the style presets minimal, modern (default), bold, animated and random.
- **REQ-VID-071** `shipped` The caption effects are karaoke (word-by-word highlight), fade and typewriter.
- **REQ-VID-072** `shipped` A render uses one caption effect, chosen deterministically from the product id.
- **REQ-VID-073** `shipped` Where randomisation is on, the caption font and colour pair are drawn from curated pools.
- **REQ-VID-148** `shipped` No bundled caption template or style preset flashes, and none scales a word beyond 1.1x: the `explosive` template's word zoom peaks at 1.10x, and `word-focus` has no animation.
- **REQ-VID-149** `shipped` A render's captions use at most three highlight colours, since one caption template or one colour pair styles the whole render.
  - Check: `explosive` uses three fills (a word before, during and after its narration), `word-focus` one box colour, and FFmpeg karaoke one sweep colour.
- **REQ-VID-162** `shipped` No caption effect scales a word to more than 1.15 times its size.
- **REQ-VID-155** `shipped` A caption entrance animation lasts at most 250 ms, and a segment leaves with a hard cut or a fade of at most 80 ms.

## Cold open

- **REQ-VID-074** `shipped` Where pre-motion is on, the first image starts at a slight zoom and settles to 1.0 over its segment, so frame 0 is in motion.
- **REQ-VID-075** `shipped` Pre-motion is off by default and on in the short profile; a profile can turn it on or off.
- **REQ-VID-076** `shipped` The pre-motion peak zoom is configurable globally and per profile (default 1.10).
- **REQ-VID-077** `shipped` Where the hook overlay is on (the bundled default), the render shows a short headline as static centre-upper text for the first 1.5 s (configurable), sized relative to the captions, with no per-word reveal.
- **REQ-VID-154** `shipped` The hook headline renders larger than the narration captions on the pycaps and ASS caption engines: the hook is `hook_overlay.size_factor` (1.1) times 5% of the frame height, about 106 px on 1920, against the pycaps templates' 72-78 px and ASS's 100 px cap. SRT captions at the bundled 7.5% (about 144 px) are larger than the hook, an accepted difference on an engine the bundled config doesn't use.
- **REQ-VID-165** `shipped` When a run resumes over a script edited since its hook headline was derived, the producer derives a new headline from the edited script; the voiceover, captions and description already follow the script file.
- **REQ-VID-078** `shipped` The on-frame disclosure is drawn above the hook overlay.
- **REQ-VID-079** `shipped` FFmpeg captions sit below the hook overlay; pycaps captions are burned after assembly and sit above both overlays.
- **REQ-VID-080** `shipped` When the hook headline is too long, the overlay wraps it to a configurable number of lines, each within a configurable share of the frame width, and shrinks the font when wrapping alone doesn't fit.
- **REQ-VID-081** `shipped` If the hook headline still doesn't fit at the minimum legible size, the overlay truncates it with an ellipsis and logs the truncation.
- **REQ-VID-082** `shipped` When no hook text is available, the render draws no overlay and doesn't fail.
- **REQ-VID-083** `shipped` The producer writes the hook headline for the screen, separately from the spoken script, so it doesn't repeat the first caption.
- **REQ-VID-084** `shipped` A product render's hook headline names the product category and never a model or SKU designation.
- **REQ-VID-085** `shipped` A topic render's hook headline names the symptom or the fix and nothing the script doesn't cover.
- **REQ-VID-086** `shipped` The hook headline is capped at a configurable word count.
- **REQ-VID-087** `shipped` If the generated headline reads as a conversational preamble or a refusal, the producer rejects it.
- **REQ-VID-088** `shipped` When no headline is available, the overlay shows the first sentence of the spoken script.
- **REQ-VID-089** `shipped` A re-render generates the headline when it is missing, skips generation when the overlay is off, and records the headline in the run state.
- **REQ-VID-090** `shipped` Each render picks one named cold-open variant from a configurable pool, the same for a product on every run, and records the variant name in the run state.
- **REQ-VID-169** `held` Where `video_settings.cold_open_looks.enabled` is on, the drawn variant's look sets the first image's motion for the render, over any profile's setting: `pre_motion: true` gives it the settle-zoom and `false` holds it still, with no still-motion move; a look with `title_card: false` renders without the hook title card; a look never shows a title card the config turned off, and a pool variant with no look fails the config load.
  - On when: `cold_open_looks.enabled` is set after a retention A/B of the variants shows they differ.
  - Why: the variant name segments retention only once the variants look different.

## Profiles

- **REQ-VID-091** `shipped` Every visual, subtitle and video setting is configurable per profile.
- **REQ-VID-092** `shipped` A profile overrides caption settings in one nested `subtitle_settings` block, setting only the fields that differ; the nested `pycaps`, `two_part_subtitles` and `safe_zone` blocks merge field by field.
- **REQ-VID-093** `shipped` If the subtitle config or a profile override carries an unknown key, the config fails to load with an error naming it.
- **REQ-VID-094** `shipped` If a profile uses a legacy flat caption key (`subtitle_anchor`, `pycaps_template`, `two_part_subtitles` and the like), the config load is refused with an error naming the nested field to move it to.
- **REQ-VID-095** `shipped` The short profile renders 15-30 s videos with a script of about 50-60 words.

## Run state and resume

- **REQ-VID-137** `shipped` When the producer renders a product again, it skips each step recorded as done in `pipeline_state.json` whose artifacts still exist and belong to the same profile's run.
- **REQ-VID-138** `shipped` If a recorded artifact is missing or belongs to another profile's run, the producer re-runs from that step and deletes the stale outputs that would make the later steps reuse an old result, only inside the product's own directory: a recorded path from a copied product directory maps onto this run's copy, and any other path outside it is left in place with a warning.
- **REQ-VID-139** `shipped` When a step runs again, the producer forgets the completed steps that read its output, so the next full run redoes them.
- **REQ-VID-140** `shipped` When `--step <name>` is passed, the producer runs only that step, after loading the artifacts of the steps it depends on.
- **REQ-VID-141** `shipped` If a step that `--step` depends on is not complete, the producer refuses the run and names that step.
- **REQ-VID-142** `shipped` When `--clean` is passed, the producer deletes the files it generated for the product before rendering, including every profile's video and the run state, and keeps the scraped inputs.

## Product input

- **REQ-VID-143** `shipped` When `--product-index N` is passed, the producer renders only the product at 0-based position N in the input file.
- **REQ-VID-144** `shipped` If `--product-index` is combined with `--batch`, the producer refuses the run.
- **REQ-VID-145** `shipped` If `--product-index` is outside the input file's range, the producer exits non-zero naming the index and the product count.

## Stock visual media

- **REQ-VID-096** `shipped` The producer fetches stock footage from a configured provider and merges it into the same visual pool as the scraped product media, not only as a fallback.
- **REQ-VID-097** `shipped` Stock search terms come from `media_settings.stock_media_keywords`, overridable per profile; a profile that declares no terms inherits the global list.
- **REQ-VID-098** `shipped` A profile that declares an empty term list searches on the product title alone.
- **REQ-VID-099** `shipped` A profile controls whether scraped product imagery is used at all (`use_scraped_images`); the bundled `slideshow_stock` profile renders entirely from stock.
- **REQ-VID-100** `shipped` A topic's own search terms replace the profile and global lists rather than joining them.
  - Why: the provider joins every term into one query, so a mixed list searches for neither.
- **REQ-VID-101** `shipped` A profile that draws no visual from the scraped product gathers its footage after the script exists, searching on phrases derived from the narration.
- **REQ-VID-102** `shipped` The producer searches the narration phrases one at a time and pools the results.
- **REQ-VID-103** `shipped` The producer drops duplicate stock results across searches, so one item never appears twice in a render.
- **REQ-VID-104** `shipped` If deriving the narration phrases fails (no key, a provider failure, or an unusable answer), the render keeps the existing search terms.
- **REQ-VID-105** `shipped` If the stock provider fails, the render continues with a smaller visual pool.
- **REQ-VID-106** `shipped` If a stock provider key is missing, the producer stops at startup naming the variable and the profiles that need it, for profiles whose whole visual layer is stock.
- **REQ-VID-107** `shipped` A profile that also draws scraped media still renders without the stock provider key.
- **REQ-VID-108** `shipped` Where the stock relevance judge is on (the bundled default), the producer scores stock candidates against the script from their thumbnails and uses the best; candidates below `min_score` are used only to fill a shortfall.
- **REQ-VID-109** `shipped` If the relevance judge returns no scores, the producer uses a random sample of the candidates.
- **REQ-VID-110** `shipped` Where the reuse guard is on, a stock clip or image used in a recent render loses to a fresh one (with the relevance judge on, among candidates at or above `min_score`; without it, it is excluded while alternatives exist), and the ids each render uses are recorded so the rule survives cleanup.

## Topic input

- **REQ-VID-111** `shipped` The producer renders a video from a topic (a title, a description and optional search terms) with no scraper run and no product directory.
- **REQ-VID-112** `shipped` A topic produces the same record the producer reads for a scraped product, and listing-only fields are empty rather than filled with plausible values.
- **REQ-VID-113** `shipped` The producer renders every topic in a topics file in turn.
- **REQ-VID-114** `shipped` If a topics file has a malformed entry, the run fails rather than skipping it.
- **REQ-VID-115** `shipped` The batch accepts topics as input and builds their records instead of scraping; a run with both products and topics handles both in one reported phase.
- **REQ-VID-116** `shipped` When a batch run has no input flags, it takes a configured number of topics in rotation alongside the configured keywords.
- **REQ-VID-117** `shipped` Topics or keywords given on the command line replace the configured set entirely.
- **REQ-VID-118** `shipped` The topic rotation advances with the date, so a daily run works through the list.
- **REQ-VID-119** `shipped` A topic renders only with profiles whose visuals come entirely from stock; a profile that draws product imagery is refused before the run starts.
- **REQ-VID-120** `shipped` On a run with both products and topics, each draws from its own profile pool, and a fixed profile that draws no stock media is refused.
- **REQ-VID-121** `shipped` Where step lists are on, a topic script is written from a sourced step list (action, exact UI path, expected result and source per step), its length set by the step count, and a topic that forks by device or needs more steps than a short video holds is set aside for a series rather than rendered.
- **REQ-VID-161** `shipped` Where step lists are on, a topic whose title asks why ("Why ...") is written as a concept explainer: its usual cause first, then the sourced checks as actions the viewer can take, in 100-160 words whatever the step count.
- **REQ-VID-122** `shipped` Where step lists are on, a step with no source is refused, and a topic that can't be sourced is dropped.
- **REQ-VID-123** `shipped` Where step visuals are on (bundled on), each tutorial step is shown as it is spoken on a UI mockup with the exact labels, stock footage covers only the opening symptom, and the video ends on the result and a path recap. With `short_labels` on (bundled on), a step with no menu path (a physical action) is named on its screen and in the recap by a short label from the step list ("Power + Volume Down"), not by its action sentence cut to fit.
- **REQ-VID-124** `shipped` Where explanatory graphics are on, a tutorial carries templated graphics from its step list, one at a time, each tied to a script fact: a step card (a counter over the step's menu path, timed to the step's narration and skipped when the narration can't be found) and the checklist (REQ-VID-164). No graphic is drawn on a render that draws step screens, and a failed graphic is skipped rather than failing the render. A breadcrumb, a callout, a spec card and a before/after split are not planned (design 0019).
- **REQ-VID-151** `shipped` Where step lists are on, a topic enters the pool only when it is specific (one device family or app and one outcome, or for a "why" question one symptom whose usual causes the steps check), searchable, demonstrable and non-default, and a topic that asks for health, financial or legal advice is excluded.
- **REQ-VID-152** `shipped` Where step visuals are on, the step a topic's step list names a common mistake at stays on screen for one more sentence than its action needs: the script names the mistake at that step (REQ-CNT-147), and the step's screen holds until the next step's narration starts, unless that sentence names the next step's label, which then starts the next screen early.
- **REQ-VID-153** `shipped` Where explanatory graphics are on, each graphic type has two or three layout variants, and each video draws its variant reproducibly.
- **REQ-VID-164** `held` Where the checklist graphic is on, at the step a topic's step list names a common mistake at, the tutorial shows the mistake and what to do instead as two lines ("Don't" and "Do"), each at most eight words, after that step's card, or in place of it when the step is too short for both, and a mistake without both short lines, or with a line wider than the frame, gets no checklist.
  - On when: `video_settings.graphics.checklist` is set after a look at a sample tutorial render with it on. It draws only where step cards do, so not on a render that draws step screens.

## Supplied scripts, beat plans and sources

- **REQ-VID-172** `shipped` Where a topic entry carries `script` (inline text) or `script_file` (a path), or the producer runs with `--script-file` beside `--topic`, the script step takes that text word for word and calls no script model, and the delivery plan, captions, hook headline and description follow it.
- **REQ-VID-173** `shipped` If a topic sets both `script` and `script_file`, or the file is missing or empty, the run fails before any model or voice call.
- **REQ-VID-174** `shipped` The render record says that the script was supplied: the pipeline state carries `script_source: supplied`.
- **REQ-VID-175** `shipped` A topic entry with a supplied script can carry `beats`, a list in script order where each beat has `at` (a run of words copied from the script, where the beat starts) and exactly one source: `stock` (a search phrase), `file` (a local video or image, relative to the topics file), `card` (a line of text) or `chart` (REQ-VID-184). A stock beat with no result is drawn as a card of its words, and the plan's record says so.
- **REQ-VID-176** `shipped` If a beat's `at` is absent from the script, the beats are out of script order, the first beat does not start at the first word, a beat has no source or more than one, or a `file` is missing, the plan is refused before any media is fetched, with the beat named.
- **REQ-VID-177** `shipped` When the voiceover is transcribed, each beat starts at the first word of its `at` in the word timings and holds until the next beat starts; a beat whose words are not found, or are heard no later than the beat before, shares its neighbours' time, and the render record names it. Without word timings every beat after the first shares the render evenly.
- **REQ-VID-178** `shipped` A beat shorter than the minimum segment length (the larger of `min_visual_segment_duration_sec` and the transition) is merged into the one before it; a short first beat merges into the next.
- **REQ-VID-179** `shipped` The render stores the beat plan with each beat's resolved start, length and media file; a topic without `beats` renders in the profile's strategy order.
- **REQ-VID-180** `shipped` Where `visual_plan.enabled` is on (default off) and a topic carries no `beats`, a model writes the beat plan from the script as JSON; the plan passes the checks of REQ-VID-176, a refused plan is asked for again up to `visual_plan.attempts` times, and after that the render uses the strategy order and records why.
- **REQ-VID-181** `shipped` In a model-written plan, a card that shows a number or a name starts no earlier than the words that say it: they are in the beat's `at` or before it, a number matched by value, and a number the script never says is refused.
- **REQ-VID-182** `planned #950` Where `visual_plan.pick_by_frames` is on (default off), a vision model picks each stock beat's clip from up to `visual_plan.candidates` candidates, shown as three frames each (start, middle, end), or picks none; a pick outside the candidates counts as none, a beat with no accepted candidate takes its next query and then a text card of its line, and a clip used in a recent render is not offered.
- **REQ-VID-183** `partial` The render stores each model decision on its visuals: the plan, each beat's candidates, scores and pick, the attempts, and any fallback taken.
  - Gap: the plan, its attempts and the fallback are stored in `temp/model_decisions.json`; candidates, scores and picks wait for the clip pick (REQ-VID-182, #950).
- **REQ-VID-198** `shipped` A topic entry can carry `sources`, each with `name`, `url` and optional `values` (the exact figures, dates and quotes taken from it), and the render stores them.

## Chart beats

- **REQ-VID-184** `shipped` A `chart` beat names `data` (a CSV path), `x` and `y` columns, a `form` (`bars`, `line` or `count`), a `title` and optional `highlight` rows, and is drawn in the render's frame size and fonts above the caption block, with direct labels and at most three colours.
- **REQ-VID-185** `shipped` Every number a chart shows is read from its data file; if the file or a named column is missing, a `y` value is not a number, or a `highlight` row is absent from the file, the plan is refused before any voice call.
- **REQ-VID-186** `shipped` A chart's values are revealed in order, a value the script names is on screen before the word that says it ends, and a count-up finishes before its word.
- **REQ-VID-187** `shipped` Each number in the script under a chart beat is compared with the beat's data file, and a number the file lacks is reported before voicing.
- **REQ-VID-188** `planned #951` Where a chart beat gives `data` and no chart spec and `charts.propose_spec` is on (default off), a model proposes the form, the columns, the title and the rows to highlight from the beat's line and the file's header and first rows; a proposal the file contradicts falls back to `bars` over the first numeric column.
- **REQ-VID-189** `shipped` Where a chart beat sets `cover`, its last frame is the render's cover frame, over a cover beat chosen from script options, and the last chart's last frame holds to the end of its beat.

## Render checks

- **REQ-VID-190** `shipped` Where `render_checks.enabled` is on (default on), a `check_render` step after the captions are burned measures the finished file and writes each check's measured value and result to a report stored with the render.
- **REQ-VID-191** `shipped` If the file's integrated loudness is outside the mix target by more than `render_checks.loudness_tolerance_lu` and `render_checks.correct` is on (default on), the audio gain is corrected with the video stream copied and the file is measured again; the report holds both measurements.
- **REQ-VID-192** `shipped` Black stretches, and frozen stretches longer than `render_checks.max_freeze_sec` outside planned holds (a still image, a text card, a step screen), are reported with their times.
- **REQ-VID-193** `shipped` If the finished file is not laid out for streaming (index first) and `render_checks.correct` is on, the step remuxes it without re-encoding.
- **REQ-VID-194** `planned #954` Caption groups that are on screen at once in the finished render are reported.
- **REQ-VID-195** `partial` The final mix is transcribed and compared with the script, and a changed or missing word is reported with its time; a length outside the content kind's target is reported.
  - Gap: the length is checked, against the spoken target widened by `render_checks.length_tolerance_sec`; the words are not transcribed (#954).
- **REQ-VID-196** `shipped` A check listed in `render_checks.fail_on` (default empty) fails the run when it does not pass; every other finding is reported and the run continues.
- **REQ-VID-197** `planned #954` Where `render_checks.frame_review` is on (default off), a vision model looks at a contact sheet of evenly spaced frames and returns findings from a fixed list (text cut off, a caption over a title, a clip that contradicts its line, an empty frame); a finding outside the list is dropped, and the findings are reported and never fail the run.

## Render records and retention notes

- **REQ-VID-199** `shipped` If a published record's directory is gone, `--reply-record` reads the parent's title and script from its kept record (REQ-PUB-211).
- **REQ-VID-203** `shipped` When a render succeeds, the producer copies the script, word timings, caption timings, assembly command, beat plan, model decisions and render report it finds in `temp/` into the product's `record/` directory, replacing an earlier render's, before it removes `temp/` (a debug run keeps `temp/`); a `--step` run leaves `record/` as it is.
  - Why: cleanup's kept record needs the timings, and a successful render removes `temp/` long before cleanup runs.
- **REQ-VID-200** `planned #958` The `retention-notes <record>` command takes drop times in seconds (`--drops`) or a platform export of time and share watched (`--curve`, from which the steepest drops are taken) and names, for each drop, the sentence, the word and the beat with its source, read from the record's directory or its kept record.
- **REQ-VID-201** `planned #958` For each drop a model picks one cause from a fixed list (the opening, backstory before the point, a list of facts, a slow line, a visual held too long, a visual off its line, the ending) with one sentence of reasoning; a cause outside the list is stored as unknown, and without a model key the command stores no cause.
- **REQ-VID-202** `planned #958` The notes are stored with the record and printed as a table, and `retention-notes --summary` counts the stored causes by content kind.

## Media validation

- **REQ-VID-125** `shipped` The scraper checks each product's media against the producer profile's requirements.
- **REQ-VID-126** `shipped` If a product has too little media, it is skipped, not failed.
