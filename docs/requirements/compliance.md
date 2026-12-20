# Compliance requirements

Ids use the prefix `REQ-CMP`. The format and the statuses are described in [the requirements index](README.md).

## On-frame disclosure

- **REQ-CMP-001** `shipped` A render that carries a material connection has a persistent disclosure overlay burned in, on every subtitle engine and every subtitle positioning mode.
- **REQ-CMP-002** `shipped` The disclosure overlay sits in a fixed corner for the full clip, sized smaller than the narration captions.
- **REQ-CMP-003** `shipped` The overlay's text, corner, size, color, outline and background are configurable under `video_settings.disclosure_overlay`.
- **REQ-CMP-004** `shipped` If a record shows that a render has nothing to disclose (a topic with no affiliate link), the render carries no overlay.
- **REQ-CMP-005** `shipped` If a record does not positively show that a render has nothing to disclose, the render discloses.

## Caption disclosure

- **REQ-CMP-006** `shipped` The caption of every post that carries a material connection leads with the disclosure on its own line, ahead of the description and the hashtag block.
- **REQ-CMP-007** `shipped` The caption disclosure and the on-frame overlay follow the same decision, so a caption and a frame never disagree about whether a render is promotional.
- **REQ-CMP-008** `shipped` The producer records the material-connection decision in the render's metadata, and the publisher reads it from there.
- **REQ-CMP-009** `shipped` Metadata written without the decision gains it on the next render.
- **REQ-CMP-010** `shipped` If a metadata file lacks the decision, the publisher discloses.
- **REQ-CMP-011** `shipped` If the caption's hashtags include the disclosure token, the published caption shows the disclosure once, on the leading line.
- **REQ-CMP-012** `shipped` If a render has no material connection, the publisher removes `#ad` and the configured disclosure token from its description and hashtags.
- **REQ-CMP-013** `shipped` The disclosure text is configurable per render, so language-matched variants need no code change.
- **REQ-CMP-022** `shipped` The overlay and the caption disclosure are in the language of the TTS voice (`tts_config.google_cloud.language_code`): `#ad` for English, `#publi` for Spanish, from `video_settings.disclosure_overlay.variants`.
  - Why: the voice's language is the only language setting a render has. The script and caption prompts are English-only, so changing `language_code` alone does not produce a Spanish script; a Spanish render also needs Spanish prompts and voice profiles, which do not exist yet.
- **REQ-CMP-023** `shipped` If `disclosure_overlay.language` differs from the voice's language, the voice's language has no variant, or a custom (non-default) `text` is shadowed by a variant, the config load logs a warning naming both; the render falls back to `disclosure_overlay.text` for a language with no variant.
- **REQ-CMP-024** `shipped` At config load, every disclosure variant and the fallback text are checked for glyphs the overlay font can draw.

## Platform disclosure settings

- **REQ-CMP-014** `shipped` Every TikTok post declares its commercial content type from the material-connection decision: `brand_organic` for a render with a material connection, `none` for one without.
- **REQ-CMP-015** `held` YouTube posts declare altered or synthetic content.
  - On when: `synthetic_media_disclosure` is set to true for output that meets YouTube's bar, such as AI-generated music or AI-generated footage of a real place.
- **REQ-CMP-016** `shipped` TikTok posts carry the AI-generated-content label by default, and `tiktok_settings.video_made_with_ai: false` turns it off.
- **REQ-CMP-021** `shipped` If the `tiktok_settings` section is invalid, every TikTok setting falls back to its default with a warning, so the AI-generated-content label stays on.
- **REQ-CMP-025** `shipped` Instagram posts carry Instagram's AI-generated-media label by default, in every payload branch, and `instagram_ai_label: false` turns it off ([design 0027](../design/0027-instagram-ai-label.md)).
  - Why: the label can only be set when a post is created, and a realistic-sounding synthetic voice can meet Meta's bar, so the default errs toward labelling, as the TikTok label does.
- **REQ-CMP-026** `held` Where `instagram_paid_partnership` is on, every Instagram post carries Instagram's paid-partnership label, true for a render with a material connection and false for one without, and a post the provider refuses the label for (an account not connected through Facebook Login) is sent again without it, with a warning to set it by hand ([design 0039](../design/0039-instagram-paid-partnership.md)).
  - On when: `instagram_paid_partnership` is set to true for an installation that publishes renders with a material connection from an Instagram account connected through Facebook Login.
- **REQ-CMP-017** `shipped` AI disclosure on each platform follows that platform's current rule, recorded with its source.
- **REQ-CMP-018** `shipped` A label beyond what a platform's rule requires is a documented, voluntary choice (the bundled config keeps the TikTok and Instagram AI labels on; an installation whose renders meet TikTok's exemption turns it off in its overlay under [decision 0013](../decisions/0013-tiktok-ai-label-goes-off-after-the-readout.md)).

## Music credit

- **REQ-CMP-027** `shipped` Where a render's music track is under a licence that requires attribution, the caption carries a credit line after the description, built from the run's music record (the title and author, or a library track's attribution as written, then the licence and the link), for provider and library tracks alike; a CC0 or public-domain track and a local stock file add none, and `description_settings.music_credit: false` turns it off.

## Manual steps

- **REQ-CMP-019** `shipped` The compliance guide says where an operator states what AI did and what a person did (the profile bio, set by hand) and what the statement must say to stay true.
- **REQ-CMP-020** `shipped` The compliance guide documents the manual steps for the disclosure settings the publishing provider does not expose: the YouTube paid-promotion checkbox, and the Instagram paid-partnership label where `instagram_paid_partnership` is off or the account is on classic Instagram Login.
