# Compliance

How the pipeline handles affiliate-content disclosure across the regulators that apply to short-form promotional video.

This doc grows as Phase 0 items in `docs/roadmap.md` land. Sections marked **(planned)** describe behavior that's not yet shipped; treat them as a contract for the implementation, not a description of current state.

## Why three regulators apply at once

Affiliate creators using this pipeline are in scope for:

1. **FTC Endorsement Guides (US)** — apply to any post that's reasonably foreseeable to reach US consumers. English audio + US Amazon links + a US-targeted persona clears that bar; physical residency outside the US is not a shield.
2. **Amazon Associates Operating Agreement** — contract, not regulation. Applies to anyone holding an Associates account, anywhere in the world.
3. **Spain CNMC + EU DSA + Royal Decree 444/2024** — apply to creators domiciled in the EU. Below the User of Special Relevance threshold (€300K/yr or 1M followers single-platform or 2M cross-platform) the form is flexible; the substance ("unambiguous to the average user that this is advertising") is not.

Disclosure is a default render output, not a per-video manual checklist. Where the pipeline can't produce a disclosure layer (because of an SDK or platform-API gap), the gap is documented under [Manual steps](#manual-steps) below and the creator is expected to handle it per video.

## What the pipeline produces today

| Layer | Status | What it satisfies |
|---|---|---|
| Persistent on-frame disclosure overlay (`#ad` burned in a fixed corner, full-clip duration) | Shipped | FTC two-punch (overlay component). Configurable via `video_settings.disclosure_overlay` in `config/video_production.yaml` (text, position, size, color, background). Sized at 45% of subtitle font by default (slightly under FTC's 50-60% band, tuned for tighter corner placement against the platform UI corridor). Survives the pycaps subtitle pass because pycaps burns its captions onto the assembler's output rather than replacing it, and applies on the FFmpeg subtitle paths including content-aware positioning, whose filter chain the assembler normalizes before drawing the overlay. |
| First-line caption disclosure (`#ad` leads the caption on TikTok / Instagram / YouTube) | Shipped | FTC two-punch (caption component) and Spain CNMC. The token is the overlay's text, resolved the same way for both; the producer records it in the metadata files and the publisher reads it, defaulting to `#ad`. Both this and the overlay are conditional on the render carrying a material connection: a topic render with no affiliate link emits neither, since a disclosure on content with no such connection is a false statement about one. (It is not primarily a reach question: TikTok's guidance says correctly disclosed branded content performs as well as or better than undisclosed, so the case for gating rests on accuracy, not on algorithmic penalty.) The gate defaults to disclosing, so only a record that positively shows there is nothing to disclose suppresses it; a product whose affiliate link failed to build still discloses. The producer records the decision in `metadata.json` and the publisher reads it, rather than the two deriving it separately and disagreeing. The string-only escape hatch lets language-aware variants inject `#publi` for Spanish renders without further code change. A render with no material connection also has any disclosure token removed from what the caption prompts wrote: they instruct the model to emit `#ad` and demonstrate it in every example, and they are not told whether this render has an affiliate link, so the publisher removes it rather than trusting the prompt. Both `#ad` and the configured token are removed, since those are two different strings on a Spanish render. |
| Language-matched disclosure (`#ad` in English, `#publi` in Spanish) | Shipped | FTC same-language rule and Spain's Royal Decree 444/2024. `video_settings.disclosure_overlay.variants` maps a language code to the text, and the language is the TTS voice's `language_code` (`es-ES` gives `#publi`), so the overlay and the caption line change with the voice and need no separate edit. That is the only language setting a render has: the script and caption prompts are English-only, so a Spanish render also needs Spanish prompts and voice profiles, which do not exist yet. `text` covers a language with no variant. Setting `language` forces one; when it differs from the voice's, the voice's language has no variant, or a custom (non-default) `text` is shadowed by a variant, the config load warns. |
| Affiliate program literal phrase (`As an Amazon Associate I earn from qualifying purchases` rendered in the caption body after `#ad`) | Shipped, **opt-in** | Amazon Associates Operating Agreement. Configurable via `config/publisher.yaml::affiliate_disclosure` (enabled, phrase, program); off by default. Enable it only while membership of the named program is active, since the phrase asserts a material connection. Non-Amazon programs can override the phrase. |
| TikTok commercial-content disclosure (`commercialContentType`, `isBrandOrganicPost`) | Shipped | TikTok platform policy. Without it, TikTok rejects affiliate posts ("Commercial content disclosure is enabled but no option selected"). Conditional on the render carrying a material connection, on the same recorded decision as the overlay and the caption: an affiliate render declares `brand_organic`, a topic render with no affiliate link declares `none`. `none` is sent explicitly rather than omitting the settings, since an absent block reads as a payload that forgot them. The settings ride in two places on the payload: per-platform, carrying both fields, and top-level, carrying `privacyLevel`, `mediaType` and `commercialContentType`. Both are built from the same per-render value, so they cannot disagree. |
| YouTube altered-or-synthetic-content disclosure (`containsSyntheticMedia`) | Shipped, **opt-in** | YouTube platform policy. Configurable via `config/publisher.yaml::synthetic_media_disclosure`; **off by default**. The policy targets realistic material that could mislead about real people or events, and its published examples explicitly exclude AI narration, AI-written scripts, faceless content and stock footage — which is what this pipeline renders, so nothing in the current feature set meets the bar. Declaring it anyway applies a viewer-facing label the policy does not ask for, and makes the flag useless internally by flagging every render alike. Two of YouTube's listed examples could apply later without any change here: AI-generated music, and AI-generated footage of a real place. Both are properties of what a music or stock provider returns, which is why the flag is gated rather than removed. |
| Instagram AI-generated-media label (`isAiGenerated`) | Shipped, **on by default** | Meta platform policy. Configurable via `config/publisher.yaml::instagram_ai_label`; **on by default**, like the TikTok label. Meta requires the label for "organic content with a photorealistic video or realistic-sounding audio that was digitally created or altered", and may apply penalties when it's missing (https://about.fb.com/news/2024/02/labeling-ai-generated-images-on-facebook-instagram-and-threads/); the label shows as "AI info" (https://about.fb.com/news/2024/04/metas-approach-to-labeling-ai-generated-content-and-manipulated-media/). A realistic-sounding TTS voice can fall under that text, so an installation turns it off only when its renders clearly don't. The flag can only be set when a post is created: a published post can't be labelled through the API. It is sent on every Instagram payload, with or without per-platform content, merged with the first comment and the cover. |
| TikTok AI-generated-content label (`videoMadeWithAi`) | Shipped; on in code and in the bundled config | TikTok platform policy. Configurable via `tiktok_settings.video_made_with_ai`; on in code and in the bundled config, and an installation whose renders meet TikTok's exemption turns it off in `config/publisher.private.yaml` ([decision 0017](../decisions/0017-the-shipped-config-is-generic.md)). TikTok's 2026-H2 guidelines, effective 24 September 2026, say disclosure is not needed for "generic text-to-speech (TTS) narration, when the TTS isn't a recognizable voice of a known individual" (https://www.tiktok.com/community-guidelines/en/integrity-authenticity); a label is required for AI or edits showing realistic people or scenes, or audio mimicking a real person. Every render here uses a generic TTS voice over real photos and stock footage, so the label is not required by that text. It stayed on, voluntarily, while the reach test ran so both arms carried it; [decision 0013](../decisions/0013-tiktok-ai-label-goes-off-after-the-readout.md) lets an installation turn it off after that; a render that adds realistic AI people or scenes, or a voice mimicking a real person, needs it back on. Disclosing is also the cheaper error: TikTok reads C2PA credentials and auto-labels undisclosed AI content, and enforcement escalates from a warning to a posting restriction to a ban. The label is not free: viewers can turn AI content down, and a large study found disclosure cut engagement by 7-8% ([design 0016](../design/0016-tiktok-ai-label.md) has the sources). Sent flat beside `tiktokSettings`, which is where the SDK models it. The opt-out reaches every publish path, including the global batch, which builds its own publisher from the same loaded config the publisher CLI uses. |

## Manual steps

Some disclosure layers can't ship as a pipeline default because the publishing API doesn't expose the relevant field. Each item below is a per-video manual action a creator takes after the pipeline publishes.

### YouTube paid-promotion checkbox

YouTube's "Includes paid promotion" platform label is set via YouTube Studio. The publisher SDK we use (Zernio) does not expose the `containsPaidPromotion` field. Until that gap closes, do this manually for every published video:

1. Open YouTube Studio, navigate to the published video.
2. Click the video's "Details" pencil.
3. Expand "Show more" at the bottom.
4. Under "Paid promotion", check "Yes, video contains paid promotion like a product placement, sponsorship, or endorsement."
5. Save.

This is a platform-policy layer (ranking impact if missed), not the FTC regulatory floor. The on-frame overlay and first-line caption disclosure cover the regulatory side independently.

### Instagram paid-partnership label

With `instagram_paid_partnership` on (`config/publisher.yaml`, off by default), the publisher sets Instagram's "Paid partnership" label on each post from the render's material connection. It needs the Instagram account connected through Facebook Login: an account on classic Instagram Login is refused, and the publisher posts again without the label and logs a warning. With the setting off, or after that warning, set it by hand in the post-edit flow:

1. Open Instagram, find the published Reel on the profile.
2. Tap the three-dot menu → Edit.
3. Tap "Add Paid Partnership Label".
4. Optionally tag a brand partner (skip for affiliate-only content; the label still applies).
5. Save.

Same regulatory framing as YouTube above: this is a platform-policy layer, not the FTC floor.

### Profile bio: Amazon Associates identification (optional)

The pipeline can render the required literal phrase in the caption body of every post, but the setting is off by default (`config/publisher.yaml::affiliate_disclosure`), because the phrase asserts membership of the named program. With it enabled the per-account bio step below is optional; with it off, the bio is the only place the phrase appears. If you want extra coverage, add it to the profile bio of every social account that links to Amazon affiliate URLs:

- TikTok bio: tight character cap (80 chars). Use the shortened form: "Amazon Associate. I earn from qualifying purchases."
- Instagram bio: 150-char cap. Same shortened form fits.
- YouTube channel description (About tab): no character pressure; use the full literal phrase.
- Link-in-bio page header: same as TikTok.

This is a one-time manual setup per account. A closing-frame render of the same phrase is deferred as a future belt-and-suspenders measure.

### Profile bio: what AI did and what a person did (optional)

A bare "AI-generated" label leads viewers to assume full automation; a statement of AI's actual role removes that effect, but only when the role it describes is limited ([design 0016](../design/0016-tiktok-ai-label.md)). It goes in the profile bio, set by hand once per account, not in each caption. It must describe the real process: in this pipeline a language model writes each script and a person chooses the topics and keywords, and no person edits each video unless the operator does. A line such as "researched and edited by a person" is false for an unreviewed render. Keep it inside each bio's limit (TikTok 80 characters, Instagram 150).

## Tracked SDK gaps

Tracked as GitHub issues, not blocking Phase 0:

- YouTube `paid_promotion` flag not exposed by Zernio SDK (issue [#119]).

The YouTube workaround stays in place until the SDK exposes the field. Instagram's paid-partnership label is exposed and sent by `instagram_paid_partnership`.

[#119]: https://github.com/stkzlv/ContentEngineAI/issues/119

## Penalty surface

| Source | Penalty | Enforcement speed | What's at risk |
|---|---|---|---|
| FTC | Up to $53,088 per violation, per post (2025) | Months; complaint-driven plus active monitoring | Civil fines |
| Amazon Associates | Account termination, affiliate ID lost | Days; algorithmic + manual review | Affiliate revenue path |
| TikTok / IG / YouTube policy | Post downrank or removal | Hours-days; algorithmic | Reach for that post |
| Spain CNMC (Royal Decree 444/2024) | Administrative warning, then fines | Months-years; under-resourced | Regulatory action against the creator |

The pipeline's Phase 0 work targets the FTC and Amazon layers. Platform policy is additive; Spain enforcement is currently the lowest-likelihood path.
