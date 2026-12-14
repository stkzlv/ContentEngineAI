# Link-in-Bio Module Notes

<!--
Read before changing this module; AGENTS.md links here.

Each entry records a defect and what it cost, so the shape that produced it is
recognisable the next time. Add to it the same way: what broke, why it was
invisible, and what now catches it.
-->

- **CLI flags**: `--link-in-bio` and `--no-link-in-bio` override `link_in_bio.enabled` config for single publish
- **Affiliate URL fallback**: Uses `affiliate_link` field first, falls back to `url` if unavailable
- **Image fallback**: Uses `images[0]` URL first, falls back to `downloaded_images[0]` local file upload
- **Lnk.Bio auth**: Requires HTTP Basic Auth (not form-encoded), plus `User-Agent: ContentEngineAI/1.0` header to bypass Cloudflare
- **Lnk.Bio API endpoints**: Auth: `POST /oauth/token`, Add: `POST /oauth/v1/lnk/add`, List: `GET /oauth/v1/lnk/list`, Edit: `POST /oauth/v1/lnk/edit` (undocumented; in-place edit of title AND destination URL via an optional `link` param, same id, same position, same image and `created_at`; `title` is replaced by whatever you send, so echo the current one back when only rewriting the URL), Delete: `POST /oauth/v1/lnk/delete`. `LnkBioProvider.edit_link` sends `link_id`, `title` and `link`, and no image. Full protocol notes in `docs/reference/lnkbio-api.md`.
- **Lnk.Bio OAuth scope is hard-capped at `basic`**: nineteen alternative scope strings (`full`, `read_write`, `all`, `links.write`, ...) all return `unsupported scope`. There is no premium scope. Don't try to widen access via OAuth.
- **`/lnk/list` 50 ceiling is an API page size, not a bio cap**: pagination is not exposed (page/offset/cursor/etc. all return the same first 50). The bio itself has no link quota on the free plan. Fetching the public page with curl is NOT the workaround: it returns only the newest ~48, the rest being rendered client-side, so both automated sources truncate newest-first on a bio that really held 300 links. Their agreement is a shared blind spot, not corroboration, and any "is the list complete" test built on the two of them gives a confident wrong answer. Enumerate by opening the bio in a browser, letting it load, and saving the page; each anchor carries `data-id`, `href`, and the full `title`. Those ids drive `/lnk/edit` and `/lnk/delete` directly, so the cap limits discovery, not modification.
- **Non-blocking**: Failures never block video publishing; logged as warnings
- **`created_at` is link-add time, not platform publish time**: The bio link is added right after `posts.create` (queue time), but YouTube/TikTok/Instagram only go live when Zernio's scheduler fires `scheduledFor`. The bio link can be clickable for days before the corresponding video is up. Don't use lnk.bio `created_at` to verify a video is actually published; use Zernio's `platforms[*].status` instead.
- **Free plan has unlimited links**: lnk.bio's free tier has no link quota (their headline differentiator vs Linktree). Paid tiers unlock customization (themes, custom domain, analytics), not link count. Safe to keep adding without worrying about a cap.
- **The pinned latest-video entry reads the live post, not the queue**: a video's YouTube URL exists only once the post fires, so the entry is updated by the delivery and analytics sweeps, which read each candidate post's YouTube leg (`status`, `platformPostId`, `publishedAt`, `platformSpecificData.title`). The candidates come from publish history, and a record's content kind is stored there at publish time because cleanup removes `data.json`; rows recorded before that carry no kind and match none. The entry counts as current when its URL matches, so a hand-edited title survives until a newer video goes live.
