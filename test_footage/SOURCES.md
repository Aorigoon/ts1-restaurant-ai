# Test footage for Table Service 1 (TS1) — sources

Real-world cafe/restaurant street clips for testing the table-detection model.
All clips are trimmed segments of Creative Commons Attribution (CC BY) YouTube
videos, verified via yt-dlp metadata (`license: Creative Commons Attribution
license (reuse allowed)`). Audio removed, re-encoded H.264 CRF 23, 720p.
Total size: 59 MB (limit was 500 MB). All clips verified with ffprobe + full
ffmpeg decode (no errors).

CC BY requires attribution — credit the uploaders (Streetfilms, ReasonTV) if
any of this footage is shown publicly.

## Clips

| File | Duration | Resolution / fps | Content | Source segment |
|---|---|---|---|---|
| `nyc_outdoor_dining_street_1.mp4` | 60.0 s | 1280x720 / 29.97 | NYC curbside outdoor dining, people at tables, bike lane, daytime | 0:10–1:10 |
| `nyc_outdoor_dining_street_2.mp4` | 60.0 s | 1280x720 / 29.97 | More curbside dining structures, umbrellas, people at tables | 1:10–2:10 |
| `nyc_outdoor_dining_closeup.mp4` | 32.0 s | 1280x720 / 29.97 | Closer view of street-side dining, red umbrellas, diners | 2:10–2:42 |
| `la_empty_patio_tables.mp4` | 45.0 s | 1280x720 / 23.98 | EMPTY outdoor patio tables/chairs, no people (tests "empty" case) | 0:05–0:50 |

## Sources

1. **"NYC Bike Access on Outdoor Dining Streets"** — Streetfilms®
   - URL: https://www.youtube.com/watch?v=RjT8oxmisso
   - License: Creative Commons Attribution (reuse allowed) — CC BY
   - Used for: clips 1–3 above.

2. **"Los Angeles County Banned Outdoor Dining. There's Zero Evidence It Spreads COVID-19."** — ReasonTV
   - URL: https://www.youtube.com/watch?v=r8pmk1KMXO8
   - License: Creative Commons Attribution (reuse allowed) — CC BY
   - Used for: `la_empty_patio_tables.mp4` (note: source has a small "reason" watermark in the corner; harmless for model testing).

## Sources checked but NOT used

- **"NYC Restaurants Need Open Streets NOW!"** (Streetfilms, CC BY,
  https://www.youtube.com/watch?v=yVziZYBnZRU) — downloaded and reviewed;
  interview-heavy with frequent talking-head cuts and title cards, no clean
  30–60 s stretch of pure street/dining footage.
- **Pexels "food and cafe" search results** — thumbnails reviewed; mostly
  indoor counters, food close-ups, or vertical portrait clips, not
  street-level table scenes.
- **PIXTA / Getty Images** — paid stock, login/paywall required. Not used.
- **Standard-license YouTube cafe clips** (e.g. Brighton street-cafe shorts) —
  license unclear / likely stock previews; skipped in favour of verified CC BY
  sources.
- No private CCTV, no webcam-aggregator/hacked-camera sites were used.
