# Live restaurant interior streams — sources

**Date:** 2026-11-16 · **Capture method:** yt-dlp se live HLS URL liya,
ffmpeg `-t 60 -c copy` se record kiya (audio nahi liya). Sab clips
1280x720 / 30 fps, 60.0 s. Sab cameras intentionally-public live streams
hain (YouTube par 24/7 live). Koi insecam / unsecured-private camera use
nahi hua.

**LICENSING (Zain ki hidayat):** ye footage SIRF TESTING (evaluation) ke
liye hai — training data NAHI banani, redistribute NAHI karni, clips ko
kisi public file/demo me NAHI dalna. Neeche har source ka URL + license
note hai.

| File | Venue | Location | Source (YouTube live) | Captured (UTC) | Local time | View type |
|---|---|---|---|---|---|---|
| `marunuma_restaurant_japan.mp4` | Marunuma Kogen Restaurant "Tonfan" (ski resort) | Gunma, Japan | https://www.youtube.com/watch?v=Xd5ssXY_BVA (via https://webcamera24.com/camera/japan/marunuma-kogen-restaurant-plateau/) | 2026-11-16 ~06:34 | 15:34 JST | Wide corner view, poora dining hall |
| `lyns_food_haus_davao.mp4` | Lyn's Food Haus, Bankerohan | Davao City, Philippines | https://www.youtube.com/watch?v=6kX0K9u3NTQ | 2026-11-16 ~06:36 | 14:36 PHT | Indoor/semi-open eatery, counter + chhota dining area |
| `supladoz_restobar_davao.mp4` | Lyn's Supladoz Illustre Restobar Club (CAM100) | Ilustre St, Davao City, Philippines | https://www.youtube.com/watch?v=9oo2RUH7nE4 | 2026-11-16 ~06:38 | 14:38 PHT | Wide corner view, bara indoor bar/club hall |

"Captured" = file mtime (recording khatam hone ka waqt); 60 s clip us se
pehle ke live stream ka hai. Teeno streams capture ke waqt LIVE verify
hue (yt-dlp `is_live=True`).

## License notes

- **Marunuma:** YouTube Standard License (video par koi Creative Commons
  license nahi likhi). Sirf evaluation ke liye use — no redistribution,
  no training.
- **Lyn's Food Haus + Supladoz (JazBaz Philippines):** channel
  description me likha hai "Copying or distribution of our videos is
  strictly prohibited without permission." Is liye ye clips sirf local
  evaluation ke liye hain — na share karne, na training data banane.
  (Zain ne test-only use ki ijazat di hai.)

## Har stream me kya nazar aata hai (frames dekh kar)

- **Marunuma:** bara dining hall, corner camera se poora hall nazar aata
  hai. ~40–60 rectangular tables (rows me), sab par kursiyan ulti rakhi
  hui hain (cleaning/closing time — lunch ke baad, dinner se pehle).
  Sirf 1 staff shakhs nazar aata hai (beech me). **Sahi jawab: sab
  tables EMPTY, 0 occupied.** Tables door/chhoti hain (wide view).
- **Lyn's Food Haus:** chhota eatery — beech me food counter (rice
  cookers, display — ye dining table NAHI hai, FP ka khatra), right side
  ~5–6 chhoti plastic dining tables (green chairs). 1 aadmi peeche wali
  table par baitha kha raha hai (**1 OCCUPIED**), baaqi khaali. Staff
  (3–4 log) counter ke paas khare/ghoomte hain.
- **Supladoz:** bara indoor club hall, corner camera se poora hall.
  ~30–40 chhoti square tables (red/green plastic chairs), sab khaali.
  **0 log nazar aate hain — sahi jawab: sab tables EMPTY, 0 occupied.**
  Tables door/chhoti hain.

## Limitation (imaandaar note)

Teeno captures dopahar/off-hours ke hain (Japan 15:34, Davao 14:36) —
is liye OCCUPIED tables ki misaal sirf Lyn's me 1 hai. Occupied-case ka
poora test dinner rush (shaam) ke waqt dobara capture karke hoga.
