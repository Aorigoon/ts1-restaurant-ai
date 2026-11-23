# CCTV/webcam clips — sources

**Date:** 2026-11-15 · **Capture method:** yt-dlp se live HLS URL liya,
ffmpeg `-t 60 -c copy` se record kiya (audio nahi liya). Sab clips
1280x720 / 30 fps, 60.0 s. Sab cameras intentionally public tourism /
street cams hain (YouTube par live stream hoti hain). Koi insecam /
unsecured-private camera use nahi hua.

| File | Camera | Location | Source (YouTube live) | Captured (UTC) | Local time | Size |
|---|---|---|---|---|---|---|
| `keywest_la_trattoria.mp4` | La Trattoria Duval Street Cam | Duval St, Key West, FL, USA | https://www.youtube.com/watch?v=3bXyYuk-XK0 (via https://volvevision.com/en/usa/key-west/la-trattoria-duval-st-cam-key-west-cam) | 2026-11-15 ~17:24 | 12:24 EST | 10.7 MB |
| `bourbon_st_cats_meow.mp4` | EarthCam Live: New Orleans Balcony View (Cat's Meow Karaoke Bar) | Bourbon St & St Peter St, New Orleans, LA, USA | https://www.youtube.com/watch?v=QxFFjXu_zqs (via https://www.livebeaches.com/webcams/new-orleans-bourbon-street-live-cam/) | 2026-11-15 ~17:26 | 11:26 CST | 14.1 MB |
| `mersea_restaurant_sf.mp4` | Mersea Restaurant LIVE Bay View | Treasure Island, San Francisco, CA, USA | https://www.youtube.com/watch?v=BSWhGNXxT9A | 2026-11-15 ~17:28 | 09:28 PST | 9.1 MB |

"Captured" = file mtime (recording khatam hone ka waqt); 60 s clip us se
pehle ke live stream ka hai.

## Har clip me kya nazar aata hai (frames dekh kar)

- **Key West:** fixed elevated street view — Duval St, pedestrians,
  bikes, pickup truck, vendor stall (white umbrella + black-cloth table)
  right side. **Koi restaurant dining terrace frame me nahi hai.**
  Aakhri table-jaisi cheez vendor stall ki table hai.
- **Bourbon St:** fixed balcony view — Bourbon St & St Peter crossing,
  pedestrians, folded yellow umbrellas, balconies (door chhoti balcony
  tables dikh sakti hain, bohot door/chhoti). **Koi dining terrace
  frame me nahi hai.**
- **Mersea:** fixed bay view — Golden Gate Bridge, Alcatraz, rocks,
  anchor sculpture, khaali parking. **Na tables, na log** — sirf
  scenic view (restaurant ka patio camera ki peeche hai). Ye clip
  negative control hai: sahi jawab 0 tables + 0 persons hai.

## Koshish ki, nahi mile (honest log)

- **Philadelphia Triangle Square** (outdoor seating foreground me) —
  YouTube account terminated, video unavailable.
- **Ocean Drive, Miami Beach** (YouTube live `lVkJlng3nSs`) — video
  unavailable.
- **News Cafe, Miami Beach** (EarthCam; sidewalk terrace — ideal
  hota) — EarthCam player JS-driven hai, static HTML me stream URL
  nahi milta; YouTube par is cam ka live stream nahi mila (sirf
  purani non-live recording).
- **SkylineWebcams** (San Marcos TX — OFFLINE; Newburyport State St —
  online par player JS-injected hai, static HTML me sirf thumbnail
  JPEG hai; stream URL nikaala nahi ja saka). European piazza cams
  (Venice/Rome cafes) capture ke waqt andhera tha (18:30 CET).
- **Jackson Square / Cafe du Monde, New Orleans** — koi live cam
  nahi mila.
- **Bourbon St "Arnaud's Restaurant" cam** — sirf still images
  (har 3 min update), video nahi.

Nateeja: jo public webcams aasani se capture ho sakti hain (YouTube
live street cams), wo streets/scenic views dikhati hain, restaurant
terraces nahi. Is liye CCTV test asal me "street scenes par table
false positives + person detection" ka test bana, "terrace par table
detection" ka nahi — wo hissa purane clips ke 0.2 retest se cover hua.
