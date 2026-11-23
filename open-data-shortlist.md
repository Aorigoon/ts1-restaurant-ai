# TS1 — Open-Source Table Training Data Shortlist

**Tareekh:** 2026-11-15 · **Maqsad:** Run 3 ke liye outdoor/cafe/restaurant table data dhoondna (COCO ke indoor dining-table bias ka ilaaj)
**Method:** Sirf research — koi training launch nahi, koi bari download nahi. License har candidate ki official page se verify ki gayi hai. Jo verify na ho saka, use "unverified" likha gaya hai.

**Zain ke sawaal ka seedha jawab:** Haan — kisi open-source vision model ka **DATA** lena bilkul jaiz hai aur "from-scratch" claim ko koi nuqsaan nahi pahunchata. Data lena ≠ model lena. Har from-scratch model kisi na kisi public dataset par train hota hai; claim architecture + weights ka hota hai, data provenance ka nahi. Shart sirf ye hai ke data ki license commercial use ki ijazat deti ho (neeche shortlist).

---

## Shortlist (sirf commercial-use-allowed licenses)

| Dataset | License (verified) | Size | Download route | Outdoor-table coverage | Recommendation |
|---|---|---|---|---|---|
| **Open Images V7** (Table family) | Annotations **CC BY 4.0**, images **CC BY 2.0** (Google official page) | Full 561 GB; **Table-subset ~10–15k images ≈ 3–5 GB (andaza)** | FiftyOne partial download (classes filter) ya `downloader.py` + bbox CSV | Likely — Flickr-sourced diverse photos, generic "Table" class me outdoor tables bhi; exact outdoor fraction **unverified** (sample check zaroori) | **#1 — Run 3 ka main data** |
| **Roboflow "cafe"** (vikas-sai) | **CC BY 4.0** (Universe page) | **600 images** (verified), <1 GB (andaza) | Roboflow SDK, COCO/YOLO export (free account + API key) | Unknown — koi description nahi, images unverified | **#2 — chhota, seedha, task-aligned** (classes: Chair, Person, Tables) |
| **Roboflow "Restaurant Detection"** (Omran) | **CC BY 4.0** (Universe page) | Image count **unverified** (page par nahi likha) | Roboflow SDK, COCO/YOLO export | Unknown — classes directly task-aligned hain: `Cleaning_the_table`, `Customer`, `Not_occupied_table` | **#2 — occupied/not-occupied classes TS1 ke kaam ki hain** |
| **Roboflow "Restaurant Tables"** (TableMate) | **CC BY 4.0** (Universe page) | Image count **unverified** | Roboflow SDK, COCO/YOLO export | Unknown — classes: Bottle, Cup, Table | #3 — count verify karke dekho |
| **LVIS v1** | Annotations **CC BY 4.0** (secondary sources; official site fetch fail hui — run-3 se pehle re-verify karo) | 164k images, ~33 GB extracted | lvis API / S3, COCO format | **Nahi** — ye COCO ki hi images hain (dobara label ki hui), koi naya outdoor data nahi | **Low** — license saaf hai magar domain gap hal nahi karta |

**Baseline (pehle se istemal me):** COCO 2017 — annotations CC BY 4.0, images Flickr per-image licenses. Run 3 me COCO + OID mix karna hai, COCO ko replace nahi karna.

---

## 1. Open Images V7 — tafseel (TOP PICK)

- **Official page:** https://storage.googleapis.com/openimages/web/index.html · License section: https://storage.googleapis.com/openimages/web/factsfigures_v7.html#licenses
- **License (official page se, lafz-ba-lafz):** "The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0 license." + caveat: "we make no representations or warranties regarding the license status of each image and you should verify the license for each image yourself." — Matlab: attribution dena hai; per-image license ki 100% guarantee Google nahi deta (yehi sab se saaf commercial license hai jo kisi bade dataset ki hai).
- **Full size (official):** train 1,743,042 images / 14.6M boxes, 600 classes; val 41,620; test 125,436. Full download 561 GB — **poora download NAHI karna**.
- **Table classes (official class list CSV se verify kiya — `oidv7-class-descriptions-boxable.csv`, 602 lines, aaj download karke check kiya):**
  - `Table` (/m/04bcr3), `Kitchen & dining room table` (/m/0h8n5zk), `Coffee table` (/m/078n6m), `Billiard table` (/m/04p0qw)
  - Saath: `Chair` (/m/01mzpv), `Person` (/m/01g317) — TS1 ki teeno classes mojood hain
  - "Picnic table" naam ki koi alag class **nahi** hai.
- **Measured counts (validation bbox CSV se, 25 MB file aaj download karke gina — total 303,980 boxes, official Table 2 se match):**

  | Class | Boxes (val) | Images (val) |
  |---|---|---|
  | Table | 949 | 593 |
  | Kitchen & dining room table | 76 | 32 |
  | Coffee table | 56 | 45 |
  | Billiard table | 32 | 29 |
  | **Koi bhi table** | — | **642 / 41,620 (1.5%)** |
  | Chair | 827 | 311 |
  | Person | 16,753 | 7,144 |

- **Train-split Table count: unverified.** Validation density (1.5% images) se andaza **~15–25k Table images** train me (andaza hai — train me annotators ne "most specific" label par box banaya, is liye generic "Table" train me validation se kam ho sakta hai). Exact count Kaggle par train bbox CSV se nikala ja sakta hai (run-3 prep step).
- **Outdoor tables — evidence + had:** OID images Flickr se hain, official page ke mutabiq "very diverse… complex scenes" — COCO ki tarah curated indoor bias nahi. Ek dilchasp nuqta: train me generic `Table` label un tables ko milta hai jo dining/coffee/billiard me fit na hon — is me outdoor/patio/garden tables aane ka imkaan zyada hai (ye **inference** hai, fact nahi). **Outdoor fraction verify nahi hua — run-3 se pehle ~50 Table images ka sample dekhna LAZMI hai.**
- **Subset size (andaza, grounded):** full train 513 GB / 1.74M images ≈ 0.3 MB/image → 10k images ≈ 3 GB, 20k ≈ 6 GB. Kaggle disk (~20 GB) me COCO ke saath fit ho jata hai.
- **Download route (official, Google FiftyOne ko recommend karta hai):**
  ```python
  import fiftyone.zoo as foz
  dataset = foz.load_zoo_dataset(
      "open-images-v7", split="train",
      classes=["Table", "Kitchen & dining room table", "Coffee table",
               "Chair", "Person"],
      label_types=["detections"],
      max_samples=15000,
  )
  ```
  Alternative (bina FiftyOne): official `downloader.py` (`wget https://raw.githubusercontent.com/openimages/dataset/master/downloader.py`) + bbox CSV se filter ki hui image-ID list. Bbox CSV format: `ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,...` (normalized coords).
- **COCO-format fit: AASAAN.** FiftyOne se seedha COCO export hota hai; ya CSV → COCO JSON script chand lines ka hai (normalized XYWH → COCO bbox). OID ke `IsGroupOf` / `IsDepiction` flags wale boxes ko filter karna (cartoon/group boxes nahi chahiye).
- **Ek nuqta:** FiftyOne ka `classes` filter OR hota hai — "Table" wali images ke saath un images ke baqi boxes bhi aayenge (achha hai: person/chair context bhi mil jayega).

## 2. Roboflow Universe — tafseel

Teeno datasets ki license unke Universe pages par **CC BY 4.0** verify hui (15 Nov 2026 ko pages khol kar parhi gayi). **Har dataset ki license alag hoti hai — ye teeno CC BY 4.0 hain, magar koi aur Roboflow dataset uthane se pehle uski apni license page par zaroor check karni hai.**

| Dataset | Link | Images | Classes (page se) | Notes |
|---|---|---|---|---|
| cafe (vikas-sai) | universe.roboflow.com/vikas-sai/cafe-0mymf | **600** (verified) | Chair, Person, Tables | Koi description nahi; outdoor ya indoor — unverified |
| Restaurant Detection (Omran) | universe.roboflow.com/omran-xkbqt/restaurant-detection-4y9qt | **unverified** | Cleaning_the_table, Customer, Not_occupied_table | `Not_occupied_table` class TS1 ke empty/occupied kaam se seedha milti hai |
| Restaurant Tables (TableMate) | universe.roboflow.com/tablemate/restaurant-tables-ymr9k-lhaiq | **unverified** | Bottle, Cup, Table | YOLOv11 model bhi hosted hai — model NAHI chahiye, sirf dataset |

- **Download route:** Roboflow Python SDK (free account + API key chahiye):
  ```python
  from roboflow import Roboflow
  rf = Roboflow(api_key="YOUR_KEY")
  project = rf.workspace().project("cafe-0mymf")
  dataset = project.version(VERSION).download("coco")  # VERSION page par dekhna hoga (unverified)
  ```
  Export formats me COCO JSON mojood hai — TS1 ke training pipeline me seedha fit ho jata hai.
- **Quality caveat:** Ye chhote community datasets hain — annotation quality COCO/OID jaisi guaranteed nahi. Download ke baad sample images dekh kar quality check karni hai. Image count aur outdoor fraction download ke waqt verify honge.
- **"Cafe Management" (29,865 images, CC BY 4.0) check kiya — REJECT:** classes Spill/Trash/Lost-items hain, tables nahi. Naam dhoka deta hai.

## 3. LVIS v1 — tafseel (low priority)

- **Kya hai:** COCO ki images par 1,203 categories, ~2M high-quality masks, 164k images, ~33 GB extracted. `dining table` category mojood hai. Format COCO jaisa hai.
- **License:** annotations CC BY 4.0, images COCO ki (CC BY 4.0) — Purdue RCAC docs + GPPF paper (arXiv 2208.02148) asset table se. **Official site (lvisdataset.org) aaj fetch nahi ho saki — istemal se pehle license dobara verify karni hai.**
- **Masla:** Images COCO ki hi hain — **koi naya outdoor table data nahi deta.** Domain gap hal nahi karta. Is liye shortlist me hai magar aakhri number par.

## 4. Koi dedicated outdoor-cafe-table dataset NAHI mila

Kaggle + web search me koi picnic/cafe/patio-specific table detection dataset nahi mila. Jo mila wo ya to tabletop-objects ka tha (OCTScenes — neeche rejected me) ya public nahi tha (Indonesian paper ka 500-image dataset — neeche rejected me). Is liye OID + Roboflow + teacher-labeling hi raasta hai.

---

## Teacher-Labeling Option

**Idea:** Public footage/images par ek bade open-weight detector se auto-labels (bounding boxes) banao, phir apne chhote TS1 model ko un labels par train karo. Ye industry me aam practice hai (Roboflow ka Autodistill — Apache-2.0 — yehi karta hai).

### License caveats — teacher ke hisaab se

| Teacher | Code license | Weights license | Teacher-labels se commercial student train karna |
|---|---|---|---|
| **Grounding DINO (original, Swin-T/B)** | Apache-2.0 | Apache-2.0 | **SAAF.** Permissive license; labels par koi copyleft nahi. |
| **OWLv2** (Google) | Apache-2.0 | Apache-2.0 | **SAAF.** |
| **RF-DETR** (Nano–Large) | Apache-2.0 | Apache-2.0 | **SAAF.** (XL/2XL/Atto–Pico alag PML 1.0 license — unse bacho.) |
| **Florence-2** (Microsoft) | MIT | MIT | **SAAF.** |
| **RT-DETR** (official repo) | Apache-2.0 | Apache-2.0 | **SAAF** — magar Ultralytics package ke through load karne par AGPL terms lag jate hain; official repo istemal karo. |
| **YOLOv8 / YOLO11 / YOLO26** (Ultralytics) | AGPL-3.0 | AGPL-3.0 | **SAF NAHI — mat karo.** Neeche tafseel. |

**YOLO wali baat tafseel se (zaroori):**
- Ultralytics ka code + weights **AGPL-3.0** hain. AGPL ka matlab: commercial use ki ijazat hai magar poori application ka source AGPL par kholna parta hai (network service par bhi, Section 13) — warna paid Enterprise License leni parti hai.
- Labels (coordinates + class names) aam taur par "facts" hote hain jin par copyright nahi lagta, aur AGPL program ke **output** ko cover nahi karta — **magar** Ultralytics ka apna stated position is se aage hai: unke community forum par official reply (Nov 2025) ke mutabiq "any project that uses Ultralytics code or models must treat its entire larger work as AGPL-licensed", aur unhon ne ek repo ko flag kiya jo "distilled model on Ultralytics ones" bech raha tha (potential AGPL violation). Matlab: **Ultralytics YOLO se distill kiye hue student model ko bhi AGPL ke dairay me manta hai.**
- Nateeja: YOLO-teacher se labels bana kar student train karna legally grey area hai jahan vendor khud dawa karta hai ke student AGPL hai. Investor diligence ya customer legal review me ye flag hoga. **Faida (YOLO thora behtar boxes de sakta hai) risk ke muqable me kuch nahi — YOLO ko teacher mat banao.** Grounding DINO / OWLv2 Apache-2.0 ke saath ye masla hi nahi.

**Grounding DINO wali ehtiyat:** Sirf **original** Grounding DINO (Swin-T/Swin-B) ke open weights hain. Grounding DINO 1.5 / 1.6 / 1.6 Pro / DINO-X ke weights public **nahi** — wo paid API hain (repo me sirf client code hai). Galat version mat uthana.

### "From-scratch" claim par asar — imaandaar note

- **Human-annotated public data (OID, Roboflow, COCO):** Claim par **koi asar nahi**. Architecture apna, weights apne, training apni — data public hona from-scratch ko khatam nahi karta. Yehi standard hai.
- **Apache-2.0 teacher se auto-labels:** Claim **barqarar rehta hai**, magar sachai se bayan karna hoga: "architecture aur weights from scratch; training labels me human annotations ke saath Apache-2.0 open-vocabulary detector se bane auto-labels bhi hain (human-verified sample ke saath)." Labels annotation hain, model ki naqal nahi — teacher ka koi weight, architecture ya code student me nahi jata. Investor ke saamne ye dawa mazboot hai **agar disclose kiya jaye**; chhupaya jaye aur baad me pakra jaye to bharosa toot-ta hai.
- **YOLO (AGPL) teacher se:** Claim **kamzor ho jata hai** — na sirf Ultralytics ke derivative-work dawe ki wajah se, balki is liye bhi ke "from scratch" kehte hue AGPL model se seekha hua student investor ko galat bayan lagega. Mat karo.
- **Ek technical caveat:** Teacher ki khamiyan student me transfer hoti hain. Grounding DINO khud COCO/Objects365/GoldG par train hua hai — uska "table" concept bhi indoor-biased ho sakta hai. Is liye teacher-labels ko **verify** karna hai: outdoor frames par teacher ke boxes ka sample insaan dekhe, phir train karo. Teacher-labels supplement hon, bunyad nahi — bunyad OID + Roboflow + apni footage ki human labels hon.

---

## Rejected List (shortlist me NAHI — wajah ke saath)

| Dataset | Wajah |
|---|---|
| **Objects365** (v1/v2) | Official site (objects365.org/download.html) par saaf likha hai: **"available for the academic purpose only"**. Annotations CC BY 4.0 hain magar dataset-level academic-only pabandi + registration (Biendata) hai. Commercial product ke liye NAHI. (Size: 1.74M train images, 712 GB — waise bhi bara.) Kahi blogs "commercial allowed" likhte hain — **wo ghalat hain; official page academic-only kehta hai.** |
| **ADE20K** | **Non-commercial research and education only.** Commercial use mana hai. (Waise bhi segmentation dataset hai, 150 classes.) |
| **Pascal VOC 2007/2012** | Academic/non-commercial use; images Flickr terms ke tehet. `diningtable` class hai magar ~11.5k images, zyada tar indoor — commercial + coverage dono me fail. |
| **Indonesian paper dataset** (Soto Madura restaurant, 500 images: Empty/Occupied/Dirty Table, YOLOv8m mAP@50 97.95%) | **Publicly available nahi** — paper me koi download link nahi mila. Sirf reference ke liye achha hai (yehi task, yehi classes). |
| **OCTScenes** | Tabletop scenes (table par rakhi cheezon) ka dataset hai — **tables khud detect karne ka nahi**. Ghalat task. |
| **ImageNet** | Non-commercial research license; table detection boxes bhi nahi. |
| **Cityscapes** | Non-commercial; driving scenes, tables nahi. |
| **Roboflow "Cafe Management"** (29,865 img, CC BY 4.0) | License saaf hai magar classes Spill/Trash/Lost-items hain — tables bilkul nahi. Naam se dhoka na khana. |

---

## Run 3 ke liye Recommendation (tarteeb se)

1. **Pehle — OID V7 Table-subset (main data).** FiftyOne se `Table` + `Kitchen & dining room table` + `Coffee table` + `Chair` + `Person`, train split, `max_samples` ~10–15k table images (≈3–5 GB andaza). COCO ke saath mix karo (COCO mat chhoro — person/chair wahan se mazboot hain). **Pehla step: ~50 OID Table images ka sample dekh kar outdoor fraction check karo** — agar outdoor tables na hon to plan badalna hoga.
2. **Saath — Roboflow datasets.** `cafe` (600 img, verified) + Omran `restaurant-detection` (occupied/not-occupied classes) + TableMate `restaurant-tables` — teeno CC BY 4.0, COCO export. Download ke waqt image counts + quality verify karo. Ye chhote hain, magar seedha restaurant domain hain.
3. **Supplement (optional) — Teacher-labeling, sirf Apache-2.0 teacher se.** Grounding DINO (original Swin-T/B) ya OWLv2 se public webcam/cafe footage frames par auto-labels; human sample-verification ke saath. **YOLO kabhi teacher nahi.**
4. **Kaggle quota note:** Quota sirf ~2h baaqi hai (run 2 ke baad) — run 3 is hafte fit nahi hota. Saturday reset ya doosra account chahiye (pehle se noted). Data prep (FiftyOne download + COCO convert) CPU ka kaam hai, GPU quota kharch kiye baghair Kaggle/VM par ho sakta hai.
5. **Attribution:** OID (CC BY 4.0 / CC BY 2.0) aur Roboflow datasets (CC BY 4.0) ke liye attribution dena hai — repo me ek `DATA-LICENSES.md` ya README section me credits likhne hain.

---

## Sources (sab 2026-11-15 ko verify kiye gaye)

- Open Images V7 factsfigures + license: storage.googleapis.com/openimages/web/factsfigures_v7.html (annotations CC BY 4.0, images CC BY 2.0)
- Open Images V7 download/FiftyOne: storage.googleapis.com/openimages/web/download_v7.html
- OID boxable class list CSV: storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv (602 lines, aaj download karke verify kiya)
- OID validation bbox CSV: storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv (25 MB, aaj download karke Table/Chair/Person counts gine; total 303,980 boxes official figure se match)
- Objects365 license: objects365.org/download.html ("available for the academic purpose only")
- Roboflow Universe pages: universe.roboflow.com/vikas-sai/cafe-0mymf · /omran-xkbqt/restaurant-detection-4y9qt · /tablemate/restaurant-tables-ymr9k-lhaiq (teeno CC BY 4.0)
- Dataset license comparison: docs.dodao.io/perception/object-perception/models-that-find/ (Sep 2026, LICENSE files se parha hua) + fullstackcv/playbook data README
- LVIS license: rcac-docs.s3-hosted.rcac.purdue.edu/datasets/ai/LVIS/ + arXiv:2208.02148 asset table (official site fetch fail — re-verify pending)
- YOLO/AGPL: savant-ai.io/blog/yolo-commercial-licensing/ · libreyolo.com/articles/yolo-licenses-explained · Ultralytics community reply (Nov 2025, community.ultralytics.com) — distilled models par AGPL dawa
- Grounding DINO / OWLv2 / RF-DETR licenses: docs.dodao.io (upar) · forasoft.com open-vocab guide (Oct 2026) · roboflow.com/licensing/2026-10-26 · nrl-ai/anylearning-oss model license policy
- Indonesian restaurant-table paper: archive.umsida.ac.id (500 images, Empty/Occupied/Dirty Table; dataset public nahi)
