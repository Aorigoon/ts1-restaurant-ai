# Open Images V7 — Table/Chair/Person subset (PLAN, NOT DOWNLOADED)

**Status: BLOCKED on license approval. DO NOT download the images until Zain
approves CC BY 2.0.** The annotations (CSVs) are CC BY 4.0; the IMAGES are
CC BY 2.0, which is NOT in the run-5 allowed-license list (CC BY 4.0, CC0,
MIT, Apache-2.0). This file is preparation only — no OID images were downloaded.

## Why it matters
The biggest remaining lever for run-5 table data. OID V7 train has ~25k
Table images (extrapolated below) — more than double the entire current
public-dataset pool (11,222 images). Directly targets run 4's distant-table
failure (OID tables are diverse: dining, outdoor, office, etc.).

## Counts (measured 2026-11-18 from the V5 validation bbox CSV — V7 validation
## is the same 41,620-image set; V7 train ≈ 41.9x validation)
Validation (41,620 images, human-verified boxes):
- Table (/m/04bcr3): 593 images, 949 boxes
- Chair (/m/01mzpv): 311 images, 827 boxes
- Person (/m/01g317): 7,144 images, 16,753 boxes
- Kitchen & dining room table (/m/0h8n5zk): 32 images, 76 boxes
- Coffee table (/m/078n6m): 45 images, 56 boxes
- UNION (any TS1 class): 7,668 images (18% of validation)

Train extrapolation (1,743,042 images = 41.9x validation):
- Table ≈ 24,800 images; Chair ≈ 13,000; Person ≈ 299,000.
- Recommended pull if approved: Table + Kitchen&dining-table images from
  train + validation ≈ 25,500 images ≈ 5 GB (at ~200 KB/image).
  (Chair/Person come along in the same images; no separate pull needed.)

## Procedure (if approved)
1. Get the V7 train bbox CSV + build the image-ID list for LabelName in
   {/m/04bcr3, /m/0h8n5zk} (Table + Kitchen&dining table).
   NOTE (2026-11-18): the V7 bbox CSV URLs 403'd from this VM
   (`oidv7-{train,val,test}-annotations-bbox.csv` — object does not exist
   under that name or is not public). The V5 validation bbox CSV
   (`openimages/v5/validation-annotations-bbox.csv`, 25 MB) downloads fine.
   Alternatives: FiftyOne `load_zoo_dataset("open-images-v7", classes=["Table",
   "Kitchen & dining room table"])` (handles URLs itself), or find the
   correct V7 bbox CSV paths from the TFDS builder at download time.
2. Download images with the official script:
   `wget https://raw.githubusercontent.com/openimages/dataset/master/downloader.py`
   `python downloader.py <id-list.txt> --download_folder=<dir> --num_processes=5`
   (ID list lines: `train/<image-id>` / `validation/<image-id>`.)
3. Convert OID boxes (normalized xmin/xmax/ymin/ymax) to COCO JSON.
4. Eye-check 4+ random samples (task rule applies) + run clean_dataset.py.
5. Filter: drop `IsDepiction=1` boxes (cartoons/drawings of tables) and
   `IsGroupOf` crowd boxes at conversion time.

## Caveats
- OID images are Flickr photos (varied domains), NOT restaurant CCTV —
  good for table diversity, not a CCTV replacement.
- Train boxes are less exhaustively verified than validation (more missing
  boxes → false negatives). Prefer validation; treat train as noisier.
- The images' CC BY 2.0 license requires attribution; the merge must record
  it per-image if Zain approves.
- Class MIDs (from oidv7-class-descriptions-boxable.csv):
  Table /m/04bcr3, Chair /m/01mzpv, Person /m/01g317,
  Kitchen & dining room table /m/0h8n5zk, Coffee table /m/078n6m.
