# TS1 Run 3 — Data Sources & Licenses

Training data for run 3. Every source below is used with its license terms
in mind; attribution is owed where the license asks for it.

## COCO 2017 (base)
- Annotations CC BY 4.0; images under per-image Flickr licenses.
- Source: https://cocodataset.org (downloaded by train.py on Kaggle).
- Role: person/chair strength; dining tables are indoor-biased (the gap
  run 3 exists to fix).

## Roboflow Universe — "Restaurant Tables" (TableMate)
- License: **CC BY 4.0** (verified on the Universe page + via API).
- Source: https://universe.roboflow.com/tablemate/restaurant-tables-ymr9k-lhaiq
  (version 2, COCO export, downloaded via the custom.roboflow connector).
- 3,612 images (1,551 unique + augmentation), 15,695 `table` boxes on real
  wide-view CCTV restaurant footage. Only table/people/waiter classes are
  used (remapped to dining table/person); 26 tabletop-object classes dropped.
- Attribution: "Restaurant Tables dataset by TableMate, CC BY 4.0, via
  Roboflow Universe."

## Teacher labels (Grounding DINO-tiny on live restaurant streams)
- Teacher: IDEA-Research/grounding-dino-tiny (Swin-T), code + weights
  **Apache-2.0**. Labels are bounding-box coordinates produced by the
  teacher; no teacher weights, architecture, or code enter the student.
- Frames: fresh clips captured from intentionally-public YouTube live
  restaurant streams during dinner rush (Marunuma Japan, Lyn's / Supladoz /
  Lyn's Sisig / Felve's, all Davao except Marunuma). Frames stay local and
  in a PRIVATE Kaggle dataset; they are not redistributed or published.
  The original test clips (footage-test/live-restaurant/clips/) are
  evaluation-only and are NEVER in the training set.
- Every labeled frame is human-verified before training (teacher false
  positives overlap true-table scores, so thresholding alone cannot clean
  the labels).
- Disclosure for investors: "Architecture and weights are from scratch.
  Training labels combine human annotations (COCO, Roboflow) with
  human-verified auto-labels from an Apache-2.0 open-vocabulary detector."

## NOT used
- **Omran "Restaurant Detection"** (Roboflow, claimed CC BY 4.0): dropped.
  Only 123 images from 1–2 Shutterstock videos (same restaurant), loose
  zone-style boxes, and visible Shutterstock watermarks make the CC BY 4.0
  claim unreliable.
- **Roboflow "cafe" (vikas-sai)**: 600 images but 0 generated versions, so
  no export exists; not downloaded.
- **Open Images V7**: sampled 60 Table-family images — only ~4% were
  target-domain (restaurant/cafe); full download stopped. A small targeted
  subset (Kitchen & dining room table, Coffee table) remains optional.
- **Objects365**: academic purpose only (official site) — never used.
- **YOLO (Ultralytics, AGPL-3.0)**: never used as a teacher or otherwise.
