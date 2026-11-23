#!/usr/bin/env python3
"""Resolve cross-dataset duplicates found by cross_dedup_check.py.

Removal policy (keeps the richer annotation for each shared image):
- headgear <-> hotel (244 pairs): hotel copy has table boxes -> remove headgear's
  copy (237); hotel copy lacks any table class -> remove hotel's copy (7).
- insper <-> varun (7 pairs): remove varun's copy (insper labels are denser;
  varun loses 0.5% of its frames).
- cafeteria-labelling <-> datasetvision (2 pairs): remove cafeteria-labelling's
  copy (person-only labels are a subset of datasetvision's 4-class labels).
- datasetvision <-> hotel (1 pair): remove datasetvision's copy.

For each removed image: delete the file, prune its COCO JSON entries, update
the dataset's clean-report (kept_images, duplicates, + cross_dataset_removed
field). READMEs are updated separately by hand (box counts recomputed).
Appends a "resolution" section to cross-dataset-dups.json.
"""
import glob
import json
import os
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(BASE, "datasets")
TABLEISH = {"Dining Tables", "Outdoor Dining Table", "End - Side Tables"}


def load_classes(ds):
    out = {}
    for j in glob.glob(os.path.join(DS, ds, "*", "_annotations.coco.json")):
        data = json.load(open(j))
        names = {c["id"]: c["name"] for c in data["categories"]}
        cls = defaultdict(set)
        for a in data["annotations"]:
            cls[a["image_id"]].add(names.get(a["category_id"], "?"))
        for im in data["images"]:
            out[im["file_name"]] = sorted(cls.get(im["id"], []))
    return out


def remove_image(ds, relpath):
    """Delete file + prune COCO JSON. Returns (was_present, n_annotations_removed)."""
    full = os.path.join(DS, relpath)
    split = os.path.dirname(relpath)  # e.g. 'headgear.../train'
    fname = os.path.basename(relpath)
    was_present = os.path.exists(full)
    if was_present:
        os.remove(full)
    cf = os.path.join(DS, split, "_annotations.coco.json")
    j = json.load(open(cf))
    img = [i for i in j["images"] if i["file_name"] == fname]
    if not img:
        return was_present, 0
    iid = img[0]["id"]
    n_ann = len([a for a in j["annotations"] if a["image_id"] == iid])
    j["images"] = [i for i in j["images"] if i["id"] != iid]
    j["annotations"] = [a for a in j["annotations"] if a["image_id"] != iid]
    json.dump(j, open(cf, "w"))
    return True, n_ann


def recount_images(ds):
    n = 0
    for cf in glob.glob(os.path.join(DS, ds, "*", "_annotations.coco.json")):
        n += len(json.load(open(cf))["images"])
    return n


def main():
    d = json.load(open(os.path.join(BASE, "cross-dataset-dups.json")))
    hotel_cls = load_classes("hotel-common-areas-restaurant")

    to_remove = defaultdict(set)  # ds -> set of relpaths
    for n in d["near_cross_dataset_pairs_hamming_le2"]:
        pair = {n[0], n[2]}
        if pair == {"headgear-restaurant-tables", "hotel-common-areas-restaurant"}:
            hfile = os.path.basename(n[3])  # hotel is n[2] or n[0]?
            # n = [dsA, fileA, dsB, fileB, ham]; figure out which is hotel
            if n[0] == "hotel-common-areas-restaurant":
                hotel_rel, hg_rel = n[1], n[3]
            else:
                hotel_rel, hg_rel = n[3], n[1]
            if set(hotel_cls.get(os.path.basename(hotel_rel), [])) & TABLEISH:
                to_remove["headgear-restaurant-tables"].add(hg_rel)
            else:
                to_remove["hotel-common-areas-restaurant"].add(hotel_rel)
        elif pair == {"insper-restaurant-tables", "varun-table-detection"}:
            v_rel = n[1] if n[0] == "varun-table-detection" else n[3]
            to_remove["varun-table-detection"].add(v_rel)
        elif pair == {"cafeteria-labelling", "datasetvision-restaurant"}:
            c_rel = n[1] if n[0] == "cafeteria-labelling" else n[3]
            to_remove["cafeteria-labelling"].add(c_rel)
        elif pair == {"datasetvision-restaurant", "hotel-common-areas-restaurant"}:
            dv_rel = n[1] if n[0] == "datasetvision-restaurant" else n[3]
            to_remove["datasetvision-restaurant"].add(dv_rel)
    for e in d["exact_cross_dataset_pairs"]:
        if {e[0], e[2]} == {"insper-restaurant-tables", "varun-table-detection"}:
            v_rel = e[1] if e[0] == "varun-table-detection" else e[3]
            to_remove["varun-table-detection"].add(v_rel)

    removed = {}
    for ds, rels in sorted(to_remove.items()):
        n_ann = 0
        newly = []
        for rel in sorted(rels):
            was_present, a = remove_image(ds, rel)
            n_ann += a
            if was_present:
                newly.append(os.path.basename(rel))
        removed[ds] = {"images": len(newly), "annotations": n_ann}
        # update clean report (self-correcting: recount from JSONs; fields are lists)
        rp = os.path.join(DS, ds + ".clean-report.json")
        r = json.load(open(rp))
        r["kept_images"] = recount_images(ds)
        dups = r.get("duplicates", [])
        if isinstance(dups, list):
            have = set(dups)
            r["duplicates"] = dups + [x for x in newly if x not in have]
        else:
            r["duplicates"] = dups + len(newly)
        r["cross_dataset_removed"] = r.get("cross_dataset_removed", 0) + len(newly)
        json.dump(r, open(rp, "w"), indent=1)
        print(f"{ds}: removed {len(newly)} images ({n_ann} annotations), kept now {r['kept_images']}")

    d["resolution"] = {
        "policy": "keep the richer annotation per shared image; see resolve_cross_dups.py",
        "removed": removed,
        "total_images_removed": sum(v["images"] for v in removed.values()),
    }
    json.dump(d, open(os.path.join(BASE, "cross-dataset-dups.json"), "w"), indent=1)
    print("total removed:", sum(v["images"] for v in removed.values()))


if __name__ == "__main__":
    main()
