"""Data-cleaning audit -> data/cleaned/ (the original renders and CSVs are never modified).

    uv run python scripts/clean_data.py

Writes
  data/cleaned/image_stats.csv   one row per image on disk: class, tissue fraction, content hash
  data/cleaned/exclusions.csv    Image, reason   (what `build_index(cleaned=True)` drops)

Exclusion rules
  flagged        flagged.txt + the corrupt ID (already excluded by default)
  no_bleed       annotators outlined no bleed, though the image sits in a hemorrhage folder
                 (course page: these were mislabelled; don't train on them)
  near_empty     < 5% of the brain-window slice is tissue (top/bottom of the skull)
  label_conflict pixel-identical copies of one slice saved under different IDs *and* different
                 classes (e.g. intraventricular vs multi): all copies dropped
  duplicate      pixel-identical copies with the same class: the first is kept
(identical = same hash of a quantised thumbnail; spot-checked as pixel-identical at 512 px)
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from hemorrhage import config
from hemorrhage.data import build_index, clean_segmentation_csvs, load_excluded_ids

OUT = config.DATA_DIR / "cleaned"
TISSUE_MIN = 0.05


def stats(path):
    with Image.open(path) as im:
        im.draft("L", (128, 128))  # fast JPEG decode at reduced size
        a = np.asarray(im.convert("L").resize((128, 128)))
    return float((a > 20).mean()), hashlib.md5((a[::2, ::2] // 8).tobytes()).hexdigest()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    idx = build_index(with_labels=False, excluded_ids=set())
    print(f"{len(idx):,} images on disk; computing stats...")
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(stats, idx["brain_window"], chunksize=256))
    idx["tissue_frac"] = [r[0] for r in res]
    idx["hash"] = [r[1] for r in res]
    idx[["Image", "target_class", "tissue_frac", "hash"]].to_csv(OUT / "image_stats.csv", index=False)

    seg = clean_segmentation_csvs(excluded_ids=set())
    reasons = []
    reasons += [(i, "flagged") for i in idx["Image"] if i in load_excluded_ids()]
    reasons += [(i, "no_bleed") for i in idx["Image"][idx["Image"].isin(seg.loc[~seg["has_bleed"], "Image"])]]
    reasons += [(i, "near_empty") for i in idx["Image"][idx["tissue_frac"] < TISSUE_MIN]]
    # Identical pixels under several IDs. If the copies disagree on the class, nobody knows
    # which label is right -> drop every copy. Otherwise keep the first copy.
    n_cls = idx.groupby("hash")["target_class"].transform("nunique")
    reasons += [(i, "label_conflict") for i in idx["Image"][n_cls > 1]]
    reasons += [(i, "duplicate") for i in idx["Image"][(n_cls == 1) & idx.duplicated("hash", keep="first")]]
    ex = pd.DataFrame(reasons, columns=["Image", "reason"]).drop_duplicates("Image")
    ex.to_csv(OUT / "exclusions.csv", index=False)

    cross = idx[idx.duplicated("hash", keep=False)].groupby("hash")["target_class"].nunique()
    print("\nexclusions by reason:", ex["reason"].value_counts().to_dict())
    print("by class:", idx[idx["Image"].isin(ex["Image"])]["target_class"].value_counts().to_dict())
    print(f"duplicate groups spanning two classes: {(cross > 1).sum()}")
    print(f"kept {len(idx) - len(ex):,} of {len(idx):,} -> {OUT}")
