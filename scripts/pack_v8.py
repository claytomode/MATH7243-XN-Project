"""Pack the v8 datasets -> data/packed_v8/ (new folder; renders and packed/ v7 data untouched).

    uv run python scripts/pack_v8.py [--crop] [--clahe] [--train-per-class 4000] [--size 256]

Classification (cls.npz)
  * cleaned images only (scripts/clean_data.py exclusions applied)
  * val and test: the SAME balanced 1,600/class pool and 70/10/20 split as
    scripts/compare_preprocessing.py -> 160 val + 320 test images per class
  * train: that pool's train part plus extra images of each class, up to
    --train-per-class (epidural only has ~1,630, the rest are capped)
  * X uint8 (N, size, size, 3), y (N,), S (N, 5) subtype flags, split, image
Segmentation (seg.npz)
  * every cleaned image with a bleed outline, same windows / crop, mask cropped identically

Also builds data/colab_upload_v8/ = {data/packed_v8, src/hemorrhage, 05_cleaned_data_two_head.ipynb}
(hard links; upload it to Google Drive as MyDrive/hemorrhage_v8).
"""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from hemorrhage import CLASSES, config
from hemorrhage.data import SUBTYPES, build_index, polygons_to_mask_and_area, split_indices
from hemorrhage.data import clean_segmentation_csvs
from hemorrhage.preprocess import load_stack

p = argparse.ArgumentParser()
p.add_argument("--size", type=int, default=256)
p.add_argument("--train-per-class", type=int, default=4000)
p.add_argument("--crop", action="store_true")
p.add_argument("--clahe", action="store_true")
p.add_argument("--windows", nargs=3, default=["brain_window", "subdural_window", "brain_bone_window"])
p.add_argument("--seg-only", action="store_true", help="only write the segmentation file")
p.add_argument("--seg-name", default="seg.npz", help="segmentation file name, e.g. seg_nocrop.npz")
args = p.parse_args()
OUT = config.DATA_DIR / "packed_v8"
EVAL_PER_CLASS = 1600


def _img(paths, size, crop, use_clahe):
    return load_stack(paths, size, crop=crop, use_clahe=use_clahe)


def _img_mask(item, size, crop, use_clahe):
    paths, poly = item
    full, _, _ = polygons_to_mask_and_area(poly, (512, 512))
    return load_stack(paths, size, crop=crop, use_clahe=use_clahe, mask=full)


def load_all(fn, items):
    with ProcessPoolExecutor(max_workers=2) as ex:
        return list(ex.map(fn, items, chunksize=64))


def pack_classification(W, kw):
    full = build_index(windows=W, cleaned=True)                      # all cleaned images
    pool = build_index(samples_per_class=EVAL_PER_CLASS, seed=42, windows=W, cleaned=True)
    y_pool = pool["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    tr, va, te = split_indices(y_pool, seed=42)
    split = pd.Series("train", index=pool.index)
    split.iloc[va], split.iloc[te] = "val", "test"
    pool["split"] = split.to_numpy()

    rng = np.random.default_rng(42)
    extra = []
    for cls in CLASSES:
        have = int(((pool["target_class"] == cls) & (pool["split"] == "train")).sum())
        cand = full[(full["target_class"] == cls) & ~full["Image"].isin(pool["Image"])]
        n = max(0, min(args.train_per_class - have, len(cand)))
        extra.append(cand.iloc[rng.permutation(len(cand))[:n]].assign(split="train"))
    cidx = pd.concat([pool, *extra], ignore_index=True)
    print(pd.crosstab(cidx["target_class"], cidx["split"]).reindex(CLASSES).to_string())

    X = np.stack(load_all(partial(_img, **kw), cidx[list(W)].itertuples(index=False, name=None)))
    y = cidx["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    np.savez_compressed(OUT / "cls.npz", X=X, y=y, S=cidx[SUBTYPES].to_numpy(np.float32),
                        split=cidx["split"].to_numpy(), image=cidx["Image"].to_numpy(),
                        classes=np.array(CLASSES), meta=np.array(str(vars(args))))


def pack_segmentation(W, kw):
    ex_ids = set(pd.read_csv(config.DATA_DIR / "cleaned" / "exclusions.csv")["Image"])
    seg = clean_segmentation_csvs()
    seg = seg[seg["has_bleed"] & ~seg["Image"].isin(ex_ids)]
    sidx = seg.merge(build_index(windows=W, with_labels=False).drop(columns="target_class"), on="Image")
    pairs = list(zip(sidx[list(W)].itertuples(index=False, name=None), sidx["polygons"]))
    #res = load_all(partial(_img_mask, **kw), pairs)
    # Preallocate arrays
    n = len(pairs)
    size = kw["size"]

    X = np.empty((n, size, size, 3), dtype=np.uint8)
    M = np.empty((n, size, size, 1), dtype=np.uint8)

    # Process images incrementally
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, (img, mask) in enumerate(
            ex.map(partial(_img_mask, **kw),
                   pairs, chunksize=16)
        ):
            X[i] = img
            M[i, ..., 0] = mask

            if (i + 1) % 100 == 0:
                print(f"Processed {i+1}/{n}", flush=True)
    s_tr, s_va, s_te = split_indices(sidx["annotation_type"], seed=42)
    s_split = np.empty(len(sidx), dtype="<U5")
    s_split[s_tr], s_split[s_va], s_split[s_te] = "train", "val", "test"
    np.savez_compressed(OUT / args.seg_name,
                        X=X,
                        M=M,
                        type=sidx["annotation_type"].to_numpy(),
                        image=sidx["Image"].to_numpy(), split=s_split, meta=np.array(str(vars(args))))
    print(f"segmentation: {len(sidx):,} images -> {OUT / args.seg_name}")


def build_upload_folder():
    up = config.DATA_DIR / "colab_upload_v8"
    shutil.rmtree(up, ignore_errors=True)
    (up / "data" / "packed_v8").mkdir(parents=True)
    for f in OUT.glob("*.npz"):
        os.link(f, up / "data" / "packed_v8" / f.name)
    shutil.copytree(config.REPO_ROOT / "src" / "hemorrhage", up / "src" / "hemorrhage",
                    ignore=shutil.ignore_patterns("__pycache__"))
    nb = config.REPO_ROOT / "notebooks" / "05_cleaned_data_two_head.ipynb"
    if nb.exists():
        shutil.copy(nb, up)
    gb = sum(f.stat().st_size for f in OUT.glob("*.npz")) / 1e9
    print(f"packed -> {OUT} ({gb:.2f} GB compressed)\nupload -> {up} (as MyDrive/hemorrhage_v8)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    W = tuple(args.windows)
    kw = dict(size=args.size, crop=args.crop, use_clahe=args.clahe)
    if not args.seg_only:
        pack_classification(W, kw)
    pack_segmentation(W, kw)
    if not args.seg_only:
        build_upload_folder()
