"""Pack the raw renders into data/packed/*.npz (used locally AND on Colab).

    uv run python scripts/pack_for_colab.py

Also assembles data/colab_upload/ = {data/packed, src/hemorrhage} (hard links, no
extra disk). Upload that folder to Google Drive as "MyDrive/hemorrhage" to run
the v7 notebook on Colab. The data is confidential: keep the Drive folder private.
"""

import os
import shutil

import numpy as np
from PIL import Image

from hemorrhage import CLASSES, config
from hemorrhage.data import build_index, split_indices
from hemorrhage.features import RGB_WINDOWS
from hemorrhage.packed import PACKED_DIR
from hemorrhage.segmentation import rasterize, seg_index

PACKED_DIR.mkdir(parents=True, exist_ok=True)


def load_rgb(index, size):
    X = np.empty((len(index), size, size, 3), dtype=np.uint8)
    for i, paths in enumerate(index[list(RGB_WINDOWS)].itertuples(index=False)):
        X[i] = np.stack([np.asarray(Image.open(p).convert("L").resize((size, size), Image.BILINEAR))
                         for p in paths], axis=-1)
        if i % 2000 == 0:
            print(f"  {i:,}/{len(index):,}")
    return X


def split_array(n, tr, va, te):
    s = np.empty(n, dtype="<U5")
    s[tr], s[va], s[te] = "train", "val", "test"
    return s


# Segmentation: every image with a bleed outline, 256 px
idx = seg_index()
print(f"segmentation: {len(idx):,} images")
np.savez(PACKED_DIR / "seg_256.npz", X=load_rgb(idx, 256), M=rasterize(idx, 256),
         type=idx["annotation_type"].to_numpy(), image=idx["Image"].to_numpy(),
         split=split_array(len(idx), *split_indices(idx["annotation_type"], seed=42)))

# Classification: balanced 1,693/class (epidural has 1,693), 224 px
cidx = build_index(samples_per_class=1693, seed=42)
y = cidx["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
print(f"classification: {len(cidx):,} images")
np.savez(PACKED_DIR / "cls_224.npz", X=load_rgb(cidx, 224), y=y, image=cidx["Image"].to_numpy(),
         split=split_array(len(cidx), *split_indices(y, seed=42)), classes=np.array(CLASSES))

# Colab upload folder: MyDrive/hemorrhage/{data/packed, src/hemorrhage}
up = config.DATA_DIR / "colab_upload"
shutil.rmtree(up, ignore_errors=True)
(up / "data" / "packed").mkdir(parents=True)
for f in PACKED_DIR.glob("*.npz"):
    os.link(f, up / "data" / "packed" / f.name)
shutil.copytree(config.REPO_ROOT / "src" / "hemorrhage", up / "src" / "hemorrhage",
                ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy(config.REPO_ROOT / "notebooks" / "04_baselines_and_transfer_learning.ipynb", up)
size = sum(f.stat().st_size for f in PACKED_DIR.glob("*.npz")) / 1e9
print(f"\npacked -> {PACKED_DIR} ({size:.1f} GB)\nupload  -> {up}  (as MyDrive/hemorrhage)")
