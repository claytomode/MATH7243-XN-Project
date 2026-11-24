"""Labels, segmentation masks, dataset index and splitting.

Ported from the first cells of notebooks/02_original_v5.ipynb, with fixes:
  * Masks: "Majority Label" polygons are a flat list of points, which the
    notebook's parser skipped, so ~55% of annotated images got an EMPTY mask.
    Both formats are handled now.
  * The intraventricular tracing file ("Brain Hemorrhage Tracing", column
    "ROI") is included; the notebook dropped it (0 intraventricular masks).
  * Flagged / corrupt IDs are excluded from the image index too (the notebook
    only excluded them from the label tables).
  * Image files are indexed once instead of glob-ing per image.
"""

from __future__ import annotations

import ast
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split

from . import CLASSES, WINDOWS, config

CORRUPT_IDS = {"ID_6431af929"}  # per the course page: never try to read it
SUBTYPES = ["epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
_EMPTY = {"", "[]", "[[]]", "null", "nan"}


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def load_excluded_ids(flagged_txt_path: Path | str = config.FLAGGED_TXT) -> set[str]:
    excluded = set(CORRUPT_IDS)
    if os.path.exists(flagged_txt_path):
        with open(flagged_txt_path, encoding="utf-8", errors="ignore") as f:
            excluded |= {os.path.splitext(line.strip())[0] for line in f if line.strip()}
    return excluded


def clean_master_labels(csv_path: Path | str = config.LABELS_CSV, excluded_ids=None) -> pd.DataFrame:
    """hemorrhage-labels.csv + a single ``target_class`` column (7 classes)."""
    excluded_ids = load_excluded_ids() if excluded_ids is None else excluded_ids
    df = pd.read_csv(csv_path)
    df = df[~df["Image"].isin(excluded_ids)].copy()
    df["num_subtypes"] = df[SUBTYPES].sum(axis=1)
    conditions = [df["num_subtypes"] == 0, df["num_subtypes"] > 1] + [df[s] == 1 for s in SUBTYPES]
    df["target_class"] = np.select(conditions, ["normal", "multi"] + SUBTYPES, default="unknown")
    return df


# ---------------------------------------------------------------------------
# Segmentation annotations
# ---------------------------------------------------------------------------
def parse_polygons(raw) -> list[np.ndarray]:
    """Annotation string -> list of (N, 2) arrays of normalised (x, y) points.

    Handles every format in the Results CSVs:
      * ``[{"x":..,"y":..}, ...]``            one polygon  (Majority Label, ROI)
      * ``[[{"x":..}, ...], [{"x":..}, ...]]`` several      (Correct Label)
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, str):
        if raw.strip() in _EMPTY:
            return []
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            try:
                obj = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                return []
    else:
        obj = raw

    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, (list, tuple)) or not obj:
        return []
    if isinstance(obj[0], dict):  # flat list of points = a single polygon
        obj = [obj]

    polys = []
    for poly in obj:
        if not isinstance(poly, (list, tuple)):
            continue
        pts = [[p.get("x", 0), p.get("y", 0)] if isinstance(p, dict) else p for p in poly]
        pts = np.asarray([p for p in pts if len(p) == 2], dtype=np.float32)
        if len(pts) >= 3:
            polys.append(pts)
    return polys


def polygons_to_mask_and_area(raw, img_shape=(256, 256)):
    """Rasterise annotations -> (mask uint8, bleed_area_px, bbox [x, y, w, h])."""
    h, w = img_shape
    mask_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_img)
    for pts in parse_polygons(raw):
        if pts.max() <= 1.0:  # normalised coordinates
            pts = pts * np.array([w, h], dtype=np.float32)
        draw.polygon([tuple(p) for p in pts], outline=1, fill=1)
    mask = np.asarray(mask_img, dtype=np.uint8)
    area = int(mask.sum())
    if area:
        ys, xs = np.nonzero(mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]
    else:
        bbox = [0, 0, 0, 0]
    return mask, area, bbox


_STATE_RANK = {"Gold Standard": 0, "Labeled": 1, "In Progress": 2, "Ready": 3}


def clean_segmentation_csvs(results_pattern: str = config.RESULTS_GLOB, excluded_ids=None) -> pd.DataFrame:
    """All Results_*.csv merged to one row per image.

    Columns: Image, source_file, annotation_type, labeling_state, polygons,
    label_source ("correct" | "majority" | "roi"), has_bleed.

    Images annotated as having *no* bleed (``has_bleed == False``) are kept so
    you can drop them: the course page says they were mislabelled as
    hemorrhage and should not be used for training.
    """
    excluded_ids = load_excluded_ids() if excluded_ids is None else excluded_ids
    files = sorted(glob.glob(results_pattern))
    if not files:
        raise ValueError(f"No results CSV files found matching: {results_pattern}")

    parts = []
    for f in files:
        d = pd.read_csv(f)
        name = os.path.basename(f)
        kind = name.removeprefix("Results_").split(" Hemorrhage")[0].lower()
        if "ROI" in d.columns:  # intraventricular tracing set
            polys, src = d["ROI"], pd.Series("roi", index=d.index)
            kind = "intraventricular"
        else:
            correct = d.get("Correct Label", pd.Series(np.nan, index=d.index))
            majority = d.get("Majority Label", pd.Series(np.nan, index=d.index))
            use_correct = correct.notna() & ~correct.astype("string").str.strip().isin(_EMPTY - {"[[]]"})
            polys = correct.where(use_correct, majority)
            src = pd.Series(np.where(use_correct, "correct", "majority"), index=d.index)
        parts.append(pd.DataFrame({
            "Image": d["Origin"].astype(str).map(lambda x: os.path.splitext(os.path.basename(x))[0]),
            "source_file": name,
            "annotation_type": kind,
            "labeling_state": d.get("Labeling State"),
            "polygons": polys,
            "label_source": src,
        }))

    seg = pd.concat(parts, ignore_index=True)
    seg = seg[~seg["Image"].isin(excluded_ids) & (seg["labeling_state"] != "Flagged")]
    seg["has_bleed"] = seg["polygons"].map(lambda p: len(parse_polygons(p)) > 0)

    # One row per image: prefer Correct Label, then the most-reviewed state.
    seg["_rank"] = (seg["label_source"] != "correct").astype(int) * 10 + \
        seg["labeling_state"].map(_STATE_RANK).fillna(9)
    seg = seg.sort_values(["Image", "_rank"]).drop_duplicates("Image").drop(columns="_rank")
    return seg.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Image index (what's on disk under renders/)
# ---------------------------------------------------------------------------
def discover_windows(renders_dir: Path = config.RENDERS_DIR) -> tuple[str, ...]:
    """Window sub-folder names actually present (course page and notebook disagree)."""
    names = set()
    for cls_dir in Path(renders_dir).iterdir():
        if cls_dir.is_dir():
            names |= {p.name for p in cls_dir.iterdir() if p.is_dir()}
    return tuple(sorted(names))


def _list_ids(folder: Path) -> dict[str, str]:
    if not folder.is_dir():
        return {}
    return {e.name.rsplit(".", 1)[0]: e.path for e in os.scandir(folder)
            if e.is_file() and not e.name.startswith(".")}


def build_index(
    samples_per_class: int | None = None,
    seed: int = 42,
    windows=WINDOWS,
    renders_dir: Path = config.RENDERS_DIR,
    excluded_ids: set[str] | None = None,
    with_labels: bool = True,
    cleaned: bool = False,
) -> pd.DataFrame:
    """One row per image present in *all* ``windows``.

    Columns: Image, target_class (from the folder), one path column per window,
    and -- if ``with_labels`` -- the 5 subtype 0/1 columns from
    hemorrhage-labels.csv for multi-label training.

    ``samples_per_class=None`` keeps everything (use with ``make_tf_dataset``);
    ``500`` reproduces the notebook's balanced 3,500-image set.
    """
    renders_dir = Path(renders_dir)
    if not renders_dir.is_dir():
        raise FileNotFoundError(f"renders folder not found: {renders_dir} (see README 'Data')")
    excluded_ids = load_excluded_ids() if excluded_ids is None else set(excluded_ids)
    if cleaned:  # drop everything listed by scripts/clean_data.py
        ex_path = config.DATA_DIR / "cleaned" / "exclusions.csv"
        if not ex_path.exists():
            raise FileNotFoundError(f"{ex_path} missing -- run `uv run python scripts/clean_data.py`")
        excluded_ids |= set(pd.read_csv(ex_path)["Image"])
    rng = np.random.default_rng(seed)

    frames = []
    for cls in CLASSES:
        per_window = [_list_ids(renders_dir / cls / w) for w in windows]
        valid = sorted(set.intersection(*(set(d) for d in per_window)) - excluded_ids)
        if samples_per_class is not None and len(valid) > samples_per_class:
            valid = sorted(rng.choice(valid, size=samples_per_class, replace=False))
        df = pd.DataFrame({"Image": valid, "target_class": cls})
        for w, d in zip(windows, per_window):
            df[w] = [d[i] for i in valid]
        frames.append(df)
    index = pd.concat(frames, ignore_index=True)
    if index.empty:
        raise ValueError(f"No images found under {renders_dir} for windows {windows}")

    if with_labels and config.LABELS_CSV.exists():
        lab = pd.read_csv(config.LABELS_CSV, usecols=["Image", *SUBTYPES])
        index = index.merge(lab, on="Image", how="left")
        index[SUBTYPES] = index[SUBTYPES].fillna(0).astype("int8")
    return index


# ---------------------------------------------------------------------------
# In-memory loading (small experiments, sklearn models)
# ---------------------------------------------------------------------------
def load_image_stack(paths, img_size=(64, 64)) -> np.ndarray:
    """One grayscale image per window, stacked -> (H, W, C) float32 in [0, 1]."""
    chans = []
    for p in paths:
        with Image.open(p) as img:
            chans.append(np.asarray(img.convert("L").resize((img_size[1], img_size[0]))))
    return np.stack(chans, axis=-1).astype(np.float32) / 255.0


def load_images(index: pd.DataFrame, img_size=(64, 64), windows=WINDOWS) -> np.ndarray:
    X = np.empty((len(index), img_size[0], img_size[1], len(windows)), dtype=np.float32)
    for i, paths in enumerate(index[list(windows)].itertuples(index=False)):
        X[i] = load_image_stack(paths, img_size)
    return X


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_indices(y, test_size=0.2, val_size=0.1, seed=42):
    """Stratified train / val / test index arrays.

    Use val for early stopping and tuning; touch test only for the final
    numbers (the notebook validated on its test set).

    NOTE: split is per image. The labels have no patient/study IDs, so slices
    from one patient can land on both sides -- results are likely optimistic.
    """
    idx = np.arange(len(y))
    y = np.asarray(y)
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    val_idx = np.array([], dtype=int)
    if val_size:
        train_idx, val_idx = train_test_split(
            train_idx, test_size=val_size / (1 - test_size), random_state=seed, stratify=y[train_idx]
        )
    return train_idx, val_idx, test_idx
