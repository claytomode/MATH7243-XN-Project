# Intracranial Hemorrhage Classification from Head CT

ML1 (MATH 7243) team project. We classify head-CT slices into 7 classes:
`normal`, `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, `multi`.

## What's here

| Path | Contents |
|---|---|
| `notebooks/ML1_project_v5.ipynb` | Current pipeline: data cleaning → LogReg / LDA / QDA / MLP / CNNs / MobileNetV2 transfer learning |
| `notebooks/ML1_project_v4.ipynb` | Previous version (v5 mainly changes plot labels for a 2×3 confusion-matrix grid) |
| `docs/` | Progress report (PDF) and meeting notes |

## Pipeline (v5)

1. **Cleaning:** drop corrupt/flagged IDs (`flagged.txt`), collapse the subtype labels in
   `hemorrhage-labels.csv` into one target class, parse segmentation-mask CSVs.
2. **Dataset:** 500 images per class (3,500 total). Only IDs that exist in all 4 CT windows
   (brain-bone, brain, max-contrast, subdural) are used; these are stacked as a 4-channel image.
3. **Classic models:** flatten 64×64×4 → standardize → PCA (653 comps) → Logistic Regression, LDA, QDA, MLP.
4. **Deep models:** CNNs at 64/128/256 px, augmentation, class weighting, MobileNetV2 transfer learning.

Test accuracy (700 held-out images, chance ≈ 14%):

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.25 |
| LDA | 0.30 |
| QDA | 0.33 |
| MLP | 0.32 |
| CNN (lower LR + He init, 64 px) | **0.37** |
| CNN 128 px | **0.37** |
| MobileNetV2 (frozen) | 0.30 |

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter lab
```

In Jupyter pick the project's `.venv` kernel.

## Data

**Confidential, property of Zeta Surgical. Never commit it or post it publicly.**
`data/` is git-ignored.

Download it from the OneDrive folder linked on the Canvas project page
("Brain CT image hemorrhage segmentation"): `renders/` (~10 GB) and
`HemorrhageLabels/` (~110 MB). `Set2.zip` on Canvas is a duplicate of the
intraventricular tracing CSV, so you don't need it. Lay it out as:

```
data/
  renders/<class>/<window>/ID_xxx.jpg       # unzip each class zip here
  Segmentations/Hemorrhage Segmentation Project/
    hemorrhage-labels.csv  flagged.txt  Results_*.csv  Segmentation Glossary.rtf
```

To keep the data elsewhere, set `HEMORRHAGE_DATA_DIR=/path/to/data`.

Check it:

```bash
uv run python scripts/check_data.py
```

## Shared code (`src/hemorrhage`)

```python
from hemorrhage.data import build_index, clean_segmentation_csvs, polygons_to_mask_and_area, split_indices
from hemorrhage.tfdata import make_tf_dataset   # streams images from disk (full dataset)
```

* `build_index(samples_per_class=None)` lists every image present in all 4 windows, with
  its folder class and the 5 subtype flags for multi-label training. Corrupt and flagged IDs are removed.
* `clean_segmentation_csvs()` gives one row per annotated image. Use `has_bleed == False` to drop
  images that turned out to have no bleed.
* `split_indices()` gives a stratified train/val/test split. The test set matches the notebook's split.

Bugs fixed compared with the notebook:
* **Segmentation masks:** "Majority Label" polygons (55% of annotations) were parsed as empty masks.
* **Intraventricular masks:** the tracing file (`ROI` column, about 1,500 images) was ignored.
* **Exclusions:** flagged and corrupt images were still used for training.
* **Validation:** the CNNs validated on the test set and set no seeds.

## Training

```bash
uv run python scripts/train_cnn.py --per-class 500 --size 64        # notebook setup, fair split
uv run python scripts/train_cnn.py --size 128 --seeds 0 1 2 --class-weight   # full data
```

Results go to `results/<run>/` (git-ignored).
