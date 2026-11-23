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

The data is **not** in this repo. Put it under `data/`:

```
data/
  hemorrhage-labels.csv
  flagged.txt
  renders/<class>/<window>/ID_xxx.jpg
  ... segmentation result CSVs
```

Then set `BASE_DIR` in the notebook's first code cell to your `data/` path. It's currently hardcoded to one teammate's machine.
