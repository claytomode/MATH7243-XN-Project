# Intracranial Hemorrhage Classification and Segmentation from Head CT

ML1 (MATH 7243) XN project with Zeta Surgical. Deliverables: **classification** of CT slices into 7 classes
(`normal`, `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, `multi`),
**regression** (bleed size), and, most importantly, **segmentation** of the bleed.

## What's here

| Path | Contents |
|---|---|
| `notebooks/ML1_project_v7.ipynb` | **Current.** All models on one shared split: baselines, CNN, transfer learning, fine-tuning, U-Net. Runs locally or on Colab. |
| `notebooks/ML1_project_v6.ipynb` | v5 pipeline on the shared code (4 windows, 500/class, 64 px) |
| `notebooks/ML1_project_v4/v5.ipynb` | Original notebooks (v5 has the bugs listed below) |
| `src/hemorrhage/` | Shared package: data cleaning, masks, splits, packed datasets, models, U-Net |
| `scripts/` | `check_data.py`, `pack_for_colab.py`, `pretrained_features.py`, `train_unet.py`, `train_cnn.py` |
| `docs/` | Progress report and meeting notes |

## Results so far (classification)

Balanced set of 1,693 images per class (11,851 total). Fixed stratified 70/10/20 split. Test n = 2,371, chance = 0.143.

| Model | Test accuracy |
|---|---|
| v5 CNN (500/class, validated on test, single run) | 0.37 |
| v6 CNN, fair split (500/class, 3 seeds) | 0.335 ± 0.015 |
| Frozen EfficientNetB0 features + logistic regression | 0.442 |
| Frozen DenseNet121 features + MLP | 0.473 |
| Frozen EfficientNetB0 features + MLP | 0.486 |
| CNN from scratch (1,693/class) | 0.426 |
| **Fine-tuned EfficientNetB0 (Colab T4, ~6 min)** | **0.622** |

The weakest class is `multi`, at about 42% recall. It is mostly confused with its own subtypes.

## Results so far (segmentation)

U-Net with an ImageNet EfficientNetB0 encoder, BCE + Dice loss, 256 px. 4,408 masked images, split 70/10/20, test n = 882.
Trained on a Colab T4 (25 epochs, 12 min).

| Type | Test Dice | Test IoU |
|---|---|---|
| Intraparenchymal | 0.696 | 0.612 |
| Intraventricular | 0.632 | 0.542 |
| Multiple | 0.571 | 0.460 |
| Epidural | 0.496 | 0.399 |
| Subdural | 0.491 | 0.382 |
| Subarachnoid | 0.362 | 0.265 |
| **All** | **0.579** | **0.484** |

More data helps steadily: with EfficientNetB0 features + logistic regression on the same test set, 100/class scores 0.364,
500/class 0.408, and 1,693/class 0.442.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run jupyter lab      # pick the project's .venv kernel
```

## Data

**Confidential, property of Zeta Surgical. Never commit it or post it publicly.** `data/` is git-ignored.

Download it from the OneDrive folder linked on the Canvas project page: `renders/` (~10 GB, one zip per class) and
`HemorrhageLabels/` (~110 MB). `Set2.zip` on Canvas duplicates the intraventricular tracing CSV, so you don't need it.

```
data/
  renders/<class>/<window>/ID_xxx.jpg       # unzip each class zip here
  Segmentations/Hemorrhage Segmentation Project/
    hemorrhage-labels.csv  flagged.txt  Results_*.csv  Segmentation Glossary.rtf
```

Then:

```bash
uv run python scripts/check_data.py       # sanity check (114,005 images in all 4 windows)
uv run python scripts/pack_for_colab.py   # -> data/packed/*.npz (~2.5 GB), used by v7 locally and on Colab
```

To keep the data elsewhere, set `HEMORRHAGE_DATA_DIR=/path/to/data`.

## Running on a GPU (Colab)

The same v7 notebook runs on Colab:

1. Run `pack_for_colab.py` (above). It also builds `data/colab_upload/`.
2. Upload `data/colab_upload/` to Google Drive as **`MyDrive/hemorrhage`**. Keep it private.
3. Open `notebooks/ML1_project_v7.ipynb` in Colab (File → Upload notebook, or Open from GitHub),
   choose **Runtime → Change runtime type → T4 GPU**, then **Run all**.

The first cell detects Colab, mounts Drive and copies the data to local disk. The fine-tuning and U-Net cells run only
when a GPU is present. Results are written to `MyDrive/hemorrhage/results/v7/`.

## Fixes compared with v5

* **Segmentation masks:** "Majority Label" polygons (55% of annotations) were parsed as **empty masks**, and the
  intraventricular tracing file (`ROI` column, about 1,500 images) was ignored. 4,408 images now have masks instead of about 2,066.
* **Exclusions:** flagged and corrupt images were still used for training.
* **Validation:** the CNNs validated and selected on the test set, and no seeds were set.
* **QDA:** with about 400 samples per class but more than 590 PCA features, the class covariance is singular. v7 uses Ledoit–Wolf shrinkage.
* **Resolution:** renders are 512×512, so the "full resolution" 256 px run in v5 was really half resolution.

## Data audit

* **Folder vs CSV labels:** the folder class agrees with `hemorrhage-labels.csv` for all 114,005 images, and no ID appears in two class folders.
* **"No bleed" images:** 73 images that annotators marked as having no bleed still sit in hemorrhage folders. The course page says not to train on them.
* **Near-empty normal slices:** `normal` has many near-empty slices (top of skull). 108 normal slices have under 5% tissue, against 1 in all other classes, which creates a possible shortcut.
* **Duplicates:** 43 groups of byte-identical images under different IDs (87 images).
* **Train/test near-copies:** 326 of the 2,371 test images have a near-identical training image (cosine ≥ 0.95 on EfficientNet features),
  most likely neighbouring slices from the same patient.

## Known limitations

* **Per-image split:** the labels have no patient IDs, so neighbouring slices from one patient can land in both train and test.
  Absolute numbers are likely optimistic. Comparisons between models are fair because every model uses the same split.
* **Balanced evaluation:** the real data is about 86% normal.
