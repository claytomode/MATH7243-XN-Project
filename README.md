# Intracranial Hemorrhage Classification and Segmentation from Head CT

ML1 (MATH 7243) XN project with Zeta Surgical. Deliverables: **classification** of CT slices into 7 classes
(`normal`, `epidural`, `intraparenchymal`, `intraventricular`, `subarachnoid`, `subdural`, `multi`),
**regression** (bleed size), and, most importantly, **segmentation** of the bleed.

## What's here

| Path | Contents |
|---|---|
| `notebooks/00_summary.ipynb` | **Start here.** All headline results and charts. Reads only `reports/`, so it needs no data. |
| `notebooks/01_original_v4.ipynb`, `02_original_v5.ipynb` | Original notebooks (v4, v5); v5 has the bugs listed below |
| `notebooks/03_shared_code_refactor.ipynb` | v6: the v5 pipeline on the shared code (4 windows, 500/class, 64 px) |
| `notebooks/04_baselines_and_transfer_learning.ipynb` | v7: class methods (LogReg/LDA/QDA), CNN, transfer learning, fine-tuning, U-Net, all on one split |
| `notebooks/05_cleaned_data_two_head.ipynb` | v8: cleaned data, head crop, 3× data, two-head classifier, U-Net |
| `notebooks/06_ensemble_and_unet_check.ipynb` | v9 (**final classifier**): ensemble EfficientNetB0 + B2, per-subtype AUC, fair U-Net comparison; includes its Colab run outputs |
| `notebooks/07_regression.ipynb` | Regression: bleed area from image features and from the U-Net mask |
| `notebooks/08_uncertainty.ipynb` | Uncertainty of the v9 results: bootstrap 95% CIs, McNemar's test (ensemble vs B0), per-image U-Net Dice |
| `notebooks/09_prevalence.ipynb` | v9 ensemble at real-world prevalence (~86% normal): precision, accuracy, any-bleed sensitivity/specificity/PPV |
| `notebooks/10_classical_on_features.ipynb` | LogReg, SVM, random forest and gradient boosting on EfficientNetB0 features |
| `notebooks/11_cam.ipynb` | Class activation maps vs the bleed masks (pointing game, energy inside the mask) |
| `notebooks/12_unet_tversky.ipynb` | U-Net retrained with BCE + Tversky loss to miss fewer small bleeds, compared with BCE + Dice |
| `notebooks/13_size_regressor.ipynb` | EfficientNetB0 fine-tuned to predict bleed size directly, combined with the U-Net's area estimate |
| `notebooks/14_segmentation_improvements.ipynb` | Segmentation experiments: alternative losses, larger EfficientNet encoders |
| `reports/` | Headline numbers (`results.json`), regression results and figure |
| `src/hemorrhage/` | Shared package: data cleaning, masks, splits, packed datasets, models, U-Net, ensembles |
| `scripts/` | Data checks, cleaning, packing, preprocessing comparison, training scripts |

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
| Fine-tuned EfficientNetB0 (v7, Colab T4, ~6 min) | 0.622 |
| **v8: cleaned data, head crop, 256 px, ~25k train images, two-head EfficientNetB0, flip TTA (Colab T4, 23 min)** | **0.722** |

| **v9: ensemble of v8 EfficientNetB0 + EfficientNetB2 (two-head, flip TTA), picked on val** | **0.739** |

**v9 (current best).** Test accuracy 0.739, macro-F1 0.740, on the same cleaned test set as v8.
The ensemble was chosen on val: B0 + B2 scored 0.727, B2 alone 0.717, B0 alone 0.702.
Recall: intraventricular 0.84, normal 0.81, subdural 0.75, subarachnoid 0.74, epidural 0.71, intraparenchymal 0.70, multi 0.62.
Per-subtype ROC AUC (the metric papers report): epidural 0.975, intraventricular 0.977, subarachnoid 0.922,
intraparenchymal 0.934, subdural 0.917, any hemorrhage 0.959. Published RSNA-scale systems reach about 0.95 or more per
subtype, but they use full 3D scans and all 750k slices.
A ConvNeXt-Tiny member was planned, but the free Colab session ended before it finished, at about 15 min per epoch.

v8 is tested on the cleaned, balanced 320/class test set (n = 2,240), so the comparison with v7 is close but not exact.
Its macro-F1 is 0.722. Recall: intraventricular 0.84, normal 0.80, subarachnoid 0.74, intraparenchymal 0.70, subdural 0.70,
epidural 0.68, multi **0.59** (v7: about 0.42). The plain softmax decoding won on val (0.702 against 0.66–0.67 for decoding
the 5 subtype sigmoids), so the multi-label head helped as an extra training signal rather than as the decoder.

The weakest class is `multi`, at about 42% recall. It is mostly confused with its own subtypes.

## Results so far (regression: bleed area, `07_regression`)

Target: bleed area in original 512 px pixels (log scale), on the same cleaned split as the U-Net (test n = 866).
The median bleed is 884 px, 0.34% of the slice.

| Approach | MAE (px) | Median abs. % error | R² (log area) | Spearman ρ |
|---|---|---|---|---|
| Baseline: train median | 1,519 | 74% | 0.00 | — |
| Ridge regression on frozen EfficientNetB0 features | 1,435 | 69% | 0.14 | 0.38 |
| MLP on the same features | 1,635 | 74% | −0.17 | 0.26 |
| U-Net mask area (v8 U-Net, threshold 0.3) | 1,081 | 47% | −0.15 | 0.57 |
| U-Net soft area (sum of pixel probabilities) | **1,067** | **46%** | 0.16 | 0.57 |
| **Calibrated: log U-Net areas + Ridge, linear fit on val** | 1,212 | 49% | **0.35** | **0.59** |

* **Direct regression is weak.** A global image embedding captures *that* there is a bleed, not *where* or *how big*.
* **Measuring the U-Net mask is much better** on absolute and % error and on rank correlation. Its log-scale R² is hurt by
  the 10 test images (1.2%) where it finds no bleed at all.
* **The calibrated combination** (fit on val only, scored once on test) gives the best R² and ρ.
* **R² stays modest because area error follows segmentation error** (Dice about 0.54). A better U-Net, e.g. at 512 px,
  is the way to improve it. The U-Net approach needs `data/models/unet_v8.keras`, from Drive `hemorrhage_v8/results/v8/`.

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

**v8 U-Net** (cleaned data + head crop, test n = 866): Dice **0.531**, IoU 0.433. By type: IPH 0.625,
IVH 0.579, multiple 0.514, epidural 0.500, subdural 0.397, SAH 0.386.
It is *lower* than v7, but the comparison mixes two changes:
1. **Different test set.** Cleaning dropped duplicate images. In v7, copies of a slice could sit in both train and test,
   which inflates v7's score.
2. **Head crop.** v8 also crops to the head.

**v9 settled it.** The v7 U-Net (no crop) on the cleaned split scores Dice **0.540** (IoU 0.444). By type:
IPH 0.641, IVH 0.587, epidural 0.530, multiple 0.514, subdural 0.412, SAH 0.372.
* **Crop:** almost no effect (0.540 vs 0.531).
* **v7's 0.579 was inflated:** duplicate images appeared in both train and test.
* **Report about 0.54 as the honest segmentation Dice.**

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
3. Open `notebooks/04_baselines_and_transfer_learning.ipynb` in Colab (File → Upload notebook, or Open from GitHub),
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

**Cleaning (v8).** `scripts/clean_data.py` writes `data/cleaned/{image_stats,exclusions}.csv`. The renders and CSVs
are never modified. `build_index(cleaned=True)` applies the exclusions:

| Reason | Images dropped |
|---|---|
| `label_conflict`: pixel-identical copies under different IDs **and different classes** (e.g. intraventricular vs multi) | 636 |
| `duplicate`: pixel-identical copies with the same class (the first copy is kept) | 1,146 |
| `near_empty`: under 5% tissue on the brain window | 431 |
| `no_bleed`: annotated as no bleed, but in a hemorrhage folder | 73 |
| `flagged`: flagged.txt and the corrupt ID | 8 |

Kept: 111,719 of 114,013. The `multi` class loses the most (806).

## Preprocessing comparison

`scripts/compare_preprocessing.py`: frozen EfficientNetB0 features on 1,600 cleaned images per class, one fixed split,
with only the preprocessing changing. Accuracy is validation / test.

| Variant | LogReg | MLP |
|---|---|---|
| Baseline: brain / subdural / bone windows as RGB | 0.430 / 0.429 | 0.437 / 0.440 |
| **Crop to the head bounding box** | 0.425 / 0.427 | **0.452 / 0.462** |
| Crop + CLAHE | 0.415 / 0.434 | 0.420 / 0.437 |
| Crop, max-contrast window instead of bone | 0.410 / 0.412 | 0.446 / 0.444 |

v8 uses crop, no CLAHE, and the brain / subdural / bone windows. The differences are small, so preprocessing is not the main
lever. This matches the literature: windowing matters, while CLAHE and skull stripping lack controlled evidence.
The cleaned baseline is lower than the uncleaned v7 number because the test sets differ: cleaning removed duplicates that
had copies in both train and test.

## v8 (`notebooks/05_cleaned_data_two_head.ipynb`)

```bash
uv run python scripts/clean_data.py          # -> data/cleaned/
uv run python scripts/pack_v8.py --crop      # -> data/packed_v8/ and data/colab_upload_v8/
```

Upload `data/colab_upload_v8/` to Drive as `MyDrive/hemorrhage_v8` and run the notebook on a T4. The changes:

* **More data:** cleaned images, up to 4,000 training images per class, and a balanced val/test of 160/320 per class.
* **Input:** 256 px with the head crop.
* **Two heads:** a 7-class softmax plus 5 subtype sigmoids (the RSNA formulation), with the decoding picked on val
  (`src/hemorrhage/v8.py`).
* **Flip test-time augmentation.**


## Known limitations

* **Per-image split:** the labels have no patient IDs, so neighbouring slices from one patient can land in both train and test.
  Absolute numbers are likely optimistic. Comparisons between models are fair because every model uses the same split.
* **Balanced evaluation:** the real data is about 86% normal.
* **No neighbouring slices:** the top RSNA 2019 solutions used neighbouring slices from the same scan
  (2.5D input and sequence models). That needs the RSNA DICOM metadata (patient, study and slice position), which this
  dataset does not include. It would also allow a proper patient-level split.
