# Team notes: where the project stands

Short writeup for the team. The details and every number's source are in the [README](README.md) and
`notebooks/00_summary.ipynb`.

## TL;DR

All three deliverables have working, reproducible results on the `shared-pipeline` branch.

| Deliverable | Best result | Notebook |
|---|---|---|
| Classification (7 classes, chance 0.14) | **0.739** test accuracy, macro-F1 0.740 (was 0.37) | `06` (v9) |
| Segmentation (U-Net) | **Dice 0.54** on cleaned data | `06` (v9) |
| Regression (bleed size) | **R² 0.35** (log area), Spearman 0.59 | `07` |

## What we fixed and cleaned

The biggest gains came from fixing the pipeline and the data, before any fancy modelling.

**Bugs in the original (v5) notebook**
- **Masks:** the mask code turned every "Majority Label" annotation into an empty mask and ignored the intraventricular
  file. We now have 4,408 usable masks instead of about 2,066.
- **Exclusions:** flagged and corrupt images were still used for training.
- **Tuning on test:** the CNNs were tuned on the test set and set no seeds, so 0.37 was optimistic and not reproducible.

**Data cleaning** (`scripts/clean_data.py` writes exclusion lists to `data/cleaned/`; the original files are never touched)

| Problem | Images removed |
|---|---|
| Exact duplicate images, same label | 1,146 |
| Same CT slice under different IDs **with different labels** (e.g. intraventricular vs multi) | 636 |
| Near-empty slices (top of skull, < 5% tissue) | 431 |
| Annotators found no bleed, but the image sat in a hemorrhage folder | 73 |
| Flagged or corrupt | 8 |

We kept 111,719 of 114,013 images. "Multi" lost the most (806).

## Results

**Classification: how we got from 0.37 to 0.739**

| Notebook | Model | Test accuracy |
|---|---|---|
| `02_original_v5` (v5) | Original CNN (tuned on test) | 0.370 |
| `04_baselines_and_transfer_learning` (v7) | Logistic regression / LDA / QDA on PCA (class methods) | 0.31 |
| `04_baselines_and_transfer_learning` (v7) | Frozen EfficientNet features + MLP | 0.484 |
| `04_baselines_and_transfer_learning` (v7) | Fine-tuned EfficientNetB0 | 0.622 |
| `05_cleaned_data_two_head` (v8) | Cleaned data, head crop, 3× more data, two-head model | 0.722 |
| **`06_ensemble_and_unet_check` (v9)** | **Ensemble: EfficientNetB0 + EfficientNetB2** | **0.739** |

- **Per-subtype ROC AUC (`06`, v9),** the metric papers report: epidural 0.975, intraventricular 0.977, intraparenchymal 0.934,
  subarachnoid 0.922, subdural 0.917, any bleed 0.959.
- **Hardest class:** "multi" (several bleed types in one slice), at 0.62 recall. It's mostly confused with its own subtypes.
- **Preprocessing:** cropping to the head helped a little. CLAHE contrast enhancement didn't, so we dropped it.

**Segmentation:** U-Net with a pretrained EfficientNetB0 encoder, BCE + Dice loss.
- **Score:** Dice **0.54** on cleaned data. By type: intraparenchymal 0.64, intraventricular 0.59, epidural 0.53,
  multiple 0.51, subdural 0.41, subarachnoid 0.37. Subarachnoid is hardest in published work too.
- **The earlier 0.58 was inflated** by duplicate images in both train and test. Report 0.54.

**Regression (bleed size):** predict bleed area in pixels.

| Approach | Median % error | R² (log area) | Spearman ρ |
|---|---|---|---|
| Always guess the median | 74% | 0.00 | — |
| Ridge regression on image features | 69% | 0.14 | 0.38 |
| U-Net outline area | 46% | 0.16 | 0.57 |
| **U-Net + Ridge, calibrated on validation** | 49% | **0.35** | **0.59** |

Estimating size from the whole image barely beats guessing. Measuring the U-Net's outline works much better. Size
estimates are only as good as the outlines, which is another reason segmentation matters most.

## How to use the repo

Start with `notebooks/00_summary.ipynb`. It shows every headline chart and opens without the data.

| Notebook | What it does |
|---|---|
| `00_summary` | All results and charts in one place (no data needed) |
| `01_original_v4`, `02_original_v5` | Original work (v4, v5) |
| `03_shared_code_refactor` | v6: the v5 pipeline on shared, fixed code |
| `04_baselines_and_transfer_learning` | v7: the class methods side by side (LogReg, LDA, QDA, CNN, transfer learning) |
| `05_cleaned_data_two_head` | v8: cleaned data, head crop, 3× more training images, two-head classifier |
| `06_ensemble_and_unet_check` | v9: best classifier (ensemble), per-subtype AUC, fair U-Net comparison; shows its run outputs |
| `07_regression` | Regression: bleed size from features and from the U-Net outline |

**Setup**
1. Clone the repo, install [uv](https://docs.astral.sh/uv/), then run `uv sync`.
2. Download the data from the OneDrive folder linked on the Canvas project page and unzip it into `data/` (layout in the README).
3. Run `uv run python scripts/clean_data.py`, then `uv run python scripts/pack_v8.py --crop`.
4. Open a notebook with `uv run jupyter lab`. Training cells need a GPU: on Colab, upload `data/colab_upload_v8/` to
   Drive as `hemorrhage_v8` and pick a T4 runtime.

**Colab gotchas**
- **Free tier limits:** about 12.7 GB RAM and limited daily GPU time.
- **Keep the tab open** while training; Colab ends the session if it closes.
- **Saved results survive disconnects:** `06_ensemble_and_unet_check` saves each model's predictions to Drive as soon as it finishes, so a
  re-run skips finished models.

**The data is Zeta Surgical's confidential property.** Never commit it or upload it anywhere public; `data/` is
excluded from git. The raw images derive from the public RSNA 2019 hemorrhage dataset, but Zeta's annotations,
renders and curation are theirs.

## Caveats to put in the paper

- **Split by image, not patient.** The data has no patient IDs, so neighbouring slices from one scan can land in both
  train and test. About 14% of test images have a near-identical training image. Absolute scores are likely a bit
  optimistic, but comparisons between models are fair because they share one split.
- **Balanced test set.** Real scans are about 86% normal, so real-world accuracy would look different.
- **Single slices only.** The top RSNA 2019 solutions used neighbouring slices together. Our files don't include slice order.
- **Regression is limited by segmentation.** Size estimates are only as good as the U-Net's outlines (Dice 0.54),
  especially for small bleeds.

Suggested wording:
> Because patient identifiers were unavailable, the split was performed at the image level; adjacent slices from the
> same patient may appear in both training and test sets, so reported accuracies are likely optimistic, although
> comparisons between models remain valid.

## Future work

- **Patient-level split:** recover patient and slice IDs from the source RSNA DICOM metadata (Kaggle account and terms;
  check with the professor first). It gives honest numbers; expect a few points lower.
- **Neighbouring-slice models:** 2.5D input or a sequence model over the scan, the approach that won RSNA 2019. It's
  likely the biggest accuracy gain left, but needs renders of slices Zeta's subset doesn't include.
- **Higher-resolution U-Net (512 px):** should help small bleeds, and with them both segmentation and regression.

## Open items

- [ ] Review and merge the `shared-pipeline` PR into `main`
- [ ] Sinead: build on the U-Net in `src/hemorrhage/segmentation.py`, or keep a separate version (avoid duplicate work)
- [ ] Write the paper sections: data cleaning, methods, results tables, caveats
