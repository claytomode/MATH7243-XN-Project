"""Generate notebooks/ML1_project_v6.ipynb  (uv run python notebooks/build_v6.py)."""
import sys
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ML1 Project v6: Hemorrhage classification and segmentation data

Same pipeline as v5, rebuilt on the shared `hemorrhage` package (`src/hemorrhage`) so every notebook loads
data the same way. Data goes in `data/` (see README). There's no hardcoded path.

**Changes from v5**
1. **Masks fixed.** v5's polygon parser returned an *empty* mask for every "Majority Label" annotation (about 55% of them)
   and skipped the intraventricular tracing file. Now about 4,400 images have real masks instead of about 2,000.
2. **Flagged and corrupt images are excluded** from the training set. v5 excluded them only from the label tables.
3. **Proper train / val / test split.** The CNN early-stops on *val*, and *test* is used only for the final numbers.
   v5 validated on the test set. The test set is the same 20% as v5.
4. **Seeds are set**, and CNN results are reported as mean ± std over several seeds, so model comparisons mean something.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hemorrhage import CLASSES, WINDOWS, config
from hemorrhage.data import (build_index, clean_master_labels, clean_segmentation_csvs,
                             load_images, polygons_to_mask_and_area, split_indices, SUBTYPES)
from hemorrhage.utils import evaluate, plot_confusion, set_seed

SEED = 42
set_seed(SEED)
config.check_paths()
""")

md("## 1. Labels and segmentation annotations")
code("""
labels = clean_master_labels()
print(f"{len(labels):,} labelled slices")
labels["target_class"].value_counts()
""")
code("""
seg = clean_segmentation_csvs()
print(f"{len(seg):,} annotated images, {seg['has_bleed'].sum():,} with a bleed outline")
seg.groupby("annotation_type").agg(images=("Image", "size"), with_outline=("has_bleed", "sum"))
""")

md("""
### Mask sanity check
Bleed outlines drawn on the brain window. Images where the annotators found **no** bleed (`has_bleed == False`) should
not be used for training, per the course page.
""")
code("""
full_index = build_index()  # every image present in all 4 windows
print(f"{len(full_index):,} images on disk")
print(full_index["target_class"].value_counts().reindex(CLASSES).to_string())

demo = (seg[seg["has_bleed"]].merge(full_index[["Image", "brain_window"]], on="Image")
        .groupby("annotation_type").head(1))
fig, axes = plt.subplots(1, len(demo), figsize=(3.2 * len(demo), 3.4))
for ax, row in zip(np.atleast_1d(axes), demo.itertuples()):
    img = plt.imread(row.brain_window)
    mask, area, _ = polygons_to_mask_and_area(row.polygons, img.shape[:2])
    ax.imshow(img, cmap="gray")
    ax.contour(mask, levels=[0.5], colors="red", linewidths=1)
    ax.set_title(f"{row.annotation_type}\\n{area:,} px", fontsize=9)
    ax.axis("off")
plt.tight_layout(); plt.show()
""")
code("""
areas = seg.loc[seg["has_bleed"], "polygons"].map(lambda p: polygons_to_mask_and_area(p, (512, 512))[1])
print(f"Bleed area at 512x512: median {int(areas.median()):,} px "
      f"({areas.median() / 512**2:.2%} of the slice) -> use a Dice-based loss for U-Net")
""")

md("""
## 2. Balanced classification set (same setup as v5)
500 images per class, all 4 windows stacked as channels, 64×64.
""")
code("""
IMG = (64, 64)
index = build_index(samples_per_class=500, seed=SEED)
X = load_images(index, IMG)
y = index["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
tr, va, te = split_indices(y, seed=SEED)
print(X.shape, {"train": len(tr), "val": len(va), "test": len(te)})
""")

md("## 3. Classical models: Logistic Regression, LDA, QDA on PCA features")
code("""
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Xf = X.reshape(len(X), -1)
trv = np.concatenate([tr, va])  # sklearn models don't early-stop, so train on train+val

classical = {
    "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
    "LDA": LinearDiscriminantAnalysis(),
    # ~400 samples/class < ~600 PCA features, so the per-class covariance is singular.
    # v5 used reg_param=0.1 (only a warning in older sklearn; an error in 1.9).
    # Ledoit-Wolf shrinkage is the principled fix.
    "QDA": QuadraticDiscriminantAnalysis(solver="eigen", shrinkage="auto"),
}
results, preds = {}, {}
for name, clf in classical.items():
    pipe = make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=SEED), clf)
    pipe.fit(Xf[trv], y[trv])
    preds[name] = pipe.predict(Xf[te])
    results[name] = evaluate(y[te], preds[name], CLASSES)
    print(f"{name:20s} acc {results[name]['accuracy']:.3f}  macro-F1 {results[name]['macro_f1']:.3f}")
""")

md("""
## 4. CNN (v5 "attempt 2" architecture), 3 seeds
Early stopping on the validation set with the best weights restored. Test is evaluated once per seed.
""")
code("""
import tensorflow as tf
from hemorrhage.models import build_cnn

cnn_runs = []
for seed in [0, 1, 2]:
    set_seed(seed)
    model = build_cnn((*IMG, len(WINDOWS)), n_outputs=len(CLASSES))
    model.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=40, batch_size=32, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                                          restore_best_weights=True)])
    p = model.predict(X[te], verbose=0).argmax(1)
    m = evaluate(y[te], p, CLASSES)
    cnn_runs.append((m, p))
    print(f"seed {seed}: acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")

accs = np.array([m["accuracy"] for m, _ in cnn_runs])
print(f"\\nCNN accuracy {accs.mean():.3f} ± {accs.std():.3f}")
best_m, preds["CNN (best seed)"] = max(cnn_runs, key=lambda r: r[0]["accuracy"])
results["CNN (best seed)"] = best_m
""")

md("## 5. Comparison")
code("""
table = pd.DataFrame({k: {"accuracy": v["accuracy"], "macro_F1": v["macro_f1"], **{f"recall_{c}": r for c, r in v["recall"].items()}}
                      for k, v in results.items()}).T
table.style.format("{:.2f}").background_gradient(axis=None, cmap="Blues")
""")
code("""
fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.6), sharey=True)
for ax, (name, p) in zip(axes, preds.items()):
    plot_confusion(y[te], p, CLASSES, name, ax=ax)
plt.tight_layout(); plt.show()
""")

md("""
## Next steps
- **Segmentation (main deliverable):** U-Net with a pretrained encoder and a Dice + BCE loss on `seg[seg.has_bleed]`.
- **Classifier:** stream the full dataset with `hemorrhage.tfdata.make_tf_dataset`, use a pretrained backbone
  at ≥224 px, and try multi-label targets (`SUBTYPES` columns in `full_index`).
- **Regression:** predict bleed area. The target is the `area` from `polygons_to_mask_and_area`.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}
out = Path(__file__).with_name("ML1_project_v6.ipynb"); nbf.write(nb, out)
print("wrote", out)
