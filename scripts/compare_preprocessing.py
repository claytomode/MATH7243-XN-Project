"""Cheap ablation of preprocessing choices with frozen EfficientNetB0 features (runs on a laptop CPU).

    uv run python scripts/compare_preprocessing.py

Same cleaned, balanced image set and the same split for every variant; only the
preprocessing changes. Scored by validation accuracy (test reported too) of a logistic
regression and an MLP on the embeddings. Fine-tuning gains are larger, but the
ranking of input choices is usually preserved.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hemorrhage import CLASSES, config
from hemorrhage.data import build_index, split_indices
from hemorrhage.features import embed_arrays
from hemorrhage.preprocess import load_stack
from hemorrhage.utils import save_json, set_seed

PER_CLASS = 1600  # epidural has 1,632 after cleaning
VARIANTS = {
    "baseline (brain/subdural/bone)": dict(windows=("brain_window", "subdural_window", "brain_bone_window")),
    "crop": dict(windows=("brain_window", "subdural_window", "brain_bone_window"), crop=True),
    "crop + CLAHE": dict(windows=("brain_window", "subdural_window", "brain_bone_window"), crop=True, use_clahe=True),
    "crop, max_contrast for bone": dict(windows=("brain_window", "subdural_window", "max_contrast_window"), crop=True),
}


def _load(paths, crop=False, use_clahe=False):
    return load_stack(paths, 224, crop=crop, use_clahe=use_clahe)


if __name__ == "__main__":
    set_seed(42)
    index = build_index(samples_per_class=PER_CLASS, seed=42, cleaned=True)
    y = index["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    tr, va, te = split_indices(y, seed=42)
    print(f"{len(index):,} images | train {len(tr)} val {len(va)} test {len(te)}")

    results = {}
    for name, v in VARIANTS.items():
        rows = index[list(v["windows"])].itertuples(index=False, name=None)
        fn = partial(_load, crop=v.get("crop", False), use_clahe=v.get("use_clahe", False))
        with ProcessPoolExecutor() as ex:
            X = np.stack(list(ex.map(fn, rows, chunksize=64)))
        E = embed_arrays(X, "efficientnetb0")
        r = {}
        for hname, clf in {
            "logreg": LogisticRegression(C=0.003, max_iter=3000),
            "mlp": MLPClassifier((512,), alpha=1e-2, early_stopping=True, validation_fraction=0.125,
                                 max_iter=300, random_state=42),
        }.items():
            pipe = make_pipeline(StandardScaler(), clf).fit(E[tr], y[tr])
            r[hname] = {"val": float((pipe.predict(E[va]) == y[va]).mean()),
                        "test": float((pipe.predict(E[te]) == y[te]).mean())}
        results[name] = r
        print(f"{name:32s} logreg val {r['logreg']['val']:.3f} test {r['logreg']['test']:.3f} | "
              f"mlp val {r['mlp']['val']:.3f} test {r['mlp']['test']:.3f}", flush=True)

    save_json(results, config.RESULTS_DIR / "preprocessing_ablation.json")
