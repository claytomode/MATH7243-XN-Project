"""v9: train several two-head members, save their val/test predictions, ensemble on val.

Each member's predictions are written to <results>/members/<name>.npz as soon as it
finishes, so a Colab crash or timeout never loses a finished model. The ensemble is
picked on the validation set (best subset of members by val accuracy); the test set
is scored once, for the chosen configuration.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from . import CLASSES
from .data import SUBTYPES


def train_member(backbone, X, y, S, tr, va, *, warmup=2, epochs=15, patience=3, batch_size=48, lr=1e-4, verbose=2):
    """Two-stage fine-tune of a two-head model (see v8.py). Returns (model, history dict, minutes)."""
    import tensorflow as tf

    from .models import unfreeze_except_bn
    from .v8 import build_two_head, compile_two_head, two_head_dataset

    K = len(CLASSES)
    train_ds = two_head_dataset(X, y, S, tr, K, train=True, batch_size=batch_size)
    val_ds = two_head_dataset(X, y, S, va, K, batch_size=batch_size)
    model = build_two_head(K, X.shape[1], backbone=backbone)
    model.backbone.trainable = False
    compile_two_head(model, 1e-3)
    model.fit(train_ds, validation_data=val_ds, epochs=warmup, verbose=verbose)
    unfreeze_except_bn(model.backbone)
    compile_two_head(model, lr)
    t0 = time.time()
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=verbose, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_cls_accuracy", mode="max", patience=patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)])
    return model, {k: [float(v) for v in vals] for k, vals in h.history.items()}, (time.time() - t0) / 60


def save_member(path: Path, model, X, va, te, extra: dict | None = None):
    """Flip-TTA predictions on val and test -> npz (cls + sub probabilities)."""
    from .v8 import predict_tta

    pv, pt = predict_tta(model, X, va), predict_tta(model, X, te)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, val_cls=pv["cls"], val_sub=pv["sub"], test_cls=pt["cls"], test_sub=pt["sub"])
    if extra:
        path.with_suffix(".json").write_text(json.dumps(extra, indent=2))
    return pv, pt


def load_members(folder: Path) -> dict[str, dict]:
    return {p.stem: dict(np.load(p)) for p in sorted(Path(folder).glob("*.npz"))}


def choose_ensemble(members: dict[str, dict], y_val: np.ndarray):
    """Val accuracy of every non-empty subset (mean of softmax probs). Returns best subset + table."""
    names = sorted(members)
    rows = []
    for r in range(1, len(names) + 1):
        for combo in itertools.combinations(names, r):
            p = np.mean([members[n]["val_cls"] for n in combo], axis=0)
            rows.append((combo, float((p.argmax(1) == y_val).mean())))
    rows.sort(key=lambda t: (-t[1], len(t[0])))
    return rows[0][0], rows


def subtype_auc(p_sub: np.ndarray, S_true: np.ndarray, p_cls: np.ndarray, y_true: np.ndarray) -> dict:
    """Per-subtype ROC AUC (the metric papers report) + 'any hemorrhage' AUC from the softmax head."""
    from sklearn.metrics import roc_auc_score

    out = {s: float(roc_auc_score(S_true[:, j], p_sub[:, j])) for j, s in enumerate(SUBTYPES)
           if 0 < S_true[:, j].sum() < len(S_true)}
    normal = CLASSES.index("normal")
    out["any"] = float(roc_auc_score(y_true != normal, 1 - p_cls[:, normal]))
    return out
