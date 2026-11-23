"""Reproducibility and evaluation helpers."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and (if installed/imported) TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def evaluate(y_true, y_pred, class_names) -> dict:
    """Accuracy, macro-F1 and per-class recall as a plain dict."""
    from sklearn.metrics import accuracy_score, f1_score, recall_score

    labels = list(range(len(class_names)))
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall": {c: float(r) for c, r in zip(class_names, recall)},
    }


def plot_confusion(y_true, y_pred, class_names, title: str, out_path: Path | None = None, ax=None):
    import matplotlib

    if out_path is not None and ax is None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    if own_fig and out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    return ax


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
