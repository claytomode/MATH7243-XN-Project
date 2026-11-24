"""v8 classifier: one fine-tuned backbone, two heads, flip test-time augmentation.

head "cls"  7-way softmax over CLASSES (as before)
head "sub"  5 independent sigmoids, one per hemorrhage subtype (the RSNA formulation).
            Decoded to the 7 classes: no subtype above threshold -> normal, two or more -> multi,
            else that subtype. The threshold is picked on the validation set.

Training both heads at once is free and the multi-label head targets the weakest class
("multi" is confused with its own subtypes). Which decoding to report is chosen on val.
"""

from __future__ import annotations

import numpy as np

from . import CLASSES
from .data import SUBTYPES

# CLASSES = normal, epidural, intraparenchymal, intraventricular, multi, subarachnoid, subdural
_SUB_TO_CLASS = np.array([CLASSES.index(s) for s in SUBTYPES])


def subtype_targets(y_cls: np.ndarray, sub: np.ndarray | None) -> np.ndarray:
    """5-d 0/1 targets. Uses the CSV subtype flags when given, else derives them from the class
    (multi without flags -> unknown mix, approximated as all-zeros except handled by the cls head)."""
    if sub is not None:
        return sub.astype(np.float32)
    t = np.zeros((len(y_cls), len(SUBTYPES)), np.float32)
    for j, c in enumerate(_SUB_TO_CLASS):
        t[y_cls == c, j] = 1
    return t


def decode_subtypes(p_sub: np.ndarray, thr: float) -> np.ndarray:
    """(N, 5) subtype probabilities -> (N,) class index over CLASSES."""
    on = p_sub > thr
    n_on = on.sum(1)
    out = _SUB_TO_CLASS[p_sub.argmax(1)]
    out = np.where(n_on == 0, CLASSES.index("normal"), out)
    out = np.where(n_on >= 2, CLASSES.index("multi"), out)
    return out


def build_two_head(n_classes: int = 7, size: int = 256, backbone: str = "EfficientNetB0", dropout: float = 0.3):
    import tensorflow as tf

    base = getattr(tf.keras.applications, backbone)(include_top=False, weights="imagenet", pooling="avg",
                                                    input_shape=(size, size, 3))
    inp = tf.keras.Input((size, size, 3))
    f = tf.keras.layers.Dropout(dropout)(base(inp))
    cls = tf.keras.layers.Dense(n_classes, activation="softmax", dtype="float32", name="cls")(f)
    sub = tf.keras.layers.Dense(len(SUBTYPES), activation="sigmoid", dtype="float32", name="sub")(f)
    model = tf.keras.Model(inp, {"cls": cls, "sub": sub}, name=f"{backbone.lower()}_two_head")
    model.backbone = base
    return model


def compile_two_head(model, lr):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss={"cls": tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              "sub": tf.keras.losses.BinaryCrossentropy()},
        loss_weights={"cls": 1.0, "sub": 1.0},
        metrics={"cls": ["accuracy"], "sub": [tf.keras.metrics.AUC(multi_label=True, name="auc")]},
    )


def two_head_dataset(X, y, S, sel, n_classes, train=False, batch_size=48, seed=42):
    """Batches of (image float 0..255, {"cls": one-hot, "sub": 5-d}) from packed arrays."""
    import tensorflow as tf

    from .packed import _augment, _indexed

    ds = _indexed((X, y, S), sel, train, seed)

    def prep(x, t, s):
        x = tf.cast(x, tf.float32)
        if train:
            x = _augment(x)
        return x, {"cls": tf.one_hot(t, n_classes), "sub": s}

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def predict_tta(model, X, sel, batch_size=64):
    """Average predictions over the image and its left-right flip."""
    import tensorflow as tf

    from .packed import _indexed

    ds = _indexed((X,), sel, False, 0).map(lambda x: tf.cast(x, tf.float32)).batch(batch_size)
    a = model.predict(ds, verbose=0)
    b = model.predict(ds.map(lambda x: tf.image.flip_left_right(x)), verbose=0)
    return {k: (a[k] + b[k]) / 2 for k in a}


def best_decoding(p, y_true):
    """Pick the decoding (softmax / subtype head at a threshold / average of both) with best accuracy."""
    cands = {"softmax": p["cls"].argmax(1)}
    for t in (0.3, 0.4, 0.5, 0.6):
        cands[f"subtypes@{t}"] = decode_subtypes(p["sub"], t)
    # blend: turn subtype probabilities into a 7-class score and average with the softmax
    for t in (0.4, 0.5):
        one = np.eye(len(CLASSES))[decode_subtypes(p["sub"], t)]
        cands[f"blend@{t}"] = (p["cls"] + one * 0.5).argmax(1)
    acc = {k: float((v == y_true).mean()) for k, v in cands.items()}
    best = max(acc, key=acc.get)
    return best, acc


def apply_decoding(p, name):
    if name == "softmax":
        return p["cls"].argmax(1)
    kind, t = name.split("@")
    t = float(t)
    if kind == "subtypes":
        return decode_subtypes(p["sub"], t)
    one = np.eye(len(CLASSES))[decode_subtypes(p["sub"], t)]
    return (p["cls"] + one * 0.5).argmax(1)
