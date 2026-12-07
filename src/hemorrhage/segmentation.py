"""U-Net segmentation: model (pretrained EfficientNetB0 encoder), Dice/IoU, training loop.

Bleeds are tiny (median ~0.3% of the slice), so the loss is BCE + soft Dice and
the metrics are Dice / IoU on the bleed class only (pixel accuracy is useless:
predicting "no bleed" everywhere scores 99.7%).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

from .data import build_index, clean_segmentation_csvs, polygons_to_mask_and_area
from .features import RGB_WINDOWS
from .models import unfreeze_except_bn
from .packed import seg_dataset


# ---------------------------------------------------------------------------
# Data (raw renders -> packed arrays; used by scripts/pack_for_colab.py)
# ---------------------------------------------------------------------------
def seg_index(windows=RGB_WINDOWS) -> pd.DataFrame:
    """Annotated images that have a bleed outline AND exist on disk in all ``windows``."""
    seg = clean_segmentation_csvs()
    seg = seg[seg["has_bleed"]]
    imgs = build_index(windows=windows, with_labels=False).drop(columns="target_class")
    return seg.merge(imgs, on="Image", how="inner").reset_index(drop=True)


def rasterize(index: pd.DataFrame, size: int) -> np.ndarray:
    """(N, size, size, 1) uint8 masks from the polygon column."""
    return np.stack([polygons_to_mask_and_area(p, (size, size))[0] for p in index["polygons"]])[..., None]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
_SKIPS = ["block2a_expand_activation", "block3a_expand_activation",
          "block4a_expand_activation", "block6a_expand_activation"]  # /2 /4 /8 /16


def _conv_block(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def build_unet(size: int = 256, pretrained: bool = True,
               backbone: str = "B0") -> tf.keras.Model:
    """U-Net with an EfficientNet encoder. Input: float 0..255 RGB."""
    encoders = {
        "B0": tf.keras.applications.EfficientNetB0,
        "B2": tf.keras.applications.EfficientNetB2,
        "B3": tf.keras.applications.EfficientNetB3,
    }
    inp = layers.Input((size, size, 3))
    enc = encoders[backbone](
        include_top=False,
        weights="imagenet" if pretrained else None,
        input_tensor=inp)
    skips = [enc.get_layer(n).output for n in _SKIPS]
    x = enc.get_layer("top_activation").output  # /32
    for skip, f in zip(reversed(skips), [256, 128, 64, 32]):
        x = layers.UpSampling2D()(x)
        x = layers.Concatenate()([x, skip])
        x = _conv_block(x, f)
    x = layers.UpSampling2D()(x)
    x = _conv_block(x, 16)
    out = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32")(x)
    model = tf.keras.Model(inp, out, name=f"unet_eff{backbone.lower()}")
    model.encoder = enc
    return model


# ---------------------------------------------------------------------------
# Loss / metrics
# ---------------------------------------------------------------------------
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [tf.shape(y_true)[0], -1])
    y_pred = tf.reshape(tf.cast(y_pred, tf.float32), [tf.shape(y_pred)[0], -1])
    inter = tf.reduce_sum(y_true * y_pred, axis=1)
    return tf.reduce_mean((2 * inter + smooth) / (tf.reduce_sum(y_true, 1) + tf.reduce_sum(y_pred, 1) + smooth))


def bce_dice_loss(y_true, y_pred):
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred)) + (1 - dice_coef(y_true, y_pred))


def dice_loss(y_true, y_pred):
    return 1 - dice_coef(y_true, y_pred)


def weighted_bce_dice_loss(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + 2 * (1 - dice_coef(y_true, y_pred))


def tversky_coef(y_true, y_pred, alpha=0.3, beta=0.7, smooth=0.5):
    """Tversky coefficient; penalizes false negatives more heavily by default."""
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [tf.shape(y_true)[0], -1])
    y_pred = tf.reshape(tf.cast(y_pred, tf.float32), [tf.shape(y_pred)[0], -1])
    tp = tf.reduce_sum(y_true * y_pred, axis=1)
    fp = tf.reduce_sum((1 - y_true) * y_pred, axis=1)
    fn = tf.reduce_sum(y_true * (1 - y_pred), axis=1)
    return tf.reduce_mean((tp + smooth) / (tp + alpha * fp + beta * fn + smooth))


def bce_tversky_loss(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + (1 - tversky_coef(y_true, y_pred))


def hard_dice(y_true, y_pred):
    return dice_coef(y_true, tf.cast(y_pred > 0.5, tf.float32))


def compile_unet(model, lr=1e-3, loss_fn=bce_dice_loss):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss_fn,
                  metrics=[hard_dice, tf.keras.metrics.BinaryIoU(
                      target_class_ids=[1], name="iou")])
    return model


def per_image_scores(y_true: np.ndarray, y_prob: np.ndarray, thr=0.5) -> pd.DataFrame:
    """Dice and IoU per image (bleed class)."""
    t = y_true.reshape(len(y_true), -1).astype(bool)
    p = y_prob.reshape(len(y_prob), -1) > thr
    inter, union, tot = (t & p).sum(1), (t | p).sum(1), t.sum(1) + p.sum(1)
    return pd.DataFrame({"dice": np.where(tot > 0, 2 * inter / np.maximum(tot, 1), 1.0),
                         "iou": np.where(union > 0, inter / np.maximum(union, 1), 1.0)})


# ---------------------------------------------------------------------------
# Training (shared by scripts/train_unet.py and the v7 notebook)
# ---------------------------------------------------------------------------
def train_unet(d, tr, va, te=None, epochs=40, warmup=3,
               batch_size=16, verbose=2,
               loss_fn=bce_dice_loss, backbone="B0"):
    """Two-stage training on packed arrays.

    Selects threshold on validation data. Test evaluation is optional
    so multiple configurations can be compared without using the test set.
    """
    X, M = d["X"], d["M"]
    train_ds = seg_dataset(X, M, tr, train=True, batch_size=batch_size)
    val_ds = seg_dataset(X, M, va, batch_size=batch_size)

    model = build_unet(X.shape[1], backbone=backbone)
    model.encoder.trainable = False  # stage 1: decoder only
    compile_unet(model, lr=1e-3, loss_fn=loss_fn)
    warmup_hist = model.fit(train_ds, validation_data=val_ds,
                            epochs=warmup, verbose=verbose)

    unfreeze_except_bn(model.encoder)  # stage 2: fine-tune everything
    compile_unet(model, lr=1e-4, loss_fn=loss_fn)
    t0 = time.time()
    hist = model.fit(
        train_ds, validation_data=val_ds,
        epochs=epochs, verbose=verbose, callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_hard_dice", mode="max", patience=6,
                restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_hard_dice", mode="max",
                factor=0.5, patience=3)
        ])
    minutes = (time.time() - t0) / 60

    # Threshold chosen on validation data.
    pv = model.predict(val_ds, verbose=0)
    val_by_thr = {
        t: float(per_image_scores(M[va], pv, t).dice.mean())
        for t in (0.3, 0.4, 0.5, 0.6, 0.7)
    }
    thr = max(val_by_thr, key=val_by_thr.get)
    val_scores = per_image_scores(M[va], pv, thr).assign(type=d["type"][va])

    results = {
        "val_dice": float(val_scores.dice.mean()),
        "val_iou": float(val_scores.iou.mean()),
        "threshold": thr,
        "val_dice_by_threshold": val_by_thr,
        "warmup_history": warmup_hist.history,
        "history": hist.history,
        "epochs": len(hist.history["loss"]),
        "minutes": round(minutes, 1),
        "prob": pv,
        "scores": val_scores
    }

    # Only evaluate test data when explicitly provided.
    if te is not None:
        test_ds = seg_dataset(X, M, te, batch_size=batch_size)
        prob = model.predict(test_ds, verbose=0)
        scores = per_image_scores(M[te], prob, thr).assign(type=d["type"][te])
        per_type = scores.groupby("type")[["dice", "iou"]].mean().round(3)

        print(per_type.to_string())
        print(f"\nTEST Dice {scores.dice.mean():.3f} | IoU {scores.iou.mean():.3f} "
              f"(threshold {thr} from val, n={len(te)}, {minutes:.1f} min)")

        results.update(
            test_dice=float(scores.dice.mean()),
            test_iou=float(scores.iou.mean()),
            per_type=per_type.to_dict(orient="index"),
            prob=prob, scores=scores
        )

    return model, results


def plot_examples(d, te, prob, scores, out_path=None, thr=0.5):
    """Best / median / worst test image per type. Green = annotation, red = prediction."""
    import matplotlib.pyplot as plt

    types = sorted(scores["type"].unique())
    fig, axes = plt.subplots(len(types), 3, figsize=(9, 3 * len(types)), squeeze=False)
    for r, t in enumerate(types):
        g = scores.reset_index().query("type == @t").sort_values("dice")
        for c, (pos, lab) in enumerate(zip([len(g) - 1, len(g) // 2, 0], ["best", "median", "worst"])):
            j = int(g.iloc[pos]["index"])
            ax = axes[r, c]
            ax.imshow(d["X"][te[j], ..., 0], cmap="gray")
            ax.contour(d["M"][te[j], ..., 0], [0.5], colors="lime", linewidths=1)
            if (prob[j, ..., 0] > thr).any():
                ax.contour(prob[j, ..., 0] > thr, [0.5], colors="red", linewidths=1)
            ax.set_title(f"{t} ({lab}) Dice {scores.dice.iloc[j]:.2f}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120)
    return fig
