"""Streaming tf.data pipeline: trains on the full dataset without loading it into RAM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import tensorflow as tf

from . import CLASSES, WINDOWS
from .data import SUBTYPES

AUTOTUNE = tf.data.AUTOTUNE


def _decode(path, img_size):
    img = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
    img = tf.image.resize(img, img_size, antialias=True)
    return tf.cast(img, tf.float32) / 255.0


def make_tf_dataset(
    index: pd.DataFrame,
    img_size=(128, 128),
    windows=WINDOWS,
    target: str = "class",
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 42,
    augment: bool = False,
) -> tf.data.Dataset:
    """Batches of (images (B, H, W, len(windows)), targets).

    target="class"      -> int label over CLASSES (7-way softmax)
    target="multilabel" -> float32 (B, 5) subtype vector (sigmoid outputs)
    """
    paths = tuple(index[w].to_numpy() for w in windows)
    if target == "class":
        y = index["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int32)
    elif target == "multilabel":
        y = index[SUBTYPES].to_numpy(np.float32)
    else:
        raise ValueError(f"unknown target {target!r}")

    ds = tf.data.Dataset.from_tensor_slices((paths, y))
    if shuffle:
        ds = ds.shuffle(len(index), seed=seed, reshuffle_each_iteration=True)

    def load(p, label):
        img = tf.concat([_decode(p[i], img_size) for i in range(len(windows))], axis=-1)
        if augment:
            img = tf.image.random_flip_left_right(img)
        return img, label

    return ds.map(load, num_parallel_calls=AUTOTUNE).batch(batch_size).prefetch(AUTOTUNE)


def class_weights(index: pd.DataFrame) -> dict[int, float]:
    """Inverse-frequency weights for the (very imbalanced) full dataset."""
    counts = index["target_class"].value_counts()
    n, k = len(index), len(CLASSES)
    return {i: n / (k * counts.get(c, 1)) for i, c in enumerate(CLASSES)}
