"""Packed datasets (data/packed/*.npz): identical inputs locally and on Colab.

Created by ``scripts/pack_for_colab.py`` from the raw renders:
  cls_224.npz  balanced 1,693 images/class, 3 windows as RGB, 224 px, fixed split
  seg_256.npz  every image with a bleed outline, 3 windows as RGB, 256 px, masks, fixed split
"""

from __future__ import annotations

import numpy as np

from . import config

PACKED_DIR = config.DATA_DIR / "packed"


def _load(name):
    path = PACKED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run `uv run python scripts/pack_for_colab.py` "
                                "(or upload data/packed to Drive when on Colab)")
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def load_cls():
    """dict: X (N,224,224,3) uint8, y (N,), split (N,) 'train'|'val'|'test', classes, image."""
    d = _load("cls_224.npz")
    d["classes"] = list(d["classes"])
    return d


def load_seg():
    """dict: X (N,256,256,3) uint8, M (N,256,256,1) uint8, type, split, image."""
    return _load("seg_256.npz")


def split_idx(split):
    return tuple(np.where(split == s)[0] for s in ("train", "val", "test"))


def _augment(x, m=None):
    import tensorflow as tf

    flip = tf.random.uniform(()) > 0.5
    x = tf.where(flip, tf.image.flip_left_right(x), x)
    x = tf.clip_by_value(tf.image.random_brightness(x, 20.0), 0.0, 255.0)
    if m is None:
        return x
    return x, tf.where(flip, tf.image.flip_left_right(m), m)


def _indexed(arrays, sel, train, seed):
    """Dataset that reads rows of in-memory numpy ``arrays`` by index.

    ``from_tensor_slices(X[sel])`` would copy each array (twice: fancy indexing,
    then into a TF constant), which blows past Colab's 12.7 GB RAM.
    """
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices(np.asarray(sel, dtype=np.int64))
    if train:
        ds = ds.shuffle(len(sel), seed=seed, reshuffle_each_iteration=True)
    dtypes = [tf.as_dtype(a.dtype) for a in arrays]

    def fetch(i):
        outs = tf.numpy_function(lambda j: tuple(a[j] for a in arrays), [i], dtypes)
        for o, a in zip(outs, arrays):
            o.set_shape(a.shape[1:])
        return tuple(outs)

    return ds.map(fetch, num_parallel_calls=tf.data.AUTOTUNE)


def seg_dataset(X, M, sel, train=False, batch_size=16, seed=42):
    """(image float 0..255, mask float 0/1) batches."""
    import tensorflow as tf

    ds = _indexed((X, M), sel, train, seed)

    def prep(x, m):
        x, m = tf.cast(x, tf.float32), tf.cast(m, tf.float32)
        return _augment(x, m) if train else (x, m)

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def cls_dataset(X, y, sel, n_classes, train=False, batch_size=64, seed=42, size=None):
    """(image float 0..255, one-hot) batches; ``size`` resizes on the fly (e.g. 64 for the small CNN)."""
    import tensorflow as tf

    ds = _indexed((X, y), sel, train, seed)

    def prep(x, t):
        x = tf.cast(x, tf.float32)
        if size:
            x = tf.image.resize(x, (size, size), antialias=True)
        if train:
            x = _augment(x)
        return x, tf.one_hot(t, n_classes)

    return ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
