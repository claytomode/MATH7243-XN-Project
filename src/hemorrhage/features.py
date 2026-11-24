"""Frozen pretrained-CNN embeddings (fast on CPU: one forward pass per image).

Three CT windows are stacked as the RGB channels of an ImageNet backbone, the
standard trick for CT. Embeddings are cached in data/cache/ so heads (logistic
regression, MLP, ...) can be trained and compared in seconds.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from . import config

RGB_WINDOWS = ("brain_window", "subdural_window", "brain_bone_window")

BACKBONES = {
    # name: (keras.applications constructor, preprocess module)
    "efficientnetb0": ("EfficientNetB0", "efficientnet"),
    "efficientnetv2s": ("EfficientNetV2S", "efficientnet_v2"),
    "resnet50": ("ResNet50", "resnet"),
    "densenet121": ("DenseNet121", "densenet"),
}


def _cache_path(index, backbone, size, windows):
    key = hashlib.md5(("|".join(index["Image"]) + f"{backbone}{size}{windows}").encode()).hexdigest()[:12]
    return config.CACHE_DIR / f"emb_{backbone}_{size}_{key}.npz"


def extract_embeddings(
    index: pd.DataFrame,
    backbone: str = "efficientnetb0",
    size: int = 224,
    windows=RGB_WINDOWS,
    batch_size: int = 64,
    cache: bool = True,
) -> np.ndarray:
    """(N, D) float32 global-average-pooled features for each row of ``index``."""
    path = _cache_path(index, backbone, size, windows)
    if cache and path.exists():
        return np.load(path)["X"]

    import tensorflow as tf

    ctor, prep = BACKBONES[backbone]
    model = getattr(tf.keras.applications, ctor)(
        weights="imagenet", include_top=False, pooling="avg", input_shape=(size, size, 3)
    )
    preprocess = getattr(tf.keras.applications, prep).preprocess_input

    def load(*paths):
        chans = []
        for p in paths:
            img = tf.io.decode_jpeg(tf.io.read_file(p), channels=1)
            chans.append(tf.image.resize(img, (size, size), antialias=True))
        return preprocess(tf.concat(chans, axis=-1))  # 0..255 in, backbone-specific out

    ds = (tf.data.Dataset.from_tensor_slices(tuple(index[w].to_numpy() for w in windows))
          .map(load, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    X = model.predict(ds, verbose=1).astype(np.float32)

    if cache:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=X, images=index["Image"].to_numpy())
    return X


def embed_arrays(X: np.ndarray, backbone: str = "efficientnetb0", batch_size: int = 64,
                 cache_name: str | None = None) -> np.ndarray:
    """Embeddings for packed uint8 RGB images (N, H, W, 3), e.g. ``load_cls()["X"]``."""
    path = config.CACHE_DIR / f"emb_{backbone}_{cache_name}.npy" if cache_name else None
    if path is not None and path.exists():
        return np.load(path)

    import tensorflow as tf

    ctor, prep = BACKBONES[backbone]
    model = getattr(tf.keras.applications, ctor)(
        weights="imagenet", include_top=False, pooling="avg", input_shape=X.shape[1:])
    preprocess = getattr(tf.keras.applications, prep).preprocess_input
    ds = (tf.data.Dataset.from_tensor_slices(X)
          .map(lambda x: preprocess(tf.cast(x, tf.float32)), num_parallel_calls=tf.data.AUTOTUNE)
          .batch(batch_size).prefetch(tf.data.AUTOTUNE))
    E = model.predict(ds, verbose=0).astype(np.float32)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, E)
    return E
