"""Image preprocessing options for the CT renders (all optional, compared in scripts/compare_preprocessing.py).

crop   cut away the black background: bounding box of the head on the brain window
       (+5% margin, made square), applied identically to every window and to the mask,
       so the head fills the frame and small bleeds get more pixels after resizing.
clahe  Contrast Limited Adaptive Histogram Equalisation per window (OpenCV), a common
       CT enhancement. The literature has no controlled evidence it helps, so we test it.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def head_bbox(brain: np.ndarray, thr: int = 20, margin: float = 0.05):
    """Square (y0, y1, x0, x1) box around the non-background pixels of a uint8 slice."""
    h, w = brain.shape
    ys, xs = np.nonzero(brain > thr)
    if len(ys) < 50:  # (almost) empty slice: keep the full frame
        return 0, h, 0, w
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) * (1 + 2 * margin))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    side = min(side, h, w)
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    return y0, y0 + side, x0, x0 + side


_CLAHE = None


def clahe(a: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    global _CLAHE
    import cv2

    if _CLAHE is None:
        _CLAHE = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return _CLAHE.apply(a)


def load_stack(paths, size: int, crop: bool = False, use_clahe: bool = False,
               mask: np.ndarray | None = None):
    """Load one grayscale image per window -> (size, size, C) uint8 (+ mask resized the same way).

    The first path must be the brain window (used for the crop box).
    ``mask`` is a full-resolution (H, W) uint8 mask that is cropped/resized with the image.
    """
    chans = [np.asarray(Image.open(p).convert("L")) for p in paths]
    box = head_bbox(chans[0]) if crop else (0, chans[0].shape[0], 0, chans[0].shape[1])
    y0, y1, x0, x1 = box
    out = []
    for a in chans:
        a = a[y0:y1, x0:x1]
        if use_clahe:
            a = clahe(a)
        out.append(np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR)))
    img = np.stack(out, axis=-1)
    if mask is None:
        return img
    m = Image.fromarray(mask[y0:y1, x0:x1] * 255).resize((size, size), Image.BILINEAR)
    return img, (np.asarray(m) > 127).astype(np.uint8)
