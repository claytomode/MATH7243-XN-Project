"""Train the baseline CNN with a proper train/val/test split and fixed seeds.

    # reproduce the notebook setup (500/class, 64 px)
    uv run python scripts/train_cnn.py --per-class 500 --size 64

    # full dataset, streamed from disk, 3 seeds
    uv run python scripts/train_cnn.py --size 128 --seeds 0 1 2

Writes results/<run-name>/{metrics.json, confusion_seed<N>.png}.
"""

import argparse
import time

import numpy as np

from hemorrhage import CLASSES, WINDOWS, config
from hemorrhage.data import build_index, discover_windows, split_indices
from hemorrhage.utils import evaluate, plot_confusion, save_json, set_seed

p = argparse.ArgumentParser()
p.add_argument("--size", type=int, default=64, help="image side in px")
p.add_argument("--per-class", type=int, default=None, help="cap images per class (default: all)")
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--seeds", type=int, nargs="+", default=[42])
p.add_argument("--class-weight", action="store_true", help="inverse-frequency class weights")
p.add_argument("--name", default=None, help="results sub-folder name")
args = p.parse_args()

import tensorflow as tf  # noqa: E402  (after argparse so --help is fast)

from hemorrhage.models import build_cnn  # noqa: E402
from hemorrhage.tfdata import class_weights, make_tf_dataset  # noqa: E402

windows = tuple(w for w in WINDOWS if w in discover_windows())
index = build_index(samples_per_class=args.per_class, windows=windows)
print(f"{len(index):,} images, windows={windows}")
print(index["target_class"].value_counts().reindex(CLASSES).to_string())

# Same split for every seed so runs differ only by initialisation/shuffle.
tr, va, te = split_indices(index["target_class"], seed=42)
img = (args.size, args.size)
mk = lambda idx, **kw: make_tf_dataset(index.iloc[idx], img, windows, batch_size=args.batch, **kw)  # noqa: E731
val_ds, test_ds = mk(va), mk(te)
y_test = index["target_class"].iloc[te].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

name = args.name or f"cnn_{args.size}px_{'all' if args.per_class is None else args.per_class}"
out = config.RESULTS_DIR / name
runs = []
for seed in args.seeds:
    set_seed(seed)
    model = build_cnn((*img, len(windows)), n_outputs=len(CLASSES), lr=args.lr)
    t0 = time.time()
    hist = model.fit(
        mk(tr, shuffle=True, seed=seed),
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights(index.iloc[tr]) if args.class_weight else None,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=2,
    )
    y_pred = model.predict(test_ds, verbose=0).argmax(axis=1)
    m = evaluate(y_test, y_pred, CLASSES)
    m.update(seed=seed, epochs_run=len(hist.history["loss"]), minutes=round((time.time() - t0) / 60, 1))
    runs.append(m)
    plot_confusion(y_test, y_pred, CLASSES, f"{name} (seed {seed}) acc={m['accuracy']:.3f}",
                   out / f"confusion_seed{seed}.png")
    print(f"seed {seed}: test acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")

acc = np.array([r["accuracy"] for r in runs])
f1 = np.array([r["macro_f1"] for r in runs])
summary = {
    "args": vars(args), "windows": windows, "n_images": len(index),
    "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
    "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std()),
    "macro_f1_mean": float(f1.mean()), "macro_f1_std": float(f1.std()),
    "runs": runs,
}
save_json(summary, out / "metrics.json")
print(f"\n{name}: acc {acc.mean():.3f} ± {acc.std():.3f} | macro-F1 {f1.mean():.3f} ± {f1.std():.3f}")
print(f"saved -> {out}")
