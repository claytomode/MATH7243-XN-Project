"""Classifier on frozen ImageNet-backbone embeddings.

    uv run python scripts/pretrained_features.py --per-class 1693 --backbone efficientnetb0

Balanced set (``--per-class`` images per class; epidural has 1,693, so that's the
largest balanced set). One fixed stratified train/val/test split; the val set
picks the regularisation strength, the test set is only used for the final numbers.
Also reports how accuracy scales with training images per class (same test set).
"""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hemorrhage import CLASSES, config
from hemorrhage.data import build_index, split_indices
from hemorrhage.features import RGB_WINDOWS, extract_embeddings
from hemorrhage.utils import evaluate, plot_confusion, save_json, set_seed

p = argparse.ArgumentParser()
p.add_argument("--per-class", type=int, default=1693)
p.add_argument("--backbone", default="efficientnetb0")
p.add_argument("--size", type=int, default=224)
p.add_argument("--windows", nargs=3, default=list(RGB_WINDOWS))
args = p.parse_args()
set_seed(42)

index = build_index(samples_per_class=args.per_class, seed=42)
y = index["target_class"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
tr, va, te = split_indices(y, seed=42)
print(f"{len(index):,} images | train {len(tr):,}  val {len(va):,}  test {len(te):,}")

X = extract_embeddings(index, args.backbone, args.size, tuple(args.windows))
print("embeddings", X.shape)

# --- pick C for logistic regression on val --------------------------------
best = None
for C in [0.001, 0.003, 0.01, 0.03, 0.1]:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    clf.fit(X[tr], y[tr])
    acc = (clf.predict(X[va]) == y[va]).mean()
    print(f"  logreg C={C:<6} val acc {acc:.3f}")
    if best is None or acc > best[0]:
        best = (acc, C)
C = best[1]

results, preds = {}, {}
trv = np.concatenate([tr, va])
models = {
    f"LogReg (C={C})": make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(
        (512,), alpha=1e-2, early_stopping=True, validation_fraction=0.125, max_iter=300, random_state=42)),
}
for name, clf in models.items():
    clf.fit(X[trv], y[trv])
    preds[name] = clf.predict(X[te])
    results[name] = evaluate(y[te], preds[name], CLASSES)
    print(f"{name:16s} test acc {results[name]['accuracy']:.3f}  macro-F1 {results[name]['macro_f1']:.3f}")

# --- data scaling: same test set, fewer training images per class ----------
rng = np.random.default_rng(42)
scaling = {}
for n in [100, 250, 500, 1000, None]:
    if n is None:
        sub = trv
    else:
        sub = np.concatenate([rng.permutation(trv[y[trv] == k])[:n] for k in range(len(CLASSES))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[sub], y[sub])
    acc = float((clf.predict(X[te]) == y[te]).mean())
    scaling[str(n or int(len(trv) / len(CLASSES)))] = acc
    print(f"  train/class {n or 'all':>5}: test acc {acc:.3f}")

name = f"emb_{args.backbone}_{args.size}_{args.per_class}"
out = config.RESULTS_DIR / name
for m, pr in preds.items():
    plot_confusion(y[te], pr, CLASSES, f"{args.backbone} + {m}", out / f"confusion_{m.split()[0]}.png")
save_json({"args": vars(args), "n_images": len(index), "results": results, "scaling_logreg": scaling},
          out / "metrics.json")
print("saved ->", out)
