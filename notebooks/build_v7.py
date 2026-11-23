"""Generate notebooks/ML1_project_v7.ipynb  (uv run python notebooks/build_v7.py)."""
import sys
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ML1 Project v7: Classification and segmentation of intracranial hemorrhage

One notebook that runs **locally or on Colab**, unchanged.
* **Locally:** run `uv run python scripts/pack_for_colab.py` once, then run this notebook (kernel = project `.venv`).
* **Colab:** upload `data/colab_upload/` to Google Drive as **`MyDrive/hemorrhage`** (private, since the data is confidential),
  choose *Runtime → T4 GPU*, then *Run all*.

The heavy cells (fine-tuning, U-Net) run only when a GPU is available. On a laptop CPU they take hours.

**Setup.** Every classifier is trained and tested on the **same** balanced set (1,693 images per class, the most
epidural has) with the **same** fixed train / val / test split (70 / 10 / 20). Val is used for model selection
and test only for the final numbers. Inputs are 3 CT windows (brain, subdural, bone) stacked as RGB.
""")

code("""
import os, sys, shutil, json
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE = '/content/drive/MyDrive/hemorrhage'
    shutil.copytree(f'{DRIVE}/data', '/content/data', dirs_exist_ok=True)  # local disk is much faster than Drive
    os.environ['HEMORRHAGE_DATA_DIR'] = '/content/data'
    sys.path.insert(0, f'{DRIVE}/src')

import numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from hemorrhage import config
from hemorrhage.packed import load_cls, load_seg, split_idx
from hemorrhage.utils import evaluate, plot_confusion, set_seed

GPU = bool(tf.config.list_physical_devices('GPU'))
RUN_HEAVY = GPU            # set True to force the slow cells on CPU
if GPU:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
set_seed(42)
RESULTS = config.RESULTS_DIR / 'v7'
RESULTS.mkdir(parents=True, exist_ok=True)
print(f'Colab={IN_COLAB}  GPU={GPU}  TF {tf.__version__}  results -> {RESULTS}')
""")

md("## 1. Data")
code("""
c = load_cls()
X, y, CLASSES = c['X'], c['y'], c['classes']
tr, va, te = split_idx(c['split'])
trv = np.concatenate([tr, va])   # for models without early stopping
print(X.shape, {'train': len(tr), 'val': len(va), 'test': len(te)})
pd.Series(np.array(CLASSES)[y]).value_counts()
""")

md("""
## 2. Baselines from class: Logistic Regression, LDA, QDA (PCA features, 64×64)
""")
code("""
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import inspect

X64 = tf.image.resize(X, (64, 64), antialias=True).numpy() / 255.0   # (N, 64, 64, 3)
Xf = X64.reshape(len(X64), -1)
# More PCA features than samples per class -> singular class covariance. sklearn >= 1.8 offers
# Ledoit-Wolf shrinkage (and rejects the old reg_param fix); older sklearn (e.g. on Colab) only reg_param.
if 'solver' in inspect.signature(QuadraticDiscriminantAnalysis).parameters:
    qda_name, qda = 'QDA (Ledoit-Wolf)', QuadraticDiscriminantAnalysis(solver='eigen', shrinkage='auto')
else:
    qda_name, qda = 'QDA (reg 0.1)', QuadraticDiscriminantAnalysis(reg_param=0.1)
results, preds = {}, {}
# sklearn is CPU-only and Colab gives 2 slow cores (this cell takes 20+ min there, ~2 min on a laptop),
# so skip it on Colab. The laptop numbers are in the README.
RUN_BASELINES = not IN_COLAB
baselines = {
    'Logistic Regression': LogisticRegression(max_iter=3000, C=0.01),
    'LDA': LinearDiscriminantAnalysis(),
    qda_name: qda,
} if RUN_BASELINES else {}
for name, clf in baselines.items():
    pipe = make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=42), clf).fit(Xf[trv], y[trv])
    preds[name] = pipe.predict(Xf[te])
    results[name] = evaluate(y[te], preds[name], CLASSES)
    print(f"{name:22s} acc {results[name]['accuracy']:.3f}  macro-F1 {results[name]['macro_f1']:.3f}")
""")

md("## 3. CNN from scratch (v5 architecture, 64×64)")
code("""
from hemorrhage.models import build_cnn
set_seed(42)
cnn = build_cnn((64, 64, 3), n_outputs=len(CLASSES))
cnn.fit(X64[tr], y[tr], validation_data=(X64[va], y[va]), epochs=40, batch_size=64, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)])
preds['CNN (scratch)'] = cnn.predict(X64[te], verbose=0).argmax(1)
results['CNN (scratch)'] = evaluate(y[te], preds['CNN (scratch)'], CLASSES)
print(f"CNN acc {results['CNN (scratch)']['accuracy']:.3f}  macro-F1 {results['CNN (scratch)']['macro_f1']:.3f}")
""")

md("""
## 4. Transfer learning: frozen ImageNet EfficientNetB0 features + classifier head
One forward pass per image (about 2 min on a laptop CPU), then fast heads on the 1,280-d embeddings.
""")
code("""
from sklearn.neural_network import MLPClassifier
from hemorrhage.features import embed_arrays

E = embed_arrays(X, 'efficientnetb0', cache_name='cls_224')
for name, clf in {
    'EffNetB0 features + LogReg': LogisticRegression(C=0.003, max_iter=3000),
    'EffNetB0 features + MLP': MLPClassifier((512,), alpha=1e-2, early_stopping=True,
                                             validation_fraction=0.125, max_iter=300, random_state=42),
}.items():
    pipe = make_pipeline(StandardScaler(), clf).fit(E[trv], y[trv])
    preds[name] = pipe.predict(E[te])
    results[name] = evaluate(y[te], preds[name], CLASSES)
    print(f"{name:28s} acc {results[name]['accuracy']:.3f}  macro-F1 {results[name]['macro_f1']:.3f}")
""")

md("""
## 5. Fine-tuned EfficientNetB0 (end to end, GPU)
Stage 1 trains the head with the backbone frozen. Stage 2 unfreezes everything except BatchNorm at lr 1e-4, with label
smoothing, flip and brightness augmentation, and early stopping on val accuracy.
""")
code("""
from hemorrhage.models import build_finetune_classifier, unfreeze_except_bn
from hemorrhage.packed import cls_dataset

if RUN_HEAVY:
    set_seed(42)
    K = len(CLASSES)
    ctrain = cls_dataset(X, y, tr, K, train=True)
    cval, ctest = cls_dataset(X, y, va, K), cls_dataset(X, y, te, K)
    ft = build_finetune_classifier(K)
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
    ft.backbone.trainable = False
    ft.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=['accuracy'])
    ft.fit(ctrain, validation_data=cval, epochs=3, verbose=2)
    unfreeze_except_bn(ft.backbone)
    ft.compile(tf.keras.optimizers.Adam(1e-4), loss, metrics=['accuracy'])
    ft.fit(ctrain, validation_data=cval, epochs=25, verbose=2, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', mode='max', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)])
    preds['EffNetB0 fine-tuned'] = ft.predict(ctest, verbose=0).argmax(1)
    results['EffNetB0 fine-tuned'] = evaluate(y[te], preds['EffNetB0 fine-tuned'], CLASSES)
    print(f"fine-tuned acc {results['EffNetB0 fine-tuned']['accuracy']:.3f}")
    ft.save(RESULTS / 'classifier_effb0_224.keras')
else:
    print('skipped: no GPU (run on Colab, or set RUN_HEAVY = True)')
""")

md("## 6. Classification results (same test set, n = 2,371, chance = 0.143)")
code("""
table = pd.DataFrame({k: {'accuracy': v['accuracy'], 'macro_F1': v['macro_f1'],
                          **{f'recall_{c}': r for c, r in v['recall'].items()}} for k, v in results.items()}).T
json.dump(results, open(RESULTS / 'classification_results.json', 'w'), indent=2)
table.style.format('{:.3f}').background_gradient(axis=None, cmap='Blues')
""")
code("""
n = len(preds); cols = min(n, 3); rows = -(-n // cols)
fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.4 * rows), squeeze=False)
for ax, (name, p) in zip(axes.flat, preds.items()):
    plot_confusion(y[te], p, CLASSES, f"{name}\\nacc {results[name]['accuracy']:.3f}", ax=ax)
for ax in axes.flat[n:]:
    ax.axis('off')
plt.tight_layout(); plt.savefig(RESULTS / 'confusion_grid.png', dpi=130); plt.show()
""")

md("""
## 7. Segmentation: U-Net with an EfficientNetB0 encoder (GPU)
Trained on every image with a bleed outline (4,408 images, 256×256). Masks use the fixed parser, which recovers the
"Majority Label" polygons and the intraventricular tracing set that v5 lost. The loss is BCE + Dice, and the threshold is
picked on val. Reported as Dice and IoU on the test set, overall and per hemorrhage type.
""")
code("""
import gc
from hemorrhage.segmentation import plot_examples, train_unet

# Free the classification data and models first: free Colab has ~12.7 GB RAM.
for _v in ['X', 'X64', 'Xf', 'E', 'c', 'cnn', 'ft', 'ctrain', 'cval', 'ctest']:
    globals().pop(_v, None)
gc.collect()
tf.keras.backend.clear_session()

if RUN_HEAVY:
    set_seed(42)
    s = load_seg()
    str_, sva, ste = split_idx(s['split'])
    print(s['X'].shape, {'train': len(str_), 'val': len(sva), 'test': len(ste)})
    unet, seg_res = train_unet(s, str_, sva, ste)
    json.dump({k: v for k, v in seg_res.items() if k not in ('prob', 'scores')},
              open(RESULTS / 'segmentation_results.json', 'w'), indent=2)
    unet.save(RESULTS / 'unet_effb0_256.keras')
    plot_examples(s, ste, seg_res['prob'], seg_res['scores'], RESULTS / 'unet_examples.png'); plt.show()
else:
    print('skipped: no GPU (run on Colab, or set RUN_HEAVY = True)')
""")

md("""
## Notes and limitations
* **Per-image split:** the labels have no patient IDs, so neighbouring slices from one patient can land in both train
  and test. The absolute numbers are likely optimistic, but the comparison between models is fair (same split).
* **Balanced evaluation:** the real class distribution is about 86% normal, so accuracy on the real distribution would differ.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.update({"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                    "accelerator": "GPU", "colab": {"gpuType": "T4"}})
out = Path(__file__).with_name("ML1_project_v7.ipynb"); nbf.write(nb, out)
print("wrote", out)
