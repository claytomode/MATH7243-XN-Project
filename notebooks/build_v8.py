"""Generate notebooks/ML1_project_v8.ipynb  (uv run python notebooks/build_v8.py)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ML1 Project v8: cleaned data, more data, two-head classifier, U-Net

**Changes from v7**
1. **Cleaned data** (`scripts/clean_data.py`, written to `data/cleaned/`; originals untouched):
   * 636 images dropped because the *same pixels* appear under several IDs with **different classes**
   * 1,146 exact duplicates (same class) dropped
   * 431 near-empty slices dropped
   * 73 "annotated as no bleed" images dropped
2. **Preprocessing** chosen by a controlled comparison (`scripts/compare_preprocessing.py`; see README).
3. **About 3× more training data**: up to 4,000 images per class, with a balanced val/test of 160/320 per class.
4. **Two-head model**: a 7-class softmax plus 5 subtype sigmoids (the RSNA formulation). The decoding is picked on val,
   and predictions use flip test-time augmentation.
5. **256 px input** (v7 used 224 px).

Run on Colab with a T4 GPU: upload `data/colab_upload_v8/` to Drive as **`MyDrive/hemorrhage_v8`**, then choose *Run all*.
""")

code("""
import os, sys, shutil, json, gc, time
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE = '/content/drive/MyDrive/hemorrhage_v8'
    shutil.copytree(f'{DRIVE}/data', '/content/data', dirs_exist_ok=True)
    os.environ['HEMORRHAGE_DATA_DIR'] = '/content/data'
    sys.path.insert(0, f'{DRIVE}/src')

import numpy as np, pandas as pd, matplotlib.pyplot as plt, tensorflow as tf
from hemorrhage import CLASSES, config
from hemorrhage.utils import evaluate, plot_confusion, set_seed
from hemorrhage.packed import split_idx

GPU = bool(tf.config.list_physical_devices('GPU'))
RUN_HEAVY = GPU
if GPU:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
set_seed(42)
PACKED = config.DATA_DIR / 'packed_v8'
RESULTS = config.RESULTS_DIR / 'v8'
RESULTS.mkdir(parents=True, exist_ok=True)
print(f'Colab={IN_COLAB}  GPU={GPU}  TF {tf.__version__}  results -> {RESULTS}')
""")

md("## 1. Data")
code("""
c = np.load(PACKED / 'cls.npz', allow_pickle=True)
X, y, S, SPLIT = c['X'], c['y'], c['S'], c['split']
print('preprocessing:', c['meta'])
tr, va, te = split_idx(SPLIT)
print(X.shape, {'train': len(tr), 'val': len(va), 'test': len(te)})
pd.crosstab(np.array(CLASSES)[y], SPLIT)
""")

md("""
## 2. Two-head fine-tuned EfficientNetB0 (GPU)
Stage 1 trains the heads with the backbone frozen. Stage 2 fine-tunes everything except BatchNorm, with early stopping on
val accuracy of the softmax head.
""")
code("""
from hemorrhage.v8 import (build_two_head, compile_two_head, two_head_dataset, predict_tta,
                           best_decoding, apply_decoding)
from hemorrhage.models import unfreeze_except_bn

if RUN_HEAVY:
    K, SIZE = len(CLASSES), X.shape[1]
    train_ds = two_head_dataset(X, y, S, tr, K, train=True)
    val_ds = two_head_dataset(X, y, S, va, K)
    model = build_two_head(K, SIZE)
    model.backbone.trainable = False
    compile_two_head(model, 1e-3)
    model.fit(train_ds, validation_data=val_ds, epochs=2, verbose=2)
    unfreeze_except_bn(model.backbone)
    compile_two_head(model, 1e-4)
    t0 = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=20, verbose=2, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor='val_cls_accuracy', mode='max', patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)])
    print(f'fine-tune {(time.time() - t0) / 60:.1f} min')
    model.save(RESULTS / 'two_head_effb0.keras')
else:
    print('skipped: no GPU')
""")

md("## 3. Decoding chosen on val, then test once (flip TTA)")
code("""
if RUN_HEAVY:
    p_val = predict_tta(model, X, va)
    best, val_acc = best_decoding(p_val, y[va])
    print('val accuracy by decoding:', {k: round(v, 3) for k, v in val_acc.items()})
    print('chosen:', best)
    p_test = predict_tta(model, X, te)
    pred = apply_decoding(p_test, best)
    res = evaluate(y[te], pred, CLASSES)
    res_soft = evaluate(y[te], p_test['cls'].argmax(1), CLASSES)
    print(f"TEST accuracy {res['accuracy']:.3f} | macro-F1 {res['macro_f1']:.3f}  ({best})")
    print(f"     softmax-only {res_soft['accuracy']:.3f}")
    print('recall:', {k: round(v, 3) for k, v in res['recall'].items()})
    json.dump({'decoding': best, 'val_by_decoding': val_acc, 'test': res, 'test_softmax_only': res_soft},
              open(RESULTS / 'classification_v8.json', 'w'), indent=2)
    plot_confusion(y[te], pred, CLASSES, f"v8 two-head ({best}) acc={res['accuracy']:.3f}")
    plt.tight_layout(); plt.savefig(RESULTS / 'confusion_v8.png', dpi=130); plt.show()
""")

md("""
## 4. Segmentation: U-Net (EfficientNetB0 encoder) on the same preprocessing
""")
code("""
from hemorrhage.segmentation import plot_examples, train_unet
for _v in ['X', 'y', 'S', 'c', 'model', 'train_ds', 'val_ds', 'p_val', 'p_test']:
    globals().pop(_v, None)
gc.collect(); tf.keras.backend.clear_session()

if RUN_HEAVY:
    set_seed(42)
    sg = np.load(PACKED / 'seg.npz', allow_pickle=True)
    s = {k: sg[k] for k in ['X', 'M', 'type', 'split']}
    s_tr, s_va, s_te = split_idx(s['split'])
    print(s['X'].shape, {'train': len(s_tr), 'val': len(s_va), 'test': len(s_te)})
    unet, seg_res = train_unet(s, s_tr, s_va, s_te)
    json.dump({k: v for k, v in seg_res.items() if k not in ('prob', 'scores')},
              open(RESULTS / 'segmentation_v8.json', 'w'), indent=2)
    unet.save(RESULTS / 'unet_v8.keras')
    plot_examples(s, s_te, seg_res['prob'], seg_res['scores'], RESULTS / 'unet_examples_v8.png'); plt.show()
""")

md("""
## Notes
* **Same evaluation protocol as `scripts/compare_preprocessing.py`:** the same cleaned, balanced val/test pool.
  v7 numbers used the uncleaned set, so the comparison with v7 is close but not exact.
* **Per-image split:** there are still no patient IDs, so neighbouring slices of one patient can sit in train and test.
""")

# Run the U-Net FIRST: tf.numpy_function keeps a reference to the 5 GB classification
# arrays alive even after `del`, so loading them first crashed free Colab (12.7 GB RAM)
# when the U-Net started. The segmentation data is ~1 GB and can stay resident.
order = [0, 1, 8, 9, 2, 3, 4, 5, 6, 7, 10]
cells = [cells[i] for i in order]
for c, old, new in [(2, "## 4. Segmentation", "## 1. Segmentation"), (4, "## 1. Data", "## 2. Classification data"),
                    (6, "## 2. Two-head", "## 3. Two-head"), (8, "## 3. Decoding", "## 4. Decoding")]:
    cells[c].source = cells[c].source.replace(old, new)
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.update({"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                    "accelerator": "GPU", "colab": {"gpuType": "T4"}})
out = Path(__file__).with_name("ML1_project_v8.ipynb")
nbf.write(nb, out)
print("wrote", out)
