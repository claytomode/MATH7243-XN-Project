"""Generate notebooks/ML1_project_v9.ipynb  (uv run python notebooks/build_v9.py)."""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# ML1 Project v9: fair U-Net comparison + classifier ensemble

Uses the v8 data already on Drive (`MyDrive/hemorrhage_v8`) plus `data/packed_v8/seg_nocrop.npz`.

1. **U-Net, fair comparison.** The v7 setup (no crop) on the **cleaned** v8 split. If this beats the v8 U-Net (0.531),
   the crop hurt segmentation. If it's close to 0.531, v7's 0.579 was inflated by duplicate images.
2. **Ensemble.** The saved v8 EfficientNetB0 plus two bigger backbones (EfficientNetB2, ConvNeXt-Tiny), all two-head
   with flip TTA. The best subset is picked on **val**, and the test set is scored once.
3. **Per-subtype ROC AUC**, the metric papers report, so the results can be compared with the literature.

Every member's predictions are saved to Drive as soon as it finishes, so re-running skips finished members.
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
from hemorrhage.packed import split_idx
from hemorrhage.utils import evaluate, plot_confusion, set_seed

GPU = bool(tf.config.list_physical_devices('GPU'))
RUN_HEAVY = GPU
if GPU:
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
PACKED = config.DATA_DIR / 'packed_v8'
RESULTS = config.RESULTS_DIR / 'v9'
MEMBERS_DIR = RESULTS / 'members'
V8_MODEL = config.RESULTS_DIR / 'v8' / 'two_head_effb0.keras'
RESULTS.mkdir(parents=True, exist_ok=True)
print(f'Colab={IN_COLAB}  GPU={GPU}  TF {tf.__version__}  results -> {RESULTS}  v8 model found: {V8_MODEL.exists()}')
""")

md("## 1. U-Net on cleaned, uncropped data (fair comparison with v7 / v8)")
code("""
from hemorrhage.segmentation import plot_examples, train_unet

out = RESULTS / 'segmentation_v9_nocrop.json'
if RUN_HEAVY and not out.exists():
    set_seed(42)
    sg = np.load(PACKED / 'seg_nocrop.npz', allow_pickle=True)
    s = {k: sg[k] for k in ['X', 'M', 'type', 'split']}
    s_tr, s_va, s_te = split_idx(s['split'])
    print(s['X'].shape, {'train': len(s_tr), 'val': len(s_va), 'test': len(s_te)})
    unet, seg_res = train_unet(s, s_tr, s_va, s_te)
    json.dump({k: v for k, v in seg_res.items() if k not in ('prob', 'scores')}, open(out, 'w'), indent=2)
    plot_examples(s, s_te, seg_res['prob'], seg_res['scores'], RESULTS / 'unet_examples_v9_nocrop.png'); plt.show()
    del unet, s, sg
    gc.collect(); tf.keras.backend.clear_session()
elif out.exists():
    print(open(out).read())
""")

md("## 2. Classification data (same v8 split)")
code("""
c = np.load(PACKED / 'cls.npz', allow_pickle=True)
X, y, S, SPLIT = c['X'], c['y'], c['S'], c['split']
tr, va, te = split_idx(SPLIT)
print(X.shape, {'train': len(tr), 'val': len(va), 'test': len(te)})
""")

md("""
## 3. Ensemble members
* `effb0_v8`: the saved v8 model (no retraining)
* `effb2`: EfficientNetB2, two-head, 256 px
* `convnext_t`: ConvNeXt-Tiny, two-head, 256 px (batch size 32 to fit T4 memory)
""")
code("""
from hemorrhage.ensemble import save_member, train_member

MEMBERS = {
    'effb0_v8':   dict(load=V8_MODEL),
    'effb2':      dict(backbone='EfficientNetB2', batch_size=48),
    'convnext_t': dict(backbone='ConvNeXtTiny', batch_size=32, lr=5e-5),
}
for name, cfg in MEMBERS.items():
    path = MEMBERS_DIR / f'{name}.npz'
    if path.exists():
        print(f'{name}: already done'); continue
    if not RUN_HEAVY:
        print(f'{name}: skipped (no GPU)'); continue
    set_seed(42)
    t0 = time.time()
    if 'load' in cfg:
        model = tf.keras.models.load_model(cfg['load'], compile=False)
        info = {'source': str(cfg['load'])}
    else:
        model, hist, minutes = train_member(cfg['backbone'], X, y, S, tr, va,
                                            batch_size=cfg['batch_size'], lr=cfg.get('lr', 1e-4))
        info = {'backbone': cfg['backbone'], 'minutes': minutes, 'history': hist}
        model.save(RESULTS / f'{name}.keras')
    pv, pt = save_member(path, model, X, va, te, info)
    print(f"{name}: val acc {(pv['cls'].argmax(1) == y[va]).mean():.3f}  ({(time.time() - t0) / 60:.1f} min)")
    del model; gc.collect(); tf.keras.backend.clear_session()
""")

md("## 4. Pick the ensemble on val, score test once")
code("""
from hemorrhage.ensemble import choose_ensemble, load_members, subtype_auc

members = load_members(MEMBERS_DIR)
best, table = choose_ensemble(members, y[va])
print('val accuracy by member subset:')
for combo, acc in table:
    print(f"  {acc:.3f}  {' + '.join(combo)}")
print('chosen:', best)

p_cls = np.mean([members[n]['test_cls'] for n in best], axis=0)
p_sub = np.mean([members[n]['test_sub'] for n in best], axis=0)
pred = p_cls.argmax(1)
res = evaluate(y[te], pred, CLASSES)
auc = subtype_auc(p_sub, S[te], p_cls, y[te])
print(f"\\nTEST accuracy {res['accuracy']:.3f} | macro-F1 {res['macro_f1']:.3f}  ({' + '.join(best)})")
print('recall:', {k: round(v, 3) for k, v in res['recall'].items()})
print('per-subtype ROC AUC:', {k: round(v, 3) for k, v in auc.items()})
json.dump({'chosen': list(best), 'val_table': [[list(c), a] for c, a in table], 'test': res, 'test_auc': auc},
          open(RESULTS / 'classification_v9.json', 'w'), indent=2)
plot_confusion(y[te], pred, CLASSES, f"v9 ensemble ({' + '.join(best)}) acc={res['accuracy']:.3f}")
plt.tight_layout(); plt.savefig(RESULTS / 'confusion_v9.png', dpi=130); plt.show()
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.update({"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                    "accelerator": "GPU", "colab": {"gpuType": "T4"}})
out = Path(__file__).with_name("ML1_project_v9.ipynb")
nbf.write(nb, out)
print("wrote", out)
