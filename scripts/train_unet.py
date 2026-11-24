"""Train the U-Net (EfficientNetB0 encoder) on data/packed/seg_256.npz.

    uv run python scripts/train_unet.py                          # full run (GPU recommended)
    uv run python scripts/train_unet.py --limit 200 --epochs 1   # quick smoke test on CPU

Same code path as the v7 notebook. Writes results/<name>/{metrics.json, examples.png, unet.keras}.
"""

import argparse

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=40, help="max fine-tune epochs (stage 2)")
p.add_argument("--warmup", type=int, default=3, help="frozen-encoder epochs (stage 1)")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--limit", type=int, default=None, help="use only N train/val/test images each (smoke)")
p.add_argument("--name", default="unet_effb0_256")
args = p.parse_args()

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from hemorrhage import config  # noqa: E402
from hemorrhage.packed import load_seg, split_idx  # noqa: E402
from hemorrhage.segmentation import plot_examples, train_unet  # noqa: E402
from hemorrhage.utils import save_json, set_seed  # noqa: E402

set_seed(42)
d = load_seg()
tr, va, te = split_idx(d["split"])
if args.limit:
    tr, va, te = tr[: args.limit], va[: args.limit // 4], te[: args.limit // 4]

model, res = train_unet(d, tr, va, te, epochs=args.epochs, warmup=args.warmup, batch_size=args.batch)
out = config.RESULTS_DIR / args.name
out.mkdir(parents=True, exist_ok=True)
save_json({k: v for k, v in res.items() if k not in ("prob", "scores")} | {"args": vars(args)},
          out / "metrics.json")
plot_examples(d, te, res["prob"], res["scores"], out / "examples.png")
model.save(out / "unet.keras")
print("saved ->", out)
