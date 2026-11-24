"""Where the data lives.

By default everything is read from ``<repo>/data``. To use a copy somewhere
else, set the ``HEMORRHAGE_DATA_DIR`` environment variable.

Expected layout (same as the original dataset download)::

    data/
      renders/<class>/<window>/ID_xxx.jpg
      Segmentations/Hemorrhage Segmentation Project/
        hemorrhage-labels.csv
        flagged.txt
        Results_*.csv
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("HEMORRHAGE_DATA_DIR", REPO_ROOT / "data")).expanduser()
RENDERS_DIR = DATA_DIR / "renders"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = REPO_ROOT / "results"


def _find_seg_dir() -> Path:
    """Folder holding hemorrhage-labels.csv / flagged.txt / Results_*.csv."""
    candidates = [
        DATA_DIR / "Segmentations" / "Hemorrhage Segmentation Project",
        DATA_DIR / "Segmentations",
        DATA_DIR,
    ]
    for c in candidates:
        if (c / "hemorrhage-labels.csv").exists():
            return c
    return candidates[0]


SEG_DIR = _find_seg_dir()
LABELS_CSV = SEG_DIR / "hemorrhage-labels.csv"
FLAGGED_TXT = SEG_DIR / "flagged.txt"
RESULTS_GLOB = str(SEG_DIR / "Results_*.csv")


def check_paths() -> None:
    """Print which expected inputs were found."""
    print(f"DATA_DIR    : {DATA_DIR}")
    print(f"renders/    : {'ok' if RENDERS_DIR.is_dir() else 'MISSING'}")
    print(f"labels csv  : {'ok' if LABELS_CSV.exists() else 'MISSING'}")
    print(f"flagged.txt : {'ok' if FLAGGED_TXT.exists() else 'missing (optional)'}")
