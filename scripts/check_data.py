"""Sanity-check the data/ folder and print what's available.

    uv run python scripts/check_data.py
"""

from hemorrhage import CLASSES, WINDOWS, config
from hemorrhage.data import (
    build_index,
    clean_master_labels,
    clean_segmentation_csvs,
    discover_windows,
    load_excluded_ids,
)

config.check_paths()

excluded = load_excluded_ids()
print(f"\nExcluded IDs (corrupt + flagged): {len(excluded)}")

if config.LABELS_CSV.exists():
    labels = clean_master_labels(excluded_ids=excluded)
    print(f"\nhemorrhage-labels.csv: {len(labels):,} slices")
    print(labels["target_class"].value_counts().to_string())

seg = clean_segmentation_csvs(excluded_ids=excluded)
print(f"\nSegmentation annotations: {len(seg):,} images ({seg['has_bleed'].sum():,} with a bleed outline)")
print(seg.groupby("annotation_type")[["has_bleed"]].agg(["sum", "count"]).to_string())
print("\nLabel source used:", seg["label_source"].value_counts().to_dict())

if config.RENDERS_DIR.is_dir():
    found = discover_windows()
    print(f"\nWindows on disk: {found}")
    missing = set(WINDOWS) - set(found)
    if missing:
        print(f"  !! expected windows not found: {missing} -- update hemorrhage.WINDOWS")
    windows = tuple(w for w in WINDOWS if w in found) or found
    index = build_index(windows=windows)
    print(f"\nImages present in all of {windows}: {len(index):,}")
    print(index["target_class"].value_counts().reindex(CLASSES).to_string())
    with_mask = index["Image"].isin(seg.loc[seg["has_bleed"], "Image"]).sum()
    print(f"\n...of which have a segmentation mask: {with_mask:,}")
else:
    print("\nrenders/ not there yet -- unzip the class zips into data/renders/")
