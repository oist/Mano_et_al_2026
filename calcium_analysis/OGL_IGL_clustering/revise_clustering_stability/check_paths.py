"""
Pre-flight check: does every input file in recordings.py actually exist, and do
the DFF files contain the datasets the ETA notebooks need?

Run this on a node that can see /bucket, before launching the 21 ETA notebooks:

    python check_paths.py

The recordings were moved into .../experiments/OL_paper_archive/ partway
through this project, so a stale path is the most likely reason a batch fails.
"""

import os
import sys

import h5py

from recordings import DATABASE

REQUIRED_DATASETS = ("F", "F_cell", "F_neuropil")

n_bad = 0
for k, d in enumerate(DATABASE):
    problems = []

    for key in ("dfffile", "syncfile", "roifile"):
        if not os.path.exists(d[key]):
            problems.append(f"missing {key}: {d[key]}")

    if d["depth_map"] is not None and not os.path.exists(d["depth_map"]):
        problems.append(f"missing depth_map: {d['depth_map']}")

    shape = ""
    if os.path.exists(d["dfffile"]):
        try:
            with h5py.File(d["dfffile"], "r") as hf:
                for ds in REQUIRED_DATASETS:
                    if ds not in hf:
                        problems.append(f"DFF.hdf5 has no dataset '{ds}' (keys: {list(hf.keys())})")
                if all(ds in hf for ds in REQUIRED_DATASETS):
                    shapes = {ds: hf[ds].shape for ds in REQUIRED_DATASETS}
                    if len(set(shapes.values())) != 1:
                        problems.append(f"dataset shapes disagree: {shapes}")
                    shape = str(shapes["F_cell"])
        except OSError as e:
            problems.append(f"cannot open DFF.hdf5: {e}")

    status = "ok  " if not problems else "FAIL"
    print(f"[{status}] {k:2d} {d['name']:>16s} {d['region']}  {shape}")
    for p in problems:
        print(f"          {p}")
    n_bad += bool(problems)

print()
print(f"{len(DATABASE) - n_bad}/{len(DATABASE)} recordings ready")
sys.exit(1 if n_bad else 0)
