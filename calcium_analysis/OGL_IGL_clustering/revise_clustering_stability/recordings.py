"""
Shared definitions for the neuropil-coefficient stability analysis.

The reviewer asked whether the neuropil correction coefficient `a` in

    F_corrected = F_cell - a * F_neuropil

was a reasonable choice (the published analysis used a = 0.5).  To answer this
we recompute the event-triggered response tables for a range of `a`, project
them through the *frozen* a = 0.5 sparse-PCA basis, and ask whether each
neuron keeps its cluster identity.

`compute_dff_v7.py` already stores `F_cell` and `F_neuropil` separately in
DFF.hdf5, so no movie needs to be re-processed: F_a is a linear recombination
of two arrays we already have on disk.

Both `clustering_leiden.ipynb` and `clustering_stability.ipynb` import DATABASE
from here so that the integer `recording` index means the same thing in both.
DO NOT reorder DATABASE once the response tables have been written.
"""

import os

# neuropil coefficients to sweep; REF_ALPHA is the published value
ALPHAS = [0.0, 0.25, 0.5, 0.75]
REF_ALPHA = 0.5

# `compute_dff_v7.py` sets F[F <= 0] = NaN to protect the division in
# dff = (F - baseline) / baseline.  This analysis never uses `dff`: it reads the
# corrected `F` and z-scores it against the baseline, so a negative corrected F
# is meaningful and the clip is not needed.  Keeping it would make large `a`
# unevaluable -- in 20250110_rec2 the median F_neuropil/F_cell is 0.95, so the
# clip discards 4.7% of all samples at a = 0.75 (and 38% at a = 1.0).  Disabling
# it lets the whole range be compared on equal footing; at the reference a = 0.5
# it changes only
# ~0.05% of samples, so the reference stays effectively identical to the
# published analysis.  The fraction that *would* have been clipped is recorded
# per `a` as a separate diagnostic (the `NP` table in each response table).
CLIP_NONPOSITIVE = False

SAVEROOT = "/bucket/ReiterU/tomo/OL/analysis/20260905_revise_clustering_stability"

# window / baseline parameters, identical to notebook/20250602_OGL_IGL_clustering_2
ETA_WINDOW = [-2000, 19000]
ETA_BASELINE_WINDOWS = [
    [-4000, 70000],    # session 0, vis_re[0::6]
    [-27000, 43000],   # session 1, vis_re[2::6]
    [-51000, 19000],   # session 2, vis_re[4::6]
]
ETA_SUBSAMPLING = 50

# number of time points per session in the trial-averaged trace
# = len(np.arange(-2000, 19000, 50))
N_TIME_PER_SESSION = 420
N_SESSIONS = 3

_DB = [
    # name,             region, experiment root,                                        recname, dff subdir,                                   roi zip,                                  depth csv,        template
    ("20250110_rec2",   "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250110_squid_cal520", "rec2",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250110_rec4",   "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250110_squid_cal520", "rec4",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250110_rec11",  "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250110_squid_cal520", "rec11", "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250121_rec8",   "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250121_squid_cal520", "rec8",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250212_rec5",   "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250212_squid_cal520", "rec5",  "dff_ROI_transformed_corrected_renamed/DFF.hdf5", "ROI_transformed_corrected_renamed.zip", "cell_depths.csv", "run1/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250318_rec9",   "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250318_squid_cal520", "rec9",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "run1/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250318_rec11",  "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250318_squid_cal520", "rec11", "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "run1/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250521_rec9",   "OGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250521_squid_cal520", "rec9",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "run1/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20241224_rec3",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20241224_squid_cal520", "rec3",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20241224_rec4",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20241224_squid_cal520", "rec4",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250106_rec2",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250106_squid_cal520", "rec2",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250106_rec4",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250106_squid_cal520", "rec4",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250110_rec5",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250110_squid_cal520", "rec5",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250110_rec7",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250110_squid_cal520", "rec7",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    # NOTE: the previous analysis had a typo here ("20259117_rec8"); the paths were correct.
    ("20250117_rec8",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250117_squid_cal520", "rec8",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250212_rec2",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250212_squid_cal520", "rec2",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 "cell_depths.csv", "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250520_rec5",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250520_squid_cal520", "rec5",  "dff_ROI_van/DFF.hdf5",                       "ROI_van_renamed.zip",                    None,              "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250520_rec9",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250520_squid_cal520", "rec9",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250521_rec4",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250521_squid_cal520", "rec4",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250522_rec3",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250522_squid_cal520", "rec3",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
    ("20250522_rec6",   "IGL", "/bucket/ReiterU/OLdev/experiments/OL_paper_archive/20250522_squid_cal520", "rec6",  "dff_ROI_yutaka/DFF.hdf5",                    "ROI_yutaka_renamed.zip",                 None,              "run2/mcorr_nonrigid/QC/QC_nonrigid/template.tif"),
]

DATABASE = []
for (name, region, rootdir, recname, dffsub, roi, depth, template) in _DB:
    twop = os.path.join(rootdir, "2P", recname)
    DATABASE.append({
        "name": name,
        "region": region,
        "rootdir": rootdir,
        "recname": recname,
        "dfffile": os.path.join(twop, dffsub),
        "syncfile": os.path.join(rootdir, "sync", f"{recname}.tdms"),
        "savedir": os.path.join(SAVEROOT, name),
        "resp_table": os.path.join(SAVEROOT, name, "response_table.hdf5"),
        "roifile": os.path.join(twop, roi),
        "depth_map": os.path.join(twop, depth) if depth else None,
        "template_img": os.path.join(twop, template),
    })

REF_DIR = os.path.join(SAVEROOT, "reference")
STABILITY_DIR = os.path.join(SAVEROOT, "stability")
