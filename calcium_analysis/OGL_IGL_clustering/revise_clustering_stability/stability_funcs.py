"""
Feature-extraction helpers shared by clustering_leiden.ipynb (which *fits* the
reference a = 0.5 basis) and clustering_stability.ipynb (which *applies* that
frozen basis to other values of a).

Keeping them here guarantees the two notebooks preprocess the data identically,
which is the whole point of the projection test.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from sklearn.decomposition import SparsePCA
from sklearn.preprocessing import StandardScaler

from recordings import N_TIME_PER_SESSION, N_SESSIONS

# sparse-PCA settings, identical to the published analysis
SPCA_N_COMPONENTS = 10
SPCA_ALPHA = 3.0
SPCA_RANDOM_STATE = 2025

# sklearn defaults, exposed so archive/spca_search.ipynb can sweep them and so any
# configuration it finds can be written back here verbatim
SPCA_METHOD = "lars"        # "lars" or "cd"
SPCA_MAX_ITER = 1000
SPCA_RIDGE_ALPHA = 0.01     # used by .transform(), not by the fit

# ---------------------------------------------------------------------------
# Feature pipeline variants
#
# The published clustering notebook contains two versions of the feature cell:
# one commented out above the other.  They give different clusterings, so which
# one was actually used matters.  Both are available here.
#
#   "legacy"   the commented-out cell.  No smoothing, no per-session row
#              centering -- just global column centering -- and SparsePCA
#              tol = 1e-5.
#
#   "current"  the cell that was left active.  Gaussian smoothing sigma = 1
#              along time, per-session per-neuron mean subtraction, then global
#              column centering, and SparsePCA tol = 1e-4.
#
#   "current_scaler"  as "current", but the row centering is done with
#              StandardScaler(with_std=False).fit_transform(x.T).T -- the line
#              commented out inside that cell.  NOTE: this is the same operation
#              as subtracting the row mean (StandardScaler removes *column*
#              means, and x is transposed), so it is expected to give identical
#              results.  Kept so that can be verified rather than assumed; the
#              two only differ if x contains NaN, which StandardScaler ignores
#              and np.mean propagates.
#
# Set PIPELINE, then re-run clustering_leiden.ipynb.  The choice is recorded in
# reference_basis.joblib so clustering_stability.ipynb can check it matches.
# ---------------------------------------------------------------------------

PRESETS = {
    "legacy": {
        "smoothing": None,        # no smoothing along time
        "smooth_param": None,
        "row_center": False,      # no per-session row centering
        "spca_tol": 1e-5,
    },
    "current": {
        "smoothing": "gaussian",  # ndi.gaussian_filter1d(..., sigma=1)
        "smooth_param": 1,
        "row_center": "subtract_mean",   # x - x.mean(axis=1, keepdims=True)
        "spca_tol": 1e-4,
    },
    "current_scaler": {
        "smoothing": "gaussian",
        "smooth_param": 1,
        "row_center": "standard_scaler",  # StandardScaler(with_std=False) on x.T
        "spca_tol": 1e-4,
    },
    # the third form that appears, commented out, inside the "legacy" cell
    "legacy_uniform": {
        "smoothing": "uniform",   # ndi.uniform_filter1d(..., size=3)
        "smooth_param": 3,
        "row_center": False,
        "spca_tol": 1e-5,
    },
}

PIPELINE = "legacy"


def config():
    """The active preset, as a plain dict.  Saved alongside the fitted basis."""
    if PIPELINE not in PRESETS:
        raise ValueError(f"unknown PIPELINE {PIPELINE!r}; choose from {sorted(PRESETS)}")
    return {"pipeline": PIPELINE, **PRESETS[PIPELINE],
            "spca_n_components": SPCA_N_COMPONENTS,
            "spca_alpha": SPCA_ALPHA,
            "spca_random_state": SPCA_RANDOM_STATE,
            "spca_method": SPCA_METHOD,
            "spca_max_iter": SPCA_MAX_ITER,
            "spca_ridge_alpha": SPCA_RIDGE_ALPHA}


def describe():
    """One-line summary, for printing at the top of a notebook."""
    c = config()
    sm = "none" if c["smoothing"] is None else f"{c['smoothing']}({c['smooth_param']})"
    rc = c["row_center"] or "none"
    return (f"PIPELINE={c['pipeline']}  smoothing={sm}  "
            f"row_center={rc}  spca_tol={c['spca_tol']:g}  "
            f"alpha={c['spca_alpha']}  n_components={c['spca_n_components']}  "
            f"method={c['spca_method']}  max_iter={c['spca_max_iter']}")


def trial_mean_trace(E_rec, neuron):
    """
    Trial-averaged response of one neuron, sessions concatenated along time.

    Reproduces the inner loop of the published clustering notebook: pivot each
    session to trials x time, drop trials that are entirely NaN, then take the
    nanmean across trials.
    """
    df = E_rec.xs(neuron, level="neuron")
    M = []
    for s in range(N_SESSIONS):
        mat = df.xs(s, level="session").reset_index().pivot(
            index="trial", columns="time", values="y").to_numpy()
        M.append(mat)
    M = np.hstack(M)
    M = M[~np.all(np.isnan(M), axis=1)]  # remove trials that are entirely NaN
    if M.shape[0] == 0:
        return np.full(N_SESSIONS * N_TIME_PER_SESSION, np.nan)
    return np.nanmean(M, axis=0)


def build_traces(E_rec, neurons):
    """Stack trial_mean_trace over `neurons` -> (n_neurons, n_time)."""
    return np.vstack([trial_mean_trace(E_rec, int(n)) for n in neurons])


def preprocess(X):
    """
    Smoothing + optional per-session, per-neuron mean subtraction.

    Which steps run is set by PIPELINE (see PRESETS above).  This part is
    stateless -- nothing is fitted -- so it is applied the same way to the
    reference data and to every other value of `a`.  The global column
    centering that follows is fitted, and lives in `fit_basis`.
    """
    c = config()

    if c["smoothing"] == "gaussian":
        X = ndi.gaussian_filter1d(X, sigma=c["smooth_param"], axis=1, mode='nearest')
    elif c["smoothing"] == "uniform":
        X = ndi.uniform_filter1d(X, size=c["smooth_param"], axis=1, mode='nearest')
    elif c["smoothing"] is not None:
        raise ValueError(f"unknown smoothing {c['smoothing']!r}")

    mode = c["row_center"]
    if not mode:
        return np.array(X, dtype=float, copy=True)
    if mode is True:                      # tolerate the old boolean form
        mode = "subtract_mean"

    X_norm = np.zeros_like(X)
    for i in range(N_SESSIONS):
        sl = slice(i * N_TIME_PER_SESSION, (i + 1) * N_TIME_PER_SESSION)
        x = X[:, sl]
        if mode == "subtract_mean":
            X_norm[:, sl] = x - np.mean(x, axis=1, keepdims=True)
        elif mode == "standard_scaler":
            # StandardScaler removes COLUMN means; x is transposed so the
            # columns are neurons -> identical to subtract_mean for finite x
            X_norm[:, sl] = StandardScaler(with_std=False).fit_transform(x.T).T
        else:
            raise ValueError(f"unknown row_center {mode!r}")
    return X_norm


def fit_basis(X_norm):
    """
    Fit the reference basis: one global column-centering scaler plus one
    SparsePCA per session.

    Returns (scaler, spca_list, S) where S is the (n_neurons, 30) score matrix.
    """
    scaler = StandardScaler(with_std=False)
    X_centered = scaler.fit_transform(X_norm)

    spca_list, S = [], []
    for i in range(N_SESSIONS):
        sl = slice(i * N_TIME_PER_SESSION, (i + 1) * N_TIME_PER_SESSION)
        spca = SparsePCA(n_components=SPCA_N_COMPONENTS, random_state=SPCA_RANDOM_STATE,
                         alpha=SPCA_ALPHA, tol=config()["spca_tol"],
                         method=SPCA_METHOD, max_iter=SPCA_MAX_ITER,
                         ridge_alpha=SPCA_RIDGE_ALPHA)
        S.append(spca.fit_transform(X_centered[:, sl]))
        spca_list.append(spca)
    return scaler, spca_list, np.hstack(S)


def apply_basis(X_norm, scaler, spca_list):
    """
    Project new data through an already-fitted basis.

    Note `SparsePCA.transform` solves a ridge regression onto the components
    rather than a plain dot product, so the fitted estimator is required --
    the component matrix alone is not enough.  The scaler is *not* refitted;
    the reference column means are subtracted.
    """
    X_centered = scaler.transform(X_norm)
    S = []
    for i, spca in enumerate(spca_list):
        sl = slice(i * N_TIME_PER_SESSION, (i + 1) * N_TIME_PER_SESSION)
        S.append(spca.transform(X_centered[:, sl]))
    return np.hstack(S)


def cluster_centroids(S, labels):
    """Mean position of each cluster in sparse-PCA space, ordered by label."""
    uniq = np.array(sorted(np.unique(labels)))
    return uniq, np.vstack([S[labels == c].mean(axis=0) for c in uniq])


def assign_nearest_centroid(S, uniq, centroids):
    """Label each row of S by the nearest reference centroid (Euclidean)."""
    d = np.linalg.norm(S[:, None, :] - centroids[None, :, :], axis=2)
    return uniq[np.argmin(d, axis=1)]
