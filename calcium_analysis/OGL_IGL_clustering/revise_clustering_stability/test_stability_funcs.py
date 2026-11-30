"""
Self-test for the stability pipeline, on synthetic data.

Run this inside the container before launching the real analysis -- it takes
seconds and catches the things that would otherwise only show up after the
21 ETA notebooks have run:

    srun ... python test_stability_funcs.py

It checks the properties the projection test depends on:
  1. fit_basis and apply_basis agree on the data the basis was fitted to
     (i.e. SparsePCA.fit_transform == fit().transform()).  If this fails, the
     a = 0.5 self-consistency check in clustering_stability.ipynb is
     meaningless.
  2. apply_basis does not refit the scaler.
  3. preprocess is per-neuron and per-session, so it is unaffected by which
     other neurons are in the matrix.
  4. trial_mean_trace reproduces a hand-computed nanmean and drops all-NaN
     trials.
  5. assign_nearest_centroid recovers the labels it was built from.
  6. F_a = F_cell - a * F_neuropil commutes with linear interpolation, which is
     the assumption behind reusing the stored F_cell / F_neuropil.
"""

import numpy as np
import pandas as pd

from recordings import N_TIME_PER_SESSION, N_SESSIONS
import stability_funcs as sf

print(sf.describe())
print()

rng = np.random.default_rng(0)
NT = N_SESSIONS * N_TIME_PER_SESSION


def make_X(n=60):
    t = np.linspace(0, 6 * np.pi, NT)
    proto = np.vstack([np.sin(t), np.cos(t), signal_ramp(t)])
    w = rng.normal(size=(n, 3))
    return w @ proto + 0.1 * rng.normal(size=(n, NT))


def signal_ramp(t):
    return (t - t.mean()) / t.std()


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    assert ok, name


# 1 + 2 --------------------------------------------------------------------
X = make_X()
Xn = sf.preprocess(X)
scaler, spca_list, S_fit = sf.fit_basis(Xn)
S_apply = sf.apply_basis(Xn, scaler, spca_list)
d = np.abs(S_fit - S_apply).max()
check("fit_basis == apply_basis on the training data", d < 1e-8, f"max abs diff {d:.3e}")

mean_before = scaler.mean_.copy()
_ = sf.apply_basis(sf.preprocess(make_X(30)), scaler, spca_list)
check("apply_basis does not refit the scaler",
      np.array_equal(mean_before, scaler.mean_))

# 3 ------------------------------------------------------------------------
Xa = make_X(40)
p_all = sf.preprocess(Xa)
p_sub = sf.preprocess(Xa[:7])
check("preprocess is row-wise", np.allclose(p_all[:7], p_sub))

if sf.config()["row_center"]:
    for i in range(N_SESSIONS):
        sl = slice(i * N_TIME_PER_SESSION, (i + 1) * N_TIME_PER_SESSION)
        check(f"preprocess: session {i} is mean-zero per neuron",
              np.abs(p_all[:, sl].mean(axis=1)).max() < 1e-10)
else:
    check("preprocess leaves rows uncentred (row_center is off)",
          np.abs(p_all[:, :N_TIME_PER_SESSION].mean(axis=1)).max() > 0)

# the two row-centering implementations must agree exactly on finite input
_saved = sf.PIPELINE
sf.PIPELINE = "current"
_a = sf.preprocess(Xa)
sf.PIPELINE = "current_scaler"
_b = sf.preprocess(Xa)
sf.PIPELINE = _saved
check("current and current_scaler row-centering agree",
      np.allclose(_a, _b, atol=1e-12), f"max diff {np.abs(_a - _b).max():.3e}")

# every preset must round-trip through fit/apply, not just the active one
_saved = sf.PIPELINE
for _name in sf.PRESETS:
    sf.PIPELINE = _name
    _Xn = sf.preprocess(make_X(40))
    _sc, _sp, _Sf = sf.fit_basis(_Xn)
    _Sa = sf.apply_basis(_Xn, _sc, _sp)
    check(f"preset {_name!r}: fit_basis == apply_basis",
          np.abs(_Sf - _Sa).max() < 1e-8)
sf.PIPELINE = _saved
print(f"    (active pipeline restored: {sf.describe()})")

# 4 ------------------------------------------------------------------------
n_trials = 5
rows = []
truth = {}
for s in range(N_SESSIONS):
    mat = rng.normal(size=(n_trials, N_TIME_PER_SESSION))
    mat[0] = np.nan                 # a trial that must be dropped entirely
    mat[1, :10] = np.nan            # partial NaN, must be handled by nanmean
    truth[s] = mat
    for tr in range(n_trials):
        rows.append(pd.DataFrame({
            "neuron": 0, "session": s, "trial": tr,
            "time": np.arange(N_TIME_PER_SESSION), "y": mat[tr],
        }))
E = pd.concat(rows).set_index(["neuron", "session", "trial", "time"])

got = sf.trial_mean_trace(E, 0)
want = np.hstack([np.nanmean(truth[s][1:], axis=0) for s in range(N_SESSIONS)])
check("trial_mean_trace matches hand-computed nanmean",
      np.allclose(got, want, equal_nan=True), f"max diff {np.nanmax(np.abs(got - want)):.3e}")
check("trial_mean_trace returns the expected length", got.shape == (NT,))

# 5 ------------------------------------------------------------------------
labels = rng.integers(1, 6, size=S_fit.shape[0])
uniq, cent = sf.cluster_centroids(S_fit, labels)
check("cluster_centroids returns sorted labels", np.array_equal(uniq, np.arange(1, 6)))
back = sf.assign_nearest_centroid(cent, uniq, cent)
check("assign_nearest_centroid recovers centroid identity", np.array_equal(back, uniq))

# 6 ------------------------------------------------------------------------
grid = np.sort(rng.choice(1000, size=200, replace=False))
f_cell = rng.normal(size=grid.size) + 10
f_np = rng.normal(size=grid.size) + 4
a = 0.5
xq = np.arange(1000)
lhs = np.interp(xq, grid, f_cell - a * f_np)
rhs = np.interp(xq, grid, f_cell) - a * np.interp(xq, grid, f_np)
check("subtraction commutes with linear interpolation",
      np.allclose(lhs, rhs), f"max diff {np.abs(lhs - rhs).max():.3e}")

print("\nall checks passed")
