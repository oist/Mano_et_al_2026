# Neuropil coefficient stability (reviewer revision)

Does each neuron keep its cluster identity when the neuropil correction
coefficient `a` changes?

    F_corrected = F_raw - a * F_neuropil

The published analysis used `a = 0.5`; the reviewer asked whether that was a
reasonable choice.

See `HANDOFF.md` for current status, the decision log, and open questions.

Source data: `/bucket/ReiterU/OLdev/experiments/OL_paper_archive/<date>_squid_cal520/`
Results:     `/bucket/ReiterU/tomo/OL/analysis/20260905_revise_clustering_stability/`

## Design

`a` is swept over `[0.0, 0.25, 0.5, 0.75]`.  `a = 0.5` is the reference and
`a = 0` — no neuropil subtraction at all — is the worst-case bound.

QC and clustering are done **once**, at the reference.  For every other `a` the
*same* neurons are re-measured, projected through the *frozen* reference
sparse-PCA basis, and assigned to the nearest reference cluster centroid.  If
`a` does not drive the cluster structure, neurons keep their identity.

`compute_dff_v7.py` already stores `F_cell` and `F_neuropil` separately in
`DFF.hdf5`, so no movie is reprocessed — `F_a` is a linear recombination of
arrays already on disk.  Interpolation and downsampling are linear and commute
with the subtraction.

The ETA itself is **not** linear in `a`: each trial is z-scored against its own
baseline and the denominator is `sqrt(var_cell - 2a*cov + a^2*var_np)`.  So the
response table is recomputed per `a` rather than recombined afterwards.

## Two tables per recording

`response_table.hdf5` holds both:

| key | what | used by |
|---|---|---|
| `E` | the sweep. Every `a` (including 0.5) recomputed the same way from `F_cell` and `F_neuropil`, clip disabled, float32. Extra `a` index level. Internally uniform, so points along the curve are comparable to each other. | `clustering_stability.ipynb` |
| `E_ref` | the reference. Built from the stored `F` dataset exactly as the published `20250602_OGL_IGL_clustering_2` notebook built it — float64, `<= 0` already clipped before interpolation, no `a` index level. | `clustering_leiden.ipynb` |
| `QC` | per-neuron quality index and the `good` flag, from `E_ref` only | `clustering_leiden.ipynb` |
| `NP` | per `a`, the fraction of samples that *would* be non-positive | `clustering_stability.ipynb` |
| `RATIO` | per-neuron `median F_neuropil / median F_cell` | `clustering_stability.ipynb` |

Reading `E_ref` is what makes the reference clustering **reproduce** the
published result rather than approximate it.  Confirmed on `20250110_rec2`:
322 good neurons, matching the original exactly.

QC is evaluated only on `E_ref`, and the resulting `good` flag is reused
unchanged for every `a`.  The neuron set is therefore identical to the published
analysis and identity can be compared one-to-one.

## The `F <= 0` clip is disabled (`CLIP_NONPOSITIVE = False`)

`compute_dff_v7.py` sets `F[F <= 0] = NaN` to protect the division in
`dff = (F - baseline) / baseline`.  This analysis reads the corrected `F` and
z-scores it against the baseline — it never divides by the baseline — so a
negative corrected `F` is meaningful and the clip is not required.

It matters at the top of the range.  In `20250110_rec2` the median
`F_neuropil / F_cell` is **0.948**: the neuropil annulus is nearly as bright as
the soma, so the subtraction approaches zero.  With the clip on, `a = 0.75`
discards 4.7% of all samples against 0.05% at `a = 0.5`, and `a = 1.0` would
discard 38% with whole trials going all-NaN.  Disabling it puts the whole range
on equal footing; at the reference it changes ~0.05% of samples, so the
reference stays effectively identical to the published pipeline.

The fraction that *would* have been clipped is still recorded (`NP`) and plotted
pooled in `clustering_stability.ipynb`.  That curve, with the
`F_neuropil / F_cell` distribution, is the physical argument for why `a` cannot
be pushed towards 1 — independent of anything to do with clustering.

## Run order

1. `python check_paths.py` — every recording exists under `OL_paper_archive/`
   and each `DFF.hdf5` has `F`, `F_cell`, `F_neuropil`.
2. `python test_stability_funcs.py` — synthetic self-test, seconds.  Run it in
   the container; it catches basis and ordering bugs before the long jobs.
3. The 21 `OGL/ETA_*.ipynb` and `IGL/ETA_*.ipynb` — independent, can run in
   parallel.  ~45 s and ~0.15 GB each; each writes one `response_table.hdf5`.
4. `clustering_leiden.ipynb` — reference clustering from `E_ref`.  Writes
   `reference_basis.joblib` (scaler + 3 fitted SparsePCA + labels + centroids)
   and `reference_clustering.hdf5` to `.../reference/`.
5. `clustering_stability.ipynb` — projects every `a` through the frozen basis;
   agreement / ARI / AMI, confusion matrices, per-cluster retention, cluster
   waveforms, and the pooled neuropil-ratio figures.  Writes to `.../stability/`.

Steps 4 and 5 depend on all of step 3 having finished.

## Reading the results

**The `a = 0.5` row is the baseline, not 100%.**  Two things hold it below 1,
neither of them about the neuropil coefficient:

1. Nearest-centroid assignment is not the same operation as Leiden community
   detection, so neurons near a cluster boundary move even when their response
   is unchanged.
2. The reference labels come from `E_ref` while the sweep — including its own
   `a = 0.5` entry — is recomputed with the clip disabled in float32.  Each ETA
   notebook's validation cell measures that seam; on `20250110_rec2` it is
   5e-7 relative on finite samples and 0.13% of samples differing in NaN status.

The sweep is internally uniform, so points along the curve are directly
comparable to each other.  Quote every `a` relative to the `a = 0.5` row.

## Layout and files

```
OGL/ETA_<name>.ipynb   x8     per-recording response tables
IGL/ETA_<name>.ipynb   x13
clustering_leiden2.ipynb      recovers the published sparse-PCA map; reproduces the published merge exactly
clustering_stability2.ipynb   THE ANALYSIS: cluster identity across a, in the published 14-type space
archive/                      how the published parameters were identified; superseded approaches
```

Run `clustering_leiden2.ipynb` then `clustering_stability2.ipynb`.  Everything
else in `archive/` is history — see `archive/README.md`.

| file | role |
|---|---|
| `recordings.py` | the 21 recordings, `ALPHAS`, `REF_ALPHA`, `CLIP_NONPOSITIVE`, paths. **Do not reorder** — the integer `recording` index depends on it. |
| `stability_funcs.py` | feature pipeline shared by the two clustering notebooks, so they cannot drift apart. `PIPELINE` selects `"legacy"` / `"current"` / `"legacy_uniform"`. |
| `check_paths.py` | pre-flight: every input file exists and has the needed datasets. |
| `clustering_leiden2.ipynb` | recovers the published feature map by least squares from the stored `(time_, spca_)` pair, reproduces the published clustering and merge, and projects every `a` through it. |
| `clustering_stability2.ipynb` | **the deliverable.** Projects `a` = 0, 0.25, 0.75 through the recovered published feature map and reclassifies each neuron by leave-one-out kNN against the published 14 merged types. |
| `test_stability_funcs.py` | synthetic self-test of the projection pipeline. |
| `generate_eta_notebooks.py` | template for the 21 ETA notebooks; writes them into `OGL/` and `IGL/`. |
| `plot_functions.py` | copied verbatim from `20250602_OGL_IGL_clustering_2`. |
| `archive/` | parameter-identification notebooks and superseded approaches; see `archive/README.md`. |
| `HANDOFF.md` | status, decision log, open questions — read when resuming. |

## Regenerating

The 21 ETA notebooks are generated, not hand-edited:

```
python generate_eta_notebooks.py      # rewrites all 21 ETA_*.ipynb
```

`clustering_leiden2.ipynb` and `clustering_stability2.ipynb` are edited
directly.  (`archive/build_clustering_notebooks.py` generates only the two
archived clustering notebooks, and writes into the parent directory.)

**Regenerating discards any outputs in those notebooks.**  Copy a notebook aside
first if you want to keep the results of a run.

Fixed in passing: the old `database` listed `20250117_rec8` as `"20259117_rec8"`
(the paths were correct).  The database in
`notebook/20260820_revise_neuropil_subtraction/fluorescence_correlation.ipynb`
still carries the typo, so join on `rec` rather than `name` across the two.
