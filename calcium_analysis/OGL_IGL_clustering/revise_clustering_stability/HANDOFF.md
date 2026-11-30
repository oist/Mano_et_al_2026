# Handoff — where this analysis stands

Last updated: 2026-09-05.  Read `README.md` first for *what* the analysis does;
this file records *where it got to*, *what was decided and why*, and *what is
still open*.

## Status

**Decision (2026-09-06): stop trying to reproduce the published clustering.**
It is not necessary for the reviewer question, which is about `a`, not about
clustering reproducibility.  The final analysis is
`clustering_stability2.ipynb`: it uses the published sparse-PCA components and
the published 14 merged cluster IDs as the reference, projects `a` = 0, 0.25 and
0.75 through the recovered published feature map, and reclassifies each neuron by
leave-one-out kNN.  `a` = 0.5 is not a result (it is the reference) but is
reported as a **control** — the kNN misassigns some boundary neurons with no
change in `a` at all, and that is the ceiling the other values must be read
against.

**Leave-one-out matters.**  The query neurons are the same neurons as the
reference, so without excluding neuron *i* from its own classification every
neuron finds itself as its nearest neighbour and the agreement is ~1 by
construction.  Verified in numpy: with self included a naive 1-NN scores 1.0000
on random labels; with LOO the same data scores 0.0725, i.e. chance.


All 21 response tables are built, and the reference clustering is complete and
on bucket.  Only the stability step remains.

| step | state |
|---|---|
| `check_paths.py` | never run |
| `test_stability_funcs.py` | never run |
| 21 ETA notebooks | **all 21 run successfully**, response tables on bucket |
| `archive/clustering_leiden.ipynb` | **complete**, results in `.../reference/` |
| `archive/inspect_old_clustering.ipynb` | sections 1-4 run; **section 5 added and not yet run** — compares the two `R` tables column by column |
| `archive/pipeline_search.ipynb` | **run — search closed**, best ARI 0.749, no exact reproduction |
| `archive/pipeline_search_preprocessing_superseded.ipynb` | the earlier preprocessing sweep, archived |
| `archive/spca_search.ipynb` | **run — decisive**: the `current` preset reproduces the published `spca_` exactly |
| `archive/clustering_leiden3.ipynb` | not yet run — identified pipeline + automatic cluster-ID correspondence |
| `clustering_leiden2.ipynb` | **run, and it works** — merged labels bit-identical to the published ones. Save cells still need running; sections 6b/6c added afterwards |
| `archive/clustering_leiden.ipynb` merge section | **awaiting a hand-written `MERGE_LUT`** — this is the next step |
| `archive/clustering_stability.ipynb` | not yet run |

`archive/clustering_leiden.ipynb` reproduces the published analysis **exactly**:

| | original | this run |
|---|---|---|
| `E` rows | 45,148,320 | 45,148,320 |
| `R` shape | (2999, 1264) | (2999, 1264) |
| good neurons | 1950 | 1950 |
| `S` shape | (1950, 30) | (1950, 30) |
| clusters | 24 | 24 |
| `reassign_cluster_ids` LUT | — | byte-identical, all 24 entries |

Cluster sizes sum to 1950, range 15–203.  The LUT match means both the Leiden
partition and the hierarchical reordering came out as published, so the `E_ref`
design did its job and the reference is a genuine reproduction, not an
approximation.

One intentional difference: `sc.tl.umap` now takes `random_state=2025`, which
the original lacked.  The UMAP layout therefore will not match the published
figure, but it is now reproducible.  Visualisation only — cluster assignments
are unaffected.

## Resolved: the `sc.pp.neighbors` hang

**Use `ophys_v2.sif`, not `ophys_v4.sif`.**  On v4, `sc.pp.neighbors` never
returned; on v2 it completes in ~40 s (nearly all numba JIT) and Leiden in 0.0 s.
The exact fault in v4 was never identified — most likely a numba/pynndescent
regression.

It was never a memory problem: at that point the data is `S`, 1950 x 30 float64
= 468 KB, and peak memory in the whole notebook is `E` at roughly 2-3 GB against
128 GB allocated.

The threading cell prints `visible CPUs: 128, affinity: 12` — a large mismatch,
which is the classic trigger for a numba thread-pool deadlock in a container.
The caps did not rescue v4 on their own, but they are harmless and worth keeping.

Mitigations in the notebook, kept for the next time this bites:

* A **threading cell at the very top** capping OMP/MKL/numba threads to 4 and
  forcing `NUMBA_THREADING_LAYER=workqueue`, set before any numeric import.  It
  also prints `os.cpu_count()` and the cpuset affinity — if those two disagree
  wildly, that is the bug.
* A **checkpoint** (`checkpoint_pre_leiden.joblib`) written straight after
  `fit_basis`, plus a commented resume cell, so the slow `R` rebuild does not
  have to be repeated on every retry.
* `sc.pp.neighbors` and `sc.tl.leiden` are now **separate cells** with timings,
  so it is unambiguous which call stalls.

The UMAP cell near the end calls `sc.pp.neighbors` again and carries the same
risk.  If v2 ever becomes unavailable, the robust fallback is to replace
`sc.pp.neighbors` with an exact `sklearn.neighbors` kNN graph (trivial at
n = 1950) fed straight into `leidenalg`, removing umap/pynndescent/numba from
the path entirely.

### Immediate next steps

1. Run the **save cells (7)** of `clustering_leiden2.ipynb` — they were not
   executed, so `published_basis.joblib`, the per-alpha scores and
   `merged_clustering.hdf5` are not on disk.  Then run the new sections 6b/6c.
2. Point `archive/clustering_stability.ipynb` at `published_basis.joblib` instead of
   `reference_basis.joblib`, and run the sweep in the published merged label
   space.
3. (superseded) Run section 5 of `archive/inspect_old_clustering.ipynb` (needs `R_old` and `R_new`
   from sections 1 and 4, so re-run from the top if the kernel is gone).  It
   compares the two `R` tables directly and says whether the divergence is in
   the inputs (`time_`), the features (`spca_`), or the clustering libraries.
   That determines whether the pipeline sweep is even the right approach.
2. Run `archive/pipeline_search.ipynb`.  Neither preset reproduces the published run
   (`current` -> 24 clusters, `legacy` -> 21, published 23), and the merge is
   not worth tuning until that is settled.  If a combination gives 23 clusters
   with a high ARI, adopt it and the original `MERGE_LUT` applies unchanged.
3. Only if the sweep fails: do the manual merge on whichever pipeline you keep,
   using the correspondence cells in `archive/clustering_leiden.ipynb` as a starting
   point, and describe the result as a new clustering rather than the published
   one.
4. Run `archive/clustering_stability.ipynb` — **in `ophys_v2.sif`**.
5. `test_stability_funcs.py` is still unrun; it is quick and would have caught
   basis/ordering bugs before now.  Worth doing before trusting the numbers.

## Decisions, and why

These took discussion; don't silently revert them.

**QC once, at `a` = 0.5, reused for every `a`.**  Changing `a` changes which
neurons pass QC, and a moving neuron set makes cluster identity impossible to
compare one-to-one.  Fixing the set at the reference keeps it identical to the
published analysis.

**Projection only, no de novo re-clustering.**  An earlier plan also refit
SparsePCA + Leiden from scratch at each `a` and compared partitions with
ARI/AMI.  That was dropped deliberately — only the frozen-basis projection is
in scope.  If a reviewer pushes on "would the clustering itself have come out
differently", that de novo variant is the thing to add back.

**`E_ref` read from the stored `F`, not recomputed.**  The reference clustering
must reproduce the published result exactly, not approximately.  Recomputing
`F_cell - 0.5*F_neuropil` gives 323 good neurons for rec2; the stored `F` gives
322, matching the original.  Hence two tables per recording.

**The sweep keeps its own recomputed `a` = 0.5 entry** even though `E_ref`
exists.  If the reference point alone came from a different convention, any
feature at 0.5 in the stability curve would be ambiguous between "the neuropil
coefficient matters" and "we changed float precision and NaN handling at exactly
that point".  The sweep is uniform; `E_ref` is exact; they serve different jobs.

**`CLIP_NONPOSITIVE = False`.**  `F[F <= 0] = NaN` exists in
`compute_dff_v7.py` to protect the division in `dff = (F - baseline) / baseline`.
This analysis never divides by the baseline — it z-scores against it — so the
clip is not required, and leaving it on would make large `a` unevaluable rather
than merely noisy.

**`sc.tl.ingest` was considered and rejected.**  It is designed to transfer
labels between *different* datasets of *different* cells, needs the reference's
`varm['PCs']`, and does not accept a custom `use_rep`.  Here the target cells
*are* the reference cells in the same row order, so the correspondence is
already known and a nearest-centroid (or kNN) assignment in the frozen basis is
simpler and easier to defend.

**The feature pipeline is switchable, and it changes the clustering.**
`stability_funcs.PIPELINE` selects between the two versions of the feature cell
that exist in the published notebook (one commented out above the other):

* `"legacy"` — no smoothing, no per-session row centering, global column
  centering only, SparsePCA `tol = 1e-5`;
* `"current"` — gaussian smoothing `sigma = 1`, per-session per-neuron mean
  subtraction, then global column centering, `tol = 1e-4`;
* `"legacy_uniform"` — as legacy but with the `uniform_filter1d(size=3)` line
  that is also commented out in that cell;
* `"current_scaler"` — as current, but row centering via
  `StandardScaler(with_std=False).fit_transform(x.T).T`, the line commented out
  inside that cell.  **This is the same operation** — StandardScaler removes
  column means and `x` is transposed — and `test_stability_funcs.py` asserts the
  two agree to 1e-12.  It exists so the equivalence can be checked rather than
  assumed; it will not explain the 23-vs-24 difference.

**Neither preset reproduces the published clustering.**  `"current"` gives 24
clusters, `"legacy"` gives 21; the published run has 23.  Under `"legacy"` the
correspondence with the published merged types is poor: agreement 0.652,
ARI 0.526, nine of 21 clusters below 0.6 purity, published type 14 not recovered
at all, and the merge ends at 13 types rather than 14.  `archive/pipeline_search.ipynb`
sweeps smoothing x row-centering x tolerance to look for a combination that does
reproduce it.
The active preset is saved into `reference_basis.joblib`, and
`archive/clustering_stability.ipynb` asserts it matches before projecting — a mismatch
would compare against centroids from a different feature space.

**`SPCA_TOL` changes the clustering.** With `SPCA_TOL = 1e-4` the reference run
reproduces the published partition exactly (cluster sizes 64, 33, 42, 178, 19,
130, ...); it is now part of the `PIPELINE` preset rather than a standalone
constant.  A different tolerance gives a materially different Leiden partition
and different cluster ids, which silently invalidates any hand-written
`MERGE_LUT`.  If the pipeline is changed, the reference clustering and the merge
LUT both have to be redone.

**Notebooks are generated, not hand-edited.**  All 21 ETA notebooks come from
`generate_eta_notebooks.py`; the two clustering notebooks from
`archive/build_clustering_notebooks.py`.  Editing a generated `.ipynb` directly will be
overwritten.  Regenerating also **discards any outputs** — that is how the rec2
test run was lost.  Copy a notebook aside before regenerating if you want to
keep its results.

## Measured facts (from the rec2 test run)

Useful sanity targets when re-running, and quotable in the rebuttal.

* `median F_neuropil / F_cell` = **0.948** (10th–90th pct 0.754–1.202);
  150 / 372 neurons have a ratio above 1.  The neuropil annulus is nearly as
  bright as the soma — this is the physical reason `a` cannot approach 1.
* Good neurons from `E_ref`: **322 / 372 (86.6%)**, matching the original
  `20250602_OGL_IGL_clustering_2` notebook exactly.
* Stored `F` vs recomputed `a` = 0.5: max relative difference **5.0e-7**
  (float32 epsilon), **0.13%** of samples differing in NaN status.
* Fraction of samples with `F_a <= 0`: 0.11% at `a` = 0, 0.17% at 0.5,
  **4.8%** at 0.75.  (At `a` = 1.0 it was 38% — that is why 1.0 was dropped
  from the grid.)
* Runtime ~45 s, output ~0.154 GB per recording.

## Open questions

**CORRECTED DIAGNOSIS (2026-09-05): `SparsePCA` is NOT the divergent step.**
`archive/spca_search.ipynb` scored candidate configurations against the published
`spca_` scores directly.  The **`current`** preset — gaussian sigma=1,
per-session row centering, alpha=3.0, tol=1e-4 — gives
`subspace_R2 = 1.0000` **and** `mean_best_r = 1.0000`: the published features are
reproduced, components matched one-to-one, not merely the same subspace.
`legacy` gives 0.9801 / 0.7895, and no other grid point comes close.  Stage 2
confirmed tol=1e-4 is optimal and that `lars` and `cd` agree there.

The earlier "features diverge" conclusion was an artifact of *which reference was
on bucket*: when `archive/inspect_old_clustering.ipynb` section 5 ran, the artifacts were
from the **legacy** run, so 5c compared legacy features (median |r| 0.824,
consistent with legacy's 0.7895 here).  I had flagged that the bucket artifacts
were legacy and then drew the conclusion anyway.  Section 5d is annotated with
the correction.

**So the divergence is in `sc.pp.neighbors` / `sc.tl.leiden`.**  The archived
preprocessing sweep corroborates this: across every sparse-PCA variant it tried,
ARI against the published partition never exceeded **0.461**, always at the
un-varied `metric="euclidean"`, `n_neighbors=5`, `resolution=1.0`.  The rewritten
`archive/pipeline_search.ipynb` sweeps exactly those three (plus `flavor` /
`n_iterations`), with the features gated by an assertion so it cannot search in
the wrong feature space.  **Result (2026-09-05): no exposed parameter reproduces the published
partition.**  With the features gated at `max |S - S_pub| = 2.2e-13`:

| setting | clusters | ARI |
|---|---|---|
| published notebook's `euclidean`, k=5, res=1.0 | 24 | 0.416 |
| best overall: `cosine`, k=5, res=0.95 | 24 | **0.749** |
| best at 23 clusters: `cosine`, k=6, res=1.0 | 23 | 0.697 |
| `leidenalg` flavor, `cosine`, k=5 | 23 | 0.676 |

Zero runs reached ARI > 0.999.  `metric="cosine"` is by far the biggest single
factor (0.42 -> 0.75); `n_neighbors`, `resolution`, `flavor` and `n_iterations`
each move it by hundredths.  `leidenalg` is the flavor that gives 23 clusters,
so the published run plausibly used `cosine` + `leidenalg` despite the saved
notebook cell saying `euclidean` + `igraph` — consistent with
`result_combined.hdf5` having come from a different execution than that
notebook's saved state.

`archive/clustering_leiden3.ipynb` runs this best-identified pipeline and then derives
the cluster-ID correspondence automatically: Hungarian optimal assignment
against the published raw 23 (giving a relabelling plus per-pair Jaccard), and
majority vote onto the published merged 14 (giving a data-derived `MERGE_LUT`
with purity flags).  Use it when a self-contained pipeline is wanted; use
`clustering_leiden2.ipynb` when the published clustering itself is wanted.

**Conclusion: the difference is inside the scanpy/leidenalg build**, not in any
exposed parameter.  Not reachable, and not needed —
`clustering_leiden2.ipynb` reproduces the published clustering *and* merge
exactly by taking the published labels directly, verified against
`result_combined_merged.hdf5`.  A final optional cell sweeps
`sc.pp.neighbors(method=..., knn=...)`, the last untried knob; if that does not
move the ARI, treat the search as closed and stop.

Historical note: this was a scanpy/leidenalg version effect rather
than a parameter,  Identical inputs, identical features, different
partition (24 vs 23 clusters, ARI 0.410).  Not tunable, and not worth chasing:
`clustering_leiden2.ipynb` takes the published labels directly and never re-runs
Leiden, and its end-to-end check passed exactly.

**Earlier finding, still valid: inputs are bit-identical.**
`archive/inspect_old_clustering.ipynb` section 5 (run 2026-09-05):

* `time_` differs by **exactly 0** across all 3,778,740 entries, same NaN
  pattern, `region` and `good` identical (1950 both).  The `E_ref` design
  reproduces the published clustering input perfectly — the 21 ETA notebooks,
  QC and trial averaging are all verified exact.
* `spca_` diverges: max abs 26.5, matched-component `|r|` 0.55–0.95, median
  0.824, only 1 of 30 above 0.95.  That is the signature of a non-convex solver
  finding a different local optimum.

ARI against the published raw partition: `current` (24 clusters) **0.410**,
`legacy` (21 clusters) **0.331** — so `legacy` is *worse*, and that hypothesis is
disfavoured.  Note section 5c compared the *legacy* features, because the
reference artifacts on bucket were from the legacy run; re-run section 5 after
settling on a pipeline.

**Careful:** `reference_basis.joblib` / `reference_clustering.hdf5` on bucket are
currently from the **legacy** run.  Whichever pipeline is chosen must be re-run
and re-copied before `archive/clustering_stability.ipynb`.

**The published feature map is recoverable — `clustering_leiden2.ipynb`.**
`SparsePCA.transform` is *linear* in X (`U = X @ V.T @ inv(V @ V.T + ridge*I)`),
so the published transform is a fixed matrix.  With `time_` bit-identical, the
stored `spca_` scores, and 1950 neurons against 420 features per session, that
matrix is recoverable exactly by least squares — no re-solving SparsePCA, and
unlike the stored scores alone it can project new values of `a`.

The notebook: identifies the published preprocessing by **cross-validated** R2
(validated on synthetic data — the right preprocessing gives held-out
R2 = 1.0000000000, a wrong one overfits to 0.95 in-sample but only 0.90 held
out, so the bar is ~1.0 not merely "high"); refits on all neurons; checks the
reconstruction against `S_pub`; runs Leiden and compares with the published
partition; applies the original `MERGE_LUT` verbatim (extracted programmatically
from `clustering_leiden_merge.ipynb`, not transcribed) and **verifies the merged
labels against `result_combined_merged.hdf5`**; then projects every `a` through
the recovered map and saves `published_basis.joblib` to
`.../reference_published_basis/`.

**It works (run 2026-09-05).**  Reconstruction R2 = 1.00000000,
`max |S_pub - S_check| = 4.6e-14`.  After applying the original `MERGE_LUT` the
merged labels are **identical to `result_combined_merged.hdf5`**: 1847 neurons,
agreement 1.0000, ARI 1.0000, 14 types with the published sizes.  This
supersedes the manual merge — the published clusters and merge are recovered,
and `W` projects the sweep.

Two caveats found afterwards:

* **The preprocessing is not identified.**  Four candidates tied at CV
  R2 = 1.000000, because smoothing is an invertible linear map that `W` simply
  absorbs.  Harmless for the reference (verified end to end) but row centering
  is rank-deficient, so tied choices can disagree on new data.  **Section 6b**
  projects every `a` under each tied preprocessing and reports whether they
  differ.  Read it before trusting the sweep.
* **The `a` = 0.5 seam**: R2 = 0.999644 but `max abs diff = 3.52` against a
  median |S| of 1.535.  **Section 6c** shows whether that is spread thinly or
  concentrated in a few neurons, and reports the nearest-centroid agreement at
  the reference alpha — the ceiling the sweep can reach.

Note the run used `metric="cosine"` in `sc.pp.neighbors` (changed from
euclidean) and 12 threads.  The Leiden re-run gave 25 clusters, ARI 0.749 vs the
published partition, so `USE_PUBLISHED_LABELS = True` was used — the reference is
the published labels themselves, not a re-derivation.

**The merge: settled, and being redone by hand.**

`archive/inspect_old_clustering.ipynb` answered this on 2026-09-05:

* The old raw run has **23** clusters, and re-deriving the merge notebook's
  reordering (`spca_` / euclidean / average) on `leiden/result_combined.hdf5`
  reproduces its printed LUT **exactly**.  So that file is definitively the one
  `MERGE_LUT` was built from — identification confirmed, not assumed.
* Both runs agree on the good set: **1950 neurons in both, zero in only one**.
* But the partitions differ substantially: **ARI = 0.41**.  Nine of the 23 old
  clusters split across several new ones, most purities below 0.7.  Old cluster
  0 scatters across new 1/3/6/17 at purity 0.41; old 3 and old 7 at 0.35.
* The old merged result has 14 clusters over 1847 good neurons.

So there is no cluster-to-cluster correspondence to recover and the old LUT
cannot be translated.  The cause is environmental — the `SparsePCA` solution
and/or the scanpy/leidenalg versions — since the data and code are the same.

**Decision (2026-09-05): redo the manual merge by eye** on the new 24 clusters.
The alternative of attaching the published 14 merged labels by
`(recording, neuron)` was considered and not taken.

`archive/clustering_leiden.ipynb` now contains the tooling for this:

* the `spca_`/euclidean/average reordering (the merge notebook's convention,
  *different* from the reference reordering earlier in the same notebook);
* a **dendrogram** on the same linkage, so the clusters the ordering considers
  similar are visible;
* `inspect_clusters([...])`, which draws a candidate group's responses and
  sparse-PCA features sorted within cluster — the view the original merge used;
* pre-merge cluster-average and clustering figures;
* a **correspondence section** that attaches the published 14-type label to
  each neuron from `result_combined_merged.hdf5` (joined on
  `(recording, neuron)`; the 103 neurons the old merge discarded become `-1`),
  prints the crosstab of our 24 clusters against the published types, and
  emits a **suggested `MERGE_LUT`** by majority vote with per-cluster purity,
  a `<-- CHECK` flag on anything below 0.6, and the agreement / ARI the
  suggestion would achieve plus which published types are recovered;
* `MERGE_LUT` as an **identity template to edit** (paste the suggestion over
  it), plus a validation cell that checks every present cluster has an entry
  and prints the resulting grouping and per-group neuron counts before anything
  is applied.

The old merge's *shape*, as a style guide only: `{5,6,7}`, `{8,9}`, `{12,13}`,
`{14,15}`, `{21,22,23}` merged, 3 and 11 discarded, 23 -> 14.

**Consequence to state plainly in any write-up:** the merged types produced here
are **not** the published ones.  The `a` sweep is unaffected — it holds
everything fixed and varies only `a`, reported relative to the `a` = 0.5
baseline.

**Not investigated:** whether the run-to-run difference comes from `SparsePCA`
or from Leiden.  A cheap test exists (run the current Leiden on the old file's
stored `spca_` scores and compare with ARI); deliberately skipped 2026-09-05.

**`FutureWarning` noise.**  `calfuncs/full_field_step.py:42` emits a pandas
concat `FutureWarning` on nearly every `get_ett2` call, which floods the ETA
notebook output.  Left alone because `calfuncs` is shared with other notebooks;
a `warnings.filterwarnings` in the ETA template would hide it locally.

## Caveats

* `/bucket` is **not mounted on the login node**, and there is no `singularity`
  binary there — the code cannot be run or path-checked from a login shell.
  Everything must go through the container via `srun`.
* Only the rec2 test run has ever exercised this code.  The 20 other ETA
  notebooks and both clustering notebooks are unexecuted; they compile and were
  audited for consistency, but that is not the same as having run.
* `recordings.py` `DATABASE` order defines the integer `recording` index and
  matches the original analysis.  **Do not reorder it** once response tables
  have been written.
