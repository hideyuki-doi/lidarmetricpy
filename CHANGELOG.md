# Changelog

## Unreleased (1.0.2.dev0, 2026-12-01)

No change to the metric code; values are identical to 1.0.1. Changes after a review of the repository by three
independent reviewers (new-user, robustness and AI-agent perspectives) before inviting testers:

- Wrong inputs are reported instead of giving silent empty or partial tables: `compute_tile` warns when no point
  can fall in the grid, when the grid covers less than half of the file's extent, when far fewer points were
  used than the grid holds (DTM not covering the tile, nodata, zrange), when heights look like elevations
  without `dtm`, and when heights are near zero with a DSM-like `dtm`; a DTM that does not overlap the grid
  (e.g. in degrees) raises ValueError instead of a MemoryError; `ncol`, `nrow`, `cell` and `Options` are checked
  (zrange order, laz_threads, boolean fields); a dict source without return numbers or intensity warns
- `compute_tiles(on_error="raise" | "skip" | "return")`; settings repeated in a job raise a clear ValueError
- LAS files are closed after reading (no ResourceWarning; files are no longer held open on Windows)
- `output_columns` exported from the package, `__all__`; `psutil` declared as a dependency; `examples` extra
  (matplotlib); `canopylazr` on fewer than two points raises ValueError
- README: install notes (platforms, pinning a release), Quick start from a clone, "Your own data" recipe
  (grid from the LAS header, LAZ + DEM → metrics → GeoTIFF), "Many tiles" with the `__main__` guard, an Options
  table, classification and noise classes, Feedback (issues), English references, test times, speed summary
- AGENTS.md: grid snapping rule, one DTM raster (VRT), canopy-height columns, output columns by options,
  compute_tiles as a generator, canopylazr_file input, MPS exactness consistent with the README, classification,
  what the new warnings mean, ref_lidr.R input, corrected paths and test times

## 1.0.1 (2026-11-22)

No change to the metric code; values are identical to 1.0.0. Documentation and validation files only:

- validation/: the four Kanagawa clips thinned to 2, 5 and 10 points per m² (make_thin.py, reference values of the
  R and Python packages in ref_thin/): all 137 metrics and all trees equal on every backend; single precision on
  the two full tiles; density_sensitivity.py and .csv (change of each metric when the same cells are thinned)
- docs/tables/table1_metrics.{csv,md} (docs/make_metrics_table.py): all 146 outputs, one per row, with a short
  meaning, the package and function, the definition and the points used; the same list in the README
- README, AGENTS.md and the package description describe the 146 outputs and which parts are defined by
  lidarmetricpy (the per-cell tree and gap summaries); Apple MPS marked as not yet run on Apple hardware
- plainer labels in the workflow, throughput and memory figures; 23 oracle cases in the README

## 1.0.0 (2026-11-10)

First stable release; the metric code is that of 0.4.0 (all 111 metrics_set3 outputs, float32 exact mode).

- examples/quickstart.py: out-of-the-box example on the synthetic tile of the tests (CPU, about a minute)
- CITATION.cff and .zenodo.json for the Zenodo DOI of each release
- 0.4.0 timings on an idle machine and the memory-budget figures in README / docs

## 0.4.0 (2026-11-08)

All 111 outputs of `lidRmetrics::metrics_set3` instead of 24, each equal to lidRmetrics 0.1.5 on every float64
backend (4 Kanagawa clips, 2 full tiles, 4 Shizuoka tiles: 3,568 cells; 23 single-cell oracle cases).

- **New columns** (87): the rest of metrics_basic (zmax, zmin, zmean, zvar, zsd, zskew, zkurt), all 21
  percentiles, metrics_percabove (pzabovemean, pzabove2–30), ziqr / zMADmean / zMADmedian, zpcum1–9, L1–L3 and
  Lcoefvar, lad_min and lad_sum, all 8 metrics_interval classes, all of metrics_echo, metrics_echo2
  (n_return_1–4), vn / vFRall / vFRcanopy / vzrumple, the KDE peak elevations, values and differences, and HOME.
- **Intensity** is read (LAZ `intensity`; `intensity` key for in-memory input, 1 when absent as in the oracle)
  for HOME. Memory constants grew by 4 bytes per point.
- lidRmetrics quirks reproduced: `n_return_k` is the count of the k-th smallest return number present (the
  table's factor is converted to level codes); `lad_sum` is 0 when LAD() returns no layer; `p_intermidiate`.
- Column order follows metrics_set3 (`lidarmetricpy.area.SET3_COLUMNS`), then `enl`.
- New oracle cases: six height layers (more than four KDE peaks), a gap in return numbers, HOME with tied heights
  and intensities.
- **float32 devices (Apple MPS) are now exact**: `Options(float32_exact=True)`, the default, computes the
  lidRmetrics metrics in float64 on the CPU (sums, moments, slice classes and quantile interpolation lose digits
  in float32); trees, canopy, rumple and the other packages' metrics stay on the device. All 120 columns and the
  17 other-package metrics equal lidR on the clips and the Shizuoka tiles with float32 (tested as torch-cuda32).
  `float32_exact=False` keeps the faster device path (differences up to ~1e-5, more for zpcum and HOME).
- AGENTS.md: guide for AI coding assistants.

## 0.3.2 (2026-10-29)

Fixes from the final review (of 0.3.1, commit 7d1f2d9). Both were reproduced and have regression tests.

- **DTM edges**: a point exactly on the right (x = xmax) or bottom (y = ymin) edge of the DTM takes the last
  column / row, as lidR's raster_cell_from_xy does; 0.3.1 read the pixel outside the raster and dropped the
  point. Checked against lidR 4.3.3 `normalize_height` on a 0.5 × 1 m DTM (edges, corner, inside). Points
  outside the DTM are still dropped (lidR takes the nearest pixel with a warning); see README.
- **GPU path, first transfer**: LAZ chunks decoded on the host are at most the GPU slice (`chunk_points` from
  `gpu_memory_gb`) as well as the RAM chunk, and in-memory input is sent in slices too; 0.3.1 sent each RAM-sized
  reading chunk to the GPU at once.
- `compare_tables` no longer triggers the pandas FutureWarning on `fillna`.

## 0.3.1 (2026-10-28)

Fixes from a second review (of 0.3.0, commit fe14561). Each item was reproduced and has a regression test.

- **Voxel metrics at zmin**: points at exactly z = zmin (e.g. 0.5) give voxels (round(0.5) = 1 > zmin, as in
  lidRmetrics create_voxels) even when no point lies above zmin. 0.3.0 skipped the voxel metrics and ENL for a
  block without points above zmin, so such a cell got different values alone and with a vegetated neighbour.
  Voxel metrics are now computed apart from the raw-height metrics (R: Euphotic = 100 for four points at 0.5 m).
- **DTM pixel on pixel edges**: the DTM column / row is floor((x - x_dtm) / res) on the DTM's own grid (as lidR),
  then shifted by the window's integer offset. 0.3.0 divided from the padded window origin, so a point on a
  pixel edge could take the neighbouring pixel depending on the metric grid's origin (e.g. 0.1 m DTM). Points
  outside the window are NA instead of clamped.
- **zentropy with zmin < 0**: entropy uses only z > 0, as metrics_dispersion does.
- **GPU path, RAM budget**: LAZ is decoded in chunks that follow `cpu_memory_gb` on the GPU path too; the GPU
  works on its own slices.
- **Validation**: `compare_tables` decides the required cells apart from the metric values (`occupied`, counted
  from the LAZ by `occupied_cells`); a missing cell fails even when its metrics are NA; non-numeric values raise;
  two empty tables give status "empty", not equal. Validation scripts check every reference file before
  computing and report how many datasets were verified. The reference shell scripts stop when the job list
  cannot be built or is empty.
- **Timing**: lidR scripts record the reading time; R and Python are compared over the same intervals
  (work inside the process: read + compute; whole process: start to saved files).

## 0.3.0 (2026-10-28)

Fixes from an independent review of 0.2.0 (commit bfe8725). Every item below was reproduced first and has a
regression test (tests/test_regressions.py, tests/test_oracle.py).

Results that changed
- **DTM**: the DTM window is read on the DTM's own pixel grid. 0.2.0 read a window with a fractional offset
  and could subtract the value of a neighbouring DTM pixel when the grid origin was not aligned with the DTM.
  Points where the DTM has no data (nodata, mask, outside the raster; also integer rasters without a nodata
  value) are dropped; 0.2.0 could read them as a ground height of 0.
- **rumple**: the highest point per 1 m pixel is chosen within each cell. In 0.2.0 neighbouring cells
  competed for the same pixel when the grid was not aligned with whole metres.
- **Cells kept**: every cell with at least one point after the preprocessing has a row (0.2.0 dropped cells
  without points above zmin, e.g. bare ground). New column `n_points`; `n` is NA without points above zmin,
  as in lidRmetrics. The columns depend only on the options.
- **Height range**: no fixed number of 1 m layers any more (0.2.0 assumed heights < 61–64 m; with a wider
  `zrange` a tall cell could change its neighbour's metrics or raise an error).
- **LAD**: bins follow R's `hist()` with its boundary fuzz (a height 1e-12 above a break changed lad_* in 0.2.0).
- **kde_peaks_count**: bit-exact port of R's `density()` (BinDist in point order, `dnorm`, R's FFT, `approx`),
  so ties at a flat density top are counted as in R, on every backend.
- **lidRmetrics edge rules**: invalid return numbers are left out of the echo metrics; equal heights give
  zpcum = 0; LAD needs more than two points and L-moments four; `zentropy` is NA when every point lies on an
  integer zmax; `pz_above_30` uses the shifted break of `hist(right = FALSE)` and is 0 without points.
- **Convex hull** for the knnidw fill of the canopy raster is exact (0.2.0 kept only row/column extremes, which
  can miss hull vertices). One, two or collinear points no longer raise an error.
- **Spike filter**: 1 m columns are split at the rows of cells on both processing paths (they differed for
  cell sizes that are not whole metres).
- **Sums over height layers** are computed in a fixed order, so a cell's values do not depend on the block it
  is computed in.

API
- `Options.lidr()`: the settings under which results equal lidR / lidRmetrics (no height range, no spike filter).
- Memory budgets below 8 MiB raise `ValueError`; LAZ read chunks follow `cpu_memory_gb`; crowded rows are split
  by the points of each cell, and a single cell larger than the budget is processed on its own with a warning.
- `lidarmetricpy.validate.compare_tables`: strict comparison of cell tables (outer join, unique keys, NA / ±Inf
  classes, relative tolerance).

Validation
- All comparisons use `compare_tables`: 0.2.0's scripts used an inner join (missing cells were not counted) and
  accepted a reference +Inf against any value.
- Reference scripts stop at the first error and replace committed files only after their row counts are checked.
- GPU tests run only when the device can be used.
- The R timing now also covers the lidRmetrics functions that the 24 metrics need (validation/ref_lidr_subset.R).

Known differences from lidR (documented, tested)
- Cells whose heights above zmin are all equal: R's Lmoments returns rounding noise for Lskew and Lkurt
  (NaN, ±Inf or any number); lidarmetricpy returns NA.

## 0.2.0 (2026-10-28)

First public version (as pcmetrics, renamed lidarmetricpy).
