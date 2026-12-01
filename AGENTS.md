# AGENTS.md — guide for AI coding assistants

This file is for AI coding agents (Claude Code, Codex, Cursor, Copilot and others) that use or change
lidarmetricpy for a person. `AGENTS.md` is the file name these tools look for; humans may use it as a checklist.
AI agents can misread data or documentation: the person who runs the analysis must check the results
(see "Check before you trust a run").

## What the package does

`compute_tile` turns one airborne lidar tile (LAS/LAZ, or arrays) into a table with one row per grid cell
(usually 25 m) and 137 forest-structure metrics: the 111 outputs of lidRmetrics `metrics_set3`, 9 tree
summaries from lidR's tree tops and crowns, and 17 metrics of leafR, PyForestScan, forestr and ForestGapR.
`canopylazr_file` gives 9 more rasters (canopyLazR) on its own grid. With `Options.lidr()` the values equal those
of the original packages (lidR 4.3.3 + lidRmetrics 0.1.5 and the others; the per-cell tree and gap summaries are
defined by lidarmetricpy from lidR's trees and ForestGapR's gaps), to floating-point rounding, on every float64
backend. docs/tables/table1_metrics.md lists all 146 outputs (with their meaning). `compute_tiles` runs many
tiles in parallel worker processes; it is a generator that yields `(name, DataFrame)` in job order.
`canopylazr_file` takes the raw LAZ (elevations, not normalised heights) and uses no DTM. README.md has the
options table ("Options") and a tested recipe ("Your own data"); this file lists what agents tend to get wrong.

## Minimal correct call

```python
from lidarmetricpy import compute_tile, Options
df = compute_tile("tile.laz", x0=-62000, y1=-57750, ncol=40, nrow=30, cell=25,
                  dtm="dtm.tif",                 # ground model (DEM/DTM), NOT a surface model (DSM)
                  backend="auto", gpu_memory_gb=8, cpu_memory_gb=16,
                  options=Options.lidr())        # lidR-identical; the defaults also filter points
```

- `x0`, `y1` are the left and top edges of the grid in the coordinates of the file; `ncol × nrow` cells of
  `cell` m. Use the tile's sheet extent when there is one. Otherwise snap the LAS header extent OUTWARDS to
  whole cells: `x0 = floor(minx / cell) * cell`, `y1 = ceil(maxy / cell) * cell`,
  `ncol = ceil((maxx - x0) / cell)`, `nrow = ceil((y1 - miny) / cell)`. Never use the raw header minimum (the grid
  shifts by a fraction of a metre and values change) or the centre of the points. Adjacent snapped tiles share
  edge cells: use `Options(closed_edges=False)` and merge the shared cells afterwards.
- `dtm=None` means Z is already height above ground. `dtm` takes ONE raster: mosaic DEM tiles into a VRT
  (`gdalbuildvrt dem.vrt *.tif`).
- Results contain only cells with at least one point; `x`, `y` are cell centres. The columns depend only on the
  options: `lidarmetricpy.output_columns(options)` (140 with the defaults, 124 with `other_packages=False`,
  128 with `trees=False`).
- Canopy height: `zq95` (robust), `zmax` (sensitive to noise) or `tree_h_max`.
- To write a metric as a GeoTIFF, follow README "Your own data" (there is no helper function).

## Rules

1. **Ground model.** Give a terrain model. Open-data portals often publish DEM, DSM and DCHM grids side by
   side, sometimes with identical file names in different folders (e.g. Yamanashi: `2024/01/LP/Grid` is DSM1,
   `2024/03/LP/Grid` is the DEM). A DSM as `dtm` gives heights near zero everywhere.
2. **Options.** `Options.lidr()` reproduces lidR. The defaults (`zrange=(-1, 60)`, `spike_filter=True`) remove
   points that lidR keeps; say which one you used. `Options.lidr(zrange=(-1, 60))` equals lidR after
   `filter_poi(Z > -1 & Z < 60)`.
3. **Coordinates.** All inputs (LAZ, DTM, grid) must be in the same projected CRS, in metres. The package does
   not reproject.
4. **Memory.** Set `gpu_memory_gb` and `cpu_memory_gb` below what is free on a shared machine; results do not
   depend on them. With `compute_tiles` the budgets are totals for all workers. Scripts that use
   `compute_tiles` need an `if __name__ == "__main__":` guard (spawned workers).
5. **Precision.** Float64 backends (cupy, torch-cuda, numpy, torch-cpu) give lidR-identical values. Apple MPS
   (chosen by `backend="auto"` on a Mac) runs in float32; with the default `float32_exact=True` the lidRmetrics
   metrics are computed in float64 on the CPU and are exact (tested on CUDA float32; MPS itself is untested).
   Use `backend="numpy"` when exactness must be guaranteed.
6. **Points outside the DTM are dropped** (lidR uses the nearest pixel). Make the DTM cover the tile.
   `compute_tile` raises ValueError when the DTM does not overlap the grid at all, and warns when far fewer
   points were used than the grid holds. Do not silence these warnings: report them to the person.
7. **Do not "fix" the definitions.** Odd-looking behaviour copied from lidRmetrics is intended (e.g.
   `n_return_k` is the count of the k-th return number present; `p_intermidiate` is spelled as in lidRmetrics;
   Lskew/Lkurt are NA when all heights are equal). See README "Known differences".
8. **Classification is ignored** (as lidR's `readLAS`): noise classes 7 and 18 enter the metrics. To drop them,
   read the file with laspy, filter, and pass a dict `{x, y, z, return_number, number_of_returns, intensity}` as
   `source` (works with `dtm=`). Say so in the methods.

## Check before you trust a run

- `df.attrs["stats"]["points"]` (points used) should be close to the file's point count (header
  `point_count`) when the grid covers the file; far fewer means DTM coverage, CRS or grid problems.
- Open a few output cells and check that heights are plausible (canopy heights of tens of metres in forest,
  `zmax` not near 0 everywhere, not hundreds of metres).
- Compare ground-classified points (class 2, where available) with the DTM: `z` of those points minus the DTM
  sampled at them (rasterio `sample()`) should be about 0.
- `n_points` per cell should match the point density you expect. A grid or CRS mismatch usually gives an empty
  table (with a warning); missing or sparse cells at tile edges usually mean the DTM does not cover the tile.
- Metrics that depend on return counts (LAI, LAD, gap fractions) change with point density and sensor; check
  for survey boundaries in maps before comparing surveys.
- For lidR-identical claims, run `lidarmetricpy.validate.compare_tables` against a lidR reference on a sample
  (validation/ref_lidr.R makes one; it expects an already normalised LAZ, Z = height, and 25 m cells).

## Changing the package

- Every metric is tested against the R packages: `pytest` (tests/, ~2–3 min with a GPU, ~15 s CPU-only;
  GPU tests skip without one) and validation/compare.py on real data. A change must keep all of them equal.
- tests/make_oracle.R and validation/ref_lidr.R regenerate references (R with lidR 4.3.3, lidRmetrics 0.1.5).
- Keep results independent of memory budgets and block splits (tests/test_budgets.py, test_regressions.py).
- docs/tables/table5_reproduction_details.md and README list the R details that exact agreement depends on (rounding, `hist()` fuzz,
  `density()`, tie orders); read them before touching a metric.
