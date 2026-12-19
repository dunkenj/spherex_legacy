# Plan: deblended SPHEREx photometry for all LS sources in a sweep

Status (2026-12-19): revised proposal with the decisions in section 7 folded in. P0 (Sersic
renderer fix), P1 (direct solver), P2 (sweep-only, catalogue-agnostic products) and P3 (streaming
run, per-image catalogue reads, faster rendering, plus a tiling-independent background mesh found
necessary by the P3 tiling gate) are implemented and have passed their gates; results in section 6.
P4 (self-calibration, bright-star/extended-source avoidance with pixel masking; PSF wings measured
but off by default) is implemented; results in section 6. P5 (two-pass prior) is implemented (gates in
section 6; off by default). P6 (optional) is still to do.

## 1. Goal and approach

Produce per-exposure deblended SPHEREx DR1 photometry for **all LS sources in one Legacy Surveys
sweep, or a sub-area of one**, for any LS release (DR8, DR9, DR10). The only input catalogue is the
sweep itself: no external target list, and no survey-specific (e.g. radio) logic in the package.
Cross-matching to other catalogues is a downstream join on `src_id` or position.

Approach:

1. **One sweep per run.** Each run's catalogue and outputs correspond one-to-one with a sweep file.
   Sweeps are independent jobs, so a cluster runs them in parallel; on one machine they run one
   after another. Neighbouring sweep files are read only for the margin sources.
2. **Direct sparse solver** (CHOLMOD via `scikit-sparse`, SuperLU fallback) with an active-set loop
   for the non-negativity constraints. Measured **~100x faster** than the current `lsq_linear` on a
   real EN1 fit, with the same solution.
3. **Every source in the sweep is fitted.** Per-exposure rows are written for sources whose fluxes
   are constrained mainly by data, chosen by an **`info_frac` threshold**. A channel-binned spectrum
   is written for every source.
4. **`nonneg: neighbours_only`.** Sources owned by the sweep are unconstrained (unbiased, stackable);
   margin sources from neighbouring sweeps are clamped at >= 0.
5. **Streaming image loop:** fetch, PSF refinement, fit every tile the image touches, write, delete.
   Peak disk is a few images.
6. **Next upgrade:** a two-pass prior (pass-1 spectra become the pass-2 prior), with a per-sweep
   image cache.

## 2. Measured baseline (EN1 sweep subset, M1 Pro, 1 BLAS thread per worker)

| Quantity | Value |
|---|---|
| Model (LS DR8 north) source density | ~60k / deg^2 (~0.18 sources per 6.15" pixel) |
| Images per sky position (DR1) | ~270 |
| Image cutout (1.27 deg) / ePSF table per image | 5.5 MB / 3.6 MB (ePSF = 40% of downloaded bytes) |
| One (exposure, tile) fit: unknowns / pixels | 6,778 / 20,409 (ROI = tile + 60" margin) |
| ... `lsq_linear` trf+LSMR (current) | 19.5 s: 11 trf iterations, ~96k sparse mat-vecs |
| ... normal matrix | 90k non-zeros (13 per column); built in 0.01 s |
| ... sparse LU (SuperLU, MMD ordering), unconstrained | 0.12 s |
| ... active-set NNLS using the same LU (4 solves, KKT-verified) | 0.19 s; cost 5.7e-7 *lower* than trf; fluxes agree to < 0.003 uJy |
| ... exact marginal variances, 95 sources | 0.08 s (~0.85 ms per source) |
| Template rendering, 6,777 sources | 1.5 s (now the dominant cost once the solver is fixed) |
| Image load + setup | ~0.9 s per image |
| Reporting 1 vs 1,345 sources in a tile | same fit time (19-20 s): reporting only selects output rows |

## 3. Design

### 3.1 Catalogue (sweep-only, release-agnostic)

- New stage `prepare` (replaces the target-matching version):
  - input: one sweep file plus an optional sub-area box (RA/Dec limits) within it;
  - reads the release schema through `catalog/ls_io` (DR8/DR9/DR10 column maps; DR9/DR10 `SHAPE_R/E1/E2`
    and `SERSIC` as well as DR8 `shapeexp_*`/`shapedev_*`);
  - writes `model.parquet` with an `owned` flag: True inside the sweep's own boundary (or the
    sub-area), False for margin sources.
- Ownership:
  - the sweep boundary is the sweep's RA/Dec box (sweeps tile the sky without overlap within a
    photometric system);
  - for a sub-area, the box given;
  - every owned source is reported by exactly one run.
- **Margins:** sources within `margin_arcsec` (+ stamp) of the boundary come from the neighbouring
  sweep files of the same release and system (paths derived from the sweep naming scheme, or given
  explicitly). They are modelled and never reported.
- **North/south systems** (DR8, DR9): a configurable `photsys_rule`, by default the LS convention
  (north = Dec > 32.375 and north Galactic cap). Sources not of the run's system are dropped before
  modelling, so the two systems never both model the same galaxy.
- The `targets`, `target_*_col` and `target_match_radius_arcsec` config keys, and target matching
  in `flag_targets`, are removed. `is_target` is replaced by `owned`.

### 3.2 Work units and streaming

- **Tiles:** nside-256 HEALPix tiles that contain owned sources. Each owned source belongs to one
  tile, and is reported from that tile's fit.
- **Image loop (new `sxforce run` stage, also runnable as the existing separate stages):**
  ```
  index (per sweep; cached) -> plan (one cutout per image covering image ∩ sweep tiles + margin)
  fetch thread pool  ──> bounded on-disk queue (max_images / max_gb) ──> worker processes:
        load -> PSF refine (Gaia stars in the cutout) -> render templates once per image
             -> for each sweep tile overlapping the image: solve, write rows for owned sources
             -> write meas/<image>.parquet + psf_corr/<image>.json, mark done, delete cutout + ePSF
  ```
  Peak disk is ~`2 x workers` images (~0.5 GB). Resumable through per-image `.done` markers.
- **One sweep at a time.** An image that overlaps several sweeps is fetched once per sweep (ePSF
  table included), about 2.7x on average. Accepted for the cleaner per-sweep bookkeeping and the
  independence of sweep jobs.
- **Gaia stars** for PSF refinement:
  - default `gaia_source: ls`, i.e. the Gaia columns in the sweep itself, with no network query and
    the same catalogue version as the model;
  - `archive` (Gaia DR3 query) stays an option.

### 3.3 Fit

- `fit_linear`:
  - build `N = A^T W A + P` and `r = A^T W d + P mu` (sparse), factorise with CHOLMOD
    (`sksparse.cholmod`, supernodal, AMD/METIS ordering) and solve;
  - SuperLU is the fallback when `scikit-sparse` is not importable or the factorisation reports
    non-positive-definite.
- **Non-negativity** (`nonneg: neighbours_only` default; `all` and `none` kept):
  - bounds apply only to margin sources;
  - solved with block-principal-pivoting BVLS, re-factorising only the free set; usually 1-3
    factorisations, since few margin sources are bound;
  - KKT check at exit; fall back to `lsq_linear` (recorded in `solver_status`) if it fails.
- **Errors:** a local-block approximation extended to second neighbours, checked against exact
  marginal variances (factor solves) on a random sample of sources per tile, logged as a ratio.
- **Rendering:**
  - render each source once per image, not once per tile ROI;
  - batch all point-like sources into one `map_coordinates` call;
  - cache the FFT of each ePSF zone;
  - Numba for the extended-source inner loop if still needed.

### 3.4 Outputs (per sweep)

Implemented after P5 (the per-row `spectra.parquet` / long `spectra_binned.parquet` of P2-P5 are replaced):

- `catalogue.parquet`: one row per owned source (every one, measured or not). Source columns
  (`src_id`, position, LS type, `src_flags`, `n_meas`, `n_good`); per-measurement arrays of length
  `n_meas` (image index, detector, MJD, wavelength, flux, error, prior, `info_frac`, fit diagnostics,
  `cal`, `flag_bits`, `bin`) with a `mask` array (failed, quality-flagged or `info_frac < info_frac_min`);
  missing values NaN / -1 / ""; the binned spectrum as fixed-length arrays over `bins.parquet`, with `bin_mask`.
- `bins.parquet`: the 102 SPHEREx nominal channels (IRSA SPECTRAL_CHANNELS table), disjoint per detector,
  or `bins_per_detector` coarser bins that merge contiguous channels.
- `images.parquet` (image index -> image metadata) and `exposures.parquet` (one row per (image, tile)).
- On EN1 (24,521 owned sources, 6.78 M measurements): 472 MB (old products 450 MB), collect 39 s per pass;
  124 measurements (0.002%, D5 at 4.44 um) fall outside every bin and are not binned; 4 bins per
  detector reproduce the inverse-variance combination of the 17-channel bins exactly.

## 4. Evaluation of limitations and how the plan handles them

### 4.1 Catalogue and model (scientific)

1. **North/south duplication** (DR8/DR9): handled by `photsys_rule` (3.1). DR10 south-only runs
   skip it. Gate in P3.
2. **Shredded large galaxies and bright stars.**
   - LS components of one large galaxy are degenerate in 6" pixels, and flux moves between them
     from image to image.
   - Bright-star wings extend past the 7-pixel stamp.
   - Plan: flag rows from `maskbits` (SGA/LSLGA large galaxy, BRIGHT/MEDIUM star); size stamps from
     flux as well as shape; option to merge components inside an SGA ellipse into one parameter.
3. **Optical shapes and COMP weights used at 1-5 um** (colour gradients). Matters only for galaxies
   SPHEREx resolves. Documented limitation; option to free bulge and disc amplitudes for COMP with
   r_e > ~3".
4. **NIR-bright sources missing from the sweep** (very red, optically faint). Their flux goes to
   neighbours or the background. They are visible in chi2 and residual statistics; documented.
5. **Release differences** (DR8 vs DR9/DR10 shape parameterisation, Sersic index, Gaia DR2 vs EDR3
   epochs): handled by the column maps in `ls_io`. Unit tests per release with sample rows.

### 4.2 Data volume and streaming (practical)

6. **Repeat downloads across sweeps** (decision: one sweep per run). Each pixel is downloaded about
   once per sweep (plus margin); ePSF tables ~2.7x. Accepted. The optional S3/HTTP range-read backend
   (fetch only the ePSF zones needed) reduces the ePSF share.
7. **Two-pass prior vs deleting images after use** (next upgrade, P5):
   - `keep_sweep_cache` keeps the sweep's cutouts (~50 GB for a full sweep) until pass 2 finishes;
   - if disk is short, pass 2 re-streams the images instead (2x downloads).
   - The prior for margin sources must come from somewhere:
     - pass 1 writes margin-source fluxes to a side table;
     - the pass-2 prior for a margin source uses the neighbouring sweep's pass-1 spectra if that
       sweep is done, otherwise this sweep's own pass-1 values (less complete, since only part of
       the source's ROI is fitted), otherwise the LS-SED prior.
   - Storing per-(image, tile) normal equations instead was rejected: ~150 GB per sweep, more than
     the pixels.
8. **IRSA throughput** at many sweeps: S3 backend and running next to the open-data bucket
   (optional P6). For single sweeps the cutout service with 4-8 fetch workers is sufficient.

### 4.3 Fit speed and numerics

9. **Active-set convergence.** Block principal pivoting with a KKT check and a `lsq_linear`
   fallback. The problem is strictly convex (every source has a prior with finite width), so the
   solution is unique.
10. **Normal equations square the condition number.** Safe in float64 with the prior bounding the
    smallest eigenvalue, up to max_corr ~0.9999. Residual check `||A^T W (d - A x) - P (x - mu)||`
    per tile, with sparse QR for tiles that fail.
11. **Unconstrained owned sources** (`neighbours_only`):
    - degenerate pairs can go strongly positive and negative together;
    - the prior limits this, and `max_corr` plus its neighbour id flag it;
    - fluxes are unbiased but may be negative, so downstream SED fitting must accept negative
      values.
12. **CHOLMOD dependency.**
    - `scikit-sparse` needs SuiteSparse; conda-forge has it, but cluster `pip` installs may lack
      the library;
    - it is an optional extra (`pip install sxforce[cholmod]`) with the SuperLU fallback always
      available;
    - the solver used is logged in `exposures.parquet`.
13. **Exact errors for every owned source cost more than the solve** (~0.85 ms per source). Local
    second-neighbour approximation plus sampled exact checks (3.3); exact variances for rows near
    the `info_frac` threshold if the check shows bias.
14. **Rendering after the solver fix:** an estimated 3-5x from the 3.3 changes, with Numba as a
    fallback.
15. **JAX:** not used.
    - It has no sparse direct solver on CPU, and CG faces the same conditioning that makes LSMR take
      ~4,400 iterations.
    - A dense Cholesky of 6.8k unknowns (~0.5-1 s) is slower than the sparse solve.
    - `jax.scipy.ndimage.map_coordinates` supports only order <= 1 (we use cubic), and variable
      stamp sizes force recompilation.
    - The Apple Metal backend is experimental.
    - Revisit only for an NVIDIA-GPU deployment.
16. **Memory per worker.** Each worker reads only the catalogue rows overlapping its current image
    (from `model.parquet`, read once per worker, or row groups sorted by tile). A full sweep
    catalogue is ~1.7M rows (~400 MB): with 8 workers on 16 GB, read by row group.

### 4.4 Statistical properties of the products (scientific)

17. **Confusion and the prior.** At ~5 pixels per source, faint fluxes lean on the LS-SED prior
    (linear in log lambda over grz+W1-W4, flat beyond).
    - `info_frac = 1 - var_post/var_prior` per row, and the prior mean, are stored;
    - per-exposure rows require `info_frac >= info_frac_min`;
    - the default threshold (around 0.5) is calibrated in P2 from the EN1 subset: the fraction of
      sources kept vs magnitude, and the scatter of kept rows about each source's running median;
    - the binned product keeps every source, with its mean info_frac.
18. **Error floor and correlations.** A fractional systematic term, calibrated from the
    repeatability of Gaia stars at fixed wavelength across exposures. `max_corr` and its neighbour id
    are stored.
19. **Image-level defects.** Seen in EN1: the red end (~1.0-1.1 um) of some D1/D2 images is bad for
    every source in it (median chi2_red 30-240). With unbounded targets these show up as strongly
    negative fluxes instead of being hidden at 0. P2 adds a per-(image, tile) chi2 flag in the
    `exposures` table, propagated to the rows.
20. **Variability and moving objects.** An outlier flag against each source's running median at
    collect time (asteroids appear as spikes in ~0.5% of bright-source points); rows are flagged,
    not dropped.

### 4.5 Large cutouts and full images (scientific/numerical)

21. **Spatial variation of the PSF and astrometry** across images up to 3.5 deg: a low-order
    polynomial (or per-zone-group) scale and shift fitted to the Gaia stars, with the current
    single-parameter fit as the fallback. P4 finding: within EN1 cutouts (~1/6 of a detector) the
    PSF-scale dependence of star fluxes is small (+8-10% per unit d ln scale, scale scatter ~2%);
    the position-dependent flux errors are flat-field-like (0.3-1.2% per half detector) and are
    removed by the photometric self-calibration in `collect` (products/selfcal.py). A polynomial PSF
    is still needed for full images. PSF wings beyond the ePSF stamp are real (~6% of the core light
    within 20 px) but modelling them radially did not help (section 6, P4); for full images a wider
    empirical ePSF is the better route.
22. **Background** (changed in P3): a bilinear mesh, nodes every `bg_mesh_pix` = 16 pixels (98")
    on a grid fixed to the parent image, fitted jointly with the sources in each ROI, with a weak
    smoothness prior between adjacent nodes (1e-3 of a node's data weight) for nodes without usable
    pixels. One constant per ROI (`bg_mesh_pix: 0`) is kept as an option but is biased: the
    zodi-subtracted images have background structure at ~0.1 x pixel noise on tile scales, so a
    constant made fluxes depend on the tile boundaries (47% of rows moved > 0.1 sigma under a
    shifted tiling; the shift tracked the change in the fitted constant, r = -0.97) and pushed fluxes
    low against LS z by 0.15-0.45 sigma at all magnitudes. The mesh costs +0.3% in errors.
23. **Tile-boundary dependence:** gate in P3 (shifted tilings and split sub-areas agree within
    0.1 sigma). Result with the mesh: median 0.006 sigma, 1.9% of rows > 0.1 sigma for a shifted
    tiling; 0.24% for a split sweep, confined to ~60" of the split line (margin sources there are
    held at >= 0 while owned sources are not).
24. **Output volume:** the `exposures` table normalises per-image fields; the `info_frac` cut
    bounds the row count; the binned product is ~2 GB for a full sweep.

## 5. Resource estimate for a full sweep (~29 deg^2 at Dec ~55, ~1.7M sources)

Updated after P3 from the streaming EN1 run (570 images, 6.78M (source, exposure) rows, 4 workers):
photometry 0.43 ms per (source, exposure) row including margin sources and setup; PSF refinement
0.8 s per image; fetch 5.5 MB/s from IRSA with 4 fetch threads, which kept up with 4 workers.

| Item | Estimate |
|---|---|
| Images touching the sweep (incl. margin) | ~1,700 (mostly full images, `full_download_fraction`) |
| Download (images + ePSF) | ~45 GB + ~6 GB, + ~5% for the PSF warm-up refetch (90 images) |
| Peak local disk, single pass (pass 2 with `keep_sweep_cache`) | ~12 x 70 MB = 0.85 GB for full images with the default `stream_max_images` (EN1 cutouts: 175 MB); set 2 x workers for more margin (~50 GB) |
| (source, exposure) rows | ~1.7M x ~270 = ~4.6e8 |
| CPU before P1 / after P1 / measured after P3 | ~800 h / ~70 h / ~55 h (0.43 ms per row) |
| Wall clock, 8 workers (one sweep per M1 Pro) | ~7 h, CPU-bound (download ~2.6 h at 5.5 MB/s) |
| Outputs | ~2 GB binned + per-exposure rows depending on `info_frac_min` |

`collect` streams (products/collect.py): the calibration is fitted from the calibrator stars' rows only,
the measurement files are read in batches (`collect_batch_rows`, default 1 M) and shuffled to per-tile
temporary files, and each tile's sources are finished (outlier flags, mask, binned spectra) and appended
to the catalogue in a process pool (`collect_workers`). EN1 pass 2 (6.8 M rows, 4 workers): 18 s and
0.7 GB main + 1.0 GB per worker, against 41 s and 3.2 GB for the in-memory version, with an identical
catalogue. Memory scales with the batch size and the largest tile (~0.8 M rows for a full sweep), not
with the sweep; temporary disk is about the size of the meas files.

## 6. Phases and validation gates (all on the EN1 sweep subset)

Test data: `sweep_subset_0p5deg2.fits` (LS DR8 north, RA 242.18-243.40, Dec 54.29-55.00,
30,187 sources), cached SPHEREx DR1 images and PSF corrections in `work/en1_0p5deg2`.

- **Owned area:** the box trimmed by 2 arcmin (RA 242.24-243.35, Dec 54.33-54.97).
- **Margin:** the rest of the subset.
- **Pseudo-sweeps** for the multi-sweep and boundary tests: the subset split at RA 242.80 into a
  west and an east sub-area.

| Phase | Content | Gate (EN1 sweep subset) |
|---|---|---|
| P0 ✅ | Sersic renderer fix + `template_total`. **Result** (2 tiles, 247 sources): bright DEV drop rate 0.63% -> 0.13% (remaining 3 have chi2_red 11-147: image defects); DEV fluxes -9% (old bias); template_total 0.985-0.999 | DEV/EXP drop rate in those tiles ≈ 0; old/new flux ratio matches the old template totals; template_total within 0.98-1.00 except sources with real light outside the stamp |
| P1 ✅ | CHOLMOD/SuperLU solver, BVLS `neighbours_only`, fallback, residual check, exact target errors. **Result** (real 6,778-unknown tile): errors = dense inverse to 1e-15; CHOLMOD = SuperLU to 1e-14 sigma; `nonneg=all` = old trf to 7e-5 sigma; fit 19.2 s -> 0.12 s (CHOLMOD, 160x) / 0.32 s (SuperLU, 60x); old local-error approximation = exact to 1e-4. Jacobi scaling added after the full run's CHOLMOD near-singular warnings (true cond 3e11 -> 95; target fluxes unchanged to 1e-14 sigma). **Full EN1 rerun** (563 images, 4 workers): ~30 min, previously ~7 h; after SED cuts, bright-source drop rate 0.21% -> 0.009% and spike rate 0.065% -> 0 | per tile: unconstrained fluxes equal a dense reference solve to 1e-6; BVLS satisfies KKT; ≥ 50x faster than `lsq_linear`; approx/exact error ratio in [0.95, 1.05] |
| P2 ✅ | Sweep-only `prepare` (owned/margin, release column maps, photsys rule); all owned sources reported; `info_frac`, prior mean, flags; `exposures` table; binned product; LoTSS/target code and config removed. **Result** (EN1 subset, 24,521 owned + 5,666 margin sources, 20 tiles, 570 images of which 481 contain owned sources; 4 workers, ~70 min; 13 s/image after rendering each template once per image): 6.78 M rows, 6.47 M with info_frac >= 0.5 for 24,519 sources; binned product for 24,428. Flux independent of the reported set (unit test: identical to machine precision). **info_frac_min = 0.5** kept: it retains 95-98% of rows at every z mag (14-24) and every source keeps rows; at 0.9 faint sources (z > 21) would keep only 17-27%. Scatter about the running median / err, relative to the 0.889 expected for pure noise with this estimator: 0.92 at z > 20 (errors ~8% conservative), 1.0 at z 18-19, 1.23 at z < 17 (bright-source errors too small: model error, mostly stars); rows with info_frac 0.5-0.7 scatter at 0.69 of expected (flux pulled toward the prior). Quality flags remove 14.1% of kept rows (LOW_VALID 8.7%, HIGH_CHI2 5.0%, IMG_BAD 3.1% from 250 of 6,234 (image, tile) fits; overlapping). Outlier gate measured independently of the OUTLIER flag (other quality flags only): >5 sigma drops 0.017%, spikes 0.003% (all sources); bright (median S/N >= 10) 0.11% / 0.04%, concentrated in PSF-type sources (0.16% vs 0.03-0.08% for DEV/EXP/COMP); the OUTLIER flag removes these. LoTSS-matched subset (1,403 associated downstream by position; same mapping as before) bright drop rate 0.022% (P1: 0.021%) | whole subset rerun: a source's flux is identical whether 1 or all sources are reported; `info_frac_min` calibrated (kept fraction vs z mag; scatter about running median ≈ errors); spectral outlier rate in kept rows < 0.1% |
| P3 ✅ | Streaming `run` stage with bounded cache; per-image catalogue reads; rendering speed-ups; **background mesh** (item 22). **Result**: point sources rendered as a separable cubic B-spline (two small matrix products, ePSF spline coefficients cached per zone): render 4x faster, image 8.5 s -> 5.5 s; equal to spline interpolation of the zero-continued ePSF to 1e-7 (differs from the old map_coordinates edge handling by < 3e-4 of the peak; fluxes 3e-4 sigma median). PSF retry/fill decided per image against a per-detector reference (warm-up of 15 images per detector, or `psf_reference`). Workers read only the model rows in tiles overlapping each image (model sorted by tile). **Real streaming EN1 run** (IRSA, 571 images): 18.8 min wall (staged P2: fetch + psf + ~70 min phot), 1.7 s/image wall, 5.9 CPU s/image (PSF 0.8, phot 5.1), **peak disk 175 MB** (12 images), 6.29 GB fetched, 1 archive error (the known HTTP 422 image), no files left. **Kill/resume** (60 images, killed in the warm-up and in the main loop): output identical (meas, tile fits, PSF records, products). **Split** (W/E at RA 242.80, 80 images): every owned source reported exactly once; median 4e-5 sigma, 0.24% of rows > 0.1 sigma (6.5% within 30" of the split, < 0.07% beyond 120"). **Shifted tiling** (rotated 0.2 deg in RA): with one constant background per ROI median 0.09 sigma, 47% > 0.1 sigma (failed; caused by the background, see item 22); with the mesh median 0.006 sigma, 1.9% > 0.1 sigma, p99 0.15 sigma. Full-run products vs P2: median offset from LS z at 0.9 um -0.2 -> ~0 sigma for z > 21 (-0.65 -> -0.43 sigma at z 16-19: open, possibly ePSF normalisation); quality-flagged rows 14.1% -> 11.2% (IMG_BAD 3.1% -> 0.03%, OUTLIER 1.5% -> 0.26%); >5 sigma drops/spikes before flags 0.135/0.356% -> 0.072/0.128% | peak disk < 1 GB; killed and resumed run gives identical output; the west and east pseudo-sweeps together report every owned source exactly once, with fluxes within 0.1 sigma of the unsplit run (also for a shifted tiling); measured s/image used to update section 5 |
| P4 ✅ | Spatially varying PSF correction; flux-dependent stamps for bright stars; SGA/shred flags. **As built**: photometric self-calibration in `collect` (quadratic flat per detector + zero point per image from the run's Gaia stars, G 13-18.5, S/N > 30; error floor); avoidance flags in `prepare` (BRIGHTSTAR: Gaia G < 13 within r(G) = 60" x (flux/G12)^0.3; EXTENDED: 2MASS XSC ellipses via IRSA TAP, optional SGA file) with **pixel masking** within 0.5 r(G) of G < 13 stars; per-source `src_flags` in the binned product; optional PSF wings (`sxforce wings` measures a per-detector radial table; `psf_wings`, off by default). **Result** (EN1, 570 images, 12 min, 4.9 CPU s/image, peak disk 175 MB). *Held-out stars* (self-cal fitted on half the stars, judged on the other half): per-image zero-point rms 0.92% -> 0.61%; quarter-detector spread 0.9-1.1% -> 0.25-0.56% (D4 x-gradient +1.22% -> +0.03%); a y-gradient of -0.4 to -0.6% remains in D1/D2 (largely degenerate with stellar SED slopes along the dispersion direction); error floor 1.9%. *Bright-star neighbours*: without masking, median chi2_red at 30-45" from G < 11 stars 6.7, from G 11-13 stars 1.7-2.3, fluxes biased (z up to +2 inside 30", -0.7 at 45-90"); a radial wing model left this unchanged and raised neighbours' chi2 (new HIGH_CHI2 rows +0.5%, 99.6% of them in star zones), so wings are off; with masking (G < 13) neighbours outside the masks have chi2 0.84-0.87 and |z| <= 0.15 at every distance, like isolated sources (0.88). HIGH_CHI2 2.46% -> 1.11%; 435 owned sources (1.8%) inside masks get no rows. Bright-source scatter / err (z < 16) 1.33 -> 1.04, (16-17) 1.15 -> 1.08. Flags: BRIGHTSTAR 9.8%, EXTENDED 0.6% of owned; 99% of LS BRIGHT and 94% of LS GALAXY sources carry them. LS-z offset at z 16-19 unchanged (-0.42 to -0.07 sigma; flux/prior 0.98: SED interpolation, not a calibration term) | Gaia-star flux repeatability flat across detector position; residual chi2 near bright stars reduced |
| P5 ✅ | Two-pass prior; `keep_sweep_cache` / re-stream; margin-source pass-1 table. **As built** (`two_pass`, off by default): pass-1 rows -> data-only estimates (LS prior pull removed) -> per-source kernel sums on the 102 nominal channels (`prior_pass1.parquet`); pass 2 holds each source near its pass-1 spectrum *leaving out the image being fitted* (width `prior2_frac` 5%, weight capped at 1x the image's own data on the source) and reports each target with only its LS prior (exact rank-1 update of the joint posterior; chi2 with the reported flux), so rows stay single-image measurements. Margin sources: pass-1 rows from this sweep (`meas/margin/`) or neighbouring sweeps' tables (`prior2_tables`). Uncapped, the rank-1 swap was ill-conditioned for faint rows (band-6 isolated fluxes -15%): fixed by the cap. **Result** (EN1, 570 images; pass 2 re-streamed from the mirror; 27.7 min for both passes, 5.4 CPU s/image per pass, peak disk 175 MB): row errors x0.999 / 0.967 / 0.864 / 0.699 / 0.522 for pass-1 max_corr < 0.2 / 0.2-0.5 / 0.5-0.8 / 0.8-0.95 / > 0.95; rows kept (info_frac >= 0.5) 6.33 M -> 6.41 M (blended 0.5-0.8: 95.6% -> 98.7%); DEGENERATE flags 0.12% -> 0.02%. *Blended sources* (median max_corr > 0.5): scatter about the running median x0.87 (x0.77 at z < 18), error x0.82, scatter/err 0.85 -> 0.91. *Isolated*: median per-source pass-2/pass-1 ratio 0.99994 (clean S/N > 5 rows; every band within 0.03%), scatter x0.995. Offsets from LS at 0.9 um unchanged (|change| <= 0.04 sigma; blended z 20-21 flux/prior 0.90 -> 0.97). *Bright galaxies* (48 EXP/DEV, z < 17.5): binned change rms 0.12 sigma; 3.3 um PAH bumps and the strongest band-4 features kept to 98-103%; >3 sigma channel residuals selected in pass 1 come out x0.93 in pass 2 (x0.97 selecting on pass 2: mostly regression to the mean, the remaining ~4% a reduction of channel-to-channel residuals, positive and negative alike) | pass-2 scatter about the running median reduced for blended sources (max_corr > 0.5) without biasing isolated sources (median pass-2/pass-1 ratio within 1%); emission features (e.g. 3.3 um PAH) preserved in the bright-galaxy examples |
| P6 (optional) | S3/HTTP range-read backend (ePSF zones only) | bytes per image reduced; same outputs |

## 7. Decisions (2026-12-18)

1. Per-exposure rows are chosen by an **`info_frac` threshold** (value calibrated in P2).
2. **`nonneg: neighbours_only`** is the default: owned sources unconstrained, margin sources >= 0.
3. **One sweep (or sub-area of one) per run**, even though images overlapping several sweeps are
   fetched more than once; sweeps run in parallel on cluster workers.
4. **Two-pass prior** is part of the next upgrade (P5; implemented, `two_pass`).
5. **`scikit-sparse` (CHOLMOD)** is added as a dependency, as an optional extra with a SuperLU
   fallback.
6. The package is **survey-agnostic**: input is LS sweeps of any release, or a sub-area of one.
   LoTSS and other target lists are not used by the package; association is downstream.

Still open, to settle during implementation:

- ~~`info_frac_min` value~~: 0.5 (P2 calibration). ~~Bright-star error floor~~: P4 self-calibration
  floor (1.9% on EN1); bright-source scatter / err now 1.04-1.08.
- Neighbour-sweep file discovery: derive paths from the sweep naming scheme vs list them in config.
- Whether DR10's south-only footprint needs any photsys handling beyond skipping the rule.
