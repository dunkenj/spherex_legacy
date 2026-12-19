# spherex_legacy: plan

Forced photometry of Legacy Surveys (LS) sources on SPHEREx spectral images, producing a
low-resolution 0.75-5 micron spectrum per source, for every LS source in one sweep (or a sub-area of one),
any LS release, on SPHEREx **DR1** (Surveys 1+2, reprocessed). The package is survey-agnostic: no external
target list; other catalogues are associated downstream. Runs on a laptop/workstation; sweeps can run in
parallel on a cluster. Scaling plan: `PLAN_sweeps.md`.

## Decisions
- **Primary backend: sparse linear solver.** Positions and shapes are fixed, so each exposure is
  `d = A x + b + noise` with PSF-convolved unit-flux templates; solved as regularised sparse least
  squares per exposure x HEALPix tile by direct factorisation (CHOLMOD / SuperLU), owned sources
  unbounded and margin sources >= 0. Tractor is a later validation reference only.
- **Catalogue:** LS DR8 (types PSF/REX/EXP/DEV/COMP; shapeexp_*/shapedev_*; Gaia DR2 epoch 2015.5).
  DR9/DR10 supported through the same schema. ALL LS sources are modelled; those inside `owned_box`
  are measured ("owned"), margin sources (outside it, or from neighbouring sweeps) only modelled.
- **Release:** SPHEREx DR1 only (IRSA advises against mixing with QR2). Collection name is a
  config value; discover with `sxforce collections` (could not be resolved offline).
- **Archive economy:** one archive query per coarse chunk (cached); ONE cutout request per
  exposure sized to the footprint tiles it overlaps (full file if the box covers >= 50% of the
  image); ePSF table stored once per exposure; SQLite manifest; atomic writes; resumable.
- **PSF:** pipeline EPSF (nearest of 441 zones; 33x33, 5x oversampled) by default; optional per-exposure
  Gaia refinement (width scale + centroid shift fitted on isolated Gaia stars, PM-propagated to the
  exposure MJD). Per exposure only the brightest unsaturated stars are used (`psf_max_stars`, default 100;
  stars with masked core pixels are skipped), each fitted independently on a small stamp (closed-form
  flux + local background), soft-L1 loss. `sxforce psf --qa` writes before/after PNGs for `psf_qa_n`
  exposures spread in wavelength plus a scale/shift/chi2-vs-wavelength summary and
  `psf_corr_summary.csv`. Empirical stacked ePSF is a later milestone.
- **Priors:** weak LS-SED priors (g,r,z,W1-W4 interpolated to the channel wavelength) so crowded
  faint sources are regularised while bright ones are data-dominated.

## Pipeline
`prepare -> index -> plan -> fetch -> psf -> phot -> collect` (CLI `sxforce <stage> -c config.yaml`).

| Stage | Module | Output |
|---|---|---|
| prepare | catalog/ls_io, footprint/tiling | work/model.parquet, tiles.parquet |
| index | archive/index | cache/exposures.sqlite |
| plan | archive/plan | work/fetch_plan.parquet + size estimate |
| fetch | archive/fetch, cache | cache/<release>/cutouts, psf |
| psf | psf/gaia_psf | work/psf_corr/*.json |
| phot | imaging/exposure, models/render, phot/linear_backend | work/meas/*.parquet |
| collect | products/collect, catalogue, selfcal | work/catalogue.parquet (+ bins, images, exposures) |

## Channel coverage (all 102 channels)
- Spectral images are the measured product: each image gives every source one measurement at the
  wavelength of the pixel it falls on; the 102 channels (6 detectors/bands x 17) are filled by the
  several hundred images that cover a position, so ALL six detectors' images must be indexed and fetched.
- `obs_id` identifies an *exposure* and is shared by its six detector images; everything is keyed by
  `image_id` (file name) instead. `detector` comes from `energy_bandpassname` (`SPHEREx-D<n>`).
- Archive queries request `sia_maxrec` rows and abort if the cap is hit (truncation hides channels);
  `spherex_collection` may be a list (e.g. `spherex_dr1` plus a deep-field collection).
- Per-source wavelength/bandwidth come from WCS-WAVE (11x11 control points, bilinear), validated against
  the ePSF zone wavelengths (axis order auto-detected); zone CWAVE is the fallback (`wave_src` column).
- Images with `FINAST != 0` are skipped (logged in `skipped_exposures.tsv`), as in the IRSA notebook.
- `sxforce coverage [--plot]` reports images per detector at each stage and measured owned sources per nominal
  channel (nominal grid: 17 channels per band, equal in ln lambda; the true edges are in the mosaic cube's
  SPECTRAL_CHANNELS table).

## Verify against real data (known assumptions)
1. SIA2/ObsCore column names in `archive/index.py` (use `sxforce index --show-columns`).
2. FLAGS bit meanings (config `ignore_flag_bits`; currently any set bit masks the pixel).
3. Whether IMAGE retains zodiacal light (assumed yes; ZODI subtracted; plus a fitted background: a bilinear
   mesh with nodes every `bg_mesh_pix` pixels fixed to the parent image, see PLAN_sweeps.md item 22).
4. ePSF normalisation (assumed unit sum over 33x33) and that its peak is at the stamp centre.
5. LS shape-angle convention vs images (`ls_shape_flip_sign`); `shape_r` taken as major-axis half-light radius.
6. Cutout `size` units/limits; `CRPIX1A/2A` convention (per IRSA PSF tutorial: x_parent = 1 + x_cut - CRPIX1A).
7. PSF header zone keywords are wrong in current files (IRSA notice 13 Mar 2026): table columns are used.
8. Error bars marginalise over direct neighbours only (local normal matrix).

## Milestones
1. [done] Scaffold: config, LS ingest, tiling, index/plan/fetch/cache, exposure loader, renderer,
   linear solver, Gaia PSF refinement, CLI, synthetic end-to-end test.
2. [done for the EN1 sweep subset] Run `index`/`plan` on a real field; measure request counts and volumes.
3. Validate against IRSA Spectrophotometry Tool on 10-20 sources; fix assumptions 1-6.
4. Tractor reference backend for cross-validation (optional).
5. Empirical ePSF stacking; PSF vs wavelength QA.
6. S3 range-read backend; performance (template caching, vectorised priors).
7. Injection-recovery suite on real cutouts; documentation and worked example.
