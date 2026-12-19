# spherex_lofar

Forced photometry of every Legacy Surveys source in a sweep (or a sub-area of one; DR8/DR9/DR10) on
SPHEREx spectral images (DR1), built around a sparse linear PSF-fitting solver. No external target list:
associate other catalogues downstream by `src_id` (`<brickname>_<objid>`) or position. See `PLAN.md`
for design decisions and `PLAN_sweeps.md` for the sweep-scale plan.

```bash
pip install -e ".[dev]"                        # optional: conda install -c conda-forge scikit-sparse (CHOLMOD)
sxforce collections -c config/example.yaml     # find the DR1 collection name, put it in the config
sxforce prepare -c my.yaml                     # sweep -> owned/margin model catalogue, tiles
sxforce index   -c my.yaml                     # archive queries (cached)
sxforce plan    -c my.yaml                     # request count + estimated download size
sxforce fetch   -c my.yaml                     # resumable downloads
sxforce psf     -c my.yaml                     # Gaia-refined PSF per exposure (brightest <= psf_max_stars unsaturated stars)
sxforce psf     -c my.yaml --qa                # ... plus before/after PNGs in <workdir>/psf_qa (--qa-only, --qa-n 8, --force)
sxforce phot    -c my.yaml                     # forced photometry
sxforce run     -c my.yaml                     # OR, after prepare + index: streaming fetch -> PSF -> phot -> delete
                                               #   per image, then collect (bounded disk; resumable; --limit/--images)
sxforce prior2  -c my.yaml                     # two-pass (staged): pass-1 prior table; then `phot --pass 2`, `collect`
sxforce wings   -c my.yaml --n-images 200      # optional: re-measure the PSF wing table from a finished run
sxforce coverage -c my.yaml --plot           # are all 6 detectors / 102 channels indexed, fetched and measured?
sxforce collect -c my.yaml                     # spectra / spectra_binned / exposures .parquet (re-run to change thresholds)
pytest                                          # synthetic tests (no network needed)
```

Staged vs streaming: the staged stages keep every image on disk (`fetch` then `psf` then `phot`), which
suits small areas and re-runs. `run` processes one image at a time: fetch (thread pool), PSF correction
and photometry (process pool), then delete; at most `stream_max_images` images are on disk (~10 MB
each as cutouts). Its PSF retry/fill decisions use a per-detector reference (`psf_reference`, or one
built from a warm-up sample of `psf_warmup_per_detector` images per detector). A killed run resumes
with identical results.

Calibration and environment (P4):
- PSF wings (`psf_wings`, off by default): the pipeline ePSF covers only the PSF core (radius ~3.3 px);
  stacked bright-star residuals show a faint radial wing (~6% of the core light within 20 px, falling as
  ~r^-1.3). `sxforce wings` measures a per-detector table and `psf_wings: default | <csv>` adds it to the
  templates of sources whose wing reaches `psf_wing_level` x the pixel noise. On EN1 this did not reduce
  the residuals around bright stars (they are not azimuthal) and raised neighbours' chi2, so it is off;
  bright stars are handled by the avoidance flags below.
- Self-calibration (`collect`, `selfcal`): from the run's Gaia stars, a quadratic flat per detector and a
  zero point per image, applied to every row (`cal` = applied factor), plus an error floor (the stars'
  scatter beyond their errors, added in quadrature x flux). Logged in `selfcal.json`. A flat that is linear
  along the dispersion direction is degenerate with stellar SED slopes and is not constrained.
- Avoidance (`prepare`, `avoid*`): sources within r(G) of Gaia stars brighter than `avoid_star_gmax`
  (BRIGHTSTAR) or inside 2MASS XSC (IRSA TAP) / local SGA ellipses (EXTENDED) are flagged, alongside LS
  MASKBITS; the zones are written to `avoid_stars.parquet` / `avoid_galaxies.parquet`. Flags are
  informational (`AVOID_FLAGS`); `spectra_binned.parquet` carries them per source as `src_flags`.
  Pixels within `avoid_mask_frac` x r(G) of stars brighter than `avoid_mask_star_gmax` (default G < 13,
  half the flag radius) are zeroed before photometry: the stars' residuals otherwise propagate through
  the shared fit to neighbours out to ~1-2 arcmin. Sources inside the masks (and those stars) get no
  rows; on EN1 that is 1.8% of owned sources, and neighbours outside the masks then fit like isolated
  sources, so BRIGHTSTAR is a conservative environment flag.

Two-pass prior (P5, `two_pass: true`): `run` measures every image (pass 1), writes the pass-1 products
with a `_pass1` suffix and `prior_pass1.parquet` (each source's pass-1 rows, with the LS prior's pull
removed, combined per nominal channel), then refits every image (pass 2, `meas_pass2/`). In pass 2 each
source's neighbours are held near their pass-1 spectra (leaving out the image being fitted; width
`prior2_frac`, weight capped at `prior2_max_weight` x the image's own data on the source), while the
reported source keeps only the LS-SED prior (rank-1 update of the joint posterior; chi2 uses the reported
flux). Rows therefore stay single-image measurements, and blends are broken by what the other images
say about the neighbours. Images are kept between passes (`keep_sweep_cache`) or fetched again. Margin
sources get pass-1 rows from this sweep (`meas/margin/`), or from neighbouring sweeps' tables
(`prior2_tables`). On EN1: errors of blended rows (max_corr 0.5-0.8) x0.86, scatter of blended sources
x0.87, isolated sources unchanged (ratio 0.9999), about twice the photometry time.

Outputs (in `<workdir>`):
- `spectra.parquet`: one row per (owned source, image) with `info_frac >= info_frac_min`: `src_id, tile, image_id,
  wave_um, bw_um, flux_ujy, err_ujy, prior_ujy, info_frac, chi2_red, npix, blend_frac, max_corr, max_corr_id,
  valid_frac, template_total, x_det, y_det, cal, flag_bits` (bits in `products/spectra.py`; `QUALITY_FLAGS` mark rows to drop).
- `spectra_binned.parquet`: every owned source, inverse-variance weighted per nominal channel (102) from rows
  without quality flags: `src_id, channel, wave_um, flux_ujy, err_ujy, n, chi2_red, info_frac, src_flags`.
- `exposures.parquet`: one row per (image, tile) fit: image metadata, PSF correction, background (mean of
  the mesh over the ROI), solver, median chi2 (`img_bad`), sampled local/exact error ratio.
- `run_summary.json` (`run`): per run: images, CPU s/image (PSF, phot), peak disk, bytes fetched, wall time.
- `selfcal.json`: flat coefficients per detector, zero-point rms, error floor.
- `psf_reference.parquet`: per-detector PSF correction statistics (reusable via `psf_reference`).
