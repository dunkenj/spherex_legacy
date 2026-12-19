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

Outputs (in `<workdir>`):
- `spectra.parquet`: one row per (owned source, image) with `info_frac >= info_frac_min`: `src_id, tile, image_id,
  wave_um, bw_um, flux_ujy, err_ujy, prior_ujy, info_frac, chi2_red, npix, blend_frac, max_corr, max_corr_id,
  valid_frac, template_total, flag_bits` (bits in `products/spectra.py`; `QUALITY_FLAGS` mark rows to drop).
- `spectra_binned.parquet`: every owned source, inverse-variance weighted per nominal channel (102) from rows
  without quality flags: `src_id, channel, wave_um, flux_ujy, err_ujy, n, chi2_red, info_frac`.
- `exposures.parquet`: one row per (image, tile) fit: image metadata, PSF correction, background (mean of
  the mesh over the ROI), solver, median chi2 (`img_bad`), sampled local/exact error ratio.
- `run_summary.json` (`run`): per run: images, CPU s/image (PSF, phot), peak disk, bytes fetched, wall time.
- `psf_reference.parquet`: per-detector PSF correction statistics (reusable via `psf_reference`).
