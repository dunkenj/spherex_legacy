# spherex_lofar

Forced photometry of Legacy Surveys sources (default DR8) on SPHEREx spectral images (default DR1),
built around a sparse linear PSF-fitting solver. See `PLAN.md` for design decisions and open checks.

```bash
pip install -e ".[dev]"
sxforce collections -c config/example.yaml     # find the DR1 collection name, put it in the config
sxforce prepare -c my.yaml                     # LS + targets -> model/tiles
sxforce index   -c my.yaml                     # archive queries (cached)
sxforce plan    -c my.yaml                     # request count + estimated download size
sxforce fetch   -c my.yaml                     # resumable downloads
sxforce psf     -c my.yaml                     # Gaia-refined PSF per exposure (brightest <= psf_max_stars unsaturated stars)
sxforce psf     -c my.yaml --qa                # ... plus before/after PNGs in <workdir>/psf_qa (--qa-only, --qa-n 8, --force)
sxforce phot    -c my.yaml                     # forced photometry
sxforce coverage -c my.yaml --plot           # are all 6 detectors / 102 channels indexed, fetched and measured?
sxforce collect -c my.yaml                     # work/spectra.parquet (long format, one row per source x exposure)
pytest                                          # synthetic tests (no network needed)
```

Output columns: `src_id, target_row, tile, obs_id, mjd, detector, wave_um, bw_um, flux_ujy, err_ujy,
chi2_red, npix, blend_frac, max_corr, valid_frac, background_ujy, psf_mode, psf_scale, version`.
