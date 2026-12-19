# spherex_legacy

Forced photometry of every Legacy Surveys source in a sweep (or a sub-area of one; DR8-DR11) on
SPHEREx spectral images (DR1), built around a sparse linear PSF-fitting solver. No external target list:
associate other catalogues downstream by `src_id` (`<brickname>_<objid>`) or position.

**User manual: [`docs/manual/sxforce_manual.pdf`](docs/manual/sxforce_manual.pdf)** (installation, pipeline,
fitting method and assumptions, calibration, output schema, every configuration option). Design notes
and validation history: `PLAN.md` and `PLAN_sweeps.md`.

```bash
pip install -e ".[dev]"                        # optional: conda install -c conda-forge scikit-sparse (CHOLMOD)
sxforce collections -c config/example.yaml     # find the DR1 collection name, put it in the config
sxforce ls-files -c my.yaml --download         # optional: LS bricks/sweeps covering ls_targets / ls_cone / owned_box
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
sxforce collect -c my.yaml                     # catalogue / bins / images / exposures .parquet (re-run to change thresholds or bins)
pytest                                          # synthetic tests (no network needed)
```

Input from targets instead of files: leave `model_catalog` empty and set `ls_targets` (a table of
RA/Dec), `ls_cone` or `owned_box`. `sxforce ls-files` (or `prepare` with `ls_download: true`) finds
the DR8-DR11 Tractor bricks or sweeps that cover the fit tiles the targets touch, downloads them from
the NERSC portal (checked against the published SHA-256) and records them in `<workdir>/ls_files.json`.
It also runs without a configuration, e.g.
`sxforce-ls-files --release dr10 --targets t.csv --radius 30 --list` (add `--download --dest DIR`).

Development: `pip install -e ".[dev]"` adds pytest and ruff. The code follows PEP 8 with a 99-character
line limit and PEP 257 docstrings for public modules, classes and functions, checked by
`ruff check src tests` and `ruff format --check src tests` (settings in `pyproject.toml`). The manual is
built with `make -C docs/manual` (LaTeX); its option, flag, detector and column tables are generated from
the code by `docs/make_tables.py`, so re-run it after changing `config.py`, where each option's comment
is its documentation. The figures in `docs/manual/figures/` are not rebuilt by `make`: they need a finished
run and its image cache. Regenerate them with
`python docs/make_figures.py -c <run config> --image-cache <cache dir> [--only psf templates region spectrum]`
(they were made from the EN1 0.5 deg² test run).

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
  informational (`AVOID_FLAGS`); `catalogue.parquet` carries them per source as `src_flags`.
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
- `catalogue.parquet`: **one row per owned source** (all of them, measured or not; `products/catalogue.py`):
  - source columns: `src_id, brickname, objid, ra, dec, ls_type, is_gaia, gaia_g, maskbits, tile, src_flags`
    (AVOID_FLAGS bits), `n_meas`, `n_good`;
  - measurement arrays, length `n_meas` (wavelength order): `image_idx` (row of `images.parquet`), `detector,
    mjd, wave_um, bw_um, flux_ujy, err_ujy, prior_ujy, info_frac, chi2_red, npix, blend_frac, max_corr,
    max_corr_id, valid_frac, template_total, x_det, y_det, cal, flag_bits, bin` and `mask`;
  - `mask` is True for a measurement not to use: failed (non-finite flux or error; FLAG_FAILED, values NaN),
    any quality flag, or prior-dominated (`info_frac < info_frac_min`); `flag_bits` says which
    (bits in `products/spectra.py`). Missing values are NaN (floats), -1 (integers), "" (strings);
  - binned spectrum, fixed-length arrays (one value per bin of `bins.parquet`): `bin_wave_um, bin_flux_ujy,
    bin_err_ujy, bin_n, bin_chi2_red, bin_info_frac, bin_mask` (inverse-variance weighted over measurements
    without quality flags, prior-dominated ones included; empty bins NaN / 0 with `bin_mask` True).
  The bin table, flag bits, mask rule and units are also in the file's schema metadata (`catalogue.metadata`).
  `catalogue.explode(path)` / `catalogue.binned(path)` give long tables. Read with `pd.read_parquet` (array
  cells become numpy arrays) or `pyarrow.parquet.read_table`.
- `bins.parquet`: the binned-spectrum wavelength bins. The default is the 102 SPHEREx nominal channels
  (`products/data/spherex_channels.csv`, the SPECTRAL_CHANNELS table of the IRSA SPHEREx mosaic-cube tutorial;
  detector ranges as in the IRSA Data Overview notebook), with edges made disjoint per detector (midpoints
  between channel centres); a measurement is binned by its detector and wavelength. `bins_per_detector`
  (one value, or six) merges contiguous nominal channels into fewer bins (e.g. 4: 5+4+4+4 channels), so a
  coarse bin is exactly the union of its channels.
- `images.parquet`: one row per image: `image_idx, image_id, obs_id, mjd, detector, version`.

`collect` streams in bounded memory (products/collect.py): batches of `collect_batch_rows` measurements
are shuffled into per-tile temporary files (removed afterwards; about the size of `meas/`), then each tile
is finished in a process pool of `collect_workers` (0 = `workers`). Memory is about one batch, or one tile
per worker (EN1: 0.7 GB + 1.0 GB per worker); lower either setting if memory is short.
- `exposures.parquet`: one row per (image, tile) fit: image metadata, PSF correction, background (mean of
  the mesh over the ROI), solver, median chi2 (`img_bad`), sampled local/exact error ratio.
- `run_summary.json` (`run`): per run: images, CPU s/image (PSF, phot), peak disk, bytes fetched, wall time.
- `selfcal.json`: flat coefficients per detector, zero-point rms, error floor.
- With `two_pass`, pass 1's products carry a `_pass1` suffix (`catalogue_pass1.parquet`, ...).
- `psf_reference.parquet`: per-detector PSF correction statistics (reusable via `psf_reference`).
