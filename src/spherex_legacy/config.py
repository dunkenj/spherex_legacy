"""Configuration (YAML -> dataclass)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    """Run configuration; every field can be set in the YAML file.

    See ``config/example.yaml`` and the user manual for the meaning of each option.
    """

    # ==== Run ====
    # Working directory: the cache, measurement files and products are written here.
    workdir: str = "work"
    # Number of processes for the PSF and photometry stages (and the default for collect).
    workers: int = 4

    # ==== Source catalogue ====
    # Legacy Surveys sweep / Tractor files (glob patterns). Every source in them, inside
    # owned_box if given, is measured ("owned").
    model_catalog: list[str] = field(default_factory=list)
    # Legacy Surveys release of the input files: dr8 | dr9 | dr10 | dr11 (see catalog/ls_io.py).
    ls_release: str = "dr8"
    # [ra_min, ra_max, dec_min, dec_max] in deg: only sources inside are owned; the others are
    # modelled but not reported. None = the whole model_catalog.
    owned_box: list | None = None
    # Neighbouring sweep files: their sources near the edge are modelled, never reported.
    margin_catalogs: list[str] = field(default_factory=list)
    # none | north | south: keep a single LS photometric system (DR8/DR9 overlap region).
    photsys: str = "none"

    # ==== Legacy Surveys input files (sxforce ls-files; used when model_catalog is empty) ====
    # Targets: a table (CSV, FITS, Parquet, ...) of RA/Dec in deg, optional radius_arcsec column;
    # the LS bricks or sweeps covering them are found (and downloaded) for `prepare`.
    ls_targets: str | None = None
    # Or one cone [ra, dec, radius_deg]. With neither, owned_box is the target area.
    ls_cone: list | None = None
    # Radius (arcsec) of targets without a radius column.
    ls_target_radius_arcsec: float = 0.0
    # tiles: measure every source in the fit tiles touched by a target (same cost) | targets:
    # only sources within a target's radius.
    ls_owned: str = "tiles"
    # bricks (Tractor catalogues) | sweeps | auto (fewer bytes to download).
    ls_files: str = "auto"
    # north | south | auto (by position; both near the boundary). DR10 has south only.
    ls_region: str = "auto"
    # The legacysurvey tree: the NERSC portal URL, or a local copy (read in place).
    ls_root: str = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey"
    # Download folder (same layout as ls_root). None = <workdir>/legacysurvey.
    ls_download_dir: str | None = None
    # Download missing files in `prepare` (otherwise run `sxforce ls-files --download` first).
    ls_download: bool = False
    # Sweep directory version; None = 8.0, 9.0, 10.1 or 11.0 for DR8-DR11.
    ls_sweep_version: str | None = None

    # ==== SPHEREx archive ====
    # SPHEREx data release label (used for the cache layout).
    spherex_release: str = "dr1"
    # IRSA collection name, or a list of names (e.g. [spherex_dr1, <deep-field collection>]);
    # `sxforce collections` lists them.
    spherex_collection: str | list | None = None
    # Row cap requested per SIA query (the server default may truncate results).
    sia_maxrec: int = 200000
    # Skip images whose fine astrometry failed (FINAST != 0), as the IRSA spectrophotometry
    # notebook does.
    skip_bad_astrometry: bool = True
    # IRSA TAP endpoint (Gaia and 2MASS XSC queries).
    tap_url: str = "https://irsa.ipac.caltech.edu/TAP"
    # Minimum SPHEREx pipeline version; for each image the newest version is used.
    min_version: str = "7.0"
    # HEALPix nside of the sky chunks used for archive queries (each chunk is cached).
    index_chunk_nside: int = 32

    # ==== Fetch and cache ====
    # irsa_cutout (one cutout per image covering its tiles) | full (whole files) | mirror (copy
    # from another sxforce cache) | s3 (planned).
    fetch_backend: str = "irsa_cutout"
    # Fetch the whole file when a cutout would cover at least this fraction of the image.
    full_download_fraction: float = 0.5
    # Parallel download threads.
    fetch_workers: int = 4
    # Pause (s) between requests per thread.
    fetch_pause_s: float = 0.2
    # Move the ePSF extension of each image to its own cache file (the cutout is then smaller).
    strip_epsf_from_cutouts: bool = True
    # fetch_backend mirror: the cache root (<work>/cache) of another run to copy images from.
    mirror_dir: str | None = None
    # Streaming `run`: at most this many images on disk; 0 = 2 x workers + fetch_workers.
    stream_max_images: int = 0
    # Keep images after they are measured (default: `run` deletes them).
    keep_cache: bool = False

    # ==== Two-pass prior ====
    # Refit every image with each neighbour's prior taken from its pass-1 spectrum (leaving out
    # the image being fitted); the reported source keeps the LS-SED prior.
    two_pass: bool = False
    # two_pass: keep the images between passes (otherwise pass 2 fetches them again).
    keep_sweep_cache: bool = True
    # Width (sigma, in nominal-channel widths in ln wavelength) of the Gaussian kernel that
    # combines a source's pass-1 measurements per channel.
    prior2_kernel: float = 0.5
    # Fractional width added in quadrature to a pass-1 prior (SED shape within the kernel,
    # calibration).
    prior2_frac: float = 0.05
    # A pass-1 prior weighs at most this x the source's own data precision in the image.
    prior2_max_weight: float = 1.0
    # Other sweeps' prior_pass1.parquet files, used for this run's margin sources.
    prior2_tables: list[str] = field(default_factory=list)

    # ==== Tiling ====
    # HEALPix nside of the fit tiles (256: ~0.23 deg); each (image, tile) is one linear fit.
    tile_nside: int = 256
    # Rotate the tiling in RA by this many degrees (moves every tile boundary; for tests).
    tile_ra_offset_deg: float = 0.0
    # Margin (arcsec) around a tile included in its fit region.
    margin_arcsec: float = 60.0

    # ==== Images ====
    # Subtract the pipeline's zodiacal-light model from the image.
    subtract_zodi: bool = True
    # FLAGS bits to ignore; any other set bit masks the pixel (imaging/exposure.py).
    ignore_flag_bits: list[int] = field(default_factory=list)
    # Source of each measurement's wavelength: wave_table (WCS-WAVE at the source position,
    # validated against the ePSF zones) | zone (central wavelength of the nearest ePSF zone).
    wavelength_source: str = "wave_table"

    # ==== PSF ====
    # gaia_refined (per-image width scale and shift fitted to Gaia stars) | pipeline (ePSF as is).
    psf_mode: str = "gaia_refined"
    # Gaia stars for the PSF fit: archive (Gaia DR3 via TAP, cached) | ls (the LS catalogue's).
    gaia_source: str = "archive"
    # Gaia G range of PSF stars.
    gaia_gmag_range: list[float] = field(default_factory=lambda: [12.0, 17.5])
    # PSF stars have no other catalogue source within this radius (arcsec).
    gaia_isolation_arcsec: float = 30.0
    # PSF stars have Gaia RUWE below this.
    gaia_ruwe_max: float = 1.4
    # Images with fewer PSF stars get the band-average correction (psf_fill_too_few).
    psf_min_stars: int = 8
    # Use only the brightest unsaturated stars per image (<= 0: no limit).
    psf_max_stars: int = 100
    # Star stamp half-size (pixels) for the PSF fit.
    psf_stamp_halfsize_pix: int = 5
    # Number of images (spread in wavelength) in the PSF QA figures.
    psf_qa_n: int = 6
    # Poor-fit retry: a failed optimisation is refitted from the average correction of the
    # other images in its band; if still poor, the lowest-chi2 of the refit, that average and
    # the pipeline ePSF is used.
    psf_retry: bool = True
    # Poor if chi2_after > (1 + tol) x chi2_before.
    psf_retry_chi2_tol: float = 0.05
    # Poor if |ln scale - band median| > nsigma x the band's robust sigma ...
    psf_retry_nsigma: float = 8.0
    # ... and > this (floor; ~10% in scale).
    psf_retry_min_dlnscale: float = 0.1
    # Poor if the fitted centroid shift exceeds this (pixels).
    psf_retry_max_shift_pix: float = 0.25
    # Images with fewer than psf_min_stars stars get the band-average correction.
    psf_fill_too_few: bool = True
    # Streaming `run`: per-detector reference for the retry/fill decisions, from this file (e.g.
    # another run's psf_reference.parquet), or else built from a warm-up sample.
    psf_reference: str | None = None
    # Warm-up sample size per detector when no psf_reference is given.
    psf_warmup_per_detector: int = 15
    # PSF wings beyond the ePSF stamp: false | default (packaged EN1 table) | path to a CSV from
    # `sxforce wings`. Off by default: on EN1 the modelled wings raised neighbours' chi2.
    psf_wings: bool | str | None = False
    # core: fluxes keep the ePSF (core) convention | total: fluxes include the wing light.
    psf_wing_normalise: str = "core"
    # Radius (pixels) where the wing starts (the ePSF holds the light inside).
    psf_wing_rin_pix: float = 3.5
    # Radius (pixels) to which the wing is modelled.
    psf_wing_rmax_pix: float = 20.0
    # Bright sources' stamps extend to where the wing is this x the pixel noise.
    psf_wing_level: float = 0.05

    # ==== Photometry ====
    # Template stamp half-size (pixels); enlarged to 6 r_e for extended sources.
    stamp_halfsize_pix: int = 7
    # Sources with half-light radius below this (arcsec) are rendered as point sources.
    point_like_r_arcsec: float = 1.0
    # Non-negativity: neighbours_only (owned sources unbounded) | all | none (true = all).
    nonneg: bool | str = "neighbours_only"
    # Linear solver: auto (CHOLMOD if scikit-sparse is installed, else SuperLU) | cholmod |
    # superlu.
    solver: str = "auto"
    # Fit a background jointly with the sources.
    fit_background: bool = True
    # Background: bilinear mesh with nodes every this many pixels, fixed to the parent image
    # (independent of the tiling); 0 = one constant per fit region.
    bg_mesh_pix: int = 16
    # Flux prior: ls_sed (from the LS optical/WISE photometry) | none.
    prior_mode: str = "ls_sed"
    # LS-SED prior width: sigma = max(prior_scale x |mu|, prior_floor_nsigma x pixel noise).
    prior_scale: float = 5.0
    prior_floor_nsigma: float = 5.0
    # Flip the sign of the LS position angle (shape convention check).
    ls_shape_flip_sign: bool = False
    # Per fit, this many owned sources also get exact errors (logged as err_check).
    err_check_n: int = 20

    # ==== Collect: flags and mask ====
    # A measurement is masked as prior-dominated when info_frac = 1 - var_post/var_prior is
    # below this.
    info_frac_min: float = 0.5
    # An (image, tile) fit is flagged bad if the median chi2_red of its owned sources exceeds this.
    img_chi2_max: float = 3.0
    # A measurement is flagged if its chi2_red exceeds this.
    flag_chi2_max: float = 5.0
    # A measurement is flagged if valid_frac (unmasked fraction of its template) is below this.
    flag_valid_min: float = 0.8
    # A measurement is flagged if max_corr (largest normalised coupling to another parameter)
    # exceeds this.
    flag_corr_max: float = 0.95
    # A measurement is flagged as an outlier if more than this many sigma from its source's
    # running spectral median ...
    outlier_nsigma: float = 5.0
    # ... over this many measurements (in wavelength order).
    outlier_window: int = 11
    # collect reads the measurement files in batches of about this many rows.
    collect_batch_rows: int = 1_000_000
    # Processes for collect (0 = workers); each holds one batch or one tile.
    collect_workers: int = 0
    # Binned spectra: 17 = the SPHEREx nominal channels; fewer merge contiguous channels. One
    # value, or one per detector.
    bins_per_detector: int | list = 17

    # ==== Collect: self-calibration ====
    # Per-detector flat (quadratic in detector position) and per-image zero point from the run's
    # Gaia stars.
    selfcal: bool = True
    # Gaia G range of calibrator stars.
    selfcal_gmag: list[float] = field(default_factory=lambda: [13.0, 18.5])
    # Calibrator measurements need S/N above this.
    selfcal_min_snr: float = 30.0
    # Images with fewer calibrator measurements keep zero point 0.
    selfcal_min_stars: int = 5
    # Zero point x n / (n + this): damps images with few stars.
    selfcal_zp_shrink: float = 5.0
    # Add the calibrators' excess fractional scatter in quadrature (x |flux|) to every error.
    error_floor: bool = True

    # ==== Avoidance (prepare) ====
    # Flag sources near bright stars (BRIGHTSTAR) or inside large galaxies (EXTENDED).
    avoid: bool = True
    # Stars brighter than this (Gaia G) define avoidance zones.
    avoid_star_gmax: float = 13.0
    # Bright stars from the Gaia archive (else the LS catalogue's Gaia stars).
    avoid_gaia_archive: bool = True
    # Zone radius (arcsec) for a G = 12 star, r(G) = r12 x 10**(-0.4 (G - 12) slope) ...
    avoid_star_r12_arcsec: float = 60.0
    # ... with this slope ...
    avoid_star_slope: float = 0.3
    # ... capped at this radius (arcsec).
    avoid_star_rmax_arcsec: float = 300.0
    # Extended-source catalogues queried at IRSA: xsc = 2MASS Extended Source Catalog.
    avoid_extended_catalogs: list[str] = field(default_factory=lambda: ["xsc"])
    # Local extended-source catalogues (e.g. SGA; columns RA, DEC, D26, BA, PA).
    avoid_extended_files: list[str] = field(default_factory=list)
    # Galaxy ellipse: semi-major axis x this ...
    avoid_gal_scale: float = 1.0
    # ... plus this (arcsec).
    avoid_gal_pad_arcsec: float = 6.0
    # > 0: zero the pixels within avoid_mask_frac x r(G) of stars brighter than this (Gaia G).
    avoid_mask_star_gmax: float = 13.0
    # Fraction of r(G) masked around those stars.
    avoid_mask_frac: float = 0.5

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load a configuration from YAML, rejecting unknown or removed keys."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        removed = {
            "targets",
            "target_id_columns",
            "target_ra_col",
            "target_dec_col",
            "target_match_radius_arcsec",
        }
        if removed & set(raw):
            raise ValueError(
                f"Config keys {sorted(removed & set(raw))} were removed: every LS source in "
                "model_catalog (inside owned_box, if set) is now measured. Associate external "
                "catalogues downstream by src_id or position; ls_targets selects the area to "
                "measure."
            )
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    @property
    def work(self) -> Path:
        """Working directory as a Path."""
        return Path(self.workdir)
