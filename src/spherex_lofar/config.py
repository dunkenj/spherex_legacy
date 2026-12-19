"""Configuration (YAML -> dataclass)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    workdir: str = "work"
    # catalogues: every LS source in model_catalog (inside owned_box, if given) is measured ("owned");
    # sources from margin_catalogs (neighbouring sweeps) and outside owned_box are modelled only
    model_catalog: list[str] = field(default_factory=list)
    ls_release: str = "dr8"                 # dr8 | dr9 | dr10 (column maps in catalog/ls_io.py)
    owned_box: list | None = None           # [ra_min, ra_max, dec_min, dec_max] deg; None = whole model_catalog
    margin_catalogs: list[str] = field(default_factory=list)   # neighbouring sweep files (modelled, never reported)
    photsys: str = "none"                   # none | north | south: keep one LS photometric system (DR8/DR9)
    # archive
    spherex_release: str = "dr1"
    spherex_collection: str | list | None = None   # one name or a list, e.g. [spherex_dr1, <deep collection>]
    sia_maxrec: int = 200000          # SIA row cap requested per archive query (server default may truncate!)
    skip_bad_astrometry: bool = True  # skip images with FINAST != 0 (as the IRSA Spectrophotometry notebook does)
    tap_url: str = "https://irsa.ipac.caltech.edu/TAP"
    min_version: str = "7.0"
    index_chunk_nside: int = 32
    # fetch / cache
    fetch_backend: str = "irsa_cutout"
    full_download_fraction: float = 0.5
    fetch_workers: int = 4
    fetch_pause_s: float = 0.2
    strip_epsf_from_cutouts: bool = True
    mirror_dir: str | None = None     # fetch_backend: mirror -> copy images from this sxforce cache root (<work>/cache)
    # streaming `run`: images are fetched, measured and deleted; at most stream_max_images on disk
    stream_max_images: int = 0        # 0 = 2 x workers + fetch_workers
    keep_cache: bool = False          # keep images after they are measured (staged runs)
    # two-pass prior (products/prior2.py): pass 2 refits every image with each neighbour's prior taken
    # from its pass-1 spectrum (leaving out the image being fitted); the reported source keeps the LS prior
    two_pass: bool = False
    keep_sweep_cache: bool = True     # two_pass: keep the images between passes (else pass 2 fetches them again)
    prior2_kernel: float = 0.5        # pass-1 rows are combined per nominal channel with a Gaussian of this
                                      # many channel widths (sigma, in ln wavelength)
    prior2_frac: float = 0.05         # fractional width added in quadrature to a pass-1 prior (SED shape, calibration)
    prior2_max_weight: float = 1.0    # a pass-1 prior weighs at most this x the source's own data in the image
    prior2_tables: list[str] = field(default_factory=list)   # other sweeps' prior_pass1.parquet: used for
                                      # this run's margin sources (better than their partial fits here)
    # tiling
    tile_nside: int = 256
    tile_ra_offset_deg: float = 0.0   # rotate the tiling in RA (moves every tile boundary; tiling tests)
    margin_arcsec: float = 60.0
    # imaging
    subtract_zodi: bool = True
    ignore_flag_bits: list[int] = field(default_factory=list)
    wavelength_source: str = "wave_table"   # wave_table (WCS-WAVE, validated vs zones) | zone (EPSF CWAVE)
    # PSF
    psf_mode: str = "gaia_refined"
    gaia_source: str = "archive"
    gaia_gmag_range: list[float] = field(default_factory=lambda: [12.0, 17.5])
    gaia_isolation_arcsec: float = 30.0
    gaia_ruwe_max: float = 1.4
    psf_min_stars: int = 8
    psf_max_stars: int = 100          # use only the brightest unsaturated stars per exposure (<=0: no limit)
    psf_stamp_halfsize_pix: int = 5   # star stamp half-size used for the PSF fit
    psf_qa_n: int = 6                 # number of exposures (spread in wavelength) in QA images
    # poor-fit retry: a failed optimisation is refitted from the average correction of the other
    # exposures in its wavelength band; if still poor, the lowest-chi2 of the refit, that average and the pipeline ePSF is used
    psf_retry: bool = True
    psf_retry_chi2_tol: float = 0.05  # poor if chi2_after > (1 + tol) * chi2_before
    psf_retry_nsigma: float = 8.0     # poor if |ln scale - band median| > nsigma * robust sigma ...
    psf_retry_min_dlnscale: float = 0.1  # ... and > this (floor; ~10% in scale)
    psf_retry_max_shift_pix: float = 0.25  # poor if centroid shift exceeds this
    psf_fill_too_few: bool = True      # exposures with < psf_min_stars stars get the band-average correction
    # streaming `run`: band statistics for the retry/fill decisions come from a reference table, from
    # this file (e.g. another run's psf_reference.parquet) or else built from a warm-up sample
    psf_reference: str | None = None
    psf_warmup_per_detector: int = 15
    # PSF wings beyond the ePSF stamp (psf/wings.py)
    psf_wings: bool | str | None = False   # false (EN1 P4 gate: modelled wings raised chi2 near bright stars) |
                                           # default (packaged EN1 table) | path to a CSV from `sxforce wings`
    psf_wing_normalise: str = "core"  # core: fluxes keep the ePSF convention | total: include the wing light
    psf_wing_rin_pix: float = 3.5     # wing starts here (the ePSF holds the light inside)
    psf_wing_rmax_pix: float = 20.0   # wing modelled to here
    psf_wing_level: float = 0.05      # bright-source stamps extend to where the wing is this x pixel noise
    # photometry
    stamp_halfsize_pix: int = 7
    point_like_r_arcsec: float = 1.0
    nonneg: bool | str = "neighbours_only"   # all | neighbours_only (targets unbounded) | none; true=all
    solver: str = "auto"                     # auto (CHOLMOD if scikit-sparse, else SuperLU) | cholmod | superlu
    fit_background: bool = True
    bg_mesh_pix: int = 16             # background: bilinear mesh with this node spacing (pixels), fixed to the
                                      # parent image, fitted jointly per ROI (tiling-independent); 0 = one constant per ROI
    prior_mode: str = "ls_sed"
    prior_scale: float = 5.0
    prior_floor_nsigma: float = 5.0
    ls_shape_flip_sign: bool = False
    workers: int = 4
    err_check_n: int = 20             # per fit, this many owned sources also get exact errors (logged ratio)
    # collect: reporting threshold and row flags
    info_frac_min: float = 0.5        # per-exposure rows written for info_frac >= this (1 - var_post/var_prior)
    img_chi2_max: float = 3.0         # (image, tile) flagged bad if the median chi2_red of its owned sources exceeds this
    flag_chi2_max: float = 5.0        # row flagged if chi2_red exceeds this
    flag_valid_min: float = 0.8       # row flagged if valid_frac is below this
    flag_corr_max: float = 0.95       # row flagged if max_corr exceeds this (near-degenerate neighbour)
    outlier_nsigma: float = 5.0       # row flagged if > this many sigma from its running spectral median
    outlier_window: int = 11          # running-median window (exposures, in wavelength order)
    collect_batch_rows: int = 1_000_000   # collect reads measurement files in batches of about this many rows
    collect_workers: int = 0          # processes for collect (0 = workers); each holds one batch or one tile
    bins_per_detector: int | list = 17   # binned spectra: 17 = the SPHEREx nominal channels; fewer merge
                                      # contiguous channels (one value, or one per detector)
    # collect: photometric self-calibration from the run's Gaia stars (products/selfcal.py)
    selfcal: bool = True              # per-detector flat (quadratic in detector position) + per-image zero point
    selfcal_gmag: list[float] = field(default_factory=lambda: [13.0, 18.5])   # Gaia G of calibrator stars
    selfcal_min_snr: float = 30.0     # calibrator rows: S/N above this
    selfcal_min_stars: int = 5        # images with fewer calibrator rows keep zero point 0
    selfcal_zp_shrink: float = 5.0    # zero point x n / (n + this): damps images with few stars
    error_floor: bool = True          # add the calibrators' excess fractional scatter in quadrature (x |flux|)
    # prepare: avoidance flags (catalog/avoid.py) -> model.avoid_bits -> row flags BRIGHTSTAR / EXTENDED
    avoid: bool = True
    avoid_star_gmax: float = 13.0     # stars brighter than this (Gaia G) define avoidance zones
    avoid_gaia_archive: bool = True   # bright stars from the Gaia archive (else the LS catalogue's Gaia stars)
    avoid_star_r12_arcsec: float = 60.0   # zone radius for a G = 12 star ... (EN1 P4 gate: neighbours' median
    avoid_star_slope: float = 0.3     # ... scaling as flux**slope         z and chi2 normal beyond 60" at G 11-13, 160" at G < 10)
    avoid_star_rmax_arcsec: float = 300.0
    avoid_extended_catalogs: list[str] = field(default_factory=lambda: ["xsc"])   # xsc = 2MASS XSC via IRSA TAP
    avoid_extended_files: list[str] = field(default_factory=list)   # local catalogues (e.g. SGA: RA, DEC, D26, BA, PA)
    avoid_gal_scale: float = 1.0      # galaxy ellipse: semi-major axis x this ...
    avoid_gal_pad_arcsec: float = 6.0 # ... plus this
    avoid_mask_star_gmax: float = 13.0  # > 0: zero the pixels within avoid_mask_frac x r(G) of stars brighter than this
                                        # (EN1 P4 gate: neighbours outside the masks then fit like isolated sources)
    avoid_mask_frac: float = 0.5

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        removed = {"targets", "target_id_columns", "target_ra_col", "target_dec_col", "target_match_radius_arcsec"}
        if removed & set(raw):
            raise ValueError(f"Config keys {sorted(removed & set(raw))} were removed: every LS source in model_catalog "
                             "(inside owned_box, if set) is now measured. Associate external catalogues downstream "
                             "by src_id or position.")
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    @property
    def work(self) -> Path:
        return Path(self.workdir)
