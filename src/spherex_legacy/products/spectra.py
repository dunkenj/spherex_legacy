"""Per-exposure measurements -> per-run products.

phot writes, per image, meas/<image>.parquet (one row per owned source measured in the image, all
of them, whatever their info_frac) and meas/tile_fits/<image>.parquet (one row per (image, tile)
fit). `collect` turns these into:

  catalogue.parquet   one row per owned source: its measurements as arrays (with a `mask`
                      array) and its binned spectrum as fixed-length arrays (products/catalogue.py)
  bins.parquet        the wavelength bins of the binned spectra (products/channels.py: the 102
                      SPHEREx nominal channels, or bins_per_detector coarser bins merging them)
  images.parquet      one row per image (image_idx in the catalogue -> image_id, obs_id, mjd,
                      detector)
  exposures.parquet   one row per (image, tile) fit: image metadata, PSF correction, background,
                      solver, median chi2 and the `img_bad` flag

Measurement flags (bitmask, `FLAG_*`): quality flags (QUALITY_FLAGS) and LOW_INFO set `mask`;
MASKBITS, BRIGHTSTAR, EXTENDED (AVOID_FLAGS: source near a bright star / inside an extended galaxy,
see catalog/avoid.py) are informational and also given per source as `src_flags`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MEAS_COLUMNS = [
    "src_id",
    "tile",
    "image_id",
    "wave_um",
    "bw_um",
    "flux_ujy",
    "err_ujy",
    "prior_ujy",
    "info_frac",
    "chi2_red",
    "npix",
    "blend_frac",
    "max_corr",
    "max_corr_id",
    "valid_frac",
    "template_total",
    "x_det",
    "y_det",
]
# x_det, y_det: the source position in parent-detector pixels (0-based), for calibration
# diagnostics.
# template_total: sum of the source's unit-flux template over its stamp (fraction of the source's
# light on the stamp, ~1 for compact sources; < 1 only for light genuinely outside the stamp).
# prior_ujy / info_frac: LS-SED prior mean, and 1 - var_post/var_prior (0 = prior only, 1 = data
# only).
TILE_FIT_COLUMNS = [
    "image_id",
    "tile",
    "obs_id",
    "mjd",
    "detector",
    "version",
    "wave_src",
    "psf_mode",
    "psf_scale",
    "psf_dx",
    "psf_dy",
    "background_ujy",
    "solver",
    "n_model",
    "n_owned_fit",
    "n_bound",
    "med_chi2",
    "err_check",
    "noise_ujy_pix",
]

FLAG_OUTLIER = 1  # > outlier_nsigma from the source's running spectral median
FLAG_IMG_BAD = 2  # its (image, tile) fit has median chi2_red > img_chi2_max
FLAG_LOW_VALID = 4  # valid_frac < flag_valid_min
FLAG_HIGH_CHI2 = 8  # chi2_red > flag_chi2_max
# LS MASKBITS: bright star, medium star, large galaxy or cluster (informational)
FLAG_MASKBITS = 16
FLAG_DEGENERATE = 32  # max_corr > flag_corr_max: nearly degenerate with a neighbour
FLAG_LOW_INFO = 64  # info_frac < info_frac_min: masked, but still used in the binned spectrum
FLAG_FIT_FALLBACK = 128  # solved by the iterative fallback (direct solver's KKT check failed)
# within the avoidance radius of a bright star (Gaia; catalog/avoid.py; informational)
FLAG_BRIGHTSTAR = 256
FLAG_EXTENDED = 512  # inside an extended galaxy (2MASS XSC / SGA ellipse; informational)
FLAG_FAILED = 1024  # no valid measurement (non-finite flux or error): values NaN
QUALITY_FLAGS = (
    FLAG_OUTLIER
    | FLAG_IMG_BAD
    | FLAG_LOW_VALID
    | FLAG_HIGH_CHI2
    | FLAG_DEGENERATE
    | FLAG_FIT_FALLBACK
    | FLAG_FAILED
)
MASK_FLAGS = QUALITY_FLAGS | FLAG_LOW_INFO  # catalogue `mask`: do not use these measurements
# environment flags: drop these for clean samples
AVOID_FLAGS = FLAG_MASKBITS | FLAG_BRIGHTSTAR | FLAG_EXTENDED


def write_measurements(df: pd.DataFrame, outdir: Path, name: str):
    """Write a per-image measurement table to outdir/name.parquet atomically."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = outdir / f".{name}.parquet.tmp"  # atomic: an interrupted write leaves no partial file
    df.to_parquet(tmp, index=False)
    tmp.replace(outdir / f"{name}.parquet")


def _read_all(d: Path, columns) -> pd.DataFrame:
    files = sorted(Path(d).glob("*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    stale = [
        f.name for f, x in zip(files, frames, strict=False) if not set(columns) <= set(x.columns)
    ]
    if stale:
        raise ValueError(
            f"{len(stale)} file(s) in {d} have an older schema (e.g. {stale[0]}): rerun "
            "`sxforce phot --force` (or move the old meas/ directory aside)"
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def running_median(df: pd.DataFrame, window: int):
    """Per source, in wavelength order: centred rolling median of flux, and 1.4826 x the rolling
    median absolute deviation about it (local spectral scatter). df must be sorted by (src_id,
    wave_um).
    """
    minp = max(3, window // 2)
    roll = lambda s: s.rolling(window, center=True, min_periods=minp).median()  # noqa: E731
    rm = df.groupby("src_id", sort=False).flux_ujy.transform(roll)
    dev = (df.flux_ujy - rm).abs()
    rs = 1.4826 * dev.groupby(df.src_id, sort=False).transform(roll)
    return rm.to_numpy(), rs.to_numpy()


def flag_rows(
    df: pd.DataFrame, fits: pd.DataFrame, model: pd.DataFrame, cfg, outliers: bool = True
) -> np.ndarray:
    """Bitmask of FLAG_* per row. df must be sorted by (src_id, wave_um)."""
    from ..catalog.schema import MASKBITS_FLAG

    f = np.zeros(len(df), np.int32)

    def put(mask, bit):
        nonlocal f
        f |= np.where(mask, bit, 0).astype(np.int32)

    fi = fits.set_index(["image_id", "tile"])
    key = pd.MultiIndex.from_arrays([df.image_id, df.tile])
    put(fi.img_bad.reindex(key).fillna(False).to_numpy(bool), FLAG_IMG_BAD)
    put(fi.solver.reindex(key).to_numpy() == "trf_fallback", FLAG_FIT_FALLBACK)
    fl, er = df.flux_ujy.to_numpy(float), df.err_ujy.to_numpy(float)
    put(~(np.isfinite(fl) & np.isfinite(er) & (er > 0)), FLAG_FAILED)
    put(df.valid_frac.to_numpy() < cfg.flag_valid_min, FLAG_LOW_VALID)
    put(df.chi2_red.to_numpy() > cfg.flag_chi2_max, FLAG_HIGH_CHI2)
    put(df.max_corr.to_numpy() > cfg.flag_corr_max, FLAG_DEGENERATE)
    put(df.info_frac.to_numpy() < cfg.info_frac_min, FLAG_LOW_INFO)
    mb = (
        model.set_index("src_id").maskbits.reindex(df.src_id).fillna(0).to_numpy().astype(np.int64)
    )
    put((mb & MASKBITS_FLAG) != 0, FLAG_MASKBITS)
    if "avoid_bits" in model:
        from ..catalog.avoid import AVOID_EXTENDED, AVOID_STAR

        ab = (
            model.set_index("src_id")
            .avoid_bits.reindex(df.src_id)
            .fillna(0)
            .to_numpy()
            .astype(np.int64)
        )
        put((ab & AVOID_STAR) != 0, FLAG_BRIGHTSTAR)
        put((ab & AVOID_EXTENDED) != 0, FLAG_EXTENDED)
    return outlier_flags(df, f, cfg) if outliers else f


def outlier_flags(df: pd.DataFrame, f: np.ndarray, cfg) -> np.ndarray:
    """f with FLAG_OUTLIER added. df sorted by (src_id, wave_um), holding every row of its
    sources.
    """
    f = np.asarray(f).copy()

    def put(mask, bit):
        nonlocal f
        f |= np.where(mask, bit, 0).astype(np.int32)

    # spectral outliers, judged against the running median of rows passing the other quality cuts;
    # rows outside that reference set use the nearest reference row's median/scatter (same source)
    ref = (f & QUALITY_FLAGS) == 0
    tmp = pd.DataFrame({"src_id": df.src_id.to_numpy(), "rm": np.nan, "rs": np.nan})
    if ref.any():
        rm_s, rs_s = running_median(df[ref], cfg.outlier_window)
        tmp.loc[ref, "rm"], tmp.loc[ref, "rs"] = rm_s, rs_s
        if (~ref).any():
            tmp[["rm", "rs"]] = tmp.groupby("src_id", sort=False)[["rm", "rs"]].transform(
                lambda s: s.ffill().bfill()
            )
    dev = np.abs(df.flux_ujy.to_numpy() - tmp.rm.to_numpy()) / np.hypot(
        df.err_ujy.to_numpy(), tmp.rs.to_numpy()
    )
    put(np.isfinite(dev) & (dev > cfg.outlier_nsigma), FLAG_OUTLIER)
    return f


def source_flags(model: pd.DataFrame) -> np.ndarray:
    """AVOID_FLAGS bits per model source (LS MASKBITS, BRIGHTSTAR, EXTENDED), as on its
    measurements.
    """
    from ..catalog.schema import MASKBITS_FLAG

    f = np.where(
        (model.maskbits.fillna(0).to_numpy().astype(np.int64) & MASKBITS_FLAG) != 0,
        FLAG_MASKBITS,
        0,
    )
    if "avoid_bits" in model:
        from ..catalog.avoid import AVOID_EXTENDED, AVOID_STAR

        ab = model.avoid_bits.fillna(0).to_numpy().astype(np.int64)
        f = (
            f
            | np.where(ab & AVOID_STAR, FLAG_BRIGHTSTAR, 0)
            | np.where(ab & AVOID_EXTENDED, FLAG_EXTENDED, 0)
        )
    return f.astype(np.int32)


def bin_spectra(df: pd.DataFrame, bins: pd.DataFrame | None = None) -> pd.DataFrame:
    """Inverse-variance weighted mean per (source, bin) over rows without quality flags. Rows are
    binned by detector (column `detector`, if present) and wavelength; bins default to the 102
    nominal channels.
    """
    from .channels import assign_bin, make_bins

    bins = make_bins() if bins is None else bins
    d = df[(df["flag_bits"].to_numpy() & QUALITY_FLAGS) == 0]
    det = d["detector"].to_numpy(float) if "detector" in d else None
    d = d.assign(bin=assign_bin(d.wave_um.to_numpy(float), det, bins))
    d = d[(d.bin >= 0) & (d.err_ujy > 0)]
    fl = d.flux_ujy.to_numpy(float)
    w = 1.0 / d.err_ujy.to_numpy(float) ** 2
    d = d.assign(_w=w, _wf=w * fl, _wl=w * d.wave_um.to_numpy(float), _wf2=w * fl**2)
    a = (
        d.groupby(["src_id", "bin"], sort=True)
        .agg(
            sw=("_w", "sum"),
            swf=("_wf", "sum"),
            swl=("_wl", "sum"),
            swf2=("_wf2", "sum"),
            n=("flux_ujy", "size"),
            info_frac=("info_frac", "mean"),
        )
        .reset_index()
    )
    mean = a.swf / a.sw
    chi2 = (a.swf2 - a.sw * mean**2) / np.maximum(a.n - 1, 1)  # reduced chi2 of the combination
    return pd.DataFrame(
        {
            "src_id": a.src_id,
            "bin": a.bin.astype(np.int16),
            "wave_um": (a.swl / a.sw).astype(np.float32),
            "flux_ujy": mean.astype(np.float32),
            "err_ujy": (1 / np.sqrt(a.sw)).astype(np.float32),
            "n": a.n.astype(np.int16),
            "chi2_red": np.where(a.n > 1, chi2, np.nan).astype(np.float32),
            "info_frac": a.info_frac.astype(np.float32),
        }
    )


def collect(cfg, meas_dir: Path | None = None, suffix: str = "") -> dict:
    """Products from the per-image files in meas_dir (streaming; see products/collect.py)."""
    from .collect import collect as _collect

    return _collect(cfg, meas_dir, suffix)


class Spectrum:
    """Convenience view of one source's measurements in a catalogue (path or pyarrow table)."""

    def __init__(self, cat, src_id: str):
        import pyarrow as pa
        import pyarrow.compute as pc

        from .catalogue import _table, explode

        t = _table(cat)
        t = t.filter(pc.equal(t.column("src_id"), pa.scalar(src_id)))
        self.table = explode(t)

    def arrays(self, good_only: bool = True):
        """(wave_um, flux_ujy, err_ujy) arrays, unmasked rows only if good_only."""
        t = self.table[~self.table["mask"]] if good_only else self.table
        return t.wave_um.values, t.flux_ujy.values, t.err_ujy.values
