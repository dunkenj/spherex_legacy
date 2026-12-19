"""Per-exposure measurements -> per-run products.

phot writes, per image, meas/<image>.parquet (one row per owned source measured in the image, all
of them, whatever their info_frac) and meas/tile_fits/<image>.parquet (one row per (image, tile)
fit). `collect` turns these into:

  exposures.parquet       one row per (image, tile) fit: image metadata, PSF correction, background,
                          solver, median chi2 and the `img_bad` flag
  spectra.parquet         per-exposure rows with info_frac >= info_frac_min, with `flag_bits`
  spectra_binned.parquet  every owned source: inverse-variance weighted flux per NOMINAL channel
                          (102 = 6 bands x 17, coverage.nominal_channels) from unflagged rows

Row flags (bitmask, `FLAG_*`): quality flags exclude a row from the binned product; MASKBITS,
BRIGHTSTAR, EXTENDED (AVOID_FLAGS: source near a bright star / inside an extended galaxy, see
catalog/avoid.py) and LOW_INFO are informational. The binned product carries `src_flags`, the
source's AVOID_FLAGS bits, to cut on.
"""
from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MEAS_COLUMNS = ["src_id", "tile", "image_id", "wave_um", "bw_um", "flux_ujy", "err_ujy", "prior_ujy", "info_frac",
                "chi2_red", "npix", "blend_frac", "max_corr", "max_corr_id", "valid_frac", "template_total",
                "x_det", "y_det"]
# x_det, y_det: the source position in parent-detector pixels (0-based), for calibration diagnostics.
# template_total: sum of the source's unit-flux template over its stamp (fraction of the source's
# light on the stamp, ~1 for compact sources; < 1 only for light genuinely outside the stamp).
# prior_ujy / info_frac: LS-SED prior mean, and 1 - var_post/var_prior (0 = prior only, 1 = data only).
TILE_FIT_COLUMNS = ["image_id", "tile", "obs_id", "mjd", "detector", "version", "wave_src", "psf_mode", "psf_scale",
                    "psf_dx", "psf_dy", "background_ujy", "solver", "n_model", "n_owned_fit", "n_bound", "med_chi2",
                    "err_check", "noise_ujy_pix"]

FLAG_OUTLIER = 1       # > outlier_nsigma from the source's running spectral median
FLAG_IMG_BAD = 2       # its (image, tile) fit has median chi2_red > img_chi2_max
FLAG_LOW_VALID = 4     # valid_frac < flag_valid_min
FLAG_HIGH_CHI2 = 8     # chi2_red > flag_chi2_max
FLAG_MASKBITS = 16     # LS MASKBITS: bright star, medium star, large galaxy or cluster (informational)
FLAG_DEGENERATE = 32   # max_corr > flag_corr_max: nearly degenerate with a neighbour
FLAG_LOW_INFO = 64     # info_frac < info_frac_min (such rows are only in the binned product)
FLAG_FIT_FALLBACK = 128  # solved by the iterative fallback (direct solver's KKT check failed)
FLAG_BRIGHTSTAR = 256  # within the avoidance radius of a bright star (Gaia; catalog/avoid.py; informational)
FLAG_EXTENDED = 512    # inside an extended galaxy (2MASS XSC / SGA ellipse; informational)
QUALITY_FLAGS = FLAG_OUTLIER | FLAG_IMG_BAD | FLAG_LOW_VALID | FLAG_HIGH_CHI2 | FLAG_DEGENERATE | FLAG_FIT_FALLBACK
AVOID_FLAGS = FLAG_MASKBITS | FLAG_BRIGHTSTAR | FLAG_EXTENDED   # environment flags: drop these for clean samples


def write_measurements(df: pd.DataFrame, outdir: Path, name: str):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = outdir / f".{name}.parquet.tmp"            # atomic: an interrupted write leaves no partial file
    df.to_parquet(tmp, index=False)
    tmp.replace(outdir / f"{name}.parquet")


def _read_all(d: Path, columns) -> pd.DataFrame:
    files = sorted(Path(d).glob("*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    stale = [f.name for f, x in zip(files, frames) if not set(columns) <= set(x.columns)]
    if stale:
        raise ValueError(f"{len(stale)} file(s) in {d} have an older schema (e.g. {stale[0]}): rerun "
                         "`sxforce phot --force` (or move the old meas/ directory aside)")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def running_median(df: pd.DataFrame, window: int):
    """Per source, in wavelength order: centred rolling median of flux, and 1.4826 x the rolling
    median absolute deviation about it (local spectral scatter). df must be sorted by (src_id, wave_um)."""
    minp = max(3, window // 2)
    roll = lambda s: s.rolling(window, center=True, min_periods=minp).median()   # noqa: E731
    rm = df.groupby("src_id", sort=False).flux_ujy.transform(roll)
    dev = (df.flux_ujy - rm).abs()
    rs = 1.4826 * dev.groupby(df.src_id, sort=False).transform(roll)
    return rm.to_numpy(), rs.to_numpy()


def flag_rows(df: pd.DataFrame, fits: pd.DataFrame, model: pd.DataFrame, cfg, outliers: bool = True) -> np.ndarray:
    """Bitmask of FLAG_* per row. df must be sorted by (src_id, wave_um)."""
    from ..catalog.schema import MASKBITS_FLAG
    f = np.zeros(len(df), np.int16)

    def put(mask, bit):
        nonlocal f
        f |= np.where(mask, bit, 0).astype(np.int16)

    fi = fits.set_index(["image_id", "tile"])
    key = pd.MultiIndex.from_arrays([df.image_id, df.tile])
    put(fi.img_bad.reindex(key).fillna(False).to_numpy(bool), FLAG_IMG_BAD)
    put(fi.solver.reindex(key).to_numpy() == "trf_fallback", FLAG_FIT_FALLBACK)
    put(df.valid_frac.to_numpy() < cfg.flag_valid_min, FLAG_LOW_VALID)
    put(df.chi2_red.to_numpy() > cfg.flag_chi2_max, FLAG_HIGH_CHI2)
    put(df.max_corr.to_numpy() > cfg.flag_corr_max, FLAG_DEGENERATE)
    put(df.info_frac.to_numpy() < cfg.info_frac_min, FLAG_LOW_INFO)
    mb = model.set_index("src_id").maskbits.reindex(df.src_id).fillna(0).to_numpy().astype(np.int64)
    put((mb & MASKBITS_FLAG) != 0, FLAG_MASKBITS)
    if "avoid_bits" in model:
        from ..catalog.avoid import AVOID_EXTENDED, AVOID_STAR
        ab = model.set_index("src_id").avoid_bits.reindex(df.src_id).fillna(0).to_numpy().astype(np.int64)
        put((ab & AVOID_STAR) != 0, FLAG_BRIGHTSTAR)
        put((ab & AVOID_EXTENDED) != 0, FLAG_EXTENDED)
    if not outliers:
        return f
    # spectral outliers, judged against the running median of rows passing the other quality cuts;
    # rows outside that reference set use the nearest reference row's median/scatter (same source)
    ref = (f & QUALITY_FLAGS) == 0
    tmp = pd.DataFrame({"src_id": df.src_id.to_numpy(), "rm": np.nan, "rs": np.nan})
    if ref.any():
        rm_s, rs_s = running_median(df[ref], cfg.outlier_window)
        tmp.loc[ref, "rm"], tmp.loc[ref, "rs"] = rm_s, rs_s
        if (~ref).any():
            tmp[["rm", "rs"]] = tmp.groupby("src_id", sort=False)[["rm", "rs"]].transform(lambda s: s.ffill().bfill())
    dev = np.abs(df.flux_ujy.to_numpy() - tmp.rm.to_numpy()) / np.hypot(df.err_ujy.to_numpy(), tmp.rs.to_numpy())
    put(np.isfinite(dev) & (dev > cfg.outlier_nsigma), FLAG_OUTLIER)
    return f


def bin_spectra(df: pd.DataFrame) -> pd.DataFrame:
    """Inverse-variance weighted mean per (source, nominal channel) over rows without quality flags."""
    from .coverage import assign_channel, nominal_channels
    ch = nominal_channels()
    d = df[(df["flag_bits"].to_numpy() & QUALITY_FLAGS) == 0]
    d = d.assign(channel=assign_channel(d.wave_um.to_numpy(float), ch))
    d = d[(d.channel >= 0) & (d.err_ujy > 0)]
    fl = d.flux_ujy.to_numpy(float)
    w = 1.0 / d.err_ujy.to_numpy(float) ** 2
    d = d.assign(_w=w, _wf=w * fl, _wl=w * d.wave_um.to_numpy(float), _wf2=w * fl ** 2)
    a = d.groupby(["src_id", "channel"], sort=True).agg(
        sw=("_w", "sum"), swf=("_wf", "sum"), swl=("_wl", "sum"), swf2=("_wf2", "sum"),
        n=("flux_ujy", "size"), info_frac=("info_frac", "mean")).reset_index()
    mean = a.swf / a.sw
    chi2 = (a.swf2 - a.sw * mean ** 2) / np.maximum(a.n - 1, 1)     # reduced chi2 of the combination
    return pd.DataFrame({
        "src_id": a.src_id, "channel": a.channel.astype(np.int16),
        "wave_um": (a.swl / a.sw).astype(np.float32),
        "flux_ujy": mean.astype(np.float32), "err_ujy": (1 / np.sqrt(a.sw)).astype(np.float32),
        "n": a.n.astype(np.int16), "chi2_red": np.where(a.n > 1, chi2, np.nan).astype(np.float32),
        "info_frac": a.info_frac.astype(np.float32)})


def collect(cfg, meas_dir: Path | None = None, suffix: str = "") -> dict:
    """Products from the per-image files in meas_dir (default <work>/meas), named <product><suffix>.parquet."""
    work = cfg.work
    md = Path(meas_dir) if meas_dir is not None else work / "meas"
    meas = _read_all(md, MEAS_COLUMNS)
    if meas.empty:
        raise FileNotFoundError(f"No measurement files in {md}; run `sxforce phot`")
    fits = _read_all(md / "tile_fits", TILE_FIT_COLUMNS)
    fits["img_bad"] = fits.med_chi2 > cfg.img_chi2_max
    cols = ["src_id", "maskbits", "owned", "is_gaia", "ls_type", "gaia_g"]
    have = set(pq.read_schema(work / "model.parquet").names)
    model = pd.read_parquet(work / "model.parquet", columns=[c for c in cols + ["avoid_bits"] if c in have])
    meas = meas.sort_values(["src_id", "wave_um"]).reset_index(drop=True)
    cal_note = "selfcal off"
    meas["cal"] = np.float32(1.0)
    if cfg.selfcal:                                   # photometric self-calibration from the run's Gaia stars
        from .selfcal import selfcal
        det = fits.set_index(["image_id", "tile"]).detector.reindex(
            pd.MultiIndex.from_arrays([meas.image_id, meas.tile])).to_numpy(float)
        pre = flag_rows(meas, fits, model, cfg, outliers=False)
        fac, info = selfcal(meas, det, model, (pre & QUALITY_FLAGS) == 0, cfg)
        meas["flux_ujy"] = (meas.flux_ujy / fac).astype(np.float32)
        meas["err_ujy"] = (meas.err_ujy / fac).astype(np.float32)
        meas["cal"] = (1.0 / fac).astype(np.float32)
        if cfg.error_floor and info.get("status") == "ok":
            meas["err_ujy"] = np.hypot(meas.err_ujy, info["floor"] * np.abs(meas.flux_ujy)).astype(np.float32)
        (work / f"selfcal{suffix}.json").write_text(json.dumps(info, indent=1))
        cal_note = (f"selfcal: {info.get('status')}, {info.get('n_stars', 0)} stars / {info.get('n_star_rows', 0)} rows; "
                    + (f"zero-point rms {info['zp_rms']:.4f} over {info['n_images_zp']} images, error floor "
                       f"{info['floor']:.4f}" if info.get("status") == "ok" else ""))
    meas["flag_bits"] = flag_rows(meas, fits, model, cfg)
    fits.sort_values(["image_id", "tile"]).to_parquet(work / f"exposures{suffix}.parquet", index=False)
    keep = (meas.info_frac >= cfg.info_frac_min).to_numpy()
    meas[keep].to_parquet(work / f"spectra{suffix}.parquet", index=False)
    binned = bin_spectra(meas)
    sf = meas.groupby("src_id").flag_bits.first() & AVOID_FLAGS           # per-source bits: same on every row
    binned["src_flags"] = sf.reindex(binned.src_id).fillna(0).to_numpy().astype(np.int16)
    binned.to_parquet(work / f"spectra_binned{suffix}.parquet", index=False)
    nq = int(((meas["flag_bits"][keep] & QUALITY_FLAGS) > 0).sum())
    return {
        f"exposures{suffix}.parquet": f"{len(fits)} (image, tile) fits from {fits.image_id.nunique()} images "
                             f"({int(fits.img_bad.sum())} flagged img_bad)",
        f"spectra{suffix}.parquet": f"{int(keep.sum())} of {len(meas)} rows with info_frac >= {cfg.info_frac_min} for "
                           f"{meas[keep].src_id.nunique()} of {int(model.owned.sum())} owned sources ({nq} with quality flags)",
        f"spectra_binned{suffix}.parquet": f"{len(binned)} (source, channel) bins for {binned.src_id.nunique()} sources",
        "calibration": cal_note,
    }


class Spectrum:
    """Convenience view of one source's measurements."""
    def __init__(self, df: pd.DataFrame, src_id: str):
        self.table = df[df.src_id == src_id].sort_values("wave_um")

    def arrays(self, quality_only: bool = True):
        t = self.table
        if quality_only and "flag_bits" in t:
            t = t[(t["flag_bits"] & QUALITY_FLAGS) == 0]
        return t.wave_um.values, t.flux_ujy.values, t.err_ujy.values
