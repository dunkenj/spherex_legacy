"""Photometric self-calibration from the run's own Gaia stars (no external photometry).

Bright, unflagged point sources with Gaia counterparts are measured in many images at many
detector positions. Their per-exposure residual about their own running spectral median,

    r = ln(f / running_median) = zp[image] + flat[detector](x_det, y_det) + noise,

measures two calibration terms the per-image PSF fit cannot: a smooth multiplicative pattern
across each detector (quadratic in parent-detector coordinates, "flat") and a grey zero point
per image ("zp"; shrunk towards 0 for images with few stars). Both are fitted by alternating least
squares (a few iterations, refreshing the running medians), and every row of an image is divided
by exp(zp + flat(x, y)). The remaining fractional scatter of the stars beyond their errors is
returned as an error floor (added in quadrature as floor x |flux|).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DET_HALF = 1020.0  # parent-detector half size (pixels), for normalised coordinates


def _flat_design(x, y):
    u, v = (
        (np.asarray(x, float) - DET_HALF) / DET_HALF,
        (np.asarray(y, float) - DET_HALF) / DET_HALF,
    )
    return np.c_[u, v, u * u, u * v, v * v]  # no constant: absorbed by the image zero points


def calibrators(model: pd.DataFrame, cfg) -> pd.Series:
    """src_id of the calibrator stars: Gaia point sources with selfcal_gmag[0] <= G <=
    selfcal_gmag[1].
    """
    if not {"is_gaia", "gaia_g"} <= set(model.columns):
        return pd.Series([], dtype=object)
    star = model.is_gaia.fillna(False).astype(bool) & model.gaia_g.between(*cfg.selfcal_gmag)
    if "ls_type" in model:
        star &= model.ls_type.astype(str) == "PSF"
    return model[star].src_id


def apply_selfcal(calib: dict | None, image_id, detector, x_det, y_det) -> np.ndarray:
    """Calibration factor exp(zp[image] + flat[detector](x, y)) per row (1 without a
    calibration).
    """
    n = len(np.atleast_1d(image_id))
    if not calib:
        return np.ones(n)
    det = np.asarray(detector, float)
    X = _flat_design(x_det, y_det)
    flat = np.zeros(n)
    for k, c in calib["coefs"].items():
        m = det == k
        flat[m] = X[m] @ np.asarray(c)
    zp = pd.Series(calib["zp"]).reindex(np.asarray(image_id)).fillna(0.0).to_numpy()
    return np.exp(zp + flat)


def fit_selfcal(
    meas: pd.DataFrame,
    detector: np.ndarray,
    model: pd.DataFrame,
    ok: np.ndarray,
    cfg,
    n_iter: int = 3,
):
    """Fit the calibration from the calibrator stars' rows of meas (other rows are ignored, so meas
    may hold only those). meas sorted by (src_id, wave_um), with x_det, y_det; detector per row; ok
    = rows usable as calibrators (no quality flags apart from OUTLIER). Returns (calib, info);
    calib (None if not fitted) holds zp per image and flat coefficients per detector, for
    apply_selfcal.
    """
    from .spectra import running_median

    if not {"is_gaia", "gaia_g"} <= set(model.columns):
        return None, {"status": "model has no Gaia columns"}
    st = calibrators(model, cfg)
    det = np.asarray(detector, float)
    use = (
        ok
        & meas.src_id.isin(st).to_numpy()
        & np.isfinite(det)
        & (meas.flux_ujy.to_numpy() > cfg.selfcal_min_snr * meas.err_ujy.to_numpy())
    )
    info = {"n_star_rows": int(use.sum()), "n_stars": int(meas.src_id[use].nunique())}
    if use.sum() < 200:
        info["status"] = "too few calibrator rows"
        return None, info
    d = meas.loc[
        use, ["src_id", "image_id", "wave_um", "flux_ujy", "err_ujy", "x_det", "y_det"]
    ].copy()
    d["det"] = det[use].astype(int)
    X = _flat_design(d.x_det, d.y_det)
    zp = pd.Series(0.0, index=pd.Index(d.image_id.unique()))
    coefs = {}
    lnfac = np.zeros(len(d))
    for _ in range(n_iter):
        cur = d.flux_ujy.to_numpy() * np.exp(-lnfac)
        rm, _ = running_median(d.assign(flux_ujy=cur), cfg.outlier_window)
        r = np.log(np.clip(cur / rm, 1e-3, None))
        r = np.where(np.isfinite(r) & (np.abs(r) < 0.3), r, np.nan)
        r_tot = r + lnfac  # residual w.r.t. the uncalibrated flux
        good = np.isfinite(r_tot)
        # flat per detector, given the current zero points
        z = zp.reindex(d.image_id).fillna(0.0).to_numpy()
        for k in np.unique(d.det):
            m = good & (d.det.to_numpy() == k)
            if m.sum() < 100:
                coefs[k] = np.zeros(5)
                continue
            coefs[k] = np.linalg.lstsq(X[m], (r_tot - z)[m], rcond=None)[0]
        flat = np.array([X[i] @ coefs.get(k, np.zeros(5)) for i, k in enumerate(d.det.to_numpy())])
        # zero point per image, shrunk towards 0 by n / (n + n0)
        g = pd.DataFrame({"img": d.image_id.to_numpy(), "v": r_tot - flat})[good].groupby("img").v
        n = g.size()
        zp = (g.median() * n / (n + cfg.selfcal_zp_shrink)).where(n >= cfg.selfcal_min_stars, 0.0)
        zp = zp.reindex(d.image_id.unique()).fillna(0.0)
        lnfac = zp.reindex(d.image_id).to_numpy() + flat
    # error floor: scatter of the calibrated stars beyond their errors
    cur = d.flux_ujy.to_numpy() * np.exp(-lnfac)
    rm, _ = running_median(d.assign(flux_ujy=cur), cfg.outlier_window)
    frac = (cur - rm) / rm
    fe = d.err_ujy.to_numpy() * np.exp(-lnfac) / np.abs(rm)
    good = np.isfinite(frac) & (np.abs(frac) < 0.3)
    s_tot = 1.4826 * np.median(np.abs(frac[good] - np.median(frac[good])))
    s_err = np.median(fe[good])
    # the running median includes the point itself (window w): scatter about it is ~0.889 of the
    # truth
    zp_nz = zp[zp != 0]
    info.update(
        status="ok",
        zp_rms=float(zp_nz.std()) if len(zp_nz) else 0.0,
        n_images_zp=int(len(zp_nz)),
        floor=float(np.sqrt(max((s_tot / 0.889) ** 2 - s_err**2, 0.0))),
        flat={int(k): [float(v) for v in c] for k, c in coefs.items()},
    )
    calib = {
        "zp": {str(k): float(v) for k, v in zp_nz.items()},
        "coefs": {int(k): [float(v) for v in c] for k, c in coefs.items()},
    }
    return calib, info


def selfcal(
    meas: pd.DataFrame,
    detector: np.ndarray,
    model: pd.DataFrame,
    ok: np.ndarray,
    cfg,
    n_iter: int = 3,
):
    """fit_selfcal + apply_selfcal to every row of meas: (factor per row, info). Calibrated flux =
    flux / factor.
    """
    calib, info = fit_selfcal(meas, detector, model, ok, cfg, n_iter)
    if calib is None:
        return np.ones(len(meas)), info
    return apply_selfcal(calib, meas.image_id.to_numpy(), detector, meas.x_det, meas.y_det), info
