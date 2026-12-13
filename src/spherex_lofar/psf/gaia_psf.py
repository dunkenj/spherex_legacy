"""Gaia-star selection and per-exposure ePSF refinement.

Pipeline ePSF is the default. `refine` fits a global width scale + centroid shift of the pipeline
ePSF to isolated Gaia stars in one exposure.

Speed: at most `psf_max_stars` stars are used per exposure - the brightest ones (smallest Gaia G)
whose central pixels are unmasked (so saturated / bad-pixel stars are rejected). Each star is fitted
independently on a small stamp with a closed-form 2-parameter (flux + local background) weighted
least squares, so one cost evaluation is ~n_stars tiny solves, not a sparse fit of the whole image.
The optimiser uses a soft-L1 loss so a blended star cannot dominate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from ..catalog.epoch import propagate
from ..models.render import PsfCorrection, render_template

POINT = [(0.0, 0.0, 0.0, 0.0, 1.0)]


def select_psf_stars(gaia: pd.DataFrame, cfg) -> pd.DataFrame:
    """Isolated, well-measured Gaia stars (cuts are configurable, tune against SPHEREx saturation/S/N)."""
    g = gaia.copy()
    lo, hi = cfg.gaia_gmag_range
    g = g[g.phot_g_mean_mag.between(lo, hi)]
    if "ruwe" in g:
        g = g[~(g.ruwe > cfg.gaia_ruwe_max)]
    if "duplicated_source" in g:
        g = g[~g.duplicated_source.fillna(False).astype(bool)]
    if "phot_variable_flag" in g:
        g = g[g.phot_variable_flag.astype(str).str.strip() != "VARIABLE"]
    return g.reset_index(drop=True)


def isolation_mask(stars_ra, stars_dec, all_ra, all_dec, radius_arcsec) -> np.ndarray:
    """True where no *other* source lies within radius_arcsec (flat-sky approx, fine for small radii)."""
    cosd = np.cos(np.deg2rad(np.median(stars_dec)))
    tree = cKDTree(np.c_[np.asarray(all_ra) * cosd, np.asarray(all_dec)])
    pts = np.c_[np.asarray(stars_ra) * cosd, np.asarray(stars_dec)]
    counts = np.array([len(x) for x in tree.query_ball_point(pts, radius_arcsec / 3600.0)])
    return counts <= 1


@dataclass
class StarSet:
    x: np.ndarray
    y: np.ndarray
    zones: np.ndarray
    g: np.ndarray
    n_in_image: int          # candidate stars inside the image (before the brightness/mask selection)


def choose_stars(exp, stars: pd.DataFrame, cfg) -> StarSet:
    """Brightest unsaturated stars in this exposure, at most cfg.psf_max_stars (deterministic)."""
    ra, dec = propagate(stars.ra, stars.dec, stars.pmra, stars.pmdec, stars.ref_epoch, exp.mjd)
    x, y = exp.world_to_pix(ra, dec)
    g = stars.phot_g_mean_mag.to_numpy(float)
    h, w = exp.shape
    edge = cfg.psf_stamp_halfsize_pix + 2
    inside = np.flatnonzero((x >= edge) & (x <= w - 1 - edge) & (y >= edge) & (y <= h - 1 - edge))
    limit = cfg.psf_max_stars if cfg.psf_max_stars and cfg.psf_max_stars > 0 else len(inside)
    keep = []
    for i in inside[np.argsort(g[inside], kind="stable")]:        # brightest (smallest G) first
        xi, yi = int(round(x[i])), int(round(y[i]))
        if (exp.ivar[yi - 2:yi + 3, xi - 2:xi + 3] > 0).all():   # no masked/saturated core pixels
            keep.append(i)
            if len(keep) >= limit:
                break
    k = np.array(keep, int)
    zones = exp.zones_for(x[k], y[k]) if len(k) else np.zeros(0, int)
    return StarSet(x[k], y[k], zones, g[k], len(inside))


def fit_star_stamps(exp, ss: StarSet, corr: PsfCorrection, cfg) -> dict:
    """Independent flux + local-background fit of every star on its own stamp (closed form)."""
    hs = cfg.psf_stamp_halfsize_pix
    N = 2 * hs + 1
    n = len(ss.x)
    out = {k: np.zeros(n) for k in ("flux", "bg", "chi2", "ndof", "snr")}
    out["data"] = np.zeros((n, N, N))
    out["model"] = np.zeros((n, N, N))     # flux * template (no background)
    out["r"] = np.zeros((n, N, N))         # pixel distance from the star
    for k in range(n):
        t = render_template(exp.epsf.stamp(ss.zones[k]), exp.epsf.ovsmp, ss.x[k], ss.y[k], POINT,
                            exp.cd_arcsec, hs=hs, corr=corr)
        sl = (slice(t.iy0, t.iy0 + N), slice(t.ix0, t.ix0 + N))
        d, wt, T = exp.flux[sl], exp.ivar[sl], t.stamp
        S, St, Stt = wt.sum(), (wt * T).sum(), (wt * T * T).sum()
        Sd, Std = (wt * d).sum(), (wt * T * d).sum()
        det = Stt * S - St ** 2
        if det <= 0:
            out["chi2"][k] = np.inf
            continue
        f = (Std * S - St * Sd) / det
        b = (Stt * Sd - St * Std) / det
        res = d - f * T - b
        out["flux"][k], out["bg"][k] = f, b
        out["chi2"][k] = (wt * res * res).sum()
        out["ndof"][k] = max(int((wt > 0).sum()) - 2, 1)
        out["snr"][k] = f * np.sqrt(det / S) if S > 0 else 0.0     # var(f) = S/det
        out["data"][k], out["model"][k] = d - b, f * T
        yy, xx = np.mgrid[t.iy0:t.iy0 + N, t.ix0:t.ix0 + N]
        out["r"][k] = np.hypot(xx - ss.x[k], yy - ss.y[k])
    return out


def _robust_cost(fit: dict) -> float:
    cr = fit["chi2"] / np.maximum(fit["ndof"], 1)
    cr = np.where(np.isfinite(cr), cr, 1e6)
    return float(np.sum(2.0 * (np.sqrt(1.0 + cr) - 1.0)))


def _median_chi2(fit: dict) -> float:
    cr = fit["chi2"] / np.maximum(fit["ndof"], 1)
    return float(np.median(cr[np.isfinite(cr)])) if np.isfinite(cr).any() else float("nan")


def refine(exp, stars: pd.DataFrame, cfg) -> dict:
    """{'corr', 'n_in_image', 'n_stars', 'chi2_before', 'chi2_after', 'wave_um'...} for one exposure.
    chi2_* are median reduced chi^2 per star."""
    ss = choose_stars(exp, stars, cfg)
    base = {"n_in_image": int(ss.n_in_image), "n_stars": int(len(ss.x)),
            "wave_um": float(np.median(exp.epsf.cwave)),
            "wave_min": float(np.min(exp.epsf.cwave)), "wave_max": float(np.max(exp.epsf.cwave))}
    if len(ss.x) < cfg.psf_min_stars:
        return {"corr": PsfCorrection(), "chi2_before": np.nan, "chi2_after": np.nan, **base}

    def corr_of(p):
        return PsfCorrection(scale=float(np.exp(p[0])), dx=float(p[1]), dy=float(p[2]))

    def cost(p):
        return _robust_cost(fit_star_stamps(exp, ss, corr_of(p), cfg))

    before = _median_chi2(fit_star_stamps(exp, ss, PsfCorrection(), cfg))
    opt = minimize(cost, [0, 0, 0], method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=1e-3, maxiter=200,
                                initial_simplex=np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])))
    corr = corr_of(opt.x)
    after = _median_chi2(fit_star_stamps(exp, ss, corr, cfg))
    return {"corr": corr, "chi2_before": before, "chi2_after": after, **base}
