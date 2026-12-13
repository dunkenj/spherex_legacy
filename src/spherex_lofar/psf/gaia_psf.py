"""Gaia-star selection and per-exposure ePSF refinement.

Pipeline ePSF is the default. `refine` fits a global width scale + centroid shift of the pipeline
ePSF to isolated Gaia stars in an exposure (stars are first fitted with the linear solver using the
pipeline ePSF, then (scale, dx, dy) are optimised on the star residuals). A full empirical
oversampled-ePSF stack (photutils EPSFBuilder) is a later milestone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from ..catalog.epoch import propagate
from ..models.render import PsfCorrection, render_template
from ..phot.linear_backend import fit_linear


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
    # isolation vs ALL Gaia sources supplied (caller passes the unfiltered list for the neighbour check)
    return g.reset_index(drop=True)


def isolation_mask(stars_ra, stars_dec, all_ra, all_dec, radius_arcsec) -> np.ndarray:
    """True where no *other* source lies within radius_arcsec (flat-sky approx, fine for small radii)."""
    cosd = np.cos(np.deg2rad(np.median(stars_dec)))
    tree = cKDTree(np.c_[np.asarray(all_ra) * cosd, np.asarray(all_dec)])
    pts = np.c_[np.asarray(stars_ra) * cosd, np.asarray(stars_dec)]
    counts = np.array([len(x) for x in tree.query_ball_point(pts, radius_arcsec / 3600.0)])
    return counts <= 1


def _star_templates(exp, xs, ys, zones, corr, cfg):
    cd = exp.cd_arcsec
    return [render_template(exp.epsf.stamp(z), exp.epsf.ovsmp, x, y, [(0.0, 0.0, 0.0, 0.0, 1.0)], cd,
                            hs=cfg.stamp_halfsize_pix, corr=corr) for x, y, z in zip(xs, ys, zones)]


def refine(exp, stars: pd.DataFrame, cfg) -> dict:
    """Return {'corr': PsfCorrection, 'n_stars', 'chi2_before', 'chi2_after'} for one exposure."""
    ra, dec = propagate(stars.ra, stars.dec, stars.pmra, stars.pmdec, stars.ref_epoch, exp.mjd)
    x, y = exp.world_to_pix(ra, dec)
    h, w = exp.shape
    m = (x > 8) & (x < w - 9) & (y > 8) & (y < h - 9)
    x, y = x[m], y[m]
    if len(x) < cfg.psf_min_stars:
        return {"corr": PsfCorrection(), "n_stars": int(len(x)), "chi2_before": np.nan, "chi2_after": np.nan}
    zones = exp.zones_for(x, y)

    def cost(p):
        corr = PsfCorrection(scale=float(np.exp(p[0])), dx=float(p[1]), dy=float(p[2]))
        tpl = _star_templates(exp, x, y, zones, corr, cfg)
        res = fit_linear(exp.flux, exp.ivar, tpl, (0, w, 0, h), nonneg=False, fit_background=True)
        return float(np.nansum(res.chi2_red * res.npix))

    c0 = cost([0, 0, 0])
    opt = minimize(cost, [0, 0, 0], method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=1e-2, maxiter=300, initial_simplex=np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])))
    p = opt.x
    corr = PsfCorrection(scale=float(np.exp(p[0])), dx=float(p[1]), dy=float(p[2]))
    return {"corr": corr, "n_stars": int(len(x)), "chi2_before": c0, "chi2_after": float(opt.fun)}
