"""Primary backend: sparse linear (regularised, non-negative) forced photometry per exposure x tile.

With positions and shapes fixed the model is  d = A x + b*1 + noise,  A = PSF-convolved unit-flux
templates. We minimise
    sum_pix ivar*(d - A x - b)^2  +  sum_src prior_ivar*(x - mu)^2     subject to x >= 0
with scipy's sparse bounded least squares (lsq_linear, LSMR). Uncertainties for the *targets* come
from the local normal matrix (target + templates sharing pixels with it), i.e. marginalising over
direct neighbours; second-order neighbours are ignored (documented approximation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import lsq_linear

from ..models.render import Template


@dataclass
class FitResult:
    flux: np.ndarray
    err: np.ndarray
    chi2_red: np.ndarray
    npix: np.ndarray
    blend_frac: np.ndarray
    max_corr: np.ndarray
    valid_frac: np.ndarray
    background: float


def fit_linear(data, ivar, templates: list, roi, prior_mu=None, prior_ivar=None, targets=None,
               nonneg=True, fit_background=True) -> FitResult:
    """data/ivar: 2D arrays (uJy/pix, 1/uJy^2). roi = (x0, x1, y0, y1) half-open pixel box to fit.
    templates: list of Template (None allowed for sources off the image). targets: indices to report
    (default all)."""
    x0, x1, y0, y1 = roi
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, data.shape[1]), min(y1, data.shape[0])
    W, H = x1 - x0, y1 - y0
    nsrc = len(templates)
    targets = np.arange(nsrc) if targets is None else np.asarray(targets)
    rows, cols, vals = [], [], []
    tot = np.zeros(nsrc)
    for j, t in enumerate(templates):
        if t is None:
            continue
        tot[j] = t.total
        N = t.stamp.shape[0]
        ax0, ax1 = max(t.ix0, x0), min(t.ix0 + N, x1)
        ay0, ay1 = max(t.iy0, y0), min(t.iy0 + N, y1)
        if ax1 <= ax0 or ay1 <= ay0:
            continue
        sub = t.stamp[ay0 - t.iy0:ay1 - t.iy0, ax0 - t.ix0:ax1 - t.ix0]
        yy, xx = np.mgrid[ay0:ay1, ax0:ax1]
        rows.append(((yy - y0) * W + (xx - x0)).ravel())
        cols.append(np.full(sub.size, j))
        vals.append(sub.ravel())
    nan = np.full(len(targets), np.nan)
    if not rows:
        return FitResult(nan, nan, nan, np.zeros(len(targets), int), nan, nan, nan, np.nan)
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(W * H, nsrc))
    d = data[y0:y1, x0:x1].ravel()
    iv = ivar[y0:y1, x0:x1].ravel()
    ok = iv > 0
    sw = np.sqrt(iv)

    ncol = nsrc + (1 if fit_background else 0)
    Aw = sp.diags(sw) @ A
    if fit_background:
        Aw = sp.hstack([Aw, sp.csr_matrix(sw[:, None])], format="csr")
    dw = sw * d
    # prior rows
    if prior_ivar is not None:
        pj = np.flatnonzero(prior_ivar > 0)
        P = sp.csr_matrix((np.sqrt(prior_ivar[pj]), (np.arange(len(pj)), pj)), shape=(len(pj), ncol))
        Aaug = sp.vstack([Aw, P], format="csr")
        daug = np.concatenate([dw, np.sqrt(prior_ivar[pj]) * prior_mu[pj]])
    else:
        Aaug, daug = Aw, dw
    lb = np.full(ncol, -np.inf)
    if nonneg:
        lb[:nsrc] = 0.0
    sol = lsq_linear(Aaug, daug, bounds=(lb, np.full(ncol, np.inf)), method="trf", lsq_solver="lsmr",
                     tol=1e-8, max_iter=500)
    x = sol.x
    flux = x[:nsrc]
    bg = x[nsrc] if fit_background else 0.0

    # diagnostics per target
    model = A @ flux + bg
    resid_w = (d - model) * sw
    N = (Aw.T @ Aw).tocsr()
    if prior_ivar is not None:
        N = N + sp.diags(np.concatenate([prior_ivar, np.zeros(ncol - nsrc)]))
    N = N.tocsr()
    Acsc = A.tocsc()
    err = np.full(len(targets), np.nan)
    chi = np.full(len(targets), np.nan)
    npix = np.zeros(len(targets), int)
    blend = np.full(len(targets), np.nan)
    mcorr = np.full(len(targets), np.nan)
    vfrac = np.full(len(targets), np.nan)
    for k, i in enumerate(targets):
        s, e = Acsc.indptr[i], Acsc.indptr[i + 1]
        if e == s:
            continue
        r_i, a_i = Acsc.indices[s:e], Acsc.data[s:e]
        good = ok[r_i]
        npix[k] = int(good.sum())
        vfrac[k] = a_i[good].sum() / tot[i] if tot[i] > 0 else np.nan
        if npix[k] > 1:
            chi[k] = (resid_w[r_i][good] ** 2).sum() / (npix[k] - 1)
        # neighbours = columns sharing a row with N[i]
        nb = N.indices[N.indptr[i]:N.indptr[i + 1]]
        nb = np.union1d(nb, [i])
        Nloc = N[nb][:, nb].toarray()
        try:
            cov = np.linalg.inv(Nloc)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(Nloc)
        ii = int(np.flatnonzero(nb == i)[0])
        err[k] = np.sqrt(max(cov[ii, ii], 0.0))
        dg = np.sqrt(np.clip(np.diag(Nloc), 1e-300, None))
        C = np.abs(Nloc / np.outer(dg, dg))
        C[ii, ii] = 0
        mcorr[k] = C[ii].max() if len(nb) > 1 else 0.0
        m_other = model[r_i] - bg - a_i * flux[i]
        denom = (a_i * (m_other + a_i * flux[i])).sum()
        blend[k] = np.clip((a_i * m_other).sum() / denom, 0, 1) if denom > 0 else np.nan
    return FitResult(flux[targets], err, chi, npix, blend, mcorr, vfrac, float(bg))
