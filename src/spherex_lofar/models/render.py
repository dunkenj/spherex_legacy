"""Render unit-flux, PSF-convolved source templates on SPHEREx pixels.

Pixel centres sit at integer (0-based) coordinates. Each pixel is sampled on an os x os fine grid
(os = ePSF oversampling). Point sources: the ePSF is interpolated onto the fine grid at the source
position. Extended sources: a fine-grid Sersic profile is convolved with the ePSF (FFT) and binned.
The ePSF is assumed to peak at its central sample and to sample 1/os pixel per element.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
from scipy.special import gamma, gammainc

from .morphology import ls_shape_to_q_theta


@dataclass
class PsfCorrection:
    """Per-exposure empirical correction of the pipeline ePSF (width scale, centroid shift in pixels)."""
    scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0


@dataclass
class Template:
    ix0: int
    iy0: int
    stamp: np.ndarray        # (N, N), fraction of unit flux per pixel

    @property
    def total(self) -> float:
        return float(self.stamp.sum())


def sersic_b(n: float) -> float:
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n ** 2)


def _fine_axes(ix0, iy0, N, os):
    f = (np.arange(N * os) + 0.5) / os - 0.5
    return ix0 + f, iy0 + f


def _psf_on_fine(psf, os, xf, yf, xs, ys, corr: PsfCorrection):
    c = (psf.shape[1] - 1) / 2.0
    s = corr.scale
    dx = (xf[None, :] - xs - corr.dx) / s
    dy = (yf[:, None] - ys - corr.dy) / s
    coords = np.array([c + dy * os + 0 * dx, c + dx * os + 0 * dy])
    vals = map_coordinates(psf, coords, order=3, mode="constant", cval=0.0)
    return vals / s ** 2   # flux-conserving under width rescale


def _ell_radius(dpx, dpy, cd_arcsec, q, th):
    """Elliptical (major-axis) radius in arcsec of pixel offsets (dpx, dpy) from the centre."""
    xi = cd_arcsec[0, 0] * dpx + cd_arcsec[0, 1] * dpy
    eta = cd_arcsec[1, 0] * dpx + cd_arcsec[1, 1] * dpy
    xm = xi * np.cos(th) + eta * np.sin(th)
    ym = -xi * np.sin(th) + eta * np.cos(th)
    return np.sqrt(xm ** 2 + (ym / q) ** 2)


# Sersic sampling (see _fine_profile): core radius in fine cells, sub-sampled zone radius in fine
# cells, and sub-samples per fine-cell axis there.
CORE_R_CELLS = 0.5
SUB_R_CELLS = 3.0
SUB_N = 8


def _fine_profile(xf, yf, xs, ys, cd_arcsec, comp, cell_area, flip):
    """Unit-total Sersic profile integrated over the fine cells (flux per fine cell).

    Point-sampling fails for cuspy profiles: the n=4 surface brightness rises ~2000x inside r_e/1000,
    so a fine-cell centre landing near the source centre inflates the cell (and template) flux by up
    to ~100x, depending on sub-pixel phase. Instead:
      * core (elliptical radius < CORE_R_CELLS fine cells): its exact enclosed flux
        P(2n, b (r_c/r_e)^(1/n)) is deposited bilinearly at the true centre (flux and centroid kept);
      * cells within SUB_R_CELLS of the centre: the profile outside the core is averaged over
        SUB_N x SUB_N sub-samples (steep but finite there);
      * elsewhere: cell-centre sampling (smooth).
    """
    n, r, e1, e2 = comp
    q, th = ls_shape_to_q_theta(e1, e2, flip)
    b = sersic_b(n)
    ie = 1.0 / (2 * np.pi * n * r ** 2 * q * np.exp(b) * b ** (-2 * n) * gamma(2 * n))
    cell = np.sqrt(cell_area)                       # fine-cell size, arcsec
    r_c = CORE_R_CELLS * cell

    def sb(rad):                                    # surface brightness outside the core, 0 inside
        return np.where(rad >= r_c, ie * np.exp(-b * ((rad / r) ** (1.0 / n) - 1.0)), 0.0)

    dpx, dpy = (xf[None, :] - xs) + 0 * yf[:, None], (yf[:, None] - ys) + 0 * xf[None, :]
    rad = _ell_radius(dpx, dpy, cd_arcsec, q, th)
    prof = sb(rad) * cell_area

    # sub-sample cells near the centre (distance measured in fine cells, circular, generous)
    os_ = 1.0 / (xf[1] - xf[0])                      # fine cells per pixel
    near = np.hypot(dpx, dpy) * os_ < SUB_R_CELLS + 1.0
    if near.any():
        o = ((np.arange(SUB_N) + 0.5) / SUB_N - 0.5) / os_
        ox, oy = np.meshgrid(o, o)
        sx = dpx[near][:, None] + ox.ravel()[None, :]
        sy = dpy[near][:, None] + oy.ravel()[None, :]
        prof[near] = sb(_ell_radius(sx, sy, cd_arcsec, q, th)).mean(axis=1) * cell_area

    # analytic core, deposited bilinearly at the centre in fine-cell index space
    lc = gammainc(2 * n, b * (r_c / r) ** (1.0 / n))
    kx = (xs - xf[0]) * os_
    ky = (ys - yf[0]) * os_
    jx, jy = int(np.floor(kx)), int(np.floor(ky))
    fx, fy = kx - jx, ky - jy
    for (ddy, wy) in ((0, 1 - fy), (1, fy)):
        for (ddx, wx) in ((0, 1 - fx), (1, fx)):
            iy, ix = jy + ddy, jx + ddx
            if 0 <= iy < prof.shape[0] and 0 <= ix < prof.shape[1]:
                prof[iy, ix] += lc * wy * wx
    return prof


def stamp_halfsize(base_hs: int, r_arcsec: float, pix_arcsec: float) -> int:
    return max(base_hs, int(np.ceil(6.0 * r_arcsec / pix_arcsec)))


def render_template(psf, os, xs, ys, comps, cd_arcsec, hs=7, point_r=1.0,
                    corr: PsfCorrection | None = None, flip=False) -> Template:
    """comps: list of (n, r_arcsec, e1, e2, w). Returns the template for one source."""
    corr = corr or PsfCorrection()
    rmax = max([c[1] for c in comps if c[4] > 0] + [0.0])
    pix = float(np.sqrt(abs(np.linalg.det(cd_arcsec))))
    hs = stamp_halfsize(hs, rmax, pix)
    N = 2 * hs + 1
    ix0, iy0 = int(round(xs)) - hs, int(round(ys)) - hs
    xf, yf = _fine_axes(ix0, iy0, N, os)
    cell_area = abs(np.linalg.det(cd_arcsec)) / os ** 2
    fine = np.zeros((N * os, N * os))
    psf_fine_pt = None
    for (n, r, e1, e2, w) in comps:
        if w <= 0:
            continue
        if n <= 0 or r < point_r:
            if psf_fine_pt is None:
                psf_fine_pt = _psf_on_fine(psf, os, xf, yf, xs, ys, corr)
            fine += w * psf_fine_pt
        else:
            prof = _fine_profile(xf, yf, xs, ys, cd_arcsec, (n, r, e1, e2), cell_area, flip)
            k = fftconvolve(prof, _centred_psf(psf, corr, os), mode="same")
            fine += w * k
    stamp = fine.reshape(N, os, N, os).sum(axis=(1, 3))
    return Template(ix0, iy0, stamp)


def _centred_psf(psf, corr, os):
    if corr.scale == 1.0:
        return psf
    c = (psf.shape[1] - 1) / 2.0
    g = np.arange(psf.shape[1]) - c
    yy, xx = np.meshgrid(g, g, indexing="ij")
    out = map_coordinates(psf, [c + yy / corr.scale, c + xx / corr.scale], order=3, cval=0.0) / corr.scale ** 2
    return out
