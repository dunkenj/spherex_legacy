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
from scipy.special import gamma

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


def _fine_profile(xf, yf, xs, ys, cd_arcsec, comp, cell_area, flip):
    n, r, e1, e2 = comp
    q, th = ls_shape_to_q_theta(e1, e2, flip)
    dpx, dpy = (xf[None, :] - xs) + 0 * yf[:, None], (yf[:, None] - ys) + 0 * xf[None, :]
    xi = cd_arcsec[0, 0] * dpx + cd_arcsec[0, 1] * dpy
    eta = cd_arcsec[1, 0] * dpx + cd_arcsec[1, 1] * dpy
    xm = xi * np.cos(th) + eta * np.sin(th)
    ym = -xi * np.sin(th) + eta * np.cos(th)
    rad = np.sqrt(xm ** 2 + (ym / q) ** 2)
    b = sersic_b(n)
    ie = 1.0 / (2 * np.pi * n * r ** 2 * q * np.exp(b) * b ** (-2 * n) * gamma(2 * n))
    return ie * np.exp(-b * ((rad / r) ** (1.0 / n) - 1.0)) * cell_area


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
