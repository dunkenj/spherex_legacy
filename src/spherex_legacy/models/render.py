"""Render unit-flux, PSF-convolved source templates on SPHEREx pixels.

Pixel centres sit at integer (0-based) coordinates. Each pixel is sampled on an os x os fine grid
(os = ePSF oversampling). Point sources: the ePSF's cubic B-spline is evaluated on the fine grid at
the source position and summed into pixels. The fine grid is a tensor product, so this is two small
matrix products with the spline coefficients (separable; no per-point interpolation call).
Extended sources: a fine-grid Sersic profile is convolved with the ePSF (FFT) and binned.
The ePSF is assumed to peak at its central sample and to sample 1/os pixel per element.

`PsfKernel` holds one ePSF zone with its spline coefficients (and width-rescaled copies for
extended sources), so they are computed once per zone and image rather than once per source.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.signal import fftconvolve
from scipy.special import gamma, gammainc

from .morphology import ls_shape_to_q_theta


@dataclass
class PsfCorrection:
    """Per-exposure empirical correction of the pipeline ePSF (width scale, centroid shift in
    pixels).
    """

    scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0


@dataclass
class Template:
    """A rendered source template: a unit-flux stamp placed at pixel (ix0, iy0)."""

    ix0: int
    iy0: int
    stamp: np.ndarray  # (N, N), fraction of unit flux per pixel

    @property
    def total(self) -> float:
        """Sum of the stamp (flux fraction falling on the stamp)."""
        return float(self.stamp.sum())


_PAD = 3  # zero samples added around the ePSF before computing spline coefficients


class PsfKernel:
    """One ePSF zone (unit-sum stamp) with cached cubic-spline coefficients.

    The coefficients are of the zero-padded stamp (mode 'grid-constant'), so the spline is the
    ePSF continued by zeros; outside the stamp the template is 0, as with
    map_coordinates(mode='constant').
    """

    def __init__(self, psf: np.ndarray):
        self.psf = np.asarray(psf, float)
        padded = np.pad(self.psf, _PAD)
        self.coef = spline_filter(padded, order=3, mode="grid-constant")
        self.n = self.psf.shape[0]
        self._centred: dict = {}

    def centred(self, corr: PsfCorrection, os: int) -> np.ndarray:
        """ePSF rescaled in width by corr.scale about its centre (for convolution kernels)."""
        k = round(float(corr.scale), 12)
        out = self._centred.get(k)
        if out is None:
            out = _centred_psf(self.psf, corr, os)
            self._centred[k] = out
        return out


def as_kernel(psf) -> PsfKernel:
    """Wrap an ePSF array in a PsfKernel (pass a PsfKernel through)."""
    return psf if isinstance(psf, PsfKernel) else PsfKernel(psf)


def _bspline3(t):
    a = np.abs(t)
    return np.where(a < 1, 2 / 3 - a**2 + 0.5 * a**3, np.where(a < 2, (2 - a) ** 3 / 6, 0.0))


def _psf_pixels(kern: PsfKernel, os, ix0, iy0, N, xs, ys, corr):
    """Point-source template summed into the N x N pixels starting at (ix0, iy0)."""
    c = (kern.n - 1) / 2.0
    s = corr.scale
    f = (np.arange(N * os) + 0.5) / os - 0.5

    ncoef = kern.coef.shape[0]
    pix = np.repeat(np.arange(N), os)  # pixel of each fine position

    def weights(o):  # (N, ncoef): fine positions summed per pixel
        u = c + (o + f) * os / s
        ok = (u >= 0) & (u <= kern.n - 1)  # outside the stamp: 0 (mode='constant')
        u, p = u[ok], pix[ok]
        i0 = np.floor(u)
        t = u - i0
        w = np.stack(
            [
                (1 - t) ** 3 / 6,
                2 / 3 - t**2 + t**3 / 2,  # 4-tap cubic B-spline
                2 / 3 - (1 - t) ** 2 + (1 - t) ** 3 / 2,
                t**3 / 6,
            ]
        )  # at i0-1 .. i0+2
        col = i0.astype(int)[None, :] + np.arange(-1, 3)[:, None] + _PAD
        idx = (p[None, :] * ncoef + col).ravel()
        out = np.bincount(idx, w.ravel(), minlength=N * ncoef).reshape(N, ncoef)
        return out / s  # 1/s per axis = 1/s^2 flux scaling

    wy = weights(iy0 - ys - corr.dy)
    wx = weights(ix0 - xs - corr.dx)
    return wy @ kern.coef @ wx.T


def sersic_b(n: float) -> float:
    """Sersic b_n (Ciotti & Bertin 1999 expansion), so r_e encloses half the light."""
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n**2)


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
    return vals / s**2  # flux-conserving under width rescale


def _ell_radius(dpx, dpy, cd_arcsec, q, th):
    """Elliptical (major-axis) radius in arcsec of pixel offsets (dpx, dpy) from the centre."""
    xi = cd_arcsec[0, 0] * dpx + cd_arcsec[0, 1] * dpy
    eta = cd_arcsec[1, 0] * dpx + cd_arcsec[1, 1] * dpy
    xm = xi * np.cos(th) + eta * np.sin(th)
    ym = -xi * np.sin(th) + eta * np.cos(th)
    return np.sqrt(xm**2 + (ym / q) ** 2)


# Sersic sampling (see _fine_profile): core radius in fine cells, sub-sampled zone radius in fine
# cells, and sub-samples per fine-cell axis there.
CORE_R_CELLS = 0.5
SUB_R_CELLS = 3.0
SUB_N = 8


def _fine_profile(xf, yf, xs, ys, cd_arcsec, comp, cell_area, flip):
    """Unit-total Sersic profile integrated over the fine cells (flux per fine cell).

    Point-sampling fails for cuspy profiles: the n=4 surface brightness rises ~2000x inside
    r_e/1000, so a fine-cell centre landing near the source centre inflates the cell (and template)
    flux by up to ~100x, depending on sub-pixel phase. Instead:
      * core (elliptical radius < CORE_R_CELLS fine cells): its exact enclosed flux
        P(2n, b (r_c/r_e)^(1/n)) is deposited bilinearly at the true centre (flux and centroid
        kept);
      * cells within SUB_R_CELLS of the centre: the profile outside the core is averaged over
        SUB_N x SUB_N sub-samples (steep but finite there);
      * elsewhere: cell-centre sampling (smooth).
    """
    n, r, e1, e2 = comp
    q, th = ls_shape_to_q_theta(e1, e2, flip)
    b = sersic_b(n)
    ie = 1.0 / (2 * np.pi * n * r**2 * q * np.exp(b) * b ** (-2 * n) * gamma(2 * n))
    cell = np.sqrt(cell_area)  # fine-cell size, arcsec
    r_c = CORE_R_CELLS * cell

    def sb(rad):  # surface brightness outside the core, 0 inside
        return np.where(rad >= r_c, ie * np.exp(-b * ((rad / r) ** (1.0 / n) - 1.0)), 0.0)

    dpx, dpy = (xf[None, :] - xs) + 0 * yf[:, None], (yf[:, None] - ys) + 0 * xf[None, :]
    rad = _ell_radius(dpx, dpy, cd_arcsec, q, th)
    prof = sb(rad) * cell_area

    # sub-sample cells near the centre (distance measured in fine cells, circular, generous)
    os_ = 1.0 / (xf[1] - xf[0])  # fine cells per pixel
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
    for ddy, wy in ((0, 1 - fy), (1, fy)):
        for ddx, wx in ((0, 1 - fx), (1, fx)):
            iy, ix = jy + ddy, jx + ddx
            if 0 <= iy < prof.shape[0] and 0 <= ix < prof.shape[1]:
                prof[iy, ix] += lc * wy * wx
    return prof


def stamp_halfsize(base_hs: int, r_arcsec: float, pix_arcsec: float) -> int:
    """Stamp half-size (pixels), enlarged to 6 r_e for extended sources."""
    return max(base_hs, int(np.ceil(6.0 * r_arcsec / pix_arcsec)))


def render_template(
    psf,
    os,
    xs,
    ys,
    comps,
    cd_arcsec,
    hs=7,
    point_r=1.0,
    corr: PsfCorrection | None = None,
    flip=False,
    wing=None,
    wing_hs: int = 0,
) -> Template:
    """comps: list of (n, r_arcsec, e1, e2, w). Returns the template for one source.
    wing (psf.wings.WingProfile): the wing is added around the source centre and the template
    scaled by wing.norm (1: per unit ePSF flux; 1/(1+W): per unit core + wing flux); wing_hs widens
    the stamp for bright sources; the wing is added only when wing_hs > 0 (wing above the noise
    level somewhere).
    """
    corr = corr or PsfCorrection()
    kern = as_kernel(psf)
    rmax = max([c[1] for c in comps if c[4] > 0] + [0.0])
    pix = float(np.sqrt(abs(np.linalg.det(cd_arcsec))))
    hs = max(stamp_halfsize(hs, rmax, pix), int(wing_hs) if wing is not None else 0)
    N = 2 * hs + 1
    ix0, iy0 = int(round(xs)) - hs, int(round(ys)) - hs
    stamp = np.zeros((N, N))
    w_pt = sum(w for (n, r, e1, e2, w) in comps if w > 0 and (n <= 0 or r < point_r))
    if w_pt > 0:
        stamp += w_pt * _psf_pixels(kern, os, ix0, iy0, N, xs, ys, corr)
    ext = [c for c in comps if c[4] > 0 and not (c[0] <= 0 or c[1] < point_r)]
    if ext:
        xf, yf = _fine_axes(ix0, iy0, N, os)
        cell_area = abs(np.linalg.det(cd_arcsec)) / os**2
        fine = np.zeros((N * os, N * os))
        ker = kern.centred(corr, os)
        for n, r, e1, e2, w in ext:
            prof = _fine_profile(xf, yf, xs, ys, cd_arcsec, (n, r, e1, e2), cell_area, flip)
            fine += w * fftconvolve(prof, ker, mode="same")
        stamp += fine.reshape(N, os, N, os).sum(axis=(1, 3))
    if wing is not None:
        if wing_hs > 0:  # the wing reaches the noise level somewhere: model it
            stamp = stamp + sum(c[4] for c in comps if c[4] > 0) * wing.pixels(xs, ys, ix0, iy0, N)
        stamp = stamp * wing.norm
    return Template(ix0, iy0, stamp)


def _centred_psf(psf, corr, os):
    if corr.scale == 1.0:
        return psf
    c = (psf.shape[1] - 1) / 2.0
    g = np.arange(psf.shape[1]) - c
    yy, xx = np.meshgrid(g, g, indexing="ij")
    out = (
        map_coordinates(psf, [c + yy / corr.scale, c + xx / corr.scale], order=3, cval=0.0)
        / corr.scale**2
    )
    return out
