"""Extended PSF wings beyond the pipeline ePSF stamp.

The SPHEREx ePSF stamps cover only the PSF core (radius ~3.3 native pixels). Bright-star residuals
show light continuing well beyond that: the encircled energy at 14 px is ~5-7% above the fitted
ePSF flux. Without a wing model, a template normalised to the core measures core flux rather than
total flux (bright sources are low compared with other photometry), and a bright star's wing lands
unmodelled on its neighbours and in the background.

A wing table gives, per detector, the azimuthally averaged surface brightness per pixel per unit
*core* flux as a function of radius (native pixels), measured from neighbour-subtracted bright
stars (`sxforce wings`). Beyond the last radius it continues as a power law fitted to the outer
points, out to `rmax`. Templates are
    norm * (ePSF + wing(r)),   norm = 1 (normalise="core", default) or 1 / (1 + W) ("total"),
with W the wing light per unit core flux out to rmax. With "core" the fitted flux keeps the SPHEREx
ePSF convention (to which the archive calibration is tied) and the wing is modelled only so that a
bright source's halo is not left on its neighbours and in the background; with "total" fluxes
include the wing light out to rmax (a definition: the measured wing falls only as ~r^-1.6, so it
depends on rmax). Bright sources get stamps wide enough for their wings to be modelled
(radius_for).

EN1 measurement (`sxforce wings`, 499 star profiles, S/N > 60, G 11-15.5): surface brightness per
pixel per unit core flux 2.3e-4 at 4 px, 0.8e-4 at 8 px, 0.35e-4 at 13 px, 0.18e-4 at 21 px
(bootstrap error ~0.1e-4); W(20 px) ~ 0.05. Beyond ~25 px the stacked profile flattens at ~0.15e-4,
not separable from background systematics, so the default rmax is 20 px.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GLOBAL = "all"


@dataclass
class WingProfile:
    """Radial PSF wing profile beyond the ePSF stamp for one detector."""

    r: np.ndarray  # radii (native px) of the tabulated points, increasing
    sb: np.ndarray  # surface brightness per pixel per unit core flux at r (>0)
    r_in: float  # no wing inside this radius (the ePSF holds that light)
    rmax: float  # wing (and normalisation) truncated here
    slope: float  # power-law index beyond r[-1]: sb ~ r**-slope
    # core: template per unit ePSF (core) flux | total: per unit core + wing flux
    normalise: str = "core"

    def __post_init__(self):
        rr = np.linspace(self.r_in, self.rmax, 4000)
        # wing light per unit core flux
        self.W = float(np.trapezoid(2 * np.pi * rr * self(rr), rr))
        self.core_frac = 1.0 / (1.0 + self.W)
        self.norm = self.core_frac if self.normalise == "total" else 1.0

    def __call__(self, rad):
        """Surface brightness per pixel per unit core flux at radius rad (px)."""
        rad = np.asarray(rad, float)
        lr, ls = np.log(self.r), np.log(self.sb)
        out = np.exp(np.interp(np.log(np.maximum(rad, self.r[0])), lr, ls))
        tail = rad > self.r[-1]
        out[tail] = self.sb[-1] * (rad[tail] / self.r[-1]) ** -self.slope
        out[(rad < self.r_in) | (rad > self.rmax)] = 0.0
        return out

    def radius_for(self, flux_total, level):
        """Radius (px) where a source of this total flux has wing surface brightness `level` (same
        flux unit per pixel); 0 if the wing is below `level` everywhere.
        """
        f = np.maximum(np.asarray(flux_total, float), 0.0) * self.core_frac
        rr = np.geomspace(self.r_in, self.rmax, 200)
        sbr = self(rr)
        out = np.zeros(np.shape(f))
        for k, fk in np.ndenumerate(f):
            above = np.flatnonzero(fk * sbr >= level)
            out[k] = rr[above[-1]] if len(above) else 0.0
        return out

    def pixels(self, xs, ys, ix0, iy0, N, sub=3):
        """Wing light per unit core flux on the N x N stamp at (ix0, iy0), sampled sub x sub per
        pixel.
        """
        o = (np.arange(sub) + 0.5) / sub - 0.5
        g = np.arange(N)
        px = (ix0 + g[:, None] + o[None, :]).ravel() - xs  # (N*sub,)
        py = (iy0 + g[:, None] + o[None, :]).ravel() - ys
        rad = np.hypot(py[:, None], px[None, :])
        return self(rad).reshape(N, sub, N, sub).mean(axis=(1, 3))


class WingTable:
    """Wing profiles keyed by detector (1-6), with an 'all' fallback."""

    def __init__(self, profiles: dict):
        self.profiles = profiles

    def get(self, detector) -> WingProfile:
        """Wing profile for a detector (the global profile if it has none)."""
        try:
            key = f"D{int(detector)}"
        except (TypeError, ValueError):
            key = GLOBAL
        return self.profiles.get(key) or self.profiles[GLOBAL]

    @classmethod
    def read(
        cls, path, rmax: float, r_in: float, normalise: str = "core", min_stars: int = 50
    ) -> WingTable:
        """CSV with columns key (D1..D6 / all), r (px), sb (per pixel per unit core flux)[, n
        (stars)].
        Keys measured from fewer than min_stars stars are dropped (the 'all' profile is used).
        """
        df = pd.read_csv(path)
        prof = {}
        for key, g in df.groupby("key"):
            if "n" in g and key != GLOBAL and g.n.iloc[0] < min_stars:
                continue
            g = g.sort_values("r")
            g = g[(g.r >= r_in) & (g.r <= max(rmax, 1.0) * 1.25)]
            if len(g) < 3 or (g.sb <= 0).any():
                continue
            outer = g[g.r >= 7.0] if (g.r >= 7.0).sum() >= 2 else g.tail(3)
            slope = float(-np.polyfit(np.log(outer.r), np.log(outer.sb), 1)[0])
            prof[str(key)] = WingProfile(
                g.r.to_numpy(float),
                g.sb.to_numpy(float),
                r_in,
                rmax,
                float(np.clip(slope, 1.0, 4.0)),
                normalise,
            )
        if GLOBAL not in prof:
            raise ValueError(f"{path}: no '{GLOBAL}' profile")
        return cls(prof)


def default_path() -> Path:
    """Path of the packaged default wing table."""
    return Path(__file__).parent / "data" / "wings_default.csv"


def load(cfg) -> WingTable | None:
    """Load the wing table selected by ``cfg.psf_wings`` (None when wings are off)."""
    if not cfg.psf_wings:
        return None
    path = default_path() if cfg.psf_wings in (True, "default") else Path(cfg.psf_wings)
    return WingTable.read(
        path, cfg.psf_wing_rmax_pix, cfg.psf_wing_rin_pix, cfg.psf_wing_normalise
    )
