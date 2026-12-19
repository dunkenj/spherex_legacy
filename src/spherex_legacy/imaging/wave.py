"""Per-pixel wavelength from the WCS-WAVE extension (IRSA SPHEREx intro tutorial).

WCS-WAVE is a one-row binary table with columns X, Y (11 control points each, parent-image pixels
1..2040) and VALUES with shape (11, 11, 2): central wavelength and bandwidth [micron] at each
control point. The axis order of VALUES (y,x vs x,y) is not stated on the tutorial page, so
`WaveMap` tests both orientations against the zone wavelengths (EPSF CWAVE) and refuses to be used
if neither agrees.
Interpolation is bilinear in parent-image pixel coordinates; the zone CWAVE is a coarse fallback
(21x21 zones, ~100 px, i.e. a sizeable fraction of a channel width).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator


class WaveMap:
    """Wavelength and bandwidth over the detector, from the image's WCS-WAVE table."""

    def __init__(self, xcp, ycp, values):
        self.xcp, self.ycp = np.asarray(xcp, float), np.asarray(ycp, float)
        v = np.asarray(values, float)
        if v.ndim != 3 or v.shape[-1] != 2:
            if v.ndim == 3 and v.shape[0] == 2:
                v = np.moveaxis(v, 0, -1)
            else:
                raise ValueError(f"unexpected WCS-WAVE VALUES shape {v.shape}")
        self.values = v
        self.orientation = "yx"  # VALUES[iy, ix]; set by validate()

    @classmethod
    def from_hdu(cls, hdu):
        """Build a WaveMap from the WCS-WAVE FITS table HDU."""
        d = hdu.data
        return cls(
            np.asarray(d["X"][0]).ravel(),
            np.asarray(d["Y"][0]).ravel(),
            np.asarray(d["VALUES"][0]),
        )

    def orientations(self) -> tuple[str, ...]:
        """VALUES orientations consistent with the control-point counts. Tables need not be square
        (e.g. 9 X by 14 Y points, stored as VALUES[14, 9, 2]); then only one orientation fits.
        """
        ny_nx = (len(self.ycp), len(self.xcp))
        out = []
        if self.values.shape[:2] == ny_nx:
            out.append("yx")
        if self.values.shape[:2] == ny_nx[::-1]:
            out.append("xy")
        return tuple(out)

    def _interp(self, orientation):
        v = self.values
        if orientation == "yx":
            pts, arr = (self.ycp, self.xcp), v
        else:
            pts, arr = (self.xcp, self.ycp), v
        fn = [
            RegularGridInterpolator(pts, arr[..., k], bounds_error=False, fill_value=None)
            for k in (0, 1)
        ]
        return fn, orientation

    def at(self, x_parent0, y_parent0):
        """Wavelength, bandwidth at 0-based parent-image pixel coordinates."""
        x = np.atleast_1d(np.asarray(x_parent0, float)) + 1.0  # control points are 1-based
        y = np.atleast_1d(np.asarray(y_parent0, float)) + 1.0
        fn, _ = self._interp(self.orientation)
        q = np.c_[y, x] if self.orientation == "yx" else np.c_[x, y]
        return fn[0](q), fn[1](q)

    def validate(self, epsf, tol_bw: float = 1.0) -> bool:
        """Pick the VALUES orientation that agrees with the zone wavelengths; True if one does."""
        zx, zy, zw = epsf.xcenter, epsf.ycenter, epsf.cwave
        bw = float(np.nanmedian(epsf.cband)) or 0.03
        best, best_rms = None, np.inf
        for o in self.orientations():
            self.orientation = o
            w, _ = self.at(zx, zy)
            rms = float(np.sqrt(np.nanmean((w - zw) ** 2)))
            if rms < best_rms:
                best, best_rms = o, rms
        self.orientation = best or "yx"
        self.rms_vs_zone = best_rms
        return bool(np.isfinite(best_rms) and best_rms < tol_bw * bw * 3)
