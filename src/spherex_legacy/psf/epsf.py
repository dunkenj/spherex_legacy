"""SPHEREx ePSF table access (IRSA PSF tutorial).

The PSF extension 'EPSF' is a binary table with one row per spatial zone (21x21 = 441 for
version >= 7.0), columns BINX BINY XCENTER YCENTER XWIDTH YWIDTH NSTAR NEFF_MEAN CWAVE CBAND EPSF,
EPSF being a 33x33 array oversampled by OVSMPX/OVSMPY (=5). Zone geometry is taken from the table
columns, NOT from header keywords (IRSA reported a header error describing the zones, Mar 2026).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EpsfTable:
    """The SPHEREx ePSF table: oversampled PSFs at a grid of detector zones."""

    xcenter: np.ndarray  # parent-image pixel coordinates of zone centres
    ycenter: np.ndarray
    epsf: np.ndarray  # (nzone, ny, nx)
    cwave: np.ndarray  # micron
    cband: np.ndarray  # micron
    ovsmp: int = 5
    _kernels: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def from_hdu(cls, hdu) -> EpsfTable:
        """Read an ePSF table from its FITS HDU."""
        d = hdu.data
        arr = np.asarray(d["EPSF"], float)
        if arr.ndim == 2:  # flattened 1089 -> 33x33
            n = int(round(np.sqrt(arr.shape[1])))
            arr = arr.reshape(-1, n, n)
        ov = int(hdu.header.get("OVSMPX", 5))
        return cls(
            np.asarray(d["XCENTER"], float),
            np.asarray(d["YCENTER"], float),
            arr,
            np.asarray(d["CWAVE"], float),
            np.asarray(d["CBAND"], float),
            ov,
        )

    def nearest_zone(self, x_parent, y_parent) -> np.ndarray:
        """Index of the nearest zone for each (parent-image pixel) position."""
        x = np.atleast_1d(x_parent)[:, None]
        y = np.atleast_1d(y_parent)[:, None]
        d2 = (x - self.xcenter[None]) ** 2 + (y - self.ycenter[None]) ** 2
        return d2.argmin(axis=1)

    def kernel(self, zone: int):
        """Unit-sum ePSF of a zone with cached spline coefficients (models.render.PsfKernel)."""
        k = self._kernels.get(int(zone))
        if k is None:
            from ..models.render import PsfKernel

            k = PsfKernel(self.stamp(zone))
            self._kernels[int(zone)] = k
        return k

    def stamp(self, zone: int, normalise: bool = True) -> np.ndarray:
        """Oversampled ePSF of a zone, normalised to unit sum by default."""
        s = self.epsf[zone].copy()
        if normalise:
            # ASSUMPTION: unit-sum over the 33x33 stamp; verify pipeline normalisation
            s /= s.sum()
        return s


def cutout_to_parent_pixels(x_cut, y_cut, header) -> tuple:
    """0-based cutout pixel -> 0-based parent-image pixel, per the IRSA PSF tutorial:
    x_orig = 1 + x_cut - CRPIX1A.  (For a full image CRPIX1A = 1 so this is the identity.)
    """
    return 1.0 + np.asarray(x_cut) - header["CRPIX1A"], 1.0 + np.asarray(y_cut) - header["CRPIX2A"]
