"""Linear proper-motion propagation to an exposure epoch (parallax ignored: << 6" pixels)."""

from __future__ import annotations

import numpy as np


def mjd_to_year(mjd: float) -> float:
    """Convert MJD to a Julian year."""
    return 2000.0 + (mjd - 51544.5) / 365.25


def propagate(ra, dec, pmra, pmdec, ref_epoch, mjd):
    """ra/dec in deg; pmra includes cos(dec) (Gaia convention), mas/yr; ref_epoch in yr.
    NaN proper motions are treated as zero.
    """
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    dt = mjd_to_year(mjd) - np.asarray(ref_epoch, float)
    pmra = np.nan_to_num(np.asarray(pmra, float))
    pmdec = np.nan_to_num(np.asarray(pmdec, float))
    cosd = np.cos(np.deg2rad(dec))
    dec_new = dec + pmdec * dt / 3.6e6
    ra_new = ra + pmra * dt / 3.6e6 / np.clip(cosd, 1e-6, None)
    return ra_new % 360.0, dec_new
