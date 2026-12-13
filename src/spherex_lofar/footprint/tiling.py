"""HEALPix tiling of the footprint and neighbour lookup."""
from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.coordinates import ICRS
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree


def _xyz(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


class TileGrid:
    def __init__(self, nside: int):
        self.nside = nside
        self.hp = HEALPix(nside=nside, order="nested", frame=ICRS())

    def tile_of(self, ra, dec):
        return np.asarray(self.hp.lonlat_to_healpix(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg))

    def centers(self, ids):
        lon, lat = self.hp.healpix_to_lonlat(np.asarray(ids))
        return lon.to_value(u.deg), lat.to_value(u.deg)

    def corners(self, ids):
        """(n,4) arrays of corner ra, dec in deg."""
        lon, lat = self.hp.boundaries_lonlat(np.asarray(ids), 1)
        return lon.to_value(u.deg), lat.to_value(u.deg)

    def radius_deg(self, ids):
        """Circumradius of each tile about its centre."""
        ids = np.atleast_1d(ids)
        cra, cdec = self.centers(ids)
        lra, ldec = self.corners(ids)
        a = _xyz(cra, cdec)[:, None, :]
        b = np.stack([_xyz(lra[:, k], ldec[:, k]) for k in range(lra.shape[1])], axis=1)
        cosang = np.clip((a * b).sum(-1), -1, 1)
        return np.rad2deg(np.arccos(cosang)).max(axis=1)


class SourceIndex:
    """KD-tree over a catalogue for cone queries."""
    def __init__(self, ra, dec):
        self.tree = cKDTree(_xyz(np.asarray(ra), np.asarray(dec)))

    def cone(self, ra, dec, radius_deg):
        chord = 2 * np.sin(np.deg2rad(radius_deg) / 2)
        return np.asarray(self.tree.query_ball_point(_xyz(np.array([ra]), np.array([dec]))[0], chord), int)


def occupied_tiles(grid: TileGrid, ra, dec):
    ids, counts = np.unique(grid.tile_of(ra, dec), return_counts=True)
    return ids, counts
