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
    """Nested HEALPix tiles, optionally rotated in RA by ra_offset_deg (tile boundaries move; used
    to test that results do not depend on where the boundaries fall).
    """

    def __init__(self, nside: int, ra_offset_deg: float = 0.0):
        self.nside = nside
        self.off = float(ra_offset_deg)
        self.hp = HEALPix(nside=nside, order="nested", frame=ICRS())

    def _to(self, ra):
        return (np.asarray(ra) + self.off) % 360.0

    def _from(self, lon):
        return (lon.to_value(u.deg) - self.off) % 360.0

    def tiles_in_cone(self, ra, dec, radius_deg):
        """Tiles overlapping a cone (deg)."""
        return np.asarray(
            self.hp.cone_search_lonlat(self._to(ra) * u.deg, dec * u.deg, radius_deg * u.deg)
        )

    def tile_of(self, ra, dec):
        """HEALPix tile index of each (ra, dec) in deg."""
        return np.asarray(self.hp.lonlat_to_healpix(self._to(ra) * u.deg, np.asarray(dec) * u.deg))

    def centers(self, ids):
        """(ra, dec) in deg of the tile centres."""
        lon, lat = self.hp.healpix_to_lonlat(np.asarray(ids))
        return self._from(lon), lat.to_value(u.deg)

    def corners(self, ids):
        """(n,4) arrays of corner ra, dec in deg."""
        lon, lat = self.hp.boundaries_lonlat(np.asarray(ids), 1)
        return self._from(lon), lat.to_value(u.deg)

    def radius_deg(self, ids):
        """Circumradius of each tile about its centre."""
        ids = np.atleast_1d(ids)
        cra, cdec = self.centers(ids)
        lra, ldec = self.corners(ids)
        a = _xyz(cra, cdec)[:, None, :]
        b = np.stack([_xyz(lra[:, k], ldec[:, k]) for k in range(lra.shape[1])], axis=1)
        cosang = np.clip((a * b).sum(-1), -1, 1)
        return np.rad2deg(np.arccos(cosang)).max(axis=1)


def roi_reach_deg(tile_radius_deg, margin_arcsec: float):
    """Distance from a tile centre within which sources can matter to its fit (deg).

    The fit region is the tile's pixel bounding box (up to ~1.5 x its circumradius from the
    centre) plus the margin, and a source just outside still spreads its template (2') into it.
    """
    return 1.5 * np.asarray(tile_radius_deg) + margin_arcsec / 3600 + 2.0 / 60


class SourceIndex:
    """KD-tree over a catalogue for cone queries."""

    def __init__(self, ra, dec):
        self.tree = cKDTree(_xyz(np.asarray(ra), np.asarray(dec)))

    def cone(self, ra, dec, radius_deg):
        """Indices of the catalogue points within radius_deg of (ra, dec)."""
        chord = 2 * np.sin(np.deg2rad(radius_deg) / 2)
        return np.asarray(
            self.tree.query_ball_point(_xyz(np.array([ra]), np.array([dec]))[0], chord), int
        )


def occupied_tiles(grid: TileGrid, ra, dec):
    """Unique tiles containing the given positions and the number in each."""
    ids, counts = np.unique(grid.tile_of(ra, dec), return_counts=True)
    return ids, counts
