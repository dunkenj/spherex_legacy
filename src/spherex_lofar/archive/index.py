"""Local index of SPHEREx exposures over the footprint.

One archive query per HEALPix chunk (index_chunk_nside) per release/collection; results are
stored in SQLite and never re-queried. The SIA2 column names below follow IVOA ObsCore; the
`pick` helper tolerates variants - VERIFY against a live result (run `sxforce index --show-columns`).
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord

from ..footprint.tiling import TileGrid

CANDIDATES = {
    "obs_id": ["obs_id", "obsid", "obs_publisher_did", "obs_creator_did"],
    "access_url": ["access_url"],
    "cloud_access": ["cloud_access"],
    "bandpass": ["energy_bandpassname", "em_bandpassname", "bandpass"],
    "t_min": ["t_min", "time_bounds_lower"],
    "t_max": ["t_max", "time_bounds_upper"],
    "em_min": ["em_min", "energy_bounds_lower"],
    "em_max": ["em_max", "energy_bounds_upper"],
    "s_region": ["s_region", "poly", "s_footprint"],
    "ra": ["s_ra", "ra"], "dec": ["s_dec", "dec"],
    "version": ["provenance_version", "version"],
}


def pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def normalise_sia(tab) -> pd.DataFrame:
    df = tab.to_pandas() if hasattr(tab, "to_pandas") else pd.DataFrame(tab)
    out = {}
    for key, names in CANDIDATES.items():
        c = pick(df.columns, names)
        out[key] = df[c] if c else None
    res = pd.DataFrame({k: v for k, v in out.items() if v is not None})
    for col in res.columns:
        if res[col].dtype == object:
            res[col] = res[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    if "obs_id" not in res and "access_url" in res:
        res["obs_id"] = res["access_url"].map(lambda s: Path(str(s).split("?")[0]).stem)
    # detector number from bandpass name (e.g. 'SPHEREx-D4') if present
    if "bandpass" in res:
        res["detector"] = res["bandpass"].astype(str).str.extract(r"D(\d)", flags=re.I)[0].astype(float)
    # MJD: SIA t_min/t_max are MJD in ObsCore
    if "t_min" in res and "t_max" in res:
        res["mjd"] = 0.5 * (res["t_min"].astype(float) + res["t_max"].astype(float))
    return res.drop_duplicates("obs_id").reset_index(drop=True)


class ExposureIndex:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(path)

    def _con(self):
        return sqlite3.connect(self.path)

    def upsert(self, df: pd.DataFrame, release: str, collection: str):
        df = df.copy()
        df["release"], df["collection"] = release, collection
        with self._con() as con:
            old = pd.read_sql("SELECT * FROM exposures", con) if self._exists(con) else pd.DataFrame()
            allx = pd.concat([old, df]).drop_duplicates(["release", "obs_id"], keep="last")
            allx.to_sql("exposures", con, if_exists="replace", index=False)

    @staticmethod
    def _exists(con) -> bool:
        return con.execute("SELECT 1 FROM sqlite_master WHERE name='exposures'").fetchone() is not None

    def frame(self, release: str) -> pd.DataFrame:
        with self._con() as con:
            if not self._exists(con):
                return pd.DataFrame()
            return pd.read_sql("SELECT * FROM exposures WHERE release=?", con, params=(release,))


def list_collections():
    from astroquery.ipac.irsa import Irsa
    return Irsa.list_collections()


def build_index(cfg, cache, tile_ra, tile_dec, tile_radius_deg, show_columns=False) -> pd.DataFrame:
    """Query IRSA (SIA2) once per coarse chunk covering the footprint tiles; cache results."""
    from astroquery.ipac.irsa import Irsa
    if not cfg.spherex_collection:
        raise SystemExit("Set `spherex_collection` in the config (see `sxforce collections`).")
    chunks = TileGrid(cfg.index_chunk_nside)
    cids = np.unique(chunks.tile_of(tile_ra, tile_dec))
    crad = chunks.radius_deg(cids) + tile_radius_deg
    cra, cdec = chunks.centers(cids)
    idx = ExposureIndex(cache.root / "exposures.sqlite")
    for cid, r, d, rad in zip(cids, cra, cdec, crad):
        key = f"{cfg.spherex_release}:{cfg.spherex_collection}:{cfg.index_chunk_nside}:{cid}"
        if cache.query_done(key):
            continue
        res = Irsa.query_sia(pos=(SkyCoord(r * u.deg, d * u.deg), rad * u.deg), collection=cfg.spherex_collection)
        if show_columns:
            print(res.colnames)
        df = normalise_sia(res)
        idx.upsert(df, cfg.spherex_release, cfg.spherex_collection)
        cache.record_query(key, cfg.spherex_collection, len(df))
        print(f"chunk {cid}: {len(df)} exposures")
    return idx.frame(cfg.spherex_release)
