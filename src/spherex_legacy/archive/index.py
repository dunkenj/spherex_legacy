"""Local index of SPHEREx exposures over the footprint.

One archive query per HEALPix chunk (index_chunk_nside) per release/collection; results are
stored in SQLite and never re-queried. The SIA2 column names below follow IVOA ObsCore; the
`pick` helper tolerates variants - VERIFY against a live result (run `sxforce index
--show-columns`).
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
    "ra": ["s_ra", "ra"],
    "dec": ["s_dec", "dec"],
    "version": ["provenance_version", "version"],
}


def pick(cols, names):
    """Return the first of names present in cols (case-insensitive), or None."""
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def _stem(url) -> str:
    name = Path(str(url).split("?")[0]).name
    return re.sub(r"\.fits(\.gz)?$", "", name)


def normalise_sia(tab) -> pd.DataFrame:
    """Map an IRSA SIA result table to the standard exposure-index columns."""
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
        res["obs_id"] = res["access_url"].map(_stem)
    # detector number from bandpass name (e.g. 'SPHEREx-D4') if present
    if "bandpass" in res:
        res["detector"] = (
            res["bandpass"].astype(str).str.extract(r"D(\d)", flags=re.I)[0].astype(float)
        )
    # MJD: SIA t_min/t_max are MJD in ObsCore
    if "t_min" in res and "t_max" in res:
        res["mjd"] = 0.5 * (res["t_min"].astype(float) + res["t_max"].astype(float))
    # NOTE: `obs_id` identifies an EXPOSURE and is shared by the six detector images, so it is NOT
    # a unique image key. The image key is the file name (access_url stem), made unique with the
    # bandpass.
    if "access_url" in res:
        res["image_id"] = res["access_url"].map(_stem)
        dup = res["image_id"].duplicated(keep=False)
        if dup.any() and "bandpass" in res:
            res.loc[dup, "image_id"] = (
                res.loc[dup, "image_id"] + "_" + res.loc[dup, "bandpass"].astype(str)
            )
    else:
        res["image_id"] = res["obs_id"].astype(str) + (
            "_" + res["bandpass"].astype(str) if "bandpass" in res else ""
        )
    return res.drop_duplicates("image_id").reset_index(drop=True)


class ExposureIndex:
    """SQLite table of SPHEREx exposures overlapping the footprint."""

    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(path)

    def _con(self):
        return sqlite3.connect(self.path)

    def upsert(self, df: pd.DataFrame, release: str, collection):
        """Insert or replace exposures for a release / collection."""
        df = df.copy()
        df["release"] = release
        df["collection"] = (
            ",".join(collection) if isinstance(collection, (list, tuple)) else collection
        )
        with self._con() as con:
            old = (
                pd.read_sql("SELECT * FROM exposures", con)
                if self._exists(con)
                else pd.DataFrame()
            )
            if len(old) and "image_id" not in old:  # index written by the old obs_id-keyed schema
                old = old[old["release"] != release]
            allx = pd.concat([old, df]).drop_duplicates(["release", "image_id"], keep="last")
            allx.to_sql("exposures", con, if_exists="replace", index=False)

    @staticmethod
    def _exists(con) -> bool:
        return (
            con.execute("SELECT 1 FROM sqlite_master WHERE name='exposures'").fetchone()
            is not None
        )

    def frame(self, release: str) -> pd.DataFrame:
        """Return all indexed exposures of a release as a DataFrame."""
        with self._con() as con:
            if not self._exists(con):
                return pd.DataFrame()
            return pd.read_sql("SELECT * FROM exposures WHERE release=?", con, params=(release,))


def list_collections():
    """Return the IRSA collections table (to find SPHEREx collection names)."""
    from astroquery.ipac.irsa import Irsa

    return Irsa.list_collections()


def build_index(
    cfg, cache, tile_ra, tile_dec, tile_radius_deg, show_columns=False
) -> pd.DataFrame:
    """Query IRSA (SIA2) once per coarse chunk covering the footprint tiles; cache results."""
    from astroquery.ipac.irsa import Irsa

    if not cfg.spherex_collection:
        raise SystemExit("Set `spherex_collection` in the config (see `sxforce collections`).")
    cols = (
        [cfg.spherex_collection]
        if isinstance(cfg.spherex_collection, str)
        else list(cfg.spherex_collection)
    )
    chunks = TileGrid(cfg.index_chunk_nside)
    cids = np.unique(chunks.tile_of(tile_ra, tile_dec))
    crad = chunks.radius_deg(cids) + tile_radius_deg
    cra, cdec = chunks.centers(cids)
    idx = ExposureIndex(cache.root / "exposures.sqlite")
    for cid, r, d, rad in zip(cids, cra, cdec, crad, strict=False):
        # v2: image_id schema
        key = f"v2:{cfg.spherex_release}:{','.join(cols)}:{cfg.index_chunk_nside}:{cid}"
        if cache.query_done(key):
            continue
        res = Irsa.sia.search(
            pos=(SkyCoord(r * u.deg, d * u.deg), rad * u.deg),
            collection=cols,
            maxrec=cfg.sia_maxrec,
        ).to_table()
        if len(res) >= cfg.sia_maxrec:
            raise SystemExit(
                f"chunk {cid}: archive returned {len(res)} rows = sia_maxrec; results are "
                "probably truncated. Raise `sia_maxrec` or use a larger `index_chunk_nside` "
                "(smaller chunks)."
            )
        if show_columns:
            print(res.colnames)
        df = normalise_sia(res)
        idx.upsert(df, cfg.spherex_release, cols)
        cache.record_query(key, ",".join(cols), len(df))
        print(f"chunk {cid}: {len(df)} images")
    out = idx.frame(cfg.spherex_release)
    if "detector" in out:
        print(
            "images per detector in index:",
            out.groupby(out.detector.fillna(-1).astype(int)).image_id.nunique().to_dict(),
        )
    return out
