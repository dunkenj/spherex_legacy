"""Read Legacy Surveys Tractor/sweep catalogues into the internal model schema.

Release differences handled here (VERIFY against the data model of the files you use):
  DR8 : types PSF/REX/EXP/DEV/COMP(/DUP); shapes in shapeexp_* and shapedev_*; fracdev for COMP.
  DR9+: types PSF/REX/EXP/DEV/SER(/DUP); shape_r/e1/e2 and sersic.
Gaia-matched sources (ref_cat 'G2' in DR8, 'GE' in DR9, 'G3' in DR10) carry pmra/pmdec/ref_epoch.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table, vstack

from .schema import FLUX_COLUMNS, LS_REF_EPOCH

NEEDED_COMMON = ["brickname", "objid", "ra", "dec", "type", "brick_primary"]
OPTIONAL = ["ref_cat", "ref_id", "pmra", "pmdec", "parallax", "ref_epoch", "maskbits",
            "gaia_phot_g_mean_mag", "fracdev", "sersic",
            "shape_r", "shape_e1", "shape_e2",
            "shapeexp_r", "shapeexp_e1", "shapeexp_e2",
            "shapedev_r", "shapedev_e1", "shapedev_e2"] + FLUX_COLUMNS


def read_tables(patterns) -> Table:
    files = []
    for p in ([patterns] if isinstance(patterns, str) else patterns):
        files += sorted(glob.glob(str(p)))
    if not files:
        raise FileNotFoundError(f"No catalogue files match {patterns}")
    tabs = []
    for f in files:
        t = Table.read(f)
        t.rename_columns(t.colnames, [c.lower() for c in t.colnames])
        keep = [c for c in NEEDED_COMMON + OPTIONAL if c in t.colnames]
        tabs.append(t[keep])
    return vstack(tabs, metadata_conflicts="silent") if len(tabs) > 1 else tabs[0]


def _col(df: pd.DataFrame, name: str, default=np.nan):
    return df[name].to_numpy() if name in df else np.full(len(df), default)


def normalise(df: pd.DataFrame, release: str) -> pd.DataFrame:
    """Raw LS dataframe (lower-case columns) -> internal model schema."""
    release = release.lower()
    df = df.copy()
    df["type"] = df["type"].astype(str).str.strip().str.upper()
    prim = df["brick_primary"].astype(bool) if "brick_primary" in df else True
    df = df[prim & (df["type"] != "DUP")].reset_index(drop=True)
    t = df["type"].to_numpy()

    def shape(prefix_dr8: str, which: str):
        # which in {"exp","dev"}; DR8 uses shapeexp_*/shapedev_*, DR9+ shape_*
        if release == "dr8":
            return (_col(df, f"shape{which}_r", 0.0), _col(df, f"shape{which}_e1", 0.0),
                    _col(df, f"shape{which}_e2", 0.0))
        return _col(df, "shape_r", 0.0), _col(df, "shape_e1", 0.0), _col(df, "shape_e2", 0.0)

    r_e, e1_e, e2_e = shape("", "exp")
    r_d, e1_d, e2_d = shape("", "dev")
    sers = _col(df, "sersic", 1.0) if release != "dr8" else np.ones(len(df))
    fdev = np.nan_to_num(_col(df, "fracdev", 0.0))

    n1 = np.select([t == "PSF", t == "REX", t == "EXP", t == "DEV", t == "SER", t == "COMP"],
                   [0.0, 1.0, 1.0, 4.0, sers, 1.0], default=0.0)
    r1 = np.select([t == "PSF", t == "DEV", t == "COMP"], [0.0, r_d, r_e], default=r_e)
    e11 = np.select([t == "PSF", t == "REX", t == "DEV", t == "COMP"], [0, 0, e1_d, e1_e], default=e1_e)
    e21 = np.select([t == "PSF", t == "REX", t == "DEV", t == "COMP"], [0, 0, e2_d, e2_e], default=e2_e)
    # DR8 COMP: exp component first (weight 1-fracdev), dev second (fracdev)
    is_comp = t == "COMP"
    # use the DEV shape for non-COMP dev, so for COMP comp1=exp, comp2=dev
    r1 = np.where(t == "DEV", r_d, r1)
    w1 = np.where(is_comp, 1.0 - fdev, 1.0)
    out = pd.DataFrame({
        "src_id": df["brickname"].astype(str).str.strip() + "_" + df["objid"].astype(int).astype(str),
        "brickname": df["brickname"].astype(str).str.strip(),
        "objid": df["objid"].astype(int),
        "ra": df["ra"].astype(float), "dec": df["dec"].astype(float),
        "ls_type": t,
        "c1_n": n1, "c1_r": np.nan_to_num(r1), "c1_e1": np.nan_to_num(e11), "c1_e2": np.nan_to_num(e21), "c1_w": w1,
        "c2_n": np.where(is_comp, 4.0, 0.0), "c2_r": np.where(is_comp, np.nan_to_num(r_d), 0.0),
        "c2_e1": np.where(is_comp, np.nan_to_num(e1_d), 0.0), "c2_e2": np.where(is_comp, np.nan_to_num(e2_d), 0.0),
        "c2_w": np.where(is_comp, fdev, 0.0),
    })
    ref_cat = pd.Series(_col(df, "ref_cat", "")).astype(str).str.strip()
    out["is_gaia"] = ref_cat.isin(["G2", "GE", "G3"]).to_numpy()
    out["pmra"] = np.where(out["is_gaia"], _col(df, "pmra"), 0.0)
    out["pmdec"] = np.where(out["is_gaia"], _col(df, "pmdec"), 0.0)
    out["parallax"] = np.where(out["is_gaia"], _col(df, "parallax"), np.nan)
    ref_ep = _col(df, "ref_epoch", np.nan)
    out["ref_epoch"] = np.where(np.isfinite(ref_ep) & (ref_ep > 1900), ref_ep, LS_REF_EPOCH[release])
    out["gaia_g"] = _col(df, "gaia_phot_g_mean_mag")
    out["maskbits"] = _col(df, "maskbits", 0)
    for c in FLUX_COLUMNS:
        out[c] = _col(df, c)
    out["is_target"] = False
    return out


def load_model_catalog(patterns, release: str) -> pd.DataFrame:
    raw = read_tables(patterns).to_pandas()
    for c in raw.columns:  # FITS byte strings
        if raw[c].dtype == object:
            raw[c] = raw[c].map(lambda v: v.decode().strip() if isinstance(v, bytes) else v)
    return normalise(raw, release)


def flag_targets(model: pd.DataFrame, targets: pd.DataFrame, cfg) -> pd.DataFrame:
    """Mark model rows that are targets. Match on (brickname, objid) if available, else position."""
    idc = cfg.target_id_columns or {}
    model = model.copy()
    if idc.get("brickname") in targets and idc.get("objid") in targets:
        key = (targets[idc["brickname"]].astype(str).str.strip() + "_" +
               targets[idc["objid"]].astype(int).astype(str))
        model["is_target"] = model["src_id"].isin(set(key))
        model["target_row"] = -1
        lookup = dict(zip(key, range(len(targets))))
        model.loc[model["is_target"], "target_row"] = model.loc[model["is_target"], "src_id"].map(lookup)
        return model
    from scipy.spatial import cKDTree
    def xyz(ra, dec):
        ra, dec = np.deg2rad(ra), np.deg2rad(dec)
        return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    tree = cKDTree(xyz(model.ra.values, model.dec.values))
    chord = 2 * np.sin(np.deg2rad(cfg.target_match_radius_arcsec / 3600) / 2)
    d, i = tree.query(xyz(targets[cfg.target_ra_col].values, targets[cfg.target_dec_col].values), distance_upper_bound=chord)
    ok = np.isfinite(d)
    model["is_target"] = False
    model["target_row"] = -1
    model.loc[i[ok], "is_target"] = True
    model.loc[i[ok], "target_row"] = np.flatnonzero(ok)
    return model
