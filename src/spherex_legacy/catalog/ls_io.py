"""Read Legacy Surveys Tractor/sweep catalogues into the internal model schema.

Release differences handled here (VERIFY against the data model of the files you use):
  DR8 : types PSF/REX/EXP/DEV/COMP(/DUP); shapes in shapeexp_* and shapedev_*; fracdev for COMP.
  DR9+: types PSF/REX/EXP/DEV/SER(/DUP); shape_r/e1/e2 and sersic (DR9, DR10, DR11).
Gaia-matched sources (ref_cat 'G2' = Gaia DR2, 'GE' = EDR3, 'G3' = DR3; DR9, DR10 and DR11 use
them in that order) carry pmra/pmdec/ref_epoch.
"""

from __future__ import annotations

import glob
import warnings

import numpy as np
import pandas as pd
from astropy.table import Table, vstack
from astropy.units import UnitsWarning

from .schema import FLUX_COLUMNS, LS_REF_EPOCH, NORTH_DEC_MIN

NEEDED_COMMON = ["brickname", "objid", "ra", "dec", "type", "brick_primary"]
OPTIONAL = [
    "ref_cat",
    "ref_id",
    "pmra",
    "pmdec",
    "parallax",
    "ref_epoch",
    "maskbits",
    "gaia_phot_g_mean_mag",
    "fracdev",
    "sersic",
    "shape_r",
    "shape_e1",
    "shape_e2",
    "shapeexp_r",
    "shapeexp_e1",
    "shapeexp_e2",
    "shapedev_r",
    "shapedev_e1",
    "shapedev_e2",
] + FLUX_COLUMNS


def read_tables(patterns) -> Table:
    """Read and stack every FITS/Parquet file matching the glob pattern(s)."""
    files = []
    for p in [patterns] if isinstance(patterns, str) else patterns:
        files += sorted(glob.glob(str(p)))
    if not files:
        raise FileNotFoundError(f"No catalogue files match {patterns}")
    tabs = []
    for f in files:
        with warnings.catch_warnings():  # Tractor files use non-FITS units (nanomaggies, ...)
            warnings.simplefilter("ignore", UnitsWarning)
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
            return (
                _col(df, f"shape{which}_r", 0.0),
                _col(df, f"shape{which}_e1", 0.0),
                _col(df, f"shape{which}_e2", 0.0),
            )
        return _col(df, "shape_r", 0.0), _col(df, "shape_e1", 0.0), _col(df, "shape_e2", 0.0)

    r_e, e1_e, e2_e = shape("", "exp")
    r_d, e1_d, e2_d = shape("", "dev")
    sers = _col(df, "sersic", 1.0) if release != "dr8" else np.ones(len(df))
    fdev = np.nan_to_num(_col(df, "fracdev", 0.0))

    n1 = np.select(
        [t == "PSF", t == "REX", t == "EXP", t == "DEV", t == "SER", t == "COMP"],
        [0.0, 1.0, 1.0, 4.0, sers, 1.0],
        default=0.0,
    )
    r1 = np.select([t == "PSF", t == "DEV", t == "COMP"], [0.0, r_d, r_e], default=r_e)
    e11 = np.select(
        [t == "PSF", t == "REX", t == "DEV", t == "COMP"], [0, 0, e1_d, e1_e], default=e1_e
    )
    e21 = np.select(
        [t == "PSF", t == "REX", t == "DEV", t == "COMP"], [0, 0, e2_d, e2_e], default=e2_e
    )
    # DR8 COMP: exp component first (weight 1-fracdev), dev second (fracdev)
    is_comp = t == "COMP"
    # use the DEV shape for non-COMP dev, so for COMP comp1=exp, comp2=dev
    r1 = np.where(t == "DEV", r_d, r1)
    w1 = np.where(is_comp, 1.0 - fdev, 1.0)
    out = pd.DataFrame(
        {
            "src_id": df["brickname"].astype(str).str.strip()
            + "_"
            + df["objid"].astype(int).astype(str),
            "brickname": df["brickname"].astype(str).str.strip(),
            "objid": df["objid"].astype(int),
            "ra": df["ra"].astype(float),
            "dec": df["dec"].astype(float),
            "ls_type": t,
            "c1_n": n1,
            "c1_r": np.nan_to_num(r1),
            "c1_e1": np.nan_to_num(e11),
            "c1_e2": np.nan_to_num(e21),
            "c1_w": w1,
            "c2_n": np.where(is_comp, 4.0, 0.0),
            "c2_r": np.where(is_comp, np.nan_to_num(r_d), 0.0),
            "c2_e1": np.where(is_comp, np.nan_to_num(e1_d), 0.0),
            "c2_e2": np.where(is_comp, np.nan_to_num(e2_d), 0.0),
            "c2_w": np.where(is_comp, fdev, 0.0),
        }
    )
    ref_cat = pd.Series(_col(df, "ref_cat", "")).astype(str).str.strip()
    out["is_gaia"] = ref_cat.isin(["G2", "GE", "G3"]).to_numpy()
    out["pmra"] = np.where(out["is_gaia"], _col(df, "pmra"), 0.0)
    out["pmdec"] = np.where(out["is_gaia"], _col(df, "pmdec"), 0.0)
    out["parallax"] = np.where(out["is_gaia"], _col(df, "parallax"), np.nan)
    ref_ep = _col(df, "ref_epoch", np.nan)
    out["ref_epoch"] = np.where(
        np.isfinite(ref_ep) & (ref_ep > 1900), ref_ep, LS_REF_EPOCH[release]
    )
    out["gaia_g"] = _col(df, "gaia_phot_g_mean_mag")
    out["maskbits"] = _col(df, "maskbits", 0)
    for c in FLUX_COLUMNS:
        out[c] = _col(df, c)
    out["owned"] = False
    return out


def load_model_catalog(patterns, release: str) -> pd.DataFrame:
    """Read Legacy Surveys sweep/tractor files and normalise them to the model schema."""
    raw = read_tables(patterns).to_pandas()
    for c in raw.columns:  # FITS byte strings
        if raw[c].dtype == object:
            raw[c] = raw[c].map(lambda v: v.decode().strip() if isinstance(v, bytes) else v)
    return normalise(raw, release)


def photsys_mask(ra, dec, photsys: str) -> np.ndarray:
    """Sources belonging to one LS photometric system (DR8/DR9 convention: north = Dec >= 32.375
    and Galactic b > 0). photsys = none keeps everything (e.g. DR10, or a catalogue from one system
    only).
    """
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if photsys in (None, "none"):
        return np.ones(len(ra), bool)
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    b = SkyCoord(ra * u.deg, dec * u.deg).galactic.b.deg
    north = (dec >= NORTH_DEC_MIN) & (b > 0)
    if photsys == "north":
        return north
    if photsys == "south":
        return ~north
    raise ValueError(f"photsys must be none, north or south, got {photsys!r}")


def in_box(ra, dec, box) -> np.ndarray:
    """box = [ra_min, ra_max, dec_min, dec_max] (deg; ra_min > ra_max wraps through 0)."""
    ra, dec = np.asarray(ra, float) % 360, np.asarray(dec, float)
    r0, r1, d0, d1 = (float(v) for v in box)
    r0, r1 = r0 % 360, r1 % 360
    in_ra = (ra >= r0) & (ra < r1) if r0 <= r1 else (ra >= r0) | (ra < r1)
    return in_ra & (dec >= d0) & (dec < d1)


def build_model(
    model_catalog,
    release: str,
    owned_box=None,
    margin_catalogs=(),
    photsys="none",
    file_regions: dict | None = None,
) -> pd.DataFrame:
    """The modelled catalogue: sources of `model_catalog` are owned (measured and reported) if
    inside owned_box (all of them if None); everything else, plus `margin_catalogs`, is modelled
    only.
    Duplicate src_id (a margin file overlapping the main one) keeps the owned copy.
    `file_regions` (file -> north | south) mixing both regions: each file keeps only the sources
    of its own region (north and south files overlap near the boundary).
    """
    if file_regions and len(set(file_regions.values())) > 1:
        parts = []
        for reg in sorted(set(file_regions.values())):
            sub = load_model_catalog(
                [f for f in model_catalog if file_regions.get(f) == reg], release
            )
            parts.append(sub[photsys_mask(sub.ra, sub.dec, reg)])
        own = pd.concat(parts, ignore_index=True)
    else:
        own = load_model_catalog(model_catalog, release)
    own["owned"] = in_box(own.ra, own.dec, owned_box) if owned_box is not None else True
    parts = [own]
    if margin_catalogs:
        mar = load_model_catalog(list(margin_catalogs), release)
        mar["owned"] = False
        parts.append(mar)
    m = pd.concat(parts, ignore_index=True)
    m = m.sort_values("owned", ascending=False).drop_duplicates("src_id").reset_index(drop=True)
    return m[photsys_mask(m.ra, m.dec, photsys)].reset_index(drop=True)
