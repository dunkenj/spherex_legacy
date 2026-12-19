"""Gaia star lists for PSF fitting (cached; fetched once per footprint chunk)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

GAIA_ADQL = """
SELECT source_id, ra, dec, pmra, pmdec, parallax, phot_g_mean_mag, phot_bp_mean_mag,
       phot_rp_mean_mag, ruwe, phot_variable_flag, duplicated_source
FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius}))
  AND phot_g_mean_mag BETWEEN {gmin} AND {gmax}
"""
GAIA_DR3_EPOCH = 2016.0


def fetch_gaia(ra, dec, radius_deg, gmag_range, cache_dir) -> pd.DataFrame:
    """Gaia DR3 cone via astroquery.gaia, cached as parquet keyed on the query."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{ra:.5f}{dec:.5f}{radius_deg:.4f}{gmag_range}".encode()).hexdigest()[:16]
    path = cache_dir / f"gaia_dr3_{key}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from astroquery.gaia import Gaia  # lazy: network only when needed

    q = GAIA_ADQL.format(ra=ra, dec=dec, radius=radius_deg, gmin=gmag_range[0], gmax=gmag_range[1])
    df = Gaia.launch_job_async(q).get_results().to_pandas()
    df["ref_epoch"] = GAIA_DR3_EPOCH
    df.to_parquet(path)
    return df


def gaia_from_ls(model: pd.DataFrame, gmag_range) -> pd.DataFrame:
    """Offline fallback: Gaia-matched stars already carried by the LS catalogue."""
    m = model[model.is_gaia & model.gaia_g.between(*gmag_range)]
    return pd.DataFrame(
        {
            "source_id": m.src_id,
            "ra": m.ra,
            "dec": m.dec,
            "pmra": m.pmra,
            "pmdec": m.pmdec,
            "parallax": m.parallax,
            "phot_g_mean_mag": m.gaia_g,
            "ruwe": np.nan,
            "ref_epoch": m.ref_epoch,
        }
    ).reset_index(drop=True)
