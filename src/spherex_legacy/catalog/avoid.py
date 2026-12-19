"""Bright-star and extended-galaxy avoidance: source flags and optional pixel masks.

Sources are tagged at `prepare` (model column `avoid_bits`), from
  * bright stars: Gaia DR3 (archive, cached; or the Gaia stars carried by the LS catalogue when
    gaia_source = ls) with G < avoid_star_gmax. A source within r(G) of such a star gets
    AVOID_STAR, with r(G) = avoid_star_r12_arcsec * 10**(-0.4 * (G - 12) * avoid_star_slope):
    for a PSF wing with surface brightness ~ F r^-alpha, the radius where the wing reaches a fixed
    level grows as F^(1/alpha), so slope = 1/alpha (calibrated from the measured SPHEREx wings).
  * extended galaxies: the 2MASS Extended Source Catalog (IRSA TAP, cached) and any local
    catalogues in avoid_extended_files (e.g. the Siena Galaxy Atlas). A source inside the galaxy's
    ellipse, semi-major axis scaled by avoid_gal_scale plus avoid_gal_pad_arcsec, gets
    AVOID_EXTENDED.
LS MASKBITS (BRIGHT/MEDIUM/GALAXY/CLUSTER) are carried separately (FLAG_MASKBITS).

Flags are informational: collect turns them into FLAG_BRIGHTSTAR / FLAG_EXTENDED row bits, and
the catalogue carries them per source as src_flags. Pixel masking (avoid_mask_star_gmax > 0)
additionally sets the inverse variance to 0 within avoid_mask_frac * r(G) of stars brighter than
that limit; the star itself is then not measured.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

AVOID_STAR = 1
AVOID_EXTENDED = 2

XSC_ADQL = """SELECT designation, ra, dec, r_k20fe, r_ext, k_ba, k_phi, k_m_k20fe
FROM fp_xsc WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius})) = 1"""


def star_radius_arcsec(g, cfg) -> np.ndarray:
    """Avoidance radius (arcsec) around a star of Gaia magnitude g.

    ``r = r12 * 10**(-0.4 (g - 12) slope)``, capped at ``avoid_star_rmax_arcsec``.
    """
    g = np.asarray(g, float)
    r = cfg.avoid_star_r12_arcsec * 10 ** (-0.4 * (g - 12.0) * cfg.avoid_star_slope)
    return np.minimum(r, cfg.avoid_star_rmax_arcsec)


def _cone(model):
    """(ra, dec, radius_deg) of a cone covering the model, padded by 0.1 deg."""
    ra0 = (
        float(
            np.rad2deg(
                np.arctan2(
                    np.sin(np.deg2rad(model.ra)).mean(), np.cos(np.deg2rad(model.ra)).mean()
                )
            )
        )
        % 360
    )
    dec0 = float(model.dec.mean())
    dra = ((model.ra - ra0 + 180) % 360 - 180) * np.cos(np.deg2rad(dec0))
    return ra0, dec0, float(np.max(np.hypot(dra, model.dec - dec0))) + 0.1


def bright_stars(cfg, model, cache_dir) -> pd.DataFrame:
    """Stars with G < avoid_star_gmax: columns ra, dec, g, radius_arcsec."""
    if cfg.gaia_source == "ls" or not cfg.avoid_gaia_archive:
        m = model[model.is_gaia.astype(bool) & (model.gaia_g < cfg.avoid_star_gmax)]
        st = pd.DataFrame({"ra": m.ra.values, "dec": m.dec.values, "g": m.gaia_g.values})
    else:
        from .gaia import fetch_gaia

        ra0, dec0, rad = _cone(model)
        q = fetch_gaia(ra0, dec0, rad, [-5.0, float(cfg.avoid_star_gmax)], cache_dir)
        st = pd.DataFrame({"ra": q.ra.values, "dec": q.dec.values, "g": q.phot_g_mean_mag.values})
    st = st[np.isfinite(st.g)].reset_index(drop=True)
    st["radius_arcsec"] = star_radius_arcsec(st.g, cfg)
    return st


def extended_galaxies(cfg, model, cache_dir) -> pd.DataFrame:
    """Extended galaxies: columns ra, dec, a_arcsec (semi-major), ba, pa_deg (E of N), source."""
    out = []
    if "xsc" in cfg.avoid_extended_catalogs:
        ra0, dec0, rad = _cone(model)
        key = hashlib.sha1(f"{ra0:.5f}{dec0:.5f}{rad:.4f}".encode()).hexdigest()[:16]
        path = Path(cache_dir) / f"2mass_xsc_{key}.parquet"
        if path.exists():
            x = pd.read_parquet(path)
        else:
            import pyvo

            x = (
                pyvo.dal.TAPService(cfg.tap_url)
                .search(XSC_ADQL.format(ra=ra0, dec=dec0, radius=rad))
                .to_table()
                .to_pandas()
            )
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            x.to_parquet(path)
        # total-extent radius
        a = np.where(np.isfinite(x.r_ext) & (x.r_ext > 0), x.r_ext, x.r_k20fe)
        out.append(
            pd.DataFrame(
                {
                    "ra": x.ra,
                    "dec": x.dec,
                    "a_arcsec": a,
                    "ba": x.k_ba.fillna(1.0),
                    "pa_deg": x.k_phi.fillna(0.0),
                    "source": "2mass_xsc",
                }
            )
        )
    for f in cfg.avoid_extended_files:  # e.g. SGA-2020: RA, DEC, D26 (arcmin), BA, PA
        from astropy.table import Table

        t = Table.read(f).to_pandas()
        up = {c.upper(): c for c in t.columns}
        if "D26" in up:
            a = 0.5 * 60 * t[up["D26"]].to_numpy(float)
        elif "RADIUS_ARCSEC" in up:
            a = t[up["RADIUS_ARCSEC"]].to_numpy(float)
        else:
            raise ValueError(f"{f}: needs D26 (arcmin) or RADIUS_ARCSEC")
        ra = t[up.get("RA", up.get("RA_LEDA", "RA"))].to_numpy(float)
        dec = t[up.get("DEC", up.get("DEC_LEDA", "DEC"))].to_numpy(float)
        out.append(
            pd.DataFrame(
                {
                    "ra": ra,
                    "dec": dec,
                    "a_arcsec": a,
                    "ba": t[up["BA"]].to_numpy(float) if "BA" in up else 1.0,
                    "pa_deg": t[up["PA"]].to_numpy(float) if "PA" in up else 0.0,
                    "source": Path(f).name,
                }
            )
        )
    if not out:
        return pd.DataFrame(columns=["ra", "dec", "a_arcsec", "ba", "pa_deg", "source"])
    g = pd.concat(out, ignore_index=True)
    return g[np.isfinite(g.a_arcsec) & (g.a_arcsec > 0)].reset_index(drop=True)


def build(cfg, model, cache_dir, out_dir):
    """Avoidance zones for the run: writes avoid_stars.parquet and avoid_galaxies.parquet in
    out_dir and returns the per-source bits (0 everywhere when cfg.avoid is false).
    """
    if not cfg.avoid:
        return np.zeros(len(model), np.int16)
    stars = bright_stars(cfg, model, cache_dir)
    try:
        gals = extended_galaxies(cfg, model, cache_dir)
    except Exception as e:  # network: flags degrade to stars + LS MASKBITS
        print(
            f"  extended-source catalogue unavailable ({type(e).__name__}: {e}); no EXTENDED flags"
        )
        gals = extended_galaxies(
            dataclasses.replace(cfg, avoid_extended_catalogs=[]), model, cache_dir
        )
    stars.to_parquet(Path(out_dir) / "avoid_stars.parquet")
    gals.to_parquet(Path(out_dir) / "avoid_galaxies.parquet")
    bits = avoid_bits(model, stars, gals, cfg)
    own = model.owned.values
    print(
        f"avoidance: {len(stars)} stars G<{cfg.avoid_star_gmax}, {len(gals)} galaxies; owned "
        f"sources flagged star {(bits[own] & AVOID_STAR).astype(bool).mean():.2%}, extended "
        f"{(bits[own] & AVOID_EXTENDED).astype(bool).mean():.2%}"
    )
    return bits


def avoid_bits(model, stars, galaxies, cfg) -> np.ndarray:
    """AVOID_* bits per model source."""
    from scipy.spatial import cKDTree

    from ..footprint.tiling import _xyz

    bits = np.zeros(len(model), np.int16)
    if len(model) == 0:
        return bits
    tree = cKDTree(_xyz(model.ra.values, model.dec.values))
    for ra, dec, r in zip(stars.ra, stars.dec, stars.radius_arcsec, strict=False):
        idx = tree.query_ball_point(
            _xyz(np.array([ra]), np.array([dec]))[0], 2 * np.sin(np.deg2rad(r / 3600) / 2)
        )
        bits[idx] |= AVOID_STAR
    for g in galaxies.itertuples():
        a = g.a_arcsec * cfg.avoid_gal_scale + cfg.avoid_gal_pad_arcsec
        b = g.a_arcsec * max(float(g.ba), 0.05) * cfg.avoid_gal_scale + cfg.avoid_gal_pad_arcsec
        idx = np.asarray(
            tree.query_ball_point(
                _xyz(np.array([g.ra]), np.array([g.dec]))[0], 2 * np.sin(np.deg2rad(a / 3600) / 2)
            ),
            int,
        )
        if not len(idx):
            continue
        # east
        dx = ((model.ra.values[idx] - g.ra + 180) % 360 - 180) * np.cos(np.deg2rad(g.dec)) * 3600
        dy = (model.dec.values[idx] - g.dec) * 3600  # north
        pa = np.deg2rad(g.pa_deg)
        u = dx * np.sin(pa) + dy * np.cos(pa)  # along the major axis (PA east of north)
        v = dx * np.cos(pa) - dy * np.sin(pa)
        inside = (u / a) ** 2 + (v / b) ** 2 <= 1
        bits[idx[inside]] |= AVOID_EXTENDED
    return bits


def mask_pixels(exp, stars, cfg):
    """Set ivar = 0 within avoid_mask_frac * r(G) of stars with G < avoid_mask_star_gmax (in
    place).
    """
    s = stars[stars.g < cfg.avoid_mask_star_gmax]
    if s.empty:
        return 0
    x, y = exp.world_to_pix(s.ra.values, s.dec.values)
    h, w = exp.shape
    n = 0
    for xi, yi, r in zip(
        x, y, cfg.avoid_mask_frac * s.radius_arcsec.values / exp.pix_arcsec, strict=False
    ):
        if xi < -r or yi < -r or xi > w + r or yi > h + r:
            continue
        x0, x1 = max(int(xi - r), 0), min(int(xi + r) + 2, w)
        y0, y1 = max(int(yi - r), 0), min(int(yi + r) + 2, h)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m = np.hypot(xx - xi, yy - yi) <= r
        n += int((exp.ivar[y0:y1, x0:x1][m] > 0).sum())
        exp.ivar[y0:y1, x0:x1][m] = 0.0
    return n
