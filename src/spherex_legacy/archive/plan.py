"""Fetch planning: one request per exposure, sized to the footprint tiles it overlaps.

Decision rule per exposure:
  * find footprint tiles whose discs intersect the exposure polygon;
  * request ONE square cutout covering those tiles (+ margin);
  * if the cutout box would cover >= full_download_fraction of the image, fetch the whole file.
Cutouts are tiled locally afterwards, so request count = number of exposures, not tiles x
exposures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FULL_FILE_MB = 70.0  # rough size of a full Spectral Image MEF (estimate; measure and update)
PIX_ARCSEC = 6.15  # SPHEREx detector pixel scale (approx.)
N_HDU_BYTES = 4 * 4  # IMAGE, FLAGS, VARIANCE, ZODI at 4 bytes/pixel


def parse_s_region(s: str) -> np.ndarray:
    """STC-S 'POLYGON [ICRS] ra dec ra dec ...' -> (n,2) array of (ra, dec) deg."""
    vals = []
    for tok in str(s).replace(",", " ").split():
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    if len(vals) < 6 or len(vals) % 2:
        raise ValueError(f"Cannot parse polygon: {s!r}")
    return np.array(vals).reshape(-1, 2)


def to_plane(ra, dec, ra0, dec0):
    """Local flat projection (deg), adequate over a few degrees."""
    dra = (np.asarray(ra) - ra0 + 180) % 360 - 180
    return dra * np.cos(np.deg2rad(dec0)), np.asarray(dec) - dec0


def polygon_area(xy: np.ndarray) -> float:
    """Area of a simple polygon given as an (n, 2) vertex array (shoelace formula)."""
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _point_in_poly(px, py, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = *poly[i], *poly[j]
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi + 1e-300) + xi:
            inside = not inside
        j = i
    return inside


def _dist_to_segment(px, py, a, b):
    ab = b - a
    t = np.clip(np.dot([px, py] - a, ab) / (np.dot(ab, ab) + 1e-300), 0, 1)
    return float(np.hypot(*([px, py] - (a + t * ab))))


def disc_intersects_polygon(cx, cy, r, poly) -> bool:
    """True if the disc (cx, cy, r) overlaps the polygon."""
    if _point_in_poly(cx, cy, poly):
        return True
    n = len(poly)
    return any(_dist_to_segment(cx, cy, poly[i], poly[(i + 1) % n]) <= r for i in range(n))


def plan_fetch(
    exposures: pd.DataFrame, tile_ra, tile_dec, tile_rad, margin_deg, full_fraction
) -> pd.DataFrame:
    """Plan the fetch: for each exposure, a cutout covering the tiles it overlaps
    (plus margin_deg), or the full file when the cutout exceeds full_fraction of it.
    """
    rows = []
    tile_ra, tile_dec, tile_rad = map(np.asarray, (tile_ra, tile_dec, tile_rad))
    for _, ex in exposures.iterrows():
        poly_sky = parse_s_region(ex["s_region"])
        ra0, dec0 = poly_sky[:, 0].mean(), poly_sky[:, 1].mean()
        poly = np.c_[to_plane(poly_sky[:, 0], poly_sky[:, 1], ra0, dec0)]
        tx, ty = to_plane(tile_ra, tile_dec, ra0, dec0)
        hit = np.array(
            [
                disc_intersects_polygon(x, y, r, poly)
                for x, y, r in zip(tx, ty, tile_rad, strict=False)
            ]
        )
        if not hit.any():
            continue
        xmin, xmax = (tx[hit] - tile_rad[hit]).min(), (tx[hit] + tile_rad[hit]).max()
        ymin, ymax = (ty[hit] - tile_rad[hit]).min(), (ty[hit] + tile_rad[hit]).max()
        xc, yc = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        size = max(xmax - xmin, ymax - ymin) + 2 * margin_deg
        area = polygon_area(poly)
        mode = "full" if size**2 >= full_fraction * area else "cutout"
        dec_c = dec0 + yc
        ra_c = (ra0 + xc / np.cos(np.deg2rad(dec_c))) % 360
        npix = (size * 3600 / PIX_ARCSEC) ** 2
        mb = FULL_FILE_MB if mode == "full" else npix * N_HDU_BYTES / 1e6
        rows.append(
            dict(
                image_id=ex["image_id"],
                obs_id=ex.get("obs_id"),
                access_url=ex.get("access_url"),
                mode=mode,
                ra_c=ra_c,
                dec_c=dec_c,
                size_deg=size,
                n_tiles=int(hit.sum()),
                est_mb=mb,
                mjd=ex.get("mjd"),
                detector=ex.get("detector"),
            )
        )
    return pd.DataFrame(rows)


def summarise(plan: pd.DataFrame) -> str:
    """One-line summary of a fetch plan (counts and estimated download)."""
    if plan.empty:
        return "No exposures overlap the footprint."
    full = (plan["mode"] == "full").sum()
    return (
        f"{len(plan)} exposures ({full} full-file, {len(plan) - full} cutouts); "
        f"estimated download {plan.est_mb.sum() / 1e3:.1f} GB (+ ePSF tables, ~4 MB/exposure)"
    )
