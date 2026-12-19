"""Find, and optionally download, the Legacy Surveys files that cover a set of targets.

The targets are a table of positions (each with an optional radius), a cone, or a box
(``owned_box``). They are turned into the SPHEREx fit tiles they touch, and the area to cover is
what the fits of those tiles need: each tile plus the region-of-interest margin and the template
stamps (the same reach `prepare` uses to keep margin sources).

Two kinds of Legacy Surveys file can cover that area:

* Tractor brick catalogues, ``<dr>/<region>/tractor/<RRR>/tractor-<brick>.fits`` (0.25 x 0.25 deg,
  about 15-30 MB). Brick edges come from the all-sky ``<dr>/survey-bricks.fits.gz``; a brick has
  a catalogue in a region if it is listed in that directory's ``sha256sum`` file.
* Sweeps, ``<dr>/<region>/sweep/<ver>/sweep-<ra1><p|m><dec1>-<ra2><p|m><dec2>.fits`` (10 x 5 deg
  in DR8/DR9, 5 x 5 deg in DR10/DR11; about 1-3 GB). Their extent is read from the file name and
  the list of files from the directory's ``sha256sum`` file.

``auto`` takes whichever needs fewer bytes. The region (north = BASS/MzLS, south = DECam) is chosen
by position with the LS rule (north: Dec >= 32.375 and Galactic b > 0); a coverage circle that
spans the boundary takes files from both regions, and `prepare` then keeps from each file only
the sources of its own region. DR10 has a south region only.

Files are read from ``root``: the NERSC portal URL, or a local copy of the ``legacysurvey`` tree
(e.g. ``/global/cfs/cdirs/cosmo/data/legacysurvey`` at NERSC). Downloads keep the same layout
under ``dest``, so ``dest`` can later be used as ``root``, and are checked against the published
SHA-256 sums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..footprint.tiling import TileGrid, roi_reach_deg
from .ls_io import photsys_mask

LS_URL = "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey"
RELEASES = ("dr8", "dr9", "dr10", "dr11")
REGIONS = {
    "dr8": ("north", "south"),
    "dr9": ("north", "south"),
    "dr10": ("south",),
    "dr11": ("north", "south"),
}
SWEEP_VERSION = {"dr8": "8.0", "dr9": "9.0", "dr10": "10.1", "dr11": "11.0"}
SWEEP_RE = re.compile(r"^sweep-(\d{3})([pm])(\d{3})-(\d{3})([pm])(\d{3})\.fits$")
MANIFEST = "ls_files.json"
CHUNK = 1 << 20


# ----------------------------------------------------------------------------------- geometry
def _sep(ra1, dec1, ra2, dec2):
    """Angular separation (deg), haversine."""
    ra1, dec1, ra2, dec2 = (np.deg2rad(np.asarray(v, float)) for v in (ra1, dec1, ra2, dec2))
    h = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


def rect_distance(ra, dec, ra1, ra2, dec1, dec2):
    """Angular distance (deg) from points to RA/Dec rectangles; 0 inside. Arrays broadcast.

    A rectangle spans RA ra1 -> ra2 eastwards (wrapping through 0 if ra2 < ra1; a span of 360
    is a polar cap) and Dec dec1 -> dec2. Its RA edges are arcs of meridians (great circles) and
    its Dec edges arcs of small circles, so the nearest point of each edge is exact: on a Dec edge
    at the point's RA (or the nearer corner), on an RA edge at the foot of the perpendicular from
    the point (clamped to the edge).
    """
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    ra1, ra2 = np.asarray(ra1, float), np.asarray(ra2, float)
    dec1, dec2 = np.asarray(dec1, float), np.asarray(dec2, float)
    width = np.where(ra2 - ra1 >= 360, 360.0, (ra2 - ra1) % 360)
    off = (ra - ra1) % 360
    in_ra = (off <= width) | (width >= 360)
    inside = in_ra & (dec >= dec1) & (dec <= dec2)
    # Dec edges: nearest RA on the edge
    to_end = (ra - ra2) % 360
    near_ra = np.where(
        in_ra,
        ra,
        np.where(np.minimum(off, 360 - off) <= np.minimum(to_end, 360 - to_end), ra1, ra2),
    )
    d = np.minimum(_sep(ra, dec, near_ra, dec1), _sep(ra, dec, near_ra, dec2))
    # RA edges: foot of the perpendicular on the meridian, clamped to the edge
    dr = np.deg2rad(dec)
    for edge in (ra1, ra2):
        foot = np.rad2deg(np.arctan2(np.sin(dr), np.cos(dr) * np.cos(np.deg2rad(ra - edge))))
        d = np.minimum(d, _sep(ra, dec, edge, np.clip(foot, dec1, dec2)))
    return np.where(inside, 0.0, d)


def _xyz(ra, dec):
    ra, dec = np.deg2rad(np.asarray(ra, float)), np.deg2rad(np.asarray(dec, float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def _chord(deg):
    return 2 * np.sin(np.deg2rad(np.minimum(deg, 180.0)) / 2)


def rects_touching(circles: pd.DataFrame, rects: pd.DataFrame) -> np.ndarray:
    """Per rectangle (ra1, ra2, dec1, dec2): True if within r of any circle (ra, dec, r)."""
    from scipy.spatial import cKDTree

    hit = np.zeros(len(rects), bool)
    if not len(rects) or not len(circles):
        return hit
    w = np.where(rects.ra2 - rects.ra1 >= 360, 360.0, (rects.ra2 - rects.ra1) % 360)
    cra = (rects.ra1 + w / 2) % 360
    cdec = 0.5 * (rects.dec1 + rects.dec2)
    half = np.max(
        [
            _sep(cra, cdec, rects[a], rects[b])
            for a, b in (("ra1", "dec1"), ("ra1", "dec2"), ("ra2", "dec1"), ("ra2", "dec2"))
        ],
        axis=0,
    )
    half = np.maximum(half, 0.5 * (rects.dec2 - rects.dec1))  # polar caps: corners coincide
    tree = cKDTree(_xyz(cra, cdec))
    reach = circles.r.to_numpy() + float(np.max(half)) + 1e-6
    cand = tree.query_ball_point(_xyz(circles.ra, circles.dec), _chord(reach))
    ci = np.repeat(np.arange(len(circles)), [len(c) for c in cand])
    ri = np.fromiter((j for c in cand for j in c), int, len(ci))
    if not len(ri):
        return hit
    d = rect_distance(
        circles.ra.to_numpy()[ci],
        circles.dec.to_numpy()[ci],
        rects.ra1.to_numpy()[ri],
        rects.ra2.to_numpy()[ri],
        rects.dec1.to_numpy()[ri],
        rects.dec2.to_numpy()[ri],
    )
    hit[ri[d <= circles.r.to_numpy()[ci]]] = True
    return hit


def sweep_rect(name: str):
    """(ra1, ra2, dec1, dec2) in deg of a sweep file name, or None if it is not one."""
    m = SWEEP_RE.match(name)
    if not m:
        return None
    r1, s1, d1, r2, s2, d2 = m.groups()
    sign = {"p": 1, "m": -1}
    return float(r1), float(r2), sign[s1] * float(d1), sign[s2] * float(d2)


# ------------------------------------------------------------------------------------- targets
@dataclass
class Selection:
    """What to cover: owned fit tiles, their coverage circles and the targets behind them."""

    tiles: np.ndarray  # owned fit tiles (HEALPix nested ids)
    circles: pd.DataFrame  # ra, dec, r (deg): the area the fits of those tiles need
    targets: pd.DataFrame | None  # ra, dec, r (deg) of target positions (None: a box)
    box: list | None  # [ra_min, ra_max, dec_min, dec_max] if the target is a box


def load_targets(
    path, radius_arcsec: float = 0.0, ra_col=None, dec_col=None, radius_col=None
) -> pd.DataFrame:
    """Target table -> DataFrame (ra, dec, r[deg]); CSV/text, Parquet, or anything astropy reads.

    Columns are found case-insensitively (ra/ra_deg/raj2000/ra_icrs, likewise dec; radius_arcsec
    or radius in arcsec); a missing radius column uses `radius_arcsec`.
    """
    p = str(path)
    if p.endswith((".csv", ".txt", ".dat", ".csv.gz")):
        df = pd.read_csv(p, comment="#", sep=None, engine="python")
    elif p.endswith(".parquet"):
        df = pd.read_parquet(p)
    else:
        from astropy.table import Table

        t = Table.read(p)
        df = t[[c for c in t.colnames if t[c].ndim == 1]].to_pandas()
    low = {c.lower(): c for c in df.columns}

    def find(given, names, what):
        if given:
            return low.get(given.lower(), given)
        for n in names:
            if n in low:
                return low[n]
        if what:
            raise KeyError(f"{path}: no {what} column (tried {', '.join(names)})")
        return None

    rc = find(ra_col, ["ra", "ra_deg", "raj2000", "ra_icrs", "radeg"], "RA")
    dc = find(
        dec_col, ["dec", "dec_deg", "dej2000", "decj2000", "de_icrs", "dec_icrs", "dedeg"], "Dec"
    )
    kc = find(radius_col, ["radius_arcsec", "radius"], None)
    r = df[kc].to_numpy(float) if kc else np.full(len(df), float(radius_arcsec))
    out = pd.DataFrame(
        {"ra": df[rc].to_numpy(float) % 360, "dec": df[dc].to_numpy(float), "r": r / 3600.0}
    )
    return out[np.isfinite(out.ra) & np.isfinite(out.dec)].reset_index(drop=True)


def tiles_for_circles(grid: TileGrid, targets: pd.DataFrame) -> np.ndarray:
    """Fit tiles overlapping any target circle (a point touches its own tile)."""
    ids = [grid.tile_of(targets.ra.to_numpy(), targets.dec.to_numpy())]
    big = targets[targets.r > 0]
    if len(big):
        step = 0.25 * float(np.median(grid.radius_deg(ids[0][:1])))  # quarter of a tile
        for ra, dec, r in big[["ra", "dec", "r"]].itertuples(index=False):
            ids.append(grid.tiles_in_cone(ra, dec, r))
            n = int(np.ceil(2 * np.pi * r / step)) + 8  # rim samples catch tiles the circle
            pa = np.linspace(0, 2 * np.pi, n, endpoint=False)  # clips without covering a centre
            lon, lat = _offset(ra, dec, r, pa)
            ids.append(grid.tile_of(lon, lat))
    return np.unique(np.concatenate(ids))


def _offset(ra, dec, r_deg, pa):
    """Points at distance r_deg and position angles pa (rad) from (ra, dec)."""
    d, a0, r = np.deg2rad(dec), np.deg2rad(ra), np.deg2rad(r_deg)
    lat = np.arcsin(np.sin(d) * np.cos(r) + np.cos(d) * np.sin(r) * np.cos(pa))
    lon = a0 + np.arctan2(np.sin(pa) * np.sin(r) * np.cos(d), np.cos(r) - np.sin(d) * np.sin(lat))
    return np.rad2deg(lon) % 360, np.rad2deg(lat)


def tiles_for_box(grid: TileGrid, box) -> np.ndarray:
    """Fit tiles overlapping an RA/Dec box [ra_min, ra_max, dec_min, dec_max]."""
    r0, r1, d0, d1 = (float(v) for v in box)
    w = (r1 - r0) % 360 or 360.0
    cra, cdec = (r0 + w / 2) % 360, 0.5 * (d0 + d1)
    reach = float(np.max(_sep(cra, cdec, [r0, r0, r1, r1], [d0, d1, d0, d1])))
    ids = grid.tiles_in_cone(cra, cdec, reach + 1.0)
    tra, tdec = grid.centers(ids)
    near = rect_distance(tra, tdec, r0 % 360, (r0 + w), d0, d1) <= grid.radius_deg(ids)
    return ids[near]


def selection(
    grid: TileGrid,
    margin_arcsec: float,
    *,
    targets: pd.DataFrame | None = None,
    box=None,
    pad_arcsec: float | None = None,
) -> Selection:
    """Owned tiles and coverage circles for targets (or a box).

    pad_arcsec None: cover what the fits of the owned tiles need (tile, ROI margin, stamps).
    pad_arcsec given: plain mode, the target circles (or box) widened by pad_arcsec, no tiles.
    """
    if targets is None and box is None:
        raise ValueError("no targets: give a target table, a cone or a box")
    if pad_arcsec is not None:
        if targets is None:
            r0, r1, d0, d1 = (float(v) for v in box)
            w = (r1 - r0) % 360 or 360.0
            circles = _box_circles(r0, w, d0, d1, pad_arcsec / 3600)
        else:
            circles = targets.assign(r=targets.r + pad_arcsec / 3600)
        return Selection(np.array([], int), circles, targets, box)
    tiles = tiles_for_box(grid, box) if targets is None else tiles_for_circles(grid, targets)
    tra, tdec = grid.centers(tiles)
    rad = grid.radius_deg(tiles)
    circles = pd.DataFrame({"ra": tra, "dec": tdec, "r": roi_reach_deg(rad, margin_arcsec)})
    return Selection(tiles, circles, targets, box)


def _box_circles(r0, w, d0, d1, pad):
    """Circles of radius ~ cell + pad that cover an RA/Dec box (plain mode)."""
    cell = 0.1
    nd = max(1, int(np.ceil((d1 - d0) / cell)))
    dec = d0 + (np.arange(nd) + 0.5) * (d1 - d0) / nd
    rows = []
    for dd in dec:
        cosd = max(np.cos(np.deg2rad(dd)), 1e-3)
        nr = max(1, int(np.ceil(w * cosd / cell)))
        ra = (r0 + (np.arange(nr) + 0.5) * w / nr) % 360
        half = 0.5 * np.hypot(w * cosd / nr, (d1 - d0) / nd)
        rows.append(pd.DataFrame({"ra": ra, "dec": dd, "r": half + pad}))
    return pd.concat(rows, ignore_index=True)


def regions_for(circles: pd.DataFrame, release: str, region: str = "auto") -> dict:
    """Per region of the release: which coverage circles need its files."""
    regs = REGIONS[release]
    if region != "auto":
        if region not in regs:
            raise ValueError(f"{release} has no {region} region (it has {', '.join(regs)})")
        return {region: np.ones(len(circles), bool)}
    if len(regs) == 1:
        return {regs[0]: np.ones(len(circles), bool)}
    n = 16
    pa = np.linspace(0, 2 * np.pi, n, endpoint=False)
    lon, lat = _offset(
        circles.ra.to_numpy()[:, None],
        circles.dec.to_numpy()[:, None],
        circles.r.to_numpy()[:, None],
        pa[None, :],
    )
    pts_ra = np.concatenate([circles.ra.to_numpy()[:, None], lon], 1)
    pts_dec = np.concatenate([circles.dec.to_numpy()[:, None], lat], 1)
    north = photsys_mask(pts_ra.ravel(), pts_dec.ravel(), "north").reshape(pts_ra.shape)
    return {"north": north.any(1), "south": (~north).any(1)}


# -------------------------------------------------------------------------------------- archive
class Archive:
    """The legacysurvey tree at `root` (URL or local path); downloads and caches go to `dest`."""

    def __init__(self, root: str = LS_URL, dest: str | Path = "legacysurvey", workers: int = 4):
        self.root = str(root).rstrip("/")
        self.remote = self.root.startswith(("http://", "https://"))
        self.dest = Path(dest)
        self.workers = workers
        self._session = None

    # paths
    def url(self, rel: str) -> str:
        """Where `rel` (path below the legacysurvey root) is read from."""
        return f"{self.root}/{rel}"

    def local(self, rel: str) -> Path:
        """Where `rel` is (or will be) on disk: in root if it is local, else under dest."""
        return Path(self.root) / rel if not self.remote else self.dest / rel

    @property
    def session(self):
        """A requests session with retries."""
        if self._session is None:
            import requests
            from requests.adapters import HTTPAdapter
            from urllib3.util.retry import Retry

            s = requests.Session()
            retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
            s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=self.workers + 2))
            s.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=self.workers + 2))
            s.headers["User-Agent"] = "sxforce-ls-files"
            self._session = s
        return self._session

    # small files (cached)
    def cached(self, rel: str, missing_ok: bool = False) -> Path | None:
        """Local path of a small file, downloading it into dest first if needed."""
        p = self.local(rel)
        if p.exists():
            return p
        if not self.remote:
            if missing_ok:
                return None
            raise FileNotFoundError(p)
        r = self.session.get(self.url(rel), timeout=120)
        if r.status_code == 404 and missing_ok:
            return None
        r.raise_for_status()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(p)
        return p

    def checksums(self, rel: str) -> dict[str, str]:
        """File name -> SHA-256 from a ``sha256sum`` listing ({} if the listing does not exist)."""
        p = self.cached(rel, missing_ok=True)
        if p is None:
            return {}
        out = {}
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                out[parts[1].lstrip("*")] = parts[0]
        return out

    def size(self, rel: str) -> int | None:
        """Size in bytes (HEAD request for a remote root)."""
        p = self.local(rel)
        if p.exists():
            return p.stat().st_size
        if not self.remote:
            return None
        r = self.session.head(self.url(rel), timeout=60, allow_redirects=True)
        n = r.headers.get("Content-Length")
        return int(n) if r.ok and n else None

    # large files
    def download(self, rel: str, sha256: str | None = None, verify: bool = False) -> Path:
        """Download one file into dest (skipped if present; `verify` re-checks its SHA-256)."""
        p = self.dest / rel
        if p.exists() and not (verify and sha256 and _sha256(p) != sha256):
            return p
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".part")
        h = hashlib.sha256()
        with self.session.get(self.url(rel), stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(CHUNK):
                    f.write(chunk)
                    h.update(chunk)
        if sha256 and h.hexdigest() != sha256:
            tmp.unlink(missing_ok=True)
            raise OSError(f"SHA-256 mismatch for {rel}")
        tmp.replace(p)
        return p


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------- file lists
def brick_table(arc: Archive, release: str) -> pd.DataFrame:
    """All bricks of the (release-independent) brick grid: brickname, ra1, ra2, dec1, dec2."""
    from astropy.io import fits

    with fits.open(arc.cached(f"{release}/survey-bricks.fits.gz")) as h:
        d = h[1].data
        df = pd.DataFrame(
            {
                c.lower(): np.asarray(d[c]).astype(d[c].dtype.newbyteorder("="))
                for c in ("BRICKNAME", "RA1", "RA2", "DEC1", "DEC2")
            }
        )
    df["brickname"] = df.brickname.astype(str).str.strip()
    return df


def find_bricks(
    arc: Archive, release: str, region: str, circles: pd.DataFrame, bricks: pd.DataFrame
) -> pd.DataFrame:
    """Tractor catalogues of `region` touching the circles (bricks without one are skipped)."""
    cand = bricks[rects_touching(circles, bricks)]
    rows = []
    for rrr, grp in cand.groupby(cand.brickname.str[:3]):
        base = f"{release}/{region}/tractor/{rrr}"
        sums = arc.checksums(f"{base}/legacysurvey_{release}_{region}_tractor_{rrr}.sha256sum")
        for b in grp.itertuples(index=False):
            name = f"tractor-{b.brickname}.fits"
            if name in sums:
                rows.append(
                    (f"{base}/{name}", region, "bricks", sums[name], b.ra1, b.ra2, b.dec1, b.dec2)
                )
    return _files(rows)


def find_sweeps(
    arc: Archive, release: str, region: str, circles: pd.DataFrame, version: str | None = None
) -> pd.DataFrame:
    """Sweep files of `region` touching the circles."""
    ver = version or SWEEP_VERSION[release]
    base = f"{release}/{region}/sweep/{ver}"
    sums = arc.checksums(f"{base}/legacysurvey_{release}_{region}_sweep_{ver}.sha256sum")
    if not sums:
        raise FileNotFoundError(f"no sweep listing at {arc.url(base)}/ (sweep version {ver}?)")
    rows = [
        (f"{base}/{n}", region, "sweeps", s, *sweep_rect(n))
        for n, s in sums.items()
        if sweep_rect(n)
    ]
    df = _files(rows)
    return df[rects_touching(circles, df)].reset_index(drop=True)


def _files(rows) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["rel", "region", "kind", "sha256", "ra1", "ra2", "dec1", "dec2"]
    )


def _total_size(arc: Archive, files: pd.DataFrame, sample: int) -> tuple[float, bool]:
    """Total bytes of `files`, from at most `sample` sizes (scaled); (bytes, exact?)."""
    if files.empty:
        return 0.0, True
    idx = np.unique(np.linspace(0, len(files) - 1, min(sample, len(files))).astype(int))
    with ThreadPoolExecutor(arc.workers) as ex:
        sizes = [s for s in ex.map(arc.size, files.rel.iloc[idx]) if s]
    if not sizes:
        return float("nan"), False
    return float(np.mean(sizes)) * len(files), len(idx) == len(files)


# ------------------------------------------------------------------------------------- finding
def find(
    arc: Archive,
    release: str,
    sel: Selection,
    kind: str = "auto",
    region: str = "auto",
    sweep_version: str | None = None,
    log=print,
) -> dict:
    """Files covering a selection. Returns the manifest dict (see `write_manifest`)."""
    release = release.lower()
    if release not in RELEASES:
        raise ValueError(f"release must be one of {', '.join(RELEASES)}, got {release!r}")
    if kind not in ("auto", "bricks", "sweeps"):
        raise ValueError(f"kind must be auto, bricks or sweeps, got {kind!r}")
    need = regions_for(sel.circles, release, region)
    found, est = {}, {}
    for k in ("bricks", "sweeps") if kind == "auto" else (kind,):
        parts = []
        bricks = brick_table(arc, release) if k == "bricks" else None
        for reg, use in need.items():
            if not use.any():
                continue
            c = sel.circles[use]
            parts.append(
                find_bricks(arc, release, reg, c, bricks)
                if k == "bricks"
                else find_sweeps(arc, release, reg, c, sweep_version)
            )
        found[k] = pd.concat(parts, ignore_index=True) if parts else _files([])
        est[k] = _total_size(arc, found[k], 5 if k == "bricks" else 40)
    if kind == "auto":
        b, s = est["bricks"][0], est["sweeps"][0]
        kind = "sweeps" if found["sweeps"].size and (np.isnan(b) or s < b) else "bricks"
    files = found[kind]
    # coverage check: circles with no file
    hit = np.zeros(len(sel.circles), bool)
    for reg in files.region.unique():
        sub = files[files.region == reg]
        for i, row in enumerate(sel.circles.itertuples(index=False)):
            if not hit[i]:
                hit[i] = (
                    rect_distance(row.ra, row.dec, sub.ra1, sub.ra2, sub.dec1, sub.dec2) <= row.r
                ).any()
    files = files.assign(path=[str(arc.local(r)) for r in files.rel])
    files["present"] = [Path(p).exists() for p in files.path]
    size, exact = est[kind]
    regs = ", ".join(sorted(files.region.unique())) or "-"
    log(
        f"{release} {kind}: {len(files)} file{'s' * (len(files) != 1)} in {regs}"
        f" ({_human(size)}{'' if exact else ' est.'}; {int(files.present.sum())} on disk)"
    )
    for k, (v, ex) in est.items():
        if k != kind:
            n = len(found[k])
            log(f"  {k} would be {n} file{'s' * (n != 1)} ({_human(v)}{'' if ex else ' est.'})")
    if (~hit).any():
        log(
            f"  WARNING: {int((~hit).sum())} of {len(hit)} coverage circles touch no {kind} file "
            f"(outside the {release} footprint?)"
        )
    return {
        "release": release,
        "kind": kind,
        "root": arc.root,
        "dest": str(arc.dest),
        "bytes": None if np.isnan(size) else int(size),
        "bytes_exact": exact,
        "n_tiles": int(len(sel.tiles)),
        "n_uncovered": int((~hit).sum()),
        "files": files[["rel", "region", "sha256", "path"]].to_dict("records"),
    }


def _human(n: float) -> str:
    if n is None or not np.isfinite(n):
        return "size unknown"
    for u in ("B", "kB", "MB", "GB", "TB"):
        if n < 1000 or u == "TB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1000
    return ""


def download(arc: Archive, manifest: dict, verify: bool = False, log=print) -> dict:
    """Download every file of the manifest that is not on disk; updates and returns it."""
    todo = [f for f in manifest["files"] if not Path(f["path"]).exists() or verify]
    if todo and not arc.remote:
        missing = [f["path"] for f in todo if not Path(f["path"]).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} files missing below {arc.root}, e.g. {missing[0]}"
            )
        return manifest
    log(f"downloading {len(todo)} files to {arc.dest} ({arc.workers} threads)")

    def one(f):
        p = arc.download(f["rel"], f["sha256"], verify)
        return f["rel"], str(p)

    done = {}
    with ThreadPoolExecutor(arc.workers) as ex:
        for k, (rel, p) in enumerate(ex.map(one, todo), 1):
            done[rel] = p
            if k % max(1, len(todo) // 20) == 0 or k == len(todo):
                log(f"  {k}/{len(todo)}")
    for f in manifest["files"]:
        f["path"] = done.get(f["rel"], f["path"])
    return manifest


def write_manifest(manifest: dict, path: Path) -> None:
    """Write the manifest (JSON): release, kind, root, dest, bytes, n_tiles, files[...]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1))


# ---------------------------------------------------------------------------- pipeline (config)
def config_selection(cfg, pad_arcsec: float | None = None) -> Selection:
    """Selection from a run configuration: ls_targets, else ls_cone, else owned_box."""
    grid = TileGrid(cfg.tile_nside, cfg.tile_ra_offset_deg)
    return selection(
        grid,
        cfg.margin_arcsec,
        targets=config_targets(cfg),
        box=cfg.owned_box,
        pad_arcsec=pad_arcsec,
    )


def config_targets(cfg) -> pd.DataFrame | None:
    """The targets of a configuration as (ra, dec, r[deg]), or None (box)."""
    if cfg.ls_targets:
        return load_targets(cfg.ls_targets, cfg.ls_target_radius_arcsec)
    if cfg.ls_cone:
        ra, dec, r = (float(v) for v in cfg.ls_cone)
        return pd.DataFrame({"ra": [ra % 360], "dec": [dec], "r": [r]})
    return None


def config_archive(cfg, workers: int | None = None) -> Archive:
    """Archive for a run configuration."""
    dest = cfg.ls_download_dir or (cfg.work / "legacysurvey")
    return Archive(cfg.ls_root, dest, workers or cfg.fetch_workers)


def _config_key(cfg) -> dict:
    t = cfg.ls_targets
    return {
        "release": cfg.ls_release,
        "kind": cfg.ls_files,
        "region": cfg.ls_region,
        "root": cfg.ls_root,
        "sweep_version": cfg.ls_sweep_version,
        "targets": [t, os.path.getmtime(t) if t and os.path.exists(t) else None],
        "radius": cfg.ls_target_radius_arcsec,
        "cone": cfg.ls_cone,
        "box": cfg.owned_box,
        "tiles": [cfg.tile_nside, cfg.tile_ra_offset_deg, cfg.margin_arcsec],
    }


def run_config(
    cfg, do_download: bool = False, verify: bool = False, kind=None, region=None, log=print
) -> dict:
    """`sxforce ls-files -c`: find (and download) a run's files; writes <workdir>/ls_files.json."""
    if kind:
        cfg.ls_files = kind
    if region:
        cfg.ls_region = region
    arc = config_archive(cfg)
    m = find(
        arc,
        cfg.ls_release,
        config_selection(cfg),
        cfg.ls_files,
        cfg.ls_region,
        cfg.ls_sweep_version,
        log,
    )
    m["key"] = _config_key(cfg)
    if do_download:
        m = download(arc, m, verify, log)
    write_manifest(m, cfg.work / MANIFEST)
    log(f"wrote {cfg.work / MANIFEST}")
    return m


def ensure_local(cfg, log=print) -> list[tuple[str, str]]:
    """For `prepare`: (path, region) of every input file, finding/downloading them as configured.

    Reuses <workdir>/ls_files.json if it was made with the same settings.
    """
    path = cfg.work / MANIFEST
    m = json.loads(path.read_text()) if path.exists() else None
    if m is None or m.get("key") != json.loads(json.dumps(_config_key(cfg))):
        m = run_config(cfg, log=log)
    missing = [f for f in m["files"] if not Path(f["path"]).exists()]
    if missing:
        if not cfg.ls_download:
            raise SystemExit(
                f"{len(missing)} Legacy Surveys files are not on disk: run "
                f"`sxforce ls-files -c <config> --download` or set ls_download: true"
            )
        m = download(config_archive(cfg), m, log=log)
        write_manifest(m, path)
    if not m["files"]:
        raise SystemExit("no Legacy Surveys files cover the targets")
    return [(f["path"], f["region"]) for f in m["files"]]


def owned_mask(cfg, model: pd.DataFrame, sel: Selection) -> np.ndarray:
    """Which model sources are owned under ls_owned (tiles | targets) for a target selection."""
    if sel.targets is None:  # a box: owned_box already decided
        return model.owned.to_numpy()
    if cfg.ls_owned == "tiles":
        return model.owned.to_numpy() & np.isin(model.tile.to_numpy(), sel.tiles)
    if cfg.ls_owned != "targets":
        raise ValueError(f"ls_owned must be tiles or targets, got {cfg.ls_owned!r}")
    t = sel.targets
    if not (t.r > 0).any():
        raise SystemExit("ls_owned: targets needs a target radius (ls_target_radius_arcsec)")
    from scipy.spatial import cKDTree

    tree = cKDTree(_xyz(model.ra, model.dec))
    near = np.zeros(len(model), bool)
    for lst in tree.query_ball_point(_xyz(t.ra, t.dec), _chord(t.r.to_numpy())):
        near[lst] = True
    return model.owned.to_numpy() & near


# ------------------------------------------------------------------------------------------ CLI
def _parser(prog="sxforce-ls-files"):
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Find (and optionally download) the Legacy Surveys Tractor bricks or sweeps "
        "that cover a set of targets.",
    )
    ap.add_argument(
        "-c",
        "--config",
        help="sxforce run configuration: targets, release, tiling "
        "and folders come from it (the options below override); writes "
        "<workdir>/ls_files.json for `prepare`",
    )
    tg = ap.add_argument_group("targets (one of; without -c)")
    tg.add_argument(
        "--targets",
        help="table of targets (CSV, FITS, Parquet, ...) with RA/Dec "
        "in deg and optionally radius_arcsec",
    )
    tg.add_argument("--cone", nargs=3, type=float, metavar=("RA", "DEC", "R_DEG"))
    tg.add_argument(
        "--box", nargs=4, type=float, metavar=("RA_MIN", "RA_MAX", "DEC_MIN", "DEC_MAX")
    )
    tg.add_argument(
        "--radius",
        type=float,
        default=None,
        help="radius (arcsec) of targets without a radius column (default 0)",
    )
    tg.add_argument("--ra-col")
    tg.add_argument("--dec-col")
    ap.add_argument(
        "--release",
        choices=RELEASES,
        help="Legacy Surveys release (default dr10, or ls_release of the config)",
    )
    ap.add_argument(
        "--kind",
        choices=["auto", "bricks", "sweeps"],
        help="file kind (default auto: fewer bytes)",
    )
    ap.add_argument(
        "--region",
        choices=["auto", "north", "south"],
        help="LS region (default auto: by position)",
    )
    ap.add_argument("--sweep-version", help="sweep directory (default 8.0/9.0/10.1/11.0)")
    ap.add_argument(
        "--pad-arcsec",
        type=float,
        default=None,
        help="plain mode: cover the targets widened by this much instead of the "
        "sxforce fit tiles they touch",
    )
    ap.add_argument("--root", help=f"legacysurvey tree: URL or local path (default {LS_URL})")
    ap.add_argument(
        "--dest",
        help="download folder (default ./legacysurvey, or the config's "
        "ls_download_dir / <workdir>/legacysurvey)",
    )
    ap.add_argument("--download", action="store_true", help="download the files not on disk")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="with --download: re-check the SHA-256 of files already on disk",
    )
    ap.add_argument("--workers", type=int, default=None, help="download threads (default 4)")
    ap.add_argument("--out", help="write the manifest (JSON) here")
    ap.add_argument("--list", action="store_true", help="print the local path of every file")
    return ap


def main(argv=None, prog="sxforce-ls-files") -> None:
    """Entry point of ``sxforce ls-files`` and ``sxforce-ls-files``."""
    cli(argv, prog)


def cli(argv=None, prog="sxforce-ls-files") -> dict:
    """Parse the command line, find (and download) the files; returns the manifest."""
    a = _parser(prog).parse_args(argv)
    if a.config:
        from ..config import Config

        cfg = Config.from_yaml(a.config)
        for opt, field in (
            ("release", "ls_release"),
            ("sweep_version", "ls_sweep_version"),
            ("root", "ls_root"),
            ("dest", "ls_download_dir"),
        ):
            if getattr(a, opt):
                setattr(cfg, field, getattr(a, opt))
        if a.targets:
            cfg.ls_targets, cfg.ls_cone = a.targets, None
        if a.cone:
            cfg.ls_targets, cfg.ls_cone = None, list(a.cone)
        if a.box:
            cfg.ls_targets, cfg.ls_cone, cfg.owned_box = None, None, list(a.box)
        if a.radius is not None:
            cfg.ls_target_radius_arcsec = a.radius
        if a.workers:
            cfg.fetch_workers = a.workers
        if a.pad_arcsec is not None:
            raise SystemExit("--pad-arcsec is for use without -c (a run covers its fit tiles)")
        m = run_config(cfg, a.download, a.verify, a.kind, a.region)
    else:
        n = sum(x is not None for x in (a.targets, a.cone, a.box))
        if n != 1:
            raise SystemExit("give one of --targets, --cone or --box (or -c config)")
        from ..config import Config

        d = Config()
        targets = None
        if a.targets:
            targets = load_targets(a.targets, a.radius or 0.0, a.ra_col, a.dec_col)
        elif a.cone:
            targets = pd.DataFrame({"ra": [a.cone[0] % 360], "dec": [a.cone[1]], "r": [a.cone[2]]})
        grid = TileGrid(d.tile_nside, d.tile_ra_offset_deg)
        sel = selection(grid, d.margin_arcsec, targets=targets, box=a.box, pad_arcsec=a.pad_arcsec)
        arc = Archive(a.root or LS_URL, a.dest or "legacysurvey", a.workers or 4)
        m = find(
            arc, a.release or "dr10", sel, a.kind or "auto", a.region or "auto", a.sweep_version
        )
        if a.download:
            m = download(arc, m, a.verify)
    if a.out:
        write_manifest(m, Path(a.out))
        print(f"wrote {a.out}")
    if a.list:
        for f in m["files"]:
            print(f["path"])
    return m


if __name__ == "__main__":
    main(sys.argv[1:])
