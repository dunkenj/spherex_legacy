"""Download backends. All write atomically and register in the cache manifest.

IRSA cutout service pattern (from the IRSA cutout/PSF tutorials):
    <access_url>?center={ra},{dec}d&size={size_deg}
VERIFY: units/limits of `size` and behaviour for non-square requests against the docs.
"""

from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from astropy.io import fits

from .cache import Cache, atomic_path


def _post_process(path, cache: Cache, obs_id: str, strip_epsf: bool):
    """Read version, move the (large) EPSF table to the per-exposure psf store."""
    with fits.open(path) as hdul:
        version = str(hdul[0].header.get("VERSION", ""))
        if "EPSF" in hdul and not cache.psf_path(obs_id).exists():
            fits.HDUList([fits.PrimaryHDU(), hdul["EPSF"].copy()]).writeto(
                cache.psf_path(obs_id), overwrite=True
            )
        if strip_epsf and "EPSF" in hdul:
            keep = fits.HDUList([h for h in hdul if h.name != "EPSF"])
            with atomic_path(path) as tmp:
                keep.writeto(tmp, overwrite=True)
    return version


class HttpBackend:
    """Fetch images (cutouts or full files) and ePSF tables from IRSA over HTTPS."""

    def __init__(self, cfg, cache: Cache):
        self.cfg, self.cache = cfg, cache
        self.s = requests.Session()
        self.s.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))

    def fetch_one(self, row) -> dict:
        """Fetch one fetch-plan row into the cache; return a status record."""
        key = str(row.image_id)
        if self.cache.has(key):
            return {"image_id": key, "status": "cached", "nbytes": 0}
        url = row.access_url
        if row.mode == "cutout":
            url = f"{url}?center={row.ra_c:.6f},{row.dec_c:.6f}d&size={row.size_deg:.5f}"
        dest = self.cache.cutout_path(key)
        try:
            with atomic_path(dest) as tmp, self.s.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                # tmp must be a valid FITS before we accept it
                with fits.open(tmp):
                    pass
            version = _post_process(dest, self.cache, key, self.cfg.strip_epsf_from_cutouts)
            self.cache.record(
                key,
                "cutout",
                dest,
                "ok",
                dest.stat().st_size,
                version,
                row.mode,
                row.ra_c,
                row.dec_c,
                row.size_deg,
            )
            time.sleep(self.cfg.fetch_pause_s)
            n = dest.stat().st_size + (
                self.cache.psf_path(key).stat().st_size if self.cache.psf_path(key).exists() else 0
            )
            return {"image_id": key, "status": "ok", "version": version, "nbytes": n}
        except Exception as e:  # keep going; failures are retried on the next `fetch`
            self.cache.record(key, "cutout", dest, f"error: {e}"[:200])
            return {"image_id": key, "status": f"error: {e}", "nbytes": 0}


class MirrorBackend:
    """Copy images from another sxforce cache (cfg.mirror_dir = its <work>/cache): for runs on
    pre-staged data, and for repeatable tests of the streaming loop without network access.
    """

    def __init__(self, cfg, cache: Cache):
        if not cfg.mirror_dir:
            raise ValueError("fetch_backend: mirror needs mirror_dir")
        self.cfg, self.cache = cfg, cache
        self.src = Cache.__new__(Cache)
        self.src.root, self.src.release = Path(cfg.mirror_dir), cache.release

    def fetch_one(self, row) -> dict:
        """Copy one fetch-plan row's image and ePSF from the mirror; return a status record."""
        key = str(row.image_id)
        if self.cache.has(key):
            return {"image_id": key, "status": "cached", "nbytes": 0}
        src, dest = self.src.cutout_path(key), self.cache.cutout_path(key)
        try:
            n = 0
            for a, b in ((src, dest), (self.src.psf_path(key), self.cache.psf_path(key))):
                if not a.exists():
                    raise FileNotFoundError(a)
                with atomic_path(b) as tmp:
                    shutil.copyfile(a, tmp)
                n += b.stat().st_size
            with fits.open(dest) as h:
                version = str(h[0].header.get("VERSION", ""))
            self.cache.record(
                key, "cutout", dest, "ok", n, version, row.mode, row.ra_c, row.dec_c, row.size_deg
            )
            return {"image_id": key, "status": "ok", "version": version, "nbytes": n}
        except Exception as e:
            self.cache.record(key, "cutout", dest, f"error: {e}"[:200])
            return {"image_id": key, "status": f"error: {e}", "nbytes": 0}


class S3Backend:
    """Range-read cutouts from s3://nasa-irsa-spherex (anonymous).  NOT IMPLEMENTED YET.

    Needs: fsspec/s3fs, WCS->pixel bbox, section reads of IMAGE/FLAGS/VARIANCE/ZODI, and header
    CRPIX/CRPIX*A bookkeeping that matches the IRSA service convention exactly (the ePSF zone
    lookup depends on it). Milestone 6.
    """

    def __init__(self, cfg, cache):
        raise NotImplementedError("S3 backend is planned; use fetch_backend: irsa_cutout or full")


def get_backend(cfg, cache):
    """Return the fetch backend selected by ``cfg.fetch_backend``."""
    if cfg.fetch_backend in ("irsa_cutout", "full"):
        return HttpBackend(cfg, cache)
    if cfg.fetch_backend == "mirror":
        return MirrorBackend(cfg, cache)
    if cfg.fetch_backend == "s3":
        return S3Backend(cfg, cache)
    raise ValueError(cfg.fetch_backend)


def fetch_all(cfg, cache: Cache, plan) -> list[dict]:
    """Fetch every row of a fetch plan with ``cfg.fetch_workers`` threads."""
    backend = get_backend(cfg, cache)
    rows = list(plan.itertuples())
    if cfg.fetch_backend == "full":
        rows = list(plan.assign(mode="full").itertuples())
    with ThreadPoolExecutor(cfg.fetch_workers) as ex:
        return list(ex.map(backend.fetch_one, rows))
