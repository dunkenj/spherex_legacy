"""Download backends. All write atomically and register in the cache manifest.

IRSA cutout service pattern (from the IRSA cutout/PSF tutorials):
    <access_url>?center={ra},{dec}d&size={size_deg}
VERIFY: units/limits of `size` and behaviour for non-square requests against the docs.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import requests
from astropy.io import fits

from .cache import Cache, atomic_path


def _post_process(path, cache: Cache, obs_id: str, strip_epsf: bool):
    """Read version, move the (large) EPSF table to the per-exposure psf store."""
    with fits.open(path) as hdul:
        version = str(hdul[0].header.get("VERSION", ""))
        if "EPSF" in hdul and not cache.psf_path(obs_id).exists():
            fits.HDUList([fits.PrimaryHDU(), hdul["EPSF"].copy()]).writeto(cache.psf_path(obs_id), overwrite=True)
        if strip_epsf and "EPSF" in hdul:
            keep = fits.HDUList([h for h in hdul if h.name != "EPSF"])
            with atomic_path(path) as tmp:
                keep.writeto(tmp, overwrite=True)
    return version


class HttpBackend:
    def __init__(self, cfg, cache: Cache):
        self.cfg, self.cache = cfg, cache
        self.s = requests.Session()
        self.s.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))

    def fetch_one(self, row) -> dict:
        key = str(row.image_id)
        if self.cache.has(key):
            return {"image_id": key, "status": "cached"}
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
            self.cache.record(key, "cutout", dest, "ok", dest.stat().st_size, version, row.mode,
                              row.ra_c, row.dec_c, row.size_deg)
            time.sleep(self.cfg.fetch_pause_s)
            return {"image_id": key, "status": "ok", "version": version}
        except Exception as e:  # keep going; failures are retried on the next `fetch`
            self.cache.record(key, "cutout", dest, f"error: {e}"[:200])
            return {"image_id": key, "status": f"error: {e}"}


class S3Backend:
    """Range-read cutouts from s3://nasa-irsa-spherex (anonymous).  NOT IMPLEMENTED YET.

    Needs: fsspec/s3fs, WCS->pixel bbox, section reads of IMAGE/FLAGS/VARIANCE/ZODI, and header
    CRPIX/CRPIX*A bookkeeping that matches the IRSA service convention exactly (the ePSF zone lookup
    depends on it). Milestone 6.
    """
    def __init__(self, cfg, cache):
        raise NotImplementedError("S3 backend is planned; use fetch_backend: irsa_cutout or full")


def get_backend(cfg, cache):
    if cfg.fetch_backend in ("irsa_cutout", "full"):
        return HttpBackend(cfg, cache)
    if cfg.fetch_backend == "s3":
        return S3Backend(cfg, cache)
    raise ValueError(cfg.fetch_backend)


def fetch_all(cfg, cache: Cache, plan) -> list[dict]:
    backend = get_backend(cfg, cache)
    rows = list(plan.itertuples())
    if cfg.fetch_backend == "full":
        rows = list(plan.assign(mode="full").itertuples())
    with ThreadPoolExecutor(cfg.fetch_workers) as ex:
        return list(ex.map(backend.fetch_one, rows))
