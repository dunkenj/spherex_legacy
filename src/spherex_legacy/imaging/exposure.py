"""Load one cached SPHEREx exposure (cutout MEF + ePSF store) into numpy arrays.

HDU names follow the QR2/QR3 Level-2 layout: IMAGE, FLAGS, VARIANCE, ZODI, PSF/EPSF, WCS-WAVE.
Units: IMAGE in MJy/sr -> converted here to microJy per pixel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area, proj_plane_pixel_scales

from ..psf.epsf import EpsfTable, cutout_to_parent_pixels
from .wave import WaveMap

MJYSR_TO_UJY_PER_SR = 1e12


class BadExposureError(Exception):
    """Image that should not be measured (e.g. failed fine astrometry)."""


@dataclass
class Exposure:
    """One SPHEREx image: calibrated flux and inverse variance, mask, WCS and ePSF."""

    obs_id: str
    mjd: float
    version: str
    header: fits.Header
    wcs: WCS
    flux: np.ndarray  # uJy / pixel (zodiacal model subtracted if requested)
    ivar: np.ndarray  # 1/uJy^2, 0 where masked
    epsf: EpsfTable
    pix_arcsec: float
    cd_arcsec: np.ndarray  # 2x2, (xi, eta) arcsec per pixel (x, y)
    wcs_wave: WCS | None = None
    wavemap: WaveMap | None = None
    wave_ok: bool = False

    @classmethod
    def load(
        cls,
        cutout_path,
        psf_path,
        obs_id,
        mjd,
        subtract_zodi=True,
        ignore_bits=(),
        skip_bad_astrometry=False,
    ) -> Exposure:
        """Read an exposure from a cached image file and its ePSF table.

        Raises BadExposureError if the image cannot be used.
        """
        with fits.open(cutout_path) as h:
            hdr = h["IMAGE"].header
            img = np.asarray(h["IMAGE"].data, float)
            var = np.asarray(h["VARIANCE"].data, float)
            flags = np.asarray(h["FLAGS"].data, np.int64)
            zodi = np.asarray(h["ZODI"].data, float) if "ZODI" in h else None
            prim = h[0].header
            version = str(prim.get("VERSION", ""))
            wcs = WCS(hdr)
            fin = prim.get("FINAST", hdr.get("FINAST"))
            if skip_bad_astrometry and fin not in (None, 0, "0"):
                # TODO(verify) keyword location
                raise BadExposureError(f"FINAST={fin} (fine astrometry failed)")
            wave = None
            try:
                wavemap = WaveMap.from_hdu(h["WCS-WAVE"]) if "WCS-WAVE" in h else None
            except Exception:
                wavemap = None
            epsf = EpsfTable.from_hdu(h["EPSF"]) if "EPSF" in h else None
        if epsf is None:
            with fits.open(psf_path) as h:
                epsf = EpsfTable.from_hdu(h["EPSF"])
        if subtract_zodi and zodi is not None:
            img = img - zodi
        omega_sr = np.deg2rad(1.0) ** 2 * proj_plane_pixel_area(wcs)  # deg^2 -> sr
        to_ujy = MJYSR_TO_UJY_PER_SR * omega_sr
        flux, sig2 = img * to_ujy, var * to_ujy**2
        ignore_mask = np.int64(sum(1 << b for b in ignore_bits))
        bad = ((flags & ~ignore_mask) != 0) | ~np.isfinite(flux) | ~np.isfinite(sig2) | (sig2 <= 0)
        ivar = np.where(bad, 0.0, 1.0 / np.where(sig2 > 0, sig2, 1.0))
        flux = np.where(bad, 0.0, flux)
        wave_ok = bool(wavemap is not None and wavemap.validate(epsf))
        cd = wcs.pixel_scale_matrix * 3600.0
        pix = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600.0)
        return cls(
            obs_id, mjd, version, hdr, wcs, flux, ivar, epsf, pix, cd, wave, wavemap, wave_ok
        )

    @property
    def shape(self):
        """Image shape (ny, nx)."""
        return self.flux.shape

    def world_to_pix(self, ra, dec):
        """0-based cutout pixel coordinates of (ra, dec) in deg."""
        return self.wcs.all_world2pix(ra, dec, 0)

    def parent_pixels(self, x, y):
        """Convert cutout pixel coordinates to parent (full-detector) pixels."""
        return cutout_to_parent_pixels(x, y, self.header)

    def wave_at(self, x, y, source="wave_table"):
        """(wavelength, bandwidth, source-label) at 0-based cutout pixel positions.
        'wave_table' uses WCS-WAVE interpolated per position when it validated against the zone
        wavelengths, otherwise the nearest ePSF zone's CWAVE/CBAND.
        """
        x, y = np.atleast_1d(x), np.atleast_1d(y)
        if source == "wave_table" and self.wavemap is not None and self.wave_ok:
            xp, yp = self.parent_pixels(x, y)
            w, bw = self.wavemap.at(xp, yp)
            return w, bw, np.full(len(w), "wave_table")
        z = self.zones_for(x, y)
        return self.epsf.cwave[z], self.epsf.cband[z], np.full(len(z), "zone")

    def zones_for(self, x, y):
        """Index of the nearest ePSF zone for each cutout pixel position."""
        xp, yp = self.parent_pixels(x, y)
        return self.epsf.nearest_zone(xp, yp)
