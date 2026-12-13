import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from spherex_lofar.config import Config
from spherex_lofar.imaging.exposure import Exposure
from spherex_lofar.models.render import PsfCorrection, render_template
from spherex_lofar.psf.epsf import EpsfTable
from spherex_lofar.psf import gaia_psf

PIX, N = 6.15, 160


def test_refine_recovers_width_scale(gauss_psf):
    psf, os_ = gauss_psf
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.crpix = [N / 2 + 0.5, N / 2 + 0.5]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    cd = w.pixel_scale_matrix * 3600
    rng = np.random.default_rng(5)
    xs, ys = rng.uniform(15, N - 15, 25), rng.uniform(15, N - 15, 25)
    img = np.zeros((N, N))
    for x, y in zip(xs, ys):
        t = render_template(psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=9, corr=PsfCorrection(1.25, 0.1, -0.05))
        img[t.iy0:t.iy0 + 19, t.ix0:t.ix0 + 19] += 300.0 * t.stamp
    sigma = 0.5
    img += rng.normal(0, sigma, img.shape)
    zx, zy = np.meshgrid(np.linspace(0, N, 21), np.linspace(0, N, 21))
    ep = EpsfTable(zx.ravel(), zy.ravel(), np.tile(psf, (441, 1, 1)), np.full(441, 2.5), np.full(441, 0.03), os_)
    hdr = fits.Header()
    hdr["CRPIX1A"], hdr["CRPIX2A"] = 1.0, 1.0
    exp = Exposure("e", 60800.0, "7.0.5", hdr, w, img, np.full(img.shape, 1 / sigma ** 2), ep, PIX, cd)
    ra, dec = w.all_pix2world(xs, ys, 0)
    stars = pd.DataFrame(dict(ra=ra, dec=dec, pmra=0.0, pmdec=0.0, ref_epoch=2016.0))
    cfg = Config(psf_min_stars=8, stamp_halfsize_pix=9)
    res = gaia_psf.refine(exp, stars, cfg)
    assert res["chi2_after"] < res["chi2_before"]
    assert abs(res["corr"].scale - 1.25) < 0.05
    assert abs(res["corr"].dx - 0.1) < 0.05 and abs(res["corr"].dy + 0.05) < 0.05


def test_isolation_mask():
    ra = np.array([10.0, 10.0 + 5 / 3600, 10.5])
    dec = np.zeros(3)
    m = gaia_psf.isolation_mask(ra, dec, ra, dec, 30.0)
    assert list(m) == [False, False, True]
