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
    stars = pd.DataFrame(dict(ra=ra, dec=dec, pmra=0.0, pmdec=0.0, ref_epoch=2016.0,
                              phot_g_mean_mag=np.linspace(13, 16, len(ra))))
    cfg = Config(psf_min_stars=8, psf_max_stars=100)
    res = gaia_psf.refine(exp, stars, cfg)
    assert res["chi2_after"] < res["chi2_before"]
    assert abs(res["corr"].scale - 1.25) < 0.05
    assert abs(res["corr"].dx - 0.1) < 0.05 and abs(res["corr"].dy + 0.05) < 0.05


def test_isolation_mask():
    ra = np.array([10.0, 10.0 + 5 / 3600, 10.5])
    dec = np.zeros(3)
    m = gaia_psf.isolation_mask(ra, dec, ra, dec, 30.0)
    assert list(m) == [False, False, True]


def _scene(n_stars=150, seed=2, sigma=0.5, scale=1.0, sat_index=None):
    psf = _gauss()
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.crpix = [N / 2 + 0.5, N / 2 + 0.5]
    w.wcs.cdelt = [-PIX / 3600, PIX / 3600]
    cd = w.pixel_scale_matrix * 3600
    rng = np.random.default_rng(seed)
    xs, ys = rng.uniform(15, N - 15, n_stars), rng.uniform(15, N - 15, n_stars)
    g = rng.uniform(12.5, 17.0, n_stars)
    img = np.zeros((N, N))
    for x, y, m in zip(xs, ys, g):
        t = render_template(psf, 5, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=9, corr=PsfCorrection(scale, 0, 0))
        img[t.iy0:t.iy0 + 19, t.ix0:t.ix0 + 19] += 400.0 * 10 ** (-0.4 * (m - 14.0)) * t.stamp
    img += rng.normal(0, sigma, img.shape)
    ivar = np.full(img.shape, 1 / sigma ** 2)
    if sat_index is not None:                      # mask the core of one (bright) star
        xi, yi = int(round(xs[sat_index])), int(round(ys[sat_index]))
        ivar[yi - 1:yi + 2, xi - 1:xi + 2] = 0
    zx, zy = np.meshgrid(np.linspace(0, N, 21), np.linspace(0, N, 21))
    ep = EpsfTable(zx.ravel(), zy.ravel(), np.tile(psf, (441, 1, 1)), np.full(441, 2.5), np.full(441, 0.03), 5)
    hdr = fits.Header()
    hdr["CRPIX1A"], hdr["CRPIX2A"] = 1.0, 1.0
    exp = Exposure("e", 60800.0, "7.0.5", hdr, w, img, ivar, ep, PIX, cd)
    ra, dec = w.all_pix2world(xs, ys, 0)
    stars = pd.DataFrame(dict(ra=ra, dec=dec, pmra=0.0, pmdec=0.0, ref_epoch=2016.0, phot_g_mean_mag=g))
    return exp, stars, g


def _gauss():
    gr = (np.arange(33) - 16) / 5
    yy, xx = np.meshgrid(gr, gr, indexing="ij")
    p = np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.9 ** 2))
    return p / p.sum()


def test_choose_brightest_and_skip_masked_core():
    exp, stars, g = _scene(sat_index=None)
    brightest = int(np.argmin(g))
    exp2, _, _ = _scene(sat_index=brightest)
    cfg = Config(psf_max_stars=40)
    ss = gaia_psf.choose_stars(exp, stars, cfg)
    assert len(ss.x) == 40 and ss.n_in_image == 150
    assert np.all(np.diff(ss.g) >= 0)                       # brightest first
    assert ss.g.max() <= np.sort(g)[41]                      # only the brightest ones
    ss2 = gaia_psf.choose_stars(exp2, stars, cfg)
    assert ss2.g.min() > g.min()                             # masked bright star skipped
    assert len(gaia_psf.choose_stars(exp, stars, Config(psf_max_stars=0)).x) == 150   # 0 = no limit


def test_qa_png_written(tmp_path):
    from spherex_lofar.psf.qa import make_qa_png, make_summary_png
    exp, stars, g = _scene(scale=1.2)
    cfg = Config(psf_max_stars=60)
    res = gaia_psf.refine(exp, stars, cfg)
    assert abs(res["corr"].scale - 1.2) < 0.05 and res["n_stars"] == 60
    ss = gaia_psf.choose_stars(exp, stars, cfg)
    p = make_qa_png(exp, ss, res["corr"], cfg, tmp_path / "qa.png")
    assert p.exists() and p.stat().st_size > 10_000
    rows = pd.DataFrame([dict(wave_um=1.0, scale=1.1, dx=0, dy=0, chi2_before=3.0, chi2_after=1.1, n_stars=50),
                         dict(wave_um=2.0, scale=1.2, dx=0, dy=0, chi2_before=3.0, chi2_after=1.1, n_stars=50)])
    assert make_summary_png(rows, tmp_path / "s.png").exists()
