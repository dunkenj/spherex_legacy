import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from spherex_legacy.config import Config
from spherex_legacy.imaging.exposure import Exposure
from spherex_legacy.models.render import PsfCorrection, render_template
from spherex_legacy.psf import gaia_psf
from spherex_legacy.psf.epsf import EpsfTable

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
    for x, y in zip(xs, ys, strict=False):
        t = render_template(
            psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=9, corr=PsfCorrection(1.25, 0.1, -0.05)
        )
        img[t.iy0 : t.iy0 + 19, t.ix0 : t.ix0 + 19] += 300.0 * t.stamp
    sigma = 0.5
    img += rng.normal(0, sigma, img.shape)
    zx, zy = np.meshgrid(np.linspace(0, N, 21), np.linspace(0, N, 21))
    ep = EpsfTable(
        zx.ravel(),
        zy.ravel(),
        np.tile(psf, (441, 1, 1)),
        np.full(441, 2.5),
        np.full(441, 0.03),
        os_,
    )
    hdr = fits.Header()
    hdr["CRPIX1A"], hdr["CRPIX2A"] = 1.0, 1.0
    exp = Exposure(
        "e", 60800.0, "7.0.5", hdr, w, img, np.full(img.shape, 1 / sigma**2), ep, PIX, cd
    )
    ra, dec = w.all_pix2world(xs, ys, 0)
    stars = pd.DataFrame(
        dict(
            ra=ra,
            dec=dec,
            pmra=0.0,
            pmdec=0.0,
            ref_epoch=2016.0,
            phot_g_mean_mag=np.linspace(13, 16, len(ra)),
        )
    )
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
    for x, y, m in zip(xs, ys, g, strict=False):
        t = render_template(
            psf, 5, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=9, corr=PsfCorrection(scale, 0, 0)
        )
        img[t.iy0 : t.iy0 + 19, t.ix0 : t.ix0 + 19] += 400.0 * 10 ** (-0.4 * (m - 14.0)) * t.stamp
    img += rng.normal(0, sigma, img.shape)
    ivar = np.full(img.shape, 1 / sigma**2)
    if sat_index is not None:  # mask the core of one (bright) star
        xi, yi = int(round(xs[sat_index])), int(round(ys[sat_index]))
        ivar[yi - 1 : yi + 2, xi - 1 : xi + 2] = 0
    zx, zy = np.meshgrid(np.linspace(0, N, 21), np.linspace(0, N, 21))
    ep = EpsfTable(
        zx.ravel(), zy.ravel(), np.tile(psf, (441, 1, 1)), np.full(441, 2.5), np.full(441, 0.03), 5
    )
    hdr = fits.Header()
    hdr["CRPIX1A"], hdr["CRPIX2A"] = 1.0, 1.0
    exp = Exposure("e", 60800.0, "7.0.5", hdr, w, img, ivar, ep, PIX, cd)
    ra, dec = w.all_pix2world(xs, ys, 0)
    stars = pd.DataFrame(
        dict(ra=ra, dec=dec, pmra=0.0, pmdec=0.0, ref_epoch=2016.0, phot_g_mean_mag=g)
    )
    return exp, stars, g


def _gauss():
    gr = (np.arange(33) - 16) / 5
    yy, xx = np.meshgrid(gr, gr, indexing="ij")
    p = np.exp(-(xx**2 + yy**2) / (2 * 0.9**2))
    return p / p.sum()


def test_choose_brightest_and_skip_masked_core():
    exp, stars, g = _scene(sat_index=None)
    brightest = int(np.argmin(g))
    exp2, _, _ = _scene(sat_index=brightest)
    cfg = Config(psf_max_stars=40)
    ss = gaia_psf.choose_stars(exp, stars, cfg)
    assert len(ss.x) == 40 and ss.n_in_image == 150
    assert np.all(np.diff(ss.g) >= 0)  # brightest first
    assert ss.g.max() <= np.sort(g)[41]  # only the brightest ones
    ss2 = gaia_psf.choose_stars(exp2, stars, cfg)
    assert ss2.g.min() > g.min()  # masked bright star skipped
    assert len(gaia_psf.choose_stars(exp, stars, Config(psf_max_stars=0)).x) == 150  # 0 = no limit


def test_qa_png_written(tmp_path):
    from spherex_legacy.psf.qa import make_qa_png, make_summary_png

    exp, stars, g = _scene(scale=1.2)
    cfg = Config(psf_max_stars=60)
    res = gaia_psf.refine(exp, stars, cfg)
    assert abs(res["corr"].scale - 1.2) < 0.05 and res["n_stars"] == 60
    ss = gaia_psf.choose_stars(exp, stars, cfg)
    p = make_qa_png(exp, ss, res["corr"], cfg, tmp_path / "qa.png")
    assert p.exists() and p.stat().st_size > 10_000
    rows = pd.DataFrame(
        [
            dict(wave_um=1.0, scale=1.1, dx=0, dy=0, chi2_before=3.0, chi2_after=1.1, n_stars=50),
            dict(wave_um=2.0, scale=1.2, dx=0, dy=0, chi2_before=3.0, chi2_after=1.1, n_stars=50),
        ]
    )
    assert make_summary_png(rows, tmp_path / "s.png").exists()


def _corr_table():
    """Two bands of healthy fits plus one failed optimisation in band 2."""
    rng = np.random.default_rng(1)
    n = 20
    rows = []
    for w, s in ((0.91, 0.75), (4.69, 0.82)):
        for _ in range(n):
            rows.append(
                dict(
                    wave_um=w,
                    scale=s * np.exp(rng.normal(0, 0.02)),
                    dx=rng.normal(0, 0.02),
                    dy=rng.normal(0, 0.02),
                    chi2_before=3.0,
                    chi2_after=2.0,
                )
            )
    rows.append(
        dict(wave_um=4.69, scale=0.079, dx=-0.47, dy=0.13, chi2_before=1.08, chi2_after=1.90)
    )  # bad
    rows.append(
        dict(wave_um=4.69, scale=0.821, dx=0.04, dy=0.0, chi2_before=1.007, chi2_after=1.008)
    )  # ~equal: fine
    rows.append(
        dict(wave_um=0.91, scale=1.0, dx=0.0, dy=0.0, chi2_before=np.nan, chi2_after=np.nan)
    )  # too few stars
    return pd.DataFrame(rows, index=[f"e{i}" for i in range(len(rows))])


def test_poor_fit_reasons_flags_only_failed_fit():
    df = _corr_table()
    r = gaia_psf.poor_fit_reasons(df, Config())
    bad = df.index[-3]
    assert set(r[bad].split(",")) == {"chi2_worse", "scale_outlier", "shift_outlier"}
    assert (r.drop(bad) == "").all()


def test_reference_corrections_per_band():
    df = _corr_table()
    r = gaia_psf.poor_fit_reasons(df, Config())
    good = np.isfinite(df.chi2_before.to_numpy()) & (r == "").to_numpy()
    ref = gaia_psf.reference_corrections(df, good)
    bad = df.index[-3]
    assert abs(ref.loc[bad, "ref_scale"] - 0.82) < 0.02 and abs(ref.loc[bad, "ref_dx"]) < 0.02
    assert abs(ref.loc[df.index[0], "ref_scale"] - 0.75) < 0.02
    assert ref.loc[bad, "ref_n"] == 21  # 20 healthy + the ~equal one, not the bad one


def test_refine_from_start_point_and_alternatives():
    exp, stars, g = _scene(scale=1.2)
    cfg = Config(psf_max_stars=60)
    alt = PsfCorrection(1.15, 0.0, 0.0)
    res = gaia_psf.refine(exp, stars, cfg, start=alt, alternatives=(alt, PsfCorrection()))
    assert abs(res["corr"].scale - 1.2) < 0.05
    c_alt, c_pipe = res["chi2_alt"]
    assert c_alt < c_pipe  # (optimiser minimises a robust cost, not the median chi2)
    assert abs(c_pipe - res["chi2_before"]) < 1e-12


def test_choose_after_retry():
    # collapsed fit (4.69 um case): band average wins
    assert gaia_psf.choose_after_retry(1.90, 1.03, 1.08) == "ref"
    # shift outlier that genuinely fits better (3.02 um case): the refit is kept
    assert gaia_psf.choose_after_retry(3.89, 7.04, 7.30) == "retry"
    # nothing beats the pipeline ePSF
    assert gaia_psf.choose_after_retry(2.0, 1.5, 1.2) == "pipeline"
    # non-finite never wins; ties prefer the simpler option
    assert gaia_psf.choose_after_retry(np.nan, 1.5, 2.0) == "ref"
    assert gaia_psf.choose_after_retry(1.0, 1.0, 1.0) == "pipeline"
    assert gaia_psf.choose_after_retry(np.nan, np.nan, np.nan) == "pipeline"


def test_too_few_star_corrections_use_clean_band_average():
    df = _corr_table()
    df["psf_status"] = "fit"
    bad, few0 = df.index[-3], df.index[-1]  # few0: _corr_table's no-fit row
    df.loc[bad, ["scale", "dx", "dy", "psf_status"]] = [
        0.82,
        0.0,
        0.0,
        "fallback_ref",
    ]  # after retry
    # an accepted outlier refit far from the band: must not pull the average
    df.loc["out"] = dict(
        wave_um=4.69,
        scale=2.0,
        dx=0.3,
        dy=0.3,
        chi2_before=7.0,
        chi2_after=3.9,
        psf_status="retry_best",
    )
    # too-few-star exposures in each band (status may be set or missing)
    df.loc["few1"] = dict(
        wave_um=4.69,
        scale=1.0,
        dx=0.0,
        dy=0.0,
        chi2_before=np.nan,
        chi2_after=np.nan,
        psf_status="too_few_stars",
    )
    df.loc["few2"] = dict(
        wave_um=0.92,
        scale=1.0,
        dx=0.0,
        dy=0.0,
        chi2_before=np.nan,
        chi2_after=np.nan,
        psf_status=None,
    )
    ref = gaia_psf.too_few_star_corrections(df, Config())
    assert set(ref.index) == {"few1", "few2", few0}  # every row without its own fit
    assert abs(ref.loc["few1", "ref_scale"] - 0.82) < 0.02 and ref.loc["few1", "ref_n"] == 21
    assert abs(ref.loc["few2", "ref_scale"] - 0.75) < 0.02 and ref.loc["few2", "ref_n"] == 20
