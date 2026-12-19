"""P4: PSF wings, avoidance flags, photometric self-calibration."""

import numpy as np
import pandas as pd
import pytest

from spherex_legacy.config import Config
from spherex_legacy.psf.wings import WingProfile, WingTable, default_path


def _profile(rmax=40.0, normalise="total"):
    r = np.array([4.0, 6.0, 9.0, 13.0, 20.0, 30.0])
    return WingProfile(r, 5e-4 * (r / 4.0) ** -3, 3.5, rmax, 3.0, normalise)


def test_wing_normalisation_and_radius():
    from spherex_legacy.models.render import render_template

    w = _profile()
    assert 0 < w.W < 0.2 and abs(w.core_frac * (1 + w.W) - 1) < 1e-12
    psf = np.zeros((41, 41))
    yy, xx = np.mgrid[-20:21, -20:21] / 5.0  # oversampling 5: a Gaussian core, sigma 1 px
    psf[:] = np.exp(-0.5 * (xx**2 + yy**2))
    psf /= psf.sum()
    cd = np.eye(2) * 6.15
    comps = [(0, 0.0, 0, 0, 1.0), (0, 0.0, 0, 0, 0.0)]
    t0 = render_template(psf, 5, 50.3, 50.6, comps, cd, hs=7)
    small = render_template(psf, 5, 50.3, 50.6, comps, cd, hs=7, wing=w, wing_hs=0)
    big = render_template(psf, 5, 50.3, 50.6, comps, cd, hs=7, wing=w, wing_hs=42)
    assert abs(t0.total - 1) < 2e-3
    assert big.total == pytest.approx(
        1.0, abs=3e-3
    )  # per unit total light: all of it on the stamp
    assert small.total < big.total - 0.01  # truncated wing: part of the light off-stamp
    assert big.stamp.shape[0] == 2 * 42 + 1
    core = render_template(
        psf, 5, 50.3, 50.6, comps, cd, hs=7, wing=_profile(normalise="core"), wing_hs=42
    )
    assert core.total == pytest.approx(
        1.0 + w.W, abs=3e-3
    )  # per unit ePSF flux: the wing is extra light
    assert np.allclose(core.stamp * w.core_frac, big.stamp)
    r = w.radius_for([1e2, 1e4, 1e6], 1.0)
    assert r[0] == 0 or r[0] < r[1] < r[2] <= w.rmax


def test_default_wing_table_loads():
    tab = WingTable.read(default_path(), 40.0, 3.5)
    for d in range(1, 7):
        p = tab.get(d)
        assert 0.01 < p.W < 0.3 and 1.0 <= p.slope <= 4.0


def test_avoid_bits_geometry():
    from spherex_legacy.catalog.avoid import (
        AVOID_EXTENDED,
        AVOID_STAR,
        avoid_bits,
        star_radius_arcsec,
    )

    cfg = Config(
        avoid_star_r12_arcsec=60.0,
        avoid_star_slope=0.25,
        avoid_gal_scale=1.0,
        avoid_gal_pad_arcsec=0.0,
    )
    ra0, dec0 = 200.0, 30.0
    c = np.cos(np.deg2rad(dec0))
    off = (
        np.array([[0, 50], [0, 70], [0, 100], [90, 0], [0, 25], [25, 0]]) / 3600.0
    )  # (east, north) arcsec
    model = pd.DataFrame({"ra": ra0 + off[:, 0] / c, "dec": dec0 + off[:, 1]})
    stars = pd.DataFrame({"ra": [ra0], "dec": [dec0], "g": [12.0]})
    stars["radius_arcsec"] = star_radius_arcsec(stars.g, cfg)
    gal = pd.DataFrame(
        {
            "ra": [ra0 + 100 / 3600 / c],
            "dec": [dec0],
            "a_arcsec": [30.0],
            "ba": [0.5],
            "pa_deg": [90.0],
            "source": ["t"],
        }
    )  # major axis east-west
    model.loc[len(model)] = [ra0 + (100 + 25) / 3600 / c, dec0]  # inside along the major axis
    model.loc[len(model)] = [
        ra0 + 100 / 3600 / c,
        dec0 + 20 / 3600,
    ]  # outside along the minor axis
    b = avoid_bits(model, stars, gal, cfg)
    assert list(b[:5] & AVOID_STAR) == [1, 0, 0, 0, 1]
    assert b[3] & AVOID_EXTENDED and b[6] & AVOID_EXTENDED and not b[7] & AVOID_EXTENDED
    assert star_radius_arcsec([8.0], cfg)[0] == pytest.approx(60 * 10 ** (0.4 * 4 * 0.25))


def test_selfcal_recovers_flat_and_zero_points():
    from spherex_legacy.products.selfcal import selfcal

    rng = np.random.default_rng(1)
    n_star, n_img = 120, 60
    cfg = Config()
    rows = []
    zp_true = rng.normal(0, 0.01, n_img)
    for s in range(n_star):
        f0 = 10 ** rng.uniform(3, 4)
        for i in range(n_img):
            x, y = rng.uniform(0, 2040, 2)
            u = (x - 1020) / 1020
            lnf = 0.01 * u + 0.005 * u * u + zp_true[i]
            rows.append(
                (
                    f"s{s}",
                    f"img{i}",
                    0.75 + 0.01 * i,
                    f0 * np.exp(lnf) * (1 + 0.002 * rng.normal()),
                    0.002 * f0,
                    x,
                    y,
                )
            )
    meas = pd.DataFrame(
        rows, columns=["src_id", "image_id", "wave_um", "flux_ujy", "err_ujy", "x_det", "y_det"]
    )
    meas = meas.sort_values(["src_id", "wave_um"]).reset_index(drop=True)
    model = pd.DataFrame(
        {
            "src_id": [f"s{s}" for s in range(n_star)],
            "is_gaia": True,
            "gaia_g": 15.0,
            "ls_type": "PSF",
        }
    )
    fac, info = selfcal(meas, np.ones(len(meas)), model, np.ones(len(meas), bool), cfg)
    assert info["status"] == "ok"
    a = info["flat"][1]
    assert a[0] == pytest.approx(0.01, abs=1e-3) and a[2] == pytest.approx(0.005, abs=1.5e-3)
    cal = meas.flux_ujy / fac
    sc = (cal / cal.groupby(meas.src_id).transform("median") - 1).std()
    raw = (meas.flux_ujy / meas.flux_ujy.groupby(meas.src_id).transform("median") - 1).std()
    assert sc < 0.4 * raw and sc < 0.004
    assert info["floor"] < 0.003


def test_mask_pixels():
    from types import SimpleNamespace

    from astropy.wcs import WCS

    from spherex_legacy.catalog.avoid import mask_pixels, star_radius_arcsec

    cfg = Config(
        avoid_mask_star_gmax=11.0,
        avoid_mask_frac=0.5,
        avoid_star_r12_arcsec=60.0,
        avoid_star_slope=0.3,
    )
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [200.0, 30.0]
    w.wcs.crpix = [51.0, 51.0]
    w.wcs.cdelt = [-6.15 / 3600, 6.15 / 3600]
    exp = SimpleNamespace(
        ivar=np.ones((101, 101)),
        pix_arcsec=6.15,
        shape=(101, 101),
        world_to_pix=lambda ra, dec: w.all_world2pix(ra, dec, 0),
    )
    stars = pd.DataFrame({"ra": [200.0, 200.0], "dec": [30.0, 30.05], "g": [10.0, 12.0]})
    stars["radius_arcsec"] = star_radius_arcsec(stars.g, cfg)
    n = mask_pixels(exp, stars, cfg)
    r_pix = 0.5 * stars.radius_arcsec[0] / 6.15  # only the G = 10 star is masked
    yy, xx = np.mgrid[:101, :101]
    rr = np.hypot(xx - 50, yy - 50)
    assert (exp.ivar[rr < r_pix - 1] == 0).all() and (exp.ivar[rr > r_pix + 1] == 1).all()
    assert n == int((exp.ivar == 0).sum()) and abs(n - np.pi * r_pix**2) < 0.15 * np.pi * r_pix**2
