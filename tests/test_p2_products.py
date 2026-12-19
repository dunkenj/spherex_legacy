"""P2: sweep-only catalogue (owned / margin), reporting independence, row flags and binned
spectra."""

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from spherex_legacy.catalog.ls_io import build_model, in_box, photsys_mask
from spherex_legacy.config import Config
from spherex_legacy.models.render import render_template
from spherex_legacy.phot.linear_backend import fit_linear
from spherex_legacy.products import spectra as SP


def _sweep(path, ra, dec, brick="0001p000"):
    n = len(ra)
    Table(
        {
            "BRICKNAME": [brick] * n,
            "OBJID": np.arange(n),
            "RA": ra,
            "DEC": dec,
            "TYPE": ["PSF"] * n,
            "BRICK_PRIMARY": np.ones(n, bool),
            "MASKBITS": np.zeros(n, np.int16),
            "FLUX_Z": np.full(n, 10.0),
        }
    ).write(path)
    return path


def test_build_model_owned_box_margin_and_duplicates(tmp_path):
    main = _sweep(tmp_path / "main.fits", np.array([10.0, 10.5, 11.5]), np.array([0.0, 0.2, 0.2]))
    nb = _sweep(
        tmp_path / "nb.fits", np.array([12.1, 10.5]), np.array([0.1, 0.2]), brick="0121p000"
    )
    m = build_model([str(main)], "dr8", owned_box=[10.0, 11.0, -1, 1], margin_catalogs=[str(nb)])
    own = dict(zip(m.src_id, m.owned, strict=False))
    assert own == {
        "0001p000_0": True,
        "0001p000_1": True,
        "0001p000_2": False,
        "0121p000_0": False,
        "0121p000_1": False,
    }
    m2 = build_model([str(main)], "dr8")  # no box: the whole file is owned
    assert m2.owned.all()


def test_in_box_wraps_ra_zero():
    assert list(in_box([359.5, 0.5, 10.0], [0, 0, 0], [359.0, 1.0, -1, 1])) == [True, True, False]


def test_photsys_split():
    ra = np.array([180.0, 180.0, 10.0])  # NGC high dec; NGC low dec; M31 direction (b ~ -22): SGC
    dec = np.array([40.0, 20.0, 41.0])
    assert list(photsys_mask(ra, dec, "north")) == [True, False, False]
    assert list(photsys_mask(ra, dec, "south")) == [False, True, True]
    assert photsys_mask(ra, dec, "none").all()


def test_config_rejects_target_keys(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("targets: lotss.fits\n")
    with pytest.raises(ValueError, match="removed"):
        Config.from_yaml(f)


def test_flux_does_not_depend_on_which_sources_are_reported(gauss_psf, cd):
    """With the bounded set fixed by ownership, reporting 1 or all owned sources gives identical
    fluxes."""
    psf, os_ = gauss_psf
    rng = np.random.default_rng(4)
    pos = [(30, 30), (32.5, 30.5), (34, 28.5), (20, 40), (31, 33)]
    flux = [5.0, 0.0, 3.0, 1.0, 0.5]
    img = rng.normal(0, 0.2, (60, 60))
    tpls = []
    for (x, y), f in zip(pos, flux, strict=False):
        t = render_template(psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=7)
        tpls.append(t)
        img[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15] += f * t.stamp
    iv = np.full(img.shape, 25.0)
    owned = [0, 1, 2]  # sources 3, 4 are margin (bounded >= 0)
    a = fit_linear(img, iv, tpls, (0, 60, 0, 60), targets=owned, unbounded=owned)
    for k in owned:
        b = fit_linear(img, iv, tpls, (0, 60, 0, 60), targets=[k], unbounded=owned)
        assert b.flux[0] == pytest.approx(a.flux[k], abs=1e-12) and b.err[0] == pytest.approx(
            a.err[k], rel=1e-12
        )


def _cfg(tmp_path, **kw):
    return Config(workdir=str(tmp_path), **kw)


def test_flags_outlier_imgbad_and_binning(tmp_path):
    rng = np.random.default_rng(0)
    n = 60
    wave = np.sort(rng.uniform(0.8, 1.05, n))
    flux = 100 + rng.normal(0, 1, n)
    flux[30] = 20.0  # a deblending-style drop
    df = pd.DataFrame(
        {
            "src_id": "s",
            "tile": 1,
            "image_id": [f"i{k}" for k in range(n)],
            "wave_um": wave,
            "flux_ujy": flux,
            "err_ujy": 1.0,
            "info_frac": 0.9,
            "chi2_red": 1.0,
            "valid_frac": 1.0,
            "max_corr": 0.1,
        }
    )
    df.loc[5, "image_id"] = "bad"
    fits = pd.DataFrame(
        {
            "image_id": list(df.image_id),
            "tile": 1,
            "solver": "cholmod",
            "img_bad": [i == "bad" for i in df.image_id],
        }
    )
    model = pd.DataFrame({"src_id": ["s"], "maskbits": [0], "owned": [True]})
    f = SP.flag_rows(df, fits, model, _cfg(tmp_path))
    assert f[30] & SP.FLAG_OUTLIER and f[5] & SP.FLAG_IMG_BAD
    assert ((f & SP.QUALITY_FLAGS) != 0).sum() == 2
    df["flag_bits"] = f
    b = SP.bin_spectra(df)
    assert b.n.sum() == n - 2  # flagged rows are not binned
    assert np.allclose(b.flux_ujy, 100, atol=1.5) and (b.err_ujy > 0).all()


def test_low_info_rows_are_binned_but_not_reported(tmp_path):
    df = pd.DataFrame(
        {
            "src_id": "s",
            "tile": 1,
            "image_id": ["a", "b", "c"],
            "wave_um": [0.80, 0.801, 0.802],
            "flux_ujy": 1.0,
            "err_ujy": 1.0,
            "info_frac": [0.9, 0.1, 0.2],
            "chi2_red": 1.0,
            "valid_frac": 1.0,
            "max_corr": 0.1,
        }
    )
    fits = pd.DataFrame(
        {"image_id": ["a", "b", "c"], "tile": 1, "solver": "cholmod", "img_bad": False}
    )
    f = SP.flag_rows(
        df,
        fits,
        pd.DataFrame({"src_id": ["s"], "maskbits": [2], "owned": [True]}),
        _cfg(tmp_path, info_frac_min=0.5),
    )
    assert list(f & SP.FLAG_LOW_INFO > 0) == [False, True, True]
    assert (f & SP.FLAG_MASKBITS).all()  # BRIGHT star maskbit -> informational flag
    df["flag_bits"] = f
    assert SP.bin_spectra(df).n.sum() == 3
