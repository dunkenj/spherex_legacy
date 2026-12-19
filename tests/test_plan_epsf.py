import numpy as np
import pandas as pd
from astropy.io import fits

from spherex_legacy.archive.plan import parse_s_region, plan_fetch
from spherex_legacy.psf.epsf import EpsfTable, cutout_to_parent_pixels


def test_parse_s_region():
    p = parse_s_region("POLYGON ICRS 10 20 11 20 11 21 10 21")
    assert p.shape == (4, 2)


def _ex(ra, dec, half=1.75):
    s = (
        f"POLYGON ICRS {ra - half} {dec - half} {ra + half} {dec - half} "
        f"{ra + half} {dec + half} {ra - half} {dec + half}"
    )
    return dict(obs_id="a", image_id="a", access_url="u", s_region=s, mjd=60000.0, detector=1)


def test_plan_cutout_vs_full():
    ex = pd.DataFrame([_ex(150.0, 2.0)])
    small = plan_fetch(ex, [150.0], [2.0], [0.15], 0.017, 0.5)
    assert small.iloc[0]["mode"] == "cutout" and small.iloc[0].size_deg < 0.5
    ra = np.linspace(148.6, 151.4, 12)
    big = plan_fetch(ex, ra, np.full(12, 2.0), np.full(12, 0.15), 0.017, 0.5)
    assert big.iloc[0]["mode"] == "full" or big.iloc[0].size_deg > 2.5
    far = plan_fetch(ex, [200.0], [2.0], [0.15], 0.017, 0.5)
    assert far.empty


def test_epsf_zone_lookup_and_pixels():
    xs, ys = np.meshgrid(np.arange(21) * 100 + 50, np.arange(21) * 100 + 50)
    n = 441
    tab = fits.BinTableHDU.from_columns(
        [
            fits.Column("XCENTER", "D", array=xs.ravel()),
            fits.Column("YCENTER", "D", array=ys.ravel()),
            fits.Column("CWAVE", "D", array=np.linspace(1, 2, n)),
            fits.Column("CBAND", "D", array=np.full(n, 0.02)),
            fits.Column("EPSF", "1089D", dim="(33,33)", array=np.ones((n, 1089))),
        ]
    )
    tab.header["OVSMPX"] = 5
    e = EpsfTable.from_hdu(tab)
    assert e.epsf.shape == (441, 33, 33)
    z = e.nearest_zone(np.array([52.0, 2049.0]), np.array([48.0, 1951.0]))
    assert (e.xcenter[z[1]], e.ycenter[z[1]]) == (2050.0, 1950.0)
    assert abs(e.xcenter[z[0]] - 50) < 1e-9 and abs(e.ycenter[z[0]] - 50) < 1e-9
    assert abs(e.stamp(0).sum() - 1) < 1e-12
    hdr = {
        "CRPIX1A": 2 - 501.0,
        "CRPIX2A": 2 - 1001.0,
    }  # cutout origin at parent (500, 1000) 0-based
    xo, yo = cutout_to_parent_pixels(10.0, 20.0, hdr)
    assert (xo, yo) == (510.0, 1020.0)
