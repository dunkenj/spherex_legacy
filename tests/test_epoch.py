import numpy as np

from spherex_legacy.catalog.epoch import mjd_to_year, propagate


def test_year():
    assert abs(mjd_to_year(51544.5) - 2000.0) < 1e-9


def test_propagate_pm():
    # 1000 mas/yr in dec over 10 yr -> 10 arcsec
    mjd = 51544.5 + 365.25 * (2026.0 - 2000.0)
    ra, dec = propagate(10.0, 0.0, 0.0, 1000.0, 2016.0, mjd)
    assert abs((dec - 0.0) * 3600 - 10.0) < 1e-6 and abs(ra - 10.0) < 1e-9
    ra, dec = propagate(10.0, 60.0, 1000.0, np.nan, 2016.0, mjd)
    assert abs((ra - 10.0) * np.cos(np.deg2rad(60)) * 3600 - 10.0) < 1e-6
