import numpy as np
import pandas as pd

from spherex_legacy.catalog.ls_io import normalise
from spherex_legacy.catalog.schema import EFF_WAVE_UM, FLUX_COLUMNS, NMGY_TO_UJY
from spherex_legacy.models.seds import ls_sed_prior


def _model(**flux):
    base = {c: 10.0 for c in FLUX_COLUMNS if c != "flux_i"}
    base.update(flux)
    return pd.DataFrame({k: [v] for k, v in base.items()})


def _loginterp(w, w0, f0, w1, f1):
    t = (np.log(w) - np.log(w0)) / (np.log(w1) - np.log(w0))
    return (f0 + t * (f1 - f0)) * NMGY_TO_UJY


def test_bands_in_wavelength_order():
    lam = [EFF_WAVE_UM[c] for c in FLUX_COLUMNS]
    assert lam == sorted(lam) and "flux_i" in FLUX_COLUMNS


def test_prior_uses_i_band():
    m = _model(flux_r=10.0, flux_i=30.0, flux_z=20.0)
    mu, _ = ls_sed_prior(m, EFF_WAVE_UM["flux_i"], 1.0)
    assert np.isclose(mu[0], 30.0 * NMGY_TO_UJY)
    mu, _ = ls_sed_prior(m, 0.85, 1.0)
    assert np.isclose(mu[0], _loginterp(0.85, 0.780, 30.0, 0.913, 20.0))


def test_prior_without_i_band_is_unchanged():
    expect = _loginterp(0.80, 0.623, 10.0, 0.913, 20.0)
    for m in (
        _model(flux_z=20.0),  # no column (older model.parquet)
        _model(flux_z=20.0, flux_i=np.nan),  # DR8/DR9, north
        # DR10/DR11 brick without i coverage
        _model(flux_z=20.0, flux_i=0.0),
    ):
        mu, _ = ls_sed_prior(m, 0.80, 1.0)
        assert np.isclose(mu[0], expect)


def test_normalise_keeps_flux_i():
    raw = pd.DataFrame(
        {
            "brickname": ["1500p020"] * 2,
            "objid": [1, 2],
            "ra": [150.0, 150.1],
            "dec": [2.0, 2.1],
            "type": ["PSF", "EXP"],
            "brick_primary": [True] * 2,
            "flux_g": [1.0, 2.0],
            "flux_i": [3.0, 4.0],
        }
    )
    m = normalise(raw, "dr10")
    assert list(m.flux_i) == [3.0, 4.0]
    m = normalise(raw.drop(columns="flux_i"), "dr9")
    assert m.flux_i.isna().all()
