"""Weak flux priors for the linear solver from LS optical (g, r, i, z) and WISE photometry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..catalog.schema import EFF_WAVE_UM, FLUX_COLUMNS, NMGY_TO_UJY


def ls_sed_prior(model: pd.DataFrame, wave_um: float, noise_floor_ujy: float, scale: float = 5.0):
    """Return (mu, ivar) in uJy per source at `wave_um`.

    mu: log-wavelength interpolation of positive LS fluxes (flat extrapolation beyond the ends).
    Bands a source has no measurement in (no i band before DR10 or in the north; flux 0 where a
    band has no coverage; a column missing from an older model.parquet) are skipped.
    sigma = max(scale*|mu|, noise_floor): deliberately broad so bright sources are data-dominated
    and only faint/degenerate sources are shrunk. Sources with no positive LS flux get mu=0.
    """
    lam = np.array([EFF_WAVE_UM[c] for c in FLUX_COLUMNS])
    F = model.reindex(columns=FLUX_COLUMNS).to_numpy(float) * NMGY_TO_UJY
    good = np.isfinite(F) & (F > 0)
    mu = np.zeros(len(model))
    x = np.log(wave_um)
    lx = np.log(lam)
    for i in range(len(model)):
        g = good[i]
        if g.sum() == 0:
            continue
        mu[i] = np.interp(x, lx[g], F[i][g])
    sigma = np.maximum(scale * np.abs(mu), noise_floor_ujy)
    return mu, 1.0 / sigma**2
