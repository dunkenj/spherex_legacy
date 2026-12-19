import numpy as np
import pandas as pd

from spherex_legacy.catalog.ls_io import normalise


def test_dr8_comp_and_types():
    raw = pd.DataFrame(
        {
            "brickname": ["0001p000"] * 5,
            "objid": [1, 2, 3, 4, 5],
            "ra": [1.0] * 5,
            "dec": [0.0] * 5,
            "type": ["PSF", "REX", "COMP", "DEV", "DUP"],
            "brick_primary": [True] * 5,
            "shapeexp_r": [0, 0.7, 2.0, 0, 0],
            "shapeexp_e1": [0, 0, 0.1, 0, 0],
            "shapeexp_e2": [0] * 5,
            "shapedev_r": [0, 0, 3.0, 1.5, 0],
            "shapedev_e1": [0, 0, 0.2, 0.3, 0],
            "shapedev_e2": [0] * 5,
            "fracdev": [0, 0, 0.25, 1.0, 0],
            "ref_cat": ["G2", "", "", "", ""],
            "pmra": [5.0] + [np.nan] * 4,
            "pmdec": [1.0] + [np.nan] * 4,
            "flux_g": [1.0] * 5,
            "flux_r": [1.0] * 5,
            "flux_z": [1.0] * 5,
            "flux_w1": [1.0] * 5,
            "flux_w2": [1.0] * 5,
        }
    )
    m = normalise(raw, "dr8")
    assert len(m) == 4  # DUP dropped
    assert list(m.ls_type) == ["PSF", "REX", "COMP", "DEV"]
    comp = m.iloc[2]
    assert comp.c1_n == 1 and comp.c1_r == 2.0 and abs(comp.c1_w - 0.75) < 1e-9
    assert comp.c2_n == 4 and comp.c2_r == 3.0 and abs(comp.c2_w - 0.25) < 1e-9
    dev = m.iloc[3]
    assert dev.c1_n == 4 and dev.c1_r == 1.5 and dev.c1_e1 == 0.3 and dev.c1_w == 1.0
    assert m.iloc[0].is_gaia and m.iloc[0].ref_epoch == 2015.5 and not m.iloc[1].is_gaia
    assert m.src_id.iloc[0] == "0001p000_1"
