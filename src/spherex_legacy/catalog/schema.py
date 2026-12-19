"""Internal model-catalogue schema (a pandas DataFrame with these columns).

Each source has up to two profile components (COMP in DR8 = exp + dev). A
component is (n, r_arcsec, e1, e2, w): Sersic index (0 = point source), half-light
radius along the major axis, Tractor ellipticity components, and flux weight.
Total weight over components is 1.
"""

from __future__ import annotations

REQUIRED = [
    "src_id",
    "ra",
    "dec",
    "pmra",
    "pmdec",
    "parallax",
    "ref_epoch",
    "is_gaia",
    "c1_n",
    "c1_r",
    "c1_e1",
    "c1_e2",
    "c1_w",
    "c2_n",
    "c2_r",
    "c2_e1",
    "c2_e2",
    "c2_w",
    "owned",
]
# LS MASKBITS (DR8-DR10): BRIGHT, MEDIUM (bright stars), GALAXY (LSLGA/SGA large galaxy), CLUSTER
MASKBITS_FLAG = (1 << 1) | (1 << 11) | (1 << 12) | (1 << 13)
NORTH_DEC_MIN = 32.375  # LS north/south split: north = Dec >= 32.375 and Galactic b > 0
# ordered by wavelength (the prior interpolates in this order)
FLUX_COLUMNS = [
    "flux_g",
    "flux_r",
    "flux_i",  # DR10/DR11 south (DECam) only; missing or zero elsewhere
    "flux_z",
    "flux_w1",
    "flux_w2",
    "flux_w3",
    "flux_w4",
]  # nanomaggies
# approximate effective wavelengths (micron) for the SED prior
EFF_WAVE_UM = {
    "flux_g": 0.477,
    "flux_r": 0.623,
    "flux_i": 0.780,
    "flux_z": 0.913,
    "flux_w1": 3.37,
    "flux_w2": 4.62,
    "flux_w3": 12.1,
    "flux_w4": 22.2,
}
NMGY_TO_UJY = 3.631  # 1 nanomaggy = 3.631 microJy

# Gaia reference epoch used by each Legacy Surveys release (verify per release docs)
LS_REF_EPOCH = {"dr8": 2015.5, "dr9": 2016.0, "dr10": 2016.0, "dr11": 2016.0}
