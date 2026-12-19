import numpy as np
import pandas as pd
from astropy.table import Table

from spherex_legacy.archive.index import normalise_sia
from spherex_legacy.imaging.wave import WaveMap
from spherex_legacy.products import coverage as cov
from spherex_legacy.psf.epsf import EpsfTable


def test_six_detector_images_of_one_exposure_are_all_kept():
    """obs_id is shared by the six detector images: the index must not collapse them."""
    rows = []
    for d in range(1, 7):
        rows.append(
            dict(
                obs_id="2025W19_1B_0166_1",
                access_url=f"https://x/level2_2025W19_1B_0166_1D{d}_spx.fits",
                energy_bandpassname=f"SPHEREx-D{d}",
                t_min=60000.0,
                t_max=60000.01,
                s_region="POLYGON ICRS 1 1 2 1 2 2 1 2",
            )
        )
    df = normalise_sia(Table(rows))
    assert len(df) == 6 and df.image_id.nunique() == 6
    assert sorted(df.detector.astype(int)) == [1, 2, 3, 4, 5, 6]
    assert df.obs_id.nunique() == 1


def test_image_id_made_unique_if_urls_collide():
    rows = [
        dict(obs_id="a", access_url="https://x/same.fits", energy_bandpassname=f"SPHEREx-D{d}")
        for d in (1, 2)
    ]
    df = normalise_sia(Table(rows))
    assert df.image_id.nunique() == 2


def _wm(orientation):
    cp = np.linspace(1, 2040, 11)
    v = np.zeros((11, 11, 2))
    lam = 1.1 + 0.5 * (cp - 1) / 2039  # wavelength varies along ONE axis
    if orientation == "yx":
        v[..., 0] = lam[:, None]  # VALUES[iy, ix]: varies with y
    else:
        v[..., 0] = lam[None, :]  # VALUES[iy, ix]: varies with x
    v[..., 1] = 0.03
    return WaveMap(cp, cp, v), lam


def _epsf_for(axis):
    zx, zy = np.meshgrid(np.linspace(50, 2000, 21), np.linspace(50, 2000, 21))
    coord = zy if axis == "y" else zx
    cw = 1.1 + 0.5 * (coord.ravel() + 1 - 1) / 2039
    return EpsfTable(zx.ravel(), zy.ravel(), np.ones((441, 33, 33)), cw, np.full(441, 0.03), 5)


def test_wavemap_orientation_is_detected_from_zones():
    for _ori, axis in (("yx", "y"), ("xy", "x")):
        wm, _ = _wm("yx" if axis == "y" else "xy")
        wm2 = WaveMap(wm.xcp, wm.ycp, wm.values)
        # a map whose VALUES axes are stored the other way round must be recognised via the zone
        # wavelengths
        ok = wm2.validate(_epsf_for(axis))
        assert ok
        w, bw = wm2.at(np.array([1000.0]), np.array([500.0]))
        want = 1.1 + 0.5 * (500.0 if axis == "y" else 1000.0) / 2039
        assert abs(w[0] - want) < 2e-3 and abs(bw[0] - 0.03) < 1e-9


def test_wavemap_non_square_table():
    """Real DR1 tables are not always 11x11: e.g. X has 9 and Y 14 control points, VALUES[14, 9, 2]
    (FITS TDIM (2,9,14)). Only the 'yx' orientation fits that shape; trying 'xy' used to crash."""
    xcp = np.linspace(1, 2040, 9)
    ycp = np.array([1, 36, 71, 105, 140, 141, 379, 617, 855, 1091, 1326, 1564, 1802, 2040], float)
    v = np.zeros((len(ycp), len(xcp), 2))
    v[..., 0] = (1.1 + 0.5 * (ycp - 1) / 2039)[:, None]  # varies with y
    v[..., 1] = 0.03
    wm = WaveMap(xcp, ycp, v)
    assert wm.orientations() == ("yx",)
    assert wm.validate(_epsf_for("y")) and wm.orientation == "yx"
    w, _ = wm.at(np.array([1000.0]), np.array([500.0]))
    assert abs(w[0] - (1.1 + 0.5 * 500.0 / 2039)) < 2e-3


def test_wavemap_rejected_when_inconsistent_with_zones():
    wm, _ = _wm("yx")
    zx, zy = np.meshgrid(np.linspace(50, 2000, 21), np.linspace(50, 2000, 21))
    bad = EpsfTable(
        zx.ravel(), zy.ravel(), np.ones((441, 33, 33)), np.full(441, 4.0), np.full(441, 0.03), 5
    )
    assert not wm.validate(bad)


def test_nominal_channels_and_coverage_tables():
    ch = cov.nominal_channels()
    assert len(ch) == 102 and ch.band.nunique() == 6
    # one measurement at every nominal channel centre, from two sources, detectors 1..6 by band
    waves = ch.centre.to_numpy()
    meas = pd.DataFrame(
        {
            "src_id": np.where(np.arange(102) % 2 == 0, "a", "b"),
            "wave_um": waves,
            "detector": ch.band.to_numpy(),
            "image_id": [f"i{k}" for k in range(102)],
        }
    )
    assert (cov.assign_channel(waves, ch) == ch.channel.to_numpy()).all()
    ct = cov.channel_table(meas, n_owned=2)
    assert (ct.n_meas == 1).all()
    # a source missing one band entirely is visible as empty channels
    ct2 = cov.channel_table(meas[meas.detector != 3], n_owned=2)
    assert (ct2.n_meas == 0).sum() == 17
    idx = pd.DataFrame(
        {"image_id": [f"i{k}" for k in range(102)], "detector": ch.band.to_numpy().astype(float)}
    )
    st = cov.stage_table(idx, None, set(), meas)
    assert list(st.index) == [1, 2, 3, 4, 5, 6] and (st.indexed == 17).all()
