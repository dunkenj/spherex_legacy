"""Per-source catalogue (products/catalogue.py) and wavelength bins (products/channels.py)."""

import numpy as np
import pandas as pd
import pytest

from spherex_legacy.config import Config
from spherex_legacy.products import catalogue as C
from spherex_legacy.products import spectra as SP
from spherex_legacy.products.channels import assign_bin, make_bins, spherex_channels


def test_official_channels_and_disjoint_bins():
    ch = spherex_channels()
    assert len(ch) == 102 and (ch.groupby("detector").size() == 17).all()
    assert ch.wave_um.iloc[0] == pytest.approx(0.753) and ch.wave_um.iloc[-1] == pytest.approx(
        4.982
    )
    b = make_bins()
    for _, g in b.groupby("detector"):  # contiguous and disjoint within a detector
        assert np.allclose(g.hi.to_numpy()[:-1], g.lo.to_numpy()[1:]) and (g.hi > g.lo).all()
    # each channel centre is in its own bin, by detector; the D1/D2 overlap is resolved by detector
    assert (assign_bin(ch.wave_um, ch.detector, b) == ch.channel).all()
    assert assign_bin([1.105], [1], b)[0] == 16 and assign_bin([1.105], [2], b)[0] == 17
    assert (
        assign_bin(ch.wave_um, None, b) == ch.channel
    ).all()  # no detector: nearest nominal centre
    # just beyond a detector's ends -> end bin; far beyond -> none
    assert assign_bin([0.7425], [1], b)[0] == 0 and assign_bin([0.70], [1], b)[0] == -1
    assert assign_bin([2.0], [1], b)[0] == -1


def test_coarse_bins_are_unions_of_channels():
    ch = spherex_channels()
    b4 = make_bins(4)
    assert len(b4) == 24 and list(b4[b4.detector == 1].n_channels) == [5, 4, 4, 4]
    fine = make_bins()
    for r in b4.itertuples():  # coarse edges are nominal edges
        g = fine[fine.detector == r.detector]
        assert np.isclose(g.lo.to_numpy(), r.lo).any() and np.isclose(g.hi.to_numpy(), r.hi).any()
    # every channel centre lands in the coarse bin that contains its sub-channel
    k = assign_bin(ch.wave_um, ch.detector, b4)
    sel = b4.set_index("bin").loc[k]
    assert (
        (ch.subchan.to_numpy() >= sel.subchan_first.to_numpy())
        & (ch.subchan.to_numpy() <= sel.subchan_last.to_numpy())
    ).all()
    mixed = make_bins([17, 17, 17, 4, 1, 1])
    assert len(mixed) == 17 * 3 + 4 + 1 + 1
    with pytest.raises(ValueError):
        make_bins(18)
    with pytest.raises(ValueError):
        make_bins([4, 4])


def _meas():
    """Two measured sources (one failed and one prior-dominated measurement) and an unmeasured
    one."""
    rows = []
    for k, (w, f, e, info) in enumerate(
        [
            (0.80, 10.0, 1.0, 0.9),
            (0.81, 11.0, 1.0, 0.2),
            (2.0, np.nan, np.nan, 0.9),
            (0.79, 9.0, 1.0, 0.9),
        ]
    ):
        rows.append(
            dict(
                src_id="a",
                image_idx=k,
                detector=1 if w < 1 else 3,
                mjd=60800.0 + k,
                wave_um=w,
                bw_um=0.02,
                flux_ujy=f,
                err_ujy=e,
                prior_ujy=10.0,
                info_frac=info,
                chi2_red=1.0,
                npix=20,
                blend_frac=0.1,
                max_corr=0.1,
                max_corr_id="",
                valid_frac=1.0,
                template_total=1.0,
                x_det=100.0,
                y_det=100.0,
                cal=1.0,
            )
        )
    rows.append({**rows[0], "src_id": "b", "image_idx": 9})
    m = pd.DataFrame(rows)
    fl = np.where(m.info_frac < 0.5, SP.FLAG_LOW_INFO, 0) | np.where(
        ~np.isfinite(m.flux_ujy), SP.FLAG_FAILED, 0
    )
    m["flag_bits"] = fl.astype(np.int32)
    m["mask"] = (m.flag_bits & SP.MASK_FLAGS) != 0
    bins = make_bins()
    m["bin"] = assign_bin(m.wave_um, m.detector, bins)
    src = pd.DataFrame(
        {"src_id": ["a", "b", "c"], "ra": [1.0, 2.0, 3.0], "dec": [0.0, 0.0, 0.0], "tile": 5}
    )
    return m, src, bins


def test_catalogue_arrays_nulls_and_mask():
    m, src, bins = _meas()
    binned = SP.bin_spectra(m, bins)
    t = C.build(m, src, binned, bins, np.array([0, SP.FLAG_BRIGHTSTAR, 0]), {"pass": "final"})
    cat = t.to_pandas()
    assert list(cat.src_id) == ["a", "b", "c"]  # one row per source, unmeasured included
    assert (
        list(cat.n_meas) == [4, 1, 0]
        and list(cat.n_good) == [2, 1, 0]
        and list(cat.src_flags) == [0, 256, 0]
    )
    a = cat.iloc[0]
    assert np.allclose(a.wave_um, [0.79, 0.80, 0.81, 2.0])  # wavelength order
    assert list(a["mask"]) == [False, False, True, True]  # LOW_INFO and FAILED masked
    assert np.isnan(a.flux_ujy[3]) and np.isnan(a.err_ujy[3]) and a.flag_bits[3] & SP.FLAG_FAILED
    assert (
        len(cat.iloc[2].flux_ujy) == 0
        and cat.iloc[2].bin_mask.all()
        and np.isnan(cat.iloc[2].bin_flux_ujy).all()
    )
    # binned: rows without quality flags (the LOW_INFO one included), fixed length = number of bins
    assert (
        len(a.bin_flux_ujy) == 102 and (~a.bin_mask).sum() == 2
    )  # 0.79 um; 0.80 + 0.81 um share a channel
    assert a.bin_n[2] == 1 and a.bin_n[3] == 2 and a.bin_flux_ujy[3] == pytest.approx(10.5)
    # explode / binned round trip
    long = C.explode(t)
    assert len(long) == 5 and set(long.src_id) == {"a", "b"}
    assert len(C.explode(t, good_only=True)) == 3
    b = C.binned(t)
    assert set(b.src_id) == {"a", "b"} and len(b) == 3


def test_collect_bins_per_detector(tmp_path):
    """bins_per_detector changes only the binned arrays."""
    m, src, _ = _meas()
    b4 = make_bins(4)
    binned = SP.bin_spectra(m, b4)
    t = C.build(
        m.assign(bin=assign_bin(m.wave_um, m.detector, b4)), src, binned, b4, np.zeros(3), {}
    )
    assert t.schema.field("bin_flux_ujy").type.list_size == 24
    a = t.to_pandas().iloc[0]
    assert (~a.bin_mask).sum() == 1 and a.bin_n[0] == 3  # 0.79-0.81 um share D1's first coarse bin
    assert Config(bins_per_detector=[17, 17, 17, 4, 1, 1]).bins_per_detector[3] == 4


def test_coarse_assignment_is_union_of_fine():
    """Any wavelength (including just beyond a detector's ends) lands in the coarse bin containing
    its fine bin."""
    rng = np.random.default_rng(2)
    fine, b4 = make_bins(), make_bins([4, 3, 2, 5, 1, 17])
    det = rng.integers(1, 7, 20000)
    lo = fine.groupby("detector").lo.min().to_numpy()[det - 1]
    hi = fine.groupby("detector").hi.max().to_numpy()[det - 1]
    w = np.exp(rng.uniform(np.log(lo) - 0.03, np.log(hi) + 0.03))
    kf, kc = assign_bin(w, det, fine), assign_bin(w, det, b4)
    assert ((kf < 0) == (kc < 0)).all()
    f2c = {}
    for r in b4.itertuples():
        for sc in range(r.subchan_first, r.subchan_last + 1):
            f2c[(r.detector - 1) * 17 + sc - 1] = r.bin
    assert all(f2c[a] == b for a, b in zip(kf[kf >= 0], kc[kf >= 0], strict=False))
