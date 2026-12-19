"""P3: streaming run (fetch -> measure -> delete), separable point-source rendering, PSF
reference."""

import numpy as np
import pandas as pd
from astropy.io import fits
from test_e2e_synthetic import make_exposure, write_model

from spherex_legacy.archive.cache import Cache
from spherex_legacy.config import Config
from spherex_legacy.models import render as R
from spherex_legacy.pipeline import stages
from spherex_legacy.psf import gaia_psf


def _plan(ids, ra=150.0, dec=2.0):
    return pd.DataFrame(
        {
            "image_id": ids,
            "obs_id": [i.split("_")[0] for i in ids],
            "access_url": "",
            "mode": "cutout",
            "ra_c": ra,
            "dec_c": dec,
            "size_deg": 0.2,
            "n_tiles": 1,
            "est_mb": 1.0,
            "mjd": 60800.0,
            "detector": 2,
        }
    )


def test_streaming_run_measures_and_deletes(tmp_path, gauss_psf):
    psf, os_ = gauss_psf
    hl, _, true = make_exposure(psf, os_)
    ids = [f"e{k}_D2" for k in range(5)]
    src = Cache(tmp_path / "mirror", "dr1")  # pre-staged images (mirror backend)
    for i in ids:
        hl.writeto(src.cutout_path(i), overwrite=True)
        fits.HDUList([fits.PrimaryHDU(), hl["EPSF"].copy()]).writeto(
            src.psf_path(i), overwrite=True
        )

    cfg = Config(
        workdir=str(tmp_path / "run"),
        tile_nside=512,
        workers=2,
        fetch_workers=1,
        stream_max_images=2,
        prior_mode="none",
        psf_mode="pipeline",
        fetch_backend="mirror",
        mirror_dir=str(src.root),
    )
    cfg.work.mkdir()
    write_model(cfg, true)
    _plan(ids).to_parquet(cfg.work / "fetch_plan.parquet")
    stages.run(cfg)

    run_cache = Cache(cfg.work, "dr1")
    assert not any(
        run_cache.cutout_path(i).exists() or run_cache.psf_path(i).exists() for i in ids
    )
    assert not any(run_cache.has(i) for i in ids)  # manifest says deleted
    summ = pd.read_json(cfg.work / "run_summary.json").iloc[-1]
    assert summ.main_images == 5 and summ.peak_images <= 2 and summ.peak_disk_bytes > 0
    meas = {
        i: pd.read_parquet(cfg.work / "meas" / f"{i}.parquet").sort_values("src_id") for i in ids
    }
    for i in ids[1:]:  # same pixels -> identical results
        pd.testing.assert_frame_equal(
            meas[i].drop(columns="image_id").reset_index(drop=True),
            meas[ids[0]].drop(columns="image_id").reset_index(drop=True),
        )
    assert set(meas[ids[0]].src_id) == {"t1", "t2", "t3"}
    assert (cfg.work / "catalogue.parquet").exists()

    # streaming collect: the catalogue does not depend on the batch size or the number of workers
    import pyarrow.parquet as pq

    from spherex_legacy.products.spectra import collect

    ref = pq.read_table(cfg.work / "catalogue.parquet")
    small = Config(**{**cfg.__dict__, "collect_batch_rows": 2, "workers": 1})
    collect(small, suffix="_b2")
    alt = pq.read_table(cfg.work / "catalogue_b2.parquet")
    import pyarrow.compute as pc

    def same(a, b):
        a, b = a.combine_chunks(), b.combine_chunks()
        while hasattr(a.type, "value_type"):  # list arrays: offsets equal, then compare values
            if not np.array_equal(
                pc.list_value_length(a).to_numpy(zero_copy_only=False),
                pc.list_value_length(b).to_numpy(zero_copy_only=False),
            ):
                return False
            a, b = pc.list_flatten(a), pc.list_flatten(b)
        a, b = a.to_numpy(zero_copy_only=False), b.to_numpy(zero_copy_only=False)
        return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")

    diff = [c for c in ref.column_names if not same(alt.column(c), ref.column(c))]
    assert not diff, diff
    assert ref.num_rows == 3 and ref.column("n_meas").to_pylist() == [5, 5, 5]
    assert not (cfg.work / ".collect_tmp_b2").exists()

    # the same result as the staged phot stage on a kept image
    stg = Config(
        **{**cfg.__dict__, "workdir": str(tmp_path / "staged"), "fetch_backend": "irsa_cutout"}
    )
    stg.work.mkdir()
    write_model(stg, true)
    c = Cache(stg.work, "dr1")
    hl.writeto(c.cutout_path(ids[0]), overwrite=True)
    c.record(ids[0], "cutout", c.cutout_path(ids[0]))
    stages._init_worker(stg)
    stages.process_exposure(_plan(ids[:1]).iloc[0].to_dict())
    pd.testing.assert_frame_equal(
        pd.read_parquet(stg.work / "meas" / f"{ids[0]}.parquet").sort_values("src_id"),
        meas[ids[0]],
    )

    # resume: nothing left to do, nothing fetched
    stages.run(cfg)
    summ = pd.read_json(cfg.work / "run_summary.json").iloc[-1]
    assert summ.todo == 0 and summ.gb_fetched == 0


def test_separable_point_source_matches_interpolation(gauss_psf):
    """Separable evaluation = cubic-spline interpolation of the zero-continued ePSF (to 1e-7), and
    within 1e-4 of the peak of the old map_coordinates(mode='constant') rendering, which treats
    the stamp edge differently (this Gaussian is ~2e-3 of its peak at the edge)."""
    from scipy.ndimage import map_coordinates

    psf, os_ = gauss_psf
    kern = R.PsfKernel(psf)
    padded = np.pad(psf, R._PAD)
    c = (psf.shape[0] - 1) / 2
    rng = np.random.default_rng(2)
    for _ in range(50):
        xs, ys = rng.uniform(20, 30, 2)
        corr = R.PsfCorrection(rng.uniform(0.7, 1.2), *rng.uniform(-0.3, 0.3, 2))
        N, ix0, iy0 = 15, int(round(xs)) - 7, int(round(ys)) - 7
        xf, yf = R._fine_axes(ix0, iy0, N, os_)
        new = R._psf_pixels(kern, os_, ix0, iy0, N, xs, ys, corr)
        u = c + (xf - xs - corr.dx) * os_ / corr.scale
        v = c + (yf - ys - corr.dy) * os_ / corr.scale
        vv, uu = np.meshgrid(v, u, indexing="ij")
        ref = map_coordinates(padded, [vv + R._PAD, uu + R._PAD], order=3, mode="grid-constant")
        ref[(uu < 0) | (uu > psf.shape[0] - 1) | (vv < 0) | (vv > psf.shape[0] - 1)] = 0
        ref = ref.reshape(N, os_, N, os_).sum(axis=(1, 3)) / corr.scale**2
        assert np.abs(new - ref).max() < 1e-7 * ref.max()  # scipy pads its prefilter finitely
        old = (
            R._psf_on_fine(psf, os_, xf, yf, xs, ys, corr).reshape(N, os_, N, os_).sum(axis=(1, 3))
        )
        assert np.abs(new - old).max() < 1e-4 * old.max()


def test_reference_judgement_matches_population():
    """Against a reference built from the same exposures, the per-image judgement agrees with the
    population-based poor_fit_reasons (one band per detector)."""
    rng = np.random.default_rng(5)
    rows = []
    for det, wave, lns in ((1, 0.9, -0.29), (4, 3.0, -0.20)):
        for _ in range(40):
            rows.append(
                dict(
                    detector=det,
                    wave_um=wave,
                    chi2_before=1.2,
                    chi2_after=1.0,
                    scale=np.exp(lns + rng.normal(0, 0.015)),
                    dx=rng.normal(0, 0.01),
                    dy=rng.normal(0, 0.01),
                )
            )
    df = pd.DataFrame(rows)
    df.loc[3, "scale"] = np.exp(-0.29 + 0.3)  # scale outlier
    df.loc[50, "chi2_after"] = 1.5  # worse than the pipeline ePSF
    df.loc[60, "dx"] = 0.4  # shift outlier
    df.loc[70, ["chi2_before", "chi2_after"]] = np.nan  # too few stars
    cfg = Config()
    pop = gaia_psf.poor_fit_reasons(df, cfg)
    ref = gaia_psf.reference_from_fits(df, cfg)
    assert set(ref.key) == {"D1", "D4", "all"} and ref.set_index("key").loc["D1", "n"] == 39
    for i, r in df.iterrows():
        row = gaia_psf.reference_row(ref, gaia_psf.band_key(r.detector, r.wave_um))
        assert gaia_psf.poor_fit_reason(r.to_dict(), row, cfg) == pop[i], i
    fill = gaia_psf.reference_correction(gaia_psf.reference_row(ref, "D4"))
    assert abs(np.log(fill.scale) + 0.20) < 0.01


def test_background_mesh_removes_gradient_bias_and_roi_dependence(gauss_psf, cd):
    """A background gradient biases fluxes with one constant per ROI, and the bias depends on where
    the ROI is; the bilinear mesh fixed to the image recovers the fluxes in either ROI."""
    from spherex_legacy.phot.linear_backend import fit_linear

    psf, os_ = gauss_psf
    rng = np.random.default_rng(4)
    n = 160
    yy, xx = np.mgrid[0:n, 0:n]
    bg = 3.0 * np.sin(xx / 25.0) + 0.02 * yy  # structured background, uJy/pix
    pos = rng.uniform(20, 140, (40, 2))
    flux = rng.uniform(20, 60, 40)
    img = bg.copy()
    tpls = []
    for (x, y), f in zip(pos, flux, strict=False):
        t = R.render_template(psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=7)
        img[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15] += f * t.stamp
        tpls.append(t)
    img += rng.normal(0, 0.5, img.shape)
    iv = np.full(img.shape, 4.0)
    inner = np.flatnonzero(
        (pos[:, 0] > 60) & (pos[:, 0] < 100) & (pos[:, 1] > 60) & (pos[:, 1] < 100)
    )
    res = {}
    for name, mesh in (("const", 0), ("mesh", 16)):
        for roi in ((10, 150, 10, 150), (40, 150, 25, 140)):
            r = fit_linear(
                img,
                iv,
                tpls,
                roi,
                targets=inner,
                nonneg="none",
                bg_mesh=mesh,
                bg_origin=(3.0, 5.0),
            )
            res[name, roi] = (r.flux - flux[inner]) / r.err
    a, b = res["mesh", (10, 150, 10, 150)], res["mesh", (40, 150, 25, 140)]
    assert np.abs(a).max() < 4 and np.abs(b).max() < 4  # unbiased within the noise
    assert np.abs(a - b).max() < 0.3  # nearly independent of the ROI
    c1, c2 = res["const", (10, 150, 10, 150)], res["const", (40, 150, 25, 140)]
    assert np.abs(c1 - c2).max() > 1.0  # the constant depends on the ROI
