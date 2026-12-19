"""P5: two-pass prior (products/prior2.py)."""

import numpy as np
import pandas as pd
from test_e2e_synthetic import make_exposure, write_model

from spherex_legacy.archive.cache import Cache
from spherex_legacy.config import Config
from spherex_legacy.pipeline import stages
from spherex_legacy.products import prior2


def test_revert_own_prior_equals_refit():
    """Rank-1 swap of one source's prior == solving again with that prior replaced."""
    rng = np.random.default_rng(0)
    n, m = 8, 40
    A = rng.normal(size=(m, n))
    A[:, 1] = A[:, 0] + 0.1 * rng.normal(size=m)  # a near-degenerate pair
    d = rng.normal(size=m)
    mu2, ivp2 = rng.normal(size=n), rng.uniform(0.5, 5, n)
    mu_ls, ivp_ls = rng.normal(size=n), rng.uniform(0.001, 0.05, n)
    N = A.T @ A + np.diag(ivp2)
    x = np.linalg.solve(N, A.T @ d + ivp2 * mu2)
    C = np.linalg.inv(N)
    f1, e1 = prior2.revert_own_prior(x, np.sqrt(np.diag(C)), mu2, ivp2, mu_ls, ivp_ls)
    for a in range(n):
        p, mm = ivp2.copy(), mu2.copy()
        p[a], mm[a] = ivp_ls[a], mu_ls[a]
        Na = A.T @ A + np.diag(p)
        xa = np.linalg.solve(Na, A.T @ d + p * mm)
        assert abs(f1[a] - xa[a]) < 1e-10 and abs(e1[a] - np.sqrt(np.linalg.inv(Na)[a, a])) < 1e-10


def _rows(n, wave, flux, err, src="s"):
    return pd.DataFrame(
        {
            "src_id": src,
            "tile": 1,
            "image_id": [f"im{k}" for k in range(n)],
            "wave_um": wave,
            "flux_ujy": flux,
            "err_ujy": err,
            "prior_ujy": 0.0,
            "chi2_red": 1.0,
            "valid_frac": 1.0,
        }
    )


def test_sums_leave_out_and_likelihood():
    cfg = Config()
    n = 30
    wave = np.full(n, 2.0)
    rng = np.random.default_rng(1)
    flux = 10 + rng.normal(0, 1, n)
    rows = _rows(n, wave, flux, np.ones(n))
    fits = pd.DataFrame(
        {"image_id": rows.image_id, "tile": 1, "noise_ujy_pix": 1e3, "med_chi2": 1.0}
    )  # ~flat prior
    sid, idx, t0, t1, t2 = prior2.row_terms(rows, fits, cfg)
    S = np.zeros((3, 1, prior2.NCH))
    for k, t in enumerate((t0, t1, t2)):
        np.add.at(S[k, 0], idx.ravel(), t.ravel())
    m, v = prior2.likelihood_at(S, [2.0])
    assert (
        abs(m[0] - flux.mean()) < 1e-4 and abs(v[0] * n - 1) < 0.1
    )  # interpolated kernel sums: slightly broader
    # leaving out row 0 == sums built without it
    S2 = S.copy()
    prior2.leave_out(S2, np.array(["s"]), rows.iloc[:1], fits, cfg)
    m2, v2 = prior2.likelihood_at(S2, [2.0])
    assert abs(m2[0] - flux[1:].mean()) < 1e-4
    # wavelength outside every band -> no likelihood
    assert np.isnan(prior2.likelihood_at(S, [6.0])[0][0])
    # combine: no likelihood -> LS prior unchanged
    lik = prior2.likelihood_ivar(np.array([np.nan]), np.array([np.nan]), 0.05)
    mu2, ivp2 = prior2.combine(np.array([1.0]), np.array([0.1]), np.array([np.nan]), lik)
    assert mu2[0] == 1.0 and ivp2[0] == 0.1


def test_two_pass_synthetic(tmp_path, gauss_psf):
    """Pass 1 writes margin rows; with one image, pass 2 (leave-one-out) equals pass 1; with a
    second image the blended target's error shrinks (its margin neighbour is now constrained)."""
    psf, os_ = gauss_psf
    cfg = Config(
        workdir=str(tmp_path),
        tile_nside=512,
        workers=1,
        psf_mode="pipeline",
        two_pass=True,
        avoid_mask_star_gmax=0,
        prior2_frac=0.01,
    )
    cache = Cache(cfg.work, cfg.spherex_release)
    recs = []
    for k, seed in enumerate((3, 4)):
        hl, w, true = make_exposure(psf, os_, seed, nb_sep_pix=1.2)
        name = f"exp{k}_D2"
        hl.writeto(cache.cutout_path(name), overwrite=True)
        cache.record(name, "cutout", cache.cutout_path(name))
        recs.append({"image_id": name, "obs_id": f"exp{k}", "mjd": 60800.0, "detector": 2})
    write_model(cfg, true)
    m = pd.read_parquet(
        cfg.work / "model.parquet"
    )  # LS fluxes = truth (flat SED), as for real priors
    for c in ["flux_g", "flux_r", "flux_z", "flux_w1", "flux_w2"]:
        m[c] = m.src_id.map({k: v[2] for k, v in true.items()}) / 3.631
    m.to_parquet(cfg.work / "model.parquet")
    stages._init_worker(cfg, 1)
    stages.process_exposure(recs[0])
    margin = pd.read_parquet(cfg.work / "meas" / "margin" / "exp0_D2.parquet")
    assert list(margin.src_id) == ["nb"]
    # one image only: its own rows are left out, so pass 2 == pass 1
    stages.prior2_stage(cfg)
    stages._init_worker(cfg, 2)
    stages.process_exposure(recs[0])
    p1 = pd.read_parquet(cfg.work / "meas" / "exp0_D2.parquet").set_index("src_id")
    p2 = pd.read_parquet(cfg.work / "meas_pass2" / "exp0_D2.parquet").set_index("src_id")
    assert np.allclose(p1.flux_ujy, p2.flux_ujy, rtol=1e-5) and np.allclose(
        p1.err_ujy, p2.err_ujy, rtol=1e-5
    )
    # second image measured in pass 1 -> pass 2 of image 0 uses it for the neighbour
    stages._init_worker(cfg, 1)
    stages.process_exposure(recs[1])
    stages.prior2_stage(cfg, rebuild=True)
    (cfg.work / "meas_pass2" / "exp0_D2.parquet").unlink()
    stages._init_worker(cfg, 2)
    stages.process_exposure(recs[0])
    p2 = pd.read_parquet(cfg.work / "meas_pass2" / "exp0_D2.parquet").set_index("src_id")
    assert p2.loc["t1", "err_ujy"] < 0.95 * p1.loc["t1", "err_ujy"]  # blended with nb
    assert abs(p2.loc["t3", "err_ujy"] / p1.loc["t3", "err_ujy"] - 1) < 0.01  # isolated: unchanged
    for s_ in ("t1", "t2", "t3"):
        assert (
            abs(p2.loc[s_, "flux_ujy"] - true[s_][2])
            < 4 * p2.loc[s_, "err_ujy"] + 0.02 * true[s_][2]
        )
    stages.collect_stage(cfg)
    assert (cfg.work / "catalogue_pass1.parquet").exists() and (
        cfg.work / "catalogue.parquet"
    ).exists()


def test_fit_linear_extra_prior_reported_without_own(gauss_psf, cd):
    """A target's own extra prior does not change its reported flux, error or chi2 (rank-1 swap,
    exact errors), however tight; a neighbour's extra prior shrinks the target's error."""
    from spherex_legacy.models.render import render_template
    from spherex_legacy.phot.linear_backend import fit_linear

    psf, os_ = gauss_psf
    rng = np.random.default_rng(5)
    pos = [(30.0, 30.0), (31.2, 30.0), (12.0, 45.0)]  # a blended pair and an isolated source
    tpl = [render_template(psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=7) for x, y in pos]
    img = rng.normal(0, 1.0, (60, 60))
    for t, f in zip(tpl, (80.0, 60.0, 50.0), strict=False):
        img[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15] += f * t.stamp
    iv = np.ones_like(img)
    mu, ivp = np.zeros(3), np.full(3, 1e-4)
    kw = dict(nonneg="none", fit_background=False, err_mode="exact")
    r0 = fit_linear(img, iv, tpl, (0, 60, 0, 60), mu, ivp, [0, 1, 2], **kw)
    # extra prior on every source, very tight, but capped at 1x data: targets 0 and 2 reported
    # alone
    em, ei = np.array([75.0, 65.0, 45.0]), np.full(3, 1e6)
    r1 = fit_linear(
        img,
        iv,
        tpl,
        (0, 60, 0, 60),
        mu,
        ivp,
        [0, 2],
        extra_mu=em,
        extra_ivar=ei,
        extra_cap=1.0,
        **kw,
    )
    assert (
        abs(r1.flux[1] - r0.flux[2]) < 1e-8 and abs(r1.err[1] - r0.err[2]) < 1e-10
    )  # isolated: unchanged
    assert abs(r1.chi2_red[1] - r0.chi2_red[2]) < 1e-8
    assert r1.err[0] < 0.9 * r0.err[0]  # blended: neighbour now constrained
