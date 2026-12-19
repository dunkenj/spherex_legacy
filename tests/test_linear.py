import numpy as np

from spherex_legacy.models.render import render_template
from spherex_legacy.phot.linear_backend import fit_linear


def _scene(gauss_psf, cd, pos, fluxes, sigma=0.05, seed=1, shape=(60, 60)):
    psf, os_ = gauss_psf
    rng = np.random.default_rng(seed)
    img = np.zeros(shape)
    tpls = []
    for (x, y), f in zip(pos, fluxes, strict=False):
        t = render_template(psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=7)
        tpls.append(t)
        img[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15] += f * t.stamp
    img += rng.normal(0, sigma, shape) + 0.3  # constant background
    return img, np.full(shape, 1 / sigma**2), tpls


def test_blended_pair_recovered(gauss_psf, cd):
    pos = [(30.0, 30.0), (33.5, 30.8), (15.0, 45.0)]
    flux = [10.0, 6.0, 3.0]
    img, iv, tpls = _scene(gauss_psf, cd, pos, flux)
    r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg=True, fit_background=True)
    assert np.allclose(r.flux, flux, rtol=0.05, atol=3 * r.err.max())
    assert abs(r.background - 0.3) < 0.02
    assert r.blend_frac[0] > r.blend_frac[2]  # the pair is blended, the loner is not
    assert np.all(r.err > 0) and r.err[0] > r.err[2]  # blending inflates the error


def test_pull_distribution(gauss_psf, cd):
    pulls = []
    for seed in range(40):
        img, iv, tpls = _scene(
            gauss_psf, cd, [(30, 30), (33.5, 30.8)], [5.0, 5.0], sigma=0.1, seed=seed
        )
        r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg=False)
        pulls += list((r.flux - 5.0) / r.err)
    assert abs(np.mean(pulls)) < 0.4 and 0.7 < np.std(pulls) < 1.3


def test_nonneg_and_prior(gauss_psf, cd):
    img, iv, tpls = _scene(gauss_psf, cd, [(30, 30)], [0.0], sigma=0.2)
    r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg=True)
    assert r.flux[0] >= 0
    r2 = fit_linear(
        img, iv, tpls, (0, 60, 0, 60), prior_mu=np.array([2.0]), prior_ivar=np.array([1e6])
    )
    assert abs(r2.flux[0] - 2.0) < 0.1


# ---- direct solver / bounded active set ------------------------------------------------------
import pytest  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402

from spherex_legacy.phot import linear_backend as LB  # noqa: E402


def _spd(n=300, seed=0, density=0.02):
    rng = np.random.default_rng(seed)
    A = sp.random(3 * n, n, density=density, random_state=seed) + sp.eye(3 * n, n)
    b = rng.normal(0, 1, 3 * n)
    return A.tocsr(), b


@pytest.mark.parametrize(
    "solver",
    [
        "superlu",
        pytest.param(
            "cholmod",
            marks=pytest.mark.skipif(not LB.HAVE_CHOLMOD, reason="scikit-sparse not installed"),
        ),
    ],
)
def test_bounded_solve_satisfies_kkt_and_matches_trf(solver):
    A, b = _spd()
    N, r = (A.T @ A).tocsc(), A.T @ b
    bounded = np.zeros(N.shape[0], bool)
    bounded[::2] = True  # half the variables bounded at 0
    x, nfac, ok, name = LB.solve_bounded(N, r, bounded, solver)
    assert ok and name == solver
    g = N @ x - r
    assert np.all(x[bounded] >= 0)
    assert np.abs(g[~bounded | (x > 0)]).max() < 1e-8  # stationary on the free set
    assert np.all(g[bounded & (x == 0)] > -1e-8)  # no clamped variable wants to increase
    ref = lsq_linear(A, b, bounds=(np.where(bounded, 0, -np.inf), np.inf), tol=1e-12).x
    assert np.allclose(x, ref, atol=1e-6)


def test_factorizations_agree_with_dense():
    A, b = _spd(seed=3)
    N, r = (A.T @ A).tocsc(), A.T @ b
    xd = np.linalg.solve(N.toarray(), r)
    for s in ["superlu"] + (["cholmod"] if LB.HAVE_CHOLMOD else []):
        solve, name = LB.factorize(N, s)
        assert name == s and np.allclose(solve(r), xd, rtol=1e-10, atol=1e-12)


def test_errors_are_exact_marginals(gauss_psf, cd):
    img, iv, tpls = _scene(
        gauss_psf, cd, [(30, 30), (32.5, 30.5), (34, 29)], [5.0, 4.0, 3.0], sigma=0.1
    )
    r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg="none", fit_background=True)
    # dense reference from the same design matrix
    A = np.zeros((3600, 4))
    for j, t in enumerate(tpls):
        blk = np.zeros((60, 60))
        blk[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15] = t.stamp
        A[:, j] = blk.ravel()
    A[:, 3] = 1.0
    cov = np.linalg.inv(A.T @ A * iv.ravel()[0])
    assert np.allclose(r.err, np.sqrt(np.diag(cov))[:3], rtol=1e-8)


def test_neighbours_only_leaves_targets_unbounded(gauss_psf, cd):
    neg_t = 0
    for seed in range(20):
        img, iv, tpls = _scene(
            gauss_psf,
            cd,
            [(30, 30), (33.5, 30.8), (15, 45)],
            [0.0, 0.0, 0.0],
            sigma=0.2,
            seed=seed,
        )
        r = fit_linear(img, iv, tpls, (0, 60, 0, 60), targets=[0], nonneg="neighbours_only")
        a = fit_linear(img, iv, tpls, (0, 60, 0, 60), targets=[0, 1, 2], nonneg="neighbours_only")
        neg_t += int(r.flux[0] < 0)
        assert r.n_bound <= 2  # only the two neighbours can be clamped
        assert a.n_bound == 0  # everything reported -> nothing bounded
    assert neg_t > 3  # an unbiased zero-flux target goes negative often


def test_nonneg_mode_parsing():
    assert LB.nonneg_mode(True) == "all" and LB.nonneg_mode(False) == "none"
    assert LB.nonneg_mode("neighbours_only") == "neighbours_only"
    with pytest.raises(ValueError):
        LB.nonneg_mode("sometimes")
