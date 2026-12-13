import numpy as np
from spherex_lofar.models.render import render_template
from spherex_lofar.phot.linear_backend import fit_linear


def _scene(gauss_psf, cd, pos, fluxes, sigma=0.05, seed=1, shape=(60, 60)):
    psf, os_ = gauss_psf
    rng = np.random.default_rng(seed)
    img = np.zeros(shape)
    tpls = []
    for (x, y), f in zip(pos, fluxes):
        t = render_template(psf, os_, x, y, [(0, 0, 0, 0, 1.0)], cd, hs=7)
        tpls.append(t)
        img[t.iy0:t.iy0 + 15, t.ix0:t.ix0 + 15] += f * t.stamp
    img += rng.normal(0, sigma, shape) + 0.3   # constant background
    return img, np.full(shape, 1 / sigma ** 2), tpls


def test_blended_pair_recovered(gauss_psf, cd):
    pos = [(30.0, 30.0), (33.5, 30.8), (15.0, 45.0)]
    flux = [10.0, 6.0, 3.0]
    img, iv, tpls = _scene(gauss_psf, cd, pos, flux)
    r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg=True, fit_background=True)
    assert np.allclose(r.flux, flux, rtol=0.05, atol=3 * r.err.max())
    assert abs(r.background - 0.3) < 0.02
    assert r.blend_frac[0] > r.blend_frac[2]          # the pair is blended, the loner is not
    assert np.all(r.err > 0) and r.err[0] > r.err[2]  # blending inflates the error


def test_pull_distribution(gauss_psf, cd):
    pulls = []
    for seed in range(40):
        img, iv, tpls = _scene(gauss_psf, cd, [(30, 30), (33.5, 30.8)], [5.0, 5.0], sigma=0.1, seed=seed)
        r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg=False)
        pulls += list((r.flux - 5.0) / r.err)
    assert abs(np.mean(pulls)) < 0.4 and 0.7 < np.std(pulls) < 1.3


def test_nonneg_and_prior(gauss_psf, cd):
    img, iv, tpls = _scene(gauss_psf, cd, [(30, 30)], [0.0], sigma=0.2)
    r = fit_linear(img, iv, tpls, (0, 60, 0, 60), nonneg=True)
    assert r.flux[0] >= 0
    r2 = fit_linear(img, iv, tpls, (0, 60, 0, 60), prior_mu=np.array([2.0]), prior_ivar=np.array([1e6]))
    assert abs(r2.flux[0] - 2.0) < 0.1
