import numpy as np

from spherex_legacy.models.render import PsfCorrection, render_template


def test_point_flux_and_centroid(gauss_psf, cd):
    psf, os_ = gauss_psf
    t = render_template(psf, os_, 20.3, 30.7, [(0, 0, 0, 0, 1.0)], cd, hs=7)
    assert abs(t.total - 1.0) < 0.01
    yy, xx = np.mgrid[t.iy0 : t.iy0 + 15, t.ix0 : t.ix0 + 15]
    assert abs((t.stamp * xx).sum() / t.total - 20.3) < 0.02
    assert abs((t.stamp * yy).sum() / t.total - 30.7) < 0.02


def test_exp_profile_conserves_flux_and_is_broader(gauss_psf, cd):
    psf, os_ = gauss_psf
    pt = render_template(psf, os_, 25.0, 25.0, [(0, 0, 0, 0, 1.0)], cd, hs=7)
    ex = render_template(psf, os_, 25.0, 25.0, [(1.0, 8.0, 0, 0, 1.0)], cd, hs=7)
    assert abs(ex.total - 1.0) < 0.05
    assert ex.stamp.max() < pt.stamp.max()


def test_ellipse_orientation(gauss_psf, cd):
    psf, os_ = gauss_psf
    # e1>0 -> theta=0 -> major axis along east = -x pixel direction; elongated in x not y
    t = render_template(psf, os_, 25.0, 25.0, [(1.0, 12.0, 0.4, 0.0, 1.0)], cd, hs=9)
    N = t.stamp.shape[0]
    c = N // 2
    assert t.stamp[c, c + 4] > t.stamp[c + 4, c]


def test_scale_correction_widens(gauss_psf, cd):
    psf, os_ = gauss_psf
    a = render_template(psf, os_, 20, 20, [(0, 0, 0, 0, 1)], cd, hs=7)
    b = render_template(
        psf, os_, 20, 20, [(0, 0, 0, 0, 1)], cd, hs=7, corr=PsfCorrection(scale=1.3)
    )
    assert b.stamp.max() < a.stamp.max()


def test_cuspy_sersic_total_independent_of_subpixel_phase(gauss_psf, cd):
    """Regression: point-sampling the n=4 cusp inflated the template total up to ~100x when the
    source centre fell on a fine-grid node, so fitted fluxes dropped by the same factor."""
    psf, os_ = gauss_psf
    phases = np.linspace(0, 1, 11)
    for comp in [(4.0, 8.0, 0.0, 0.0, 1.0), (4.0, 7.0, 0.3, -0.1, 1.0), (1.0, 7.0, 0.2, 0.0, 1.0)]:
        tot = [
            render_template(psf, os_, 25.0 + fx, 25.0 + fy, [comp], cd, hs=9).total
            for fx in phases
            for fy in phases
        ]
        assert max(tot) - min(tot) < 0.02, comp
        assert 0.9 < min(tot) and max(tot) < 1.01, comp


def test_cuspy_sersic_centroid(gauss_psf, cd):
    psf, os_ = gauss_psf
    t = render_template(psf, os_, 20.3, 30.7, [(4.0, 8.0, 0.0, 0.0, 1.0)], cd, hs=9)
    N = t.stamp.shape[0]
    yy, xx = np.mgrid[t.iy0 : t.iy0 + N, t.ix0 : t.ix0 + N]
    assert abs((t.stamp * xx).sum() / t.total - 20.3) < 0.05
    assert abs((t.stamp * yy).sum() / t.total - 30.7) < 0.05
