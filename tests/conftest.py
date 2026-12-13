import numpy as np
import pytest


@pytest.fixture
def gauss_psf():
    """Synthetic 33x33 ePSF, 5x oversampled, Gaussian with sigma = 0.9 pixel, unit sum."""
    os_ = 5
    g = (np.arange(33) - 16) / os_
    yy, xx = np.meshgrid(g, g, indexing="ij")
    p = np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.9 ** 2))
    return p / p.sum(), os_


@pytest.fixture
def cd():
    return np.array([[-6.15, 0.0], [0.0, 6.15]])   # arcsec/pixel (east to the left)
