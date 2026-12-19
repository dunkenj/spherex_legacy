"""Legacy Surveys shape conventions -> (axis ratio, angle)."""

from __future__ import annotations

import numpy as np


def ls_shape_to_q_theta(e1, e2, flip_sign: bool = False):
    """Tractor ellipticity (e1, e2) -> axis ratio q and major-axis angle theta [rad].

    |e| = hypot(e1, e2);  q = (1-|e|)/(1+|e|);  theta = 0.5*atan2(e2, e1) in the (east, north)
    tangent-plane frame, measured from east towards north.
    TODO(validate): the sign/frame convention against LS DR8 cutout images (`ls_shape_flip_sign`).
    """
    e = np.hypot(e1, e2)
    q = (1.0 - e) / (1.0 + e)
    theta = 0.5 * np.arctan2(e2, e1)
    return q, (-theta if flip_sign else theta)
