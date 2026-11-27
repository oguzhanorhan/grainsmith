"""Shared fixtures for the coherent-twin (H+) tests: small periodic tessellations."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from grainsmith.orientation.quaternion import matrix_to_quat
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.sdot import fit_power_weights, sample_target_volumes
from grainsmith.tessellation.twins.params import TwinParams

A_CU = 3.615


def make_flat(n: int, box: float, seed: int, power: bool = False):
    """(tess, quats, L, rng) of an n-grain periodic box (Voronoi or SDOT power diagram)."""
    ss = np.random.SeedSequence([seed, 11]).spawn(3)
    r_pts, r_vol, r_rot = (np.random.default_rng(s) for s in ss)
    L = np.full(3, float(box))
    pts = r_pts.random((n, 3)) * L
    if power:
        targets = sample_target_volumes("lognormal", n, float(np.prod(L)), r_vol, 0.35)
        res = fit_power_weights(pts, L, [True] * 3, targets)
        tess = res.tess
    else:
        tess = FlatTessellation(pts, L, [True] * 3)
    R = Rotation.random(n, rng=r_rot).as_matrix()
    q = np.array([matrix_to_quat(r) for r in R])
    return tess, q, L, np.random.default_rng(np.random.SeedSequence([seed, 12]))


def params(**kw) -> TwinParams:
    return TwinParams(a=A_CU, **kw)
