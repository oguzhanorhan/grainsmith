"""Crofton estimator on analytic surfaces + the sample-based engine on a curved envelope."""
from __future__ import annotations

import numpy as np
import pytest

from grainsmith.tessellation.twins.sampled import crofton_sv


def lab_slabs(L, m):
    m = np.asarray(m, float)
    return (lambda P: (np.floor(2.0 * (P @ m) / L) % 2).astype(np.int8)), 2.0 * np.linalg.norm(m) / L


def lab_sphere(L, R):
    c = np.full(3, L / 2)

    def f(P):
        d = (P - c + L / 2) % L - L / 2
        return ((d ** 2).sum(1) < R * R).astype(np.int8)
    return f, 4.0 * np.pi * R * R / L ** 3


def lab_sinusoid(L, amp):
    def h(x, y):
        return amp * np.sin(2 * np.pi * x / L) * np.cos(2 * np.pi * y / L)

    def f(P):
        return (((P[:, 2] - h(P[:, 0], P[:, 1])) % L) < L / 2).astype(np.int8)
    n = 1500
    g = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    k = 2 * np.pi / L
    hx = amp * k * np.cos(k * X) * np.cos(k * Y)
    hy = -amp * k * np.sin(k * X) * np.sin(k * Y)
    area = float(np.sqrt(1 + hx ** 2 + hy ** 2).sum() * (L / n) ** 2)
    return f, 2.0 * area / L ** 3


@pytest.mark.parametrize("name,maker", [
    ("slabs [100]", lambda L: lab_slabs(L, (1, 0, 0))),
    ("slabs [110]-ish (2,1,0)", lambda L: lab_slabs(L, (2, 1, 0))),
    ("sphere", lambda L: lab_sphere(L, 0.3 * L)),
    ("sinusoid", lambda L: lab_sinusoid(L, 0.12 * L)),
])
def test_crofton_sv_matches_analytic_surface_density(name, maker):
    L = 60.0
    label, sv_true = maker(L)
    out = crofton_sv(label, L, n_lines=6000, length=2 * L, step=0.5, rng=np.random.default_rng(3))
    assert abs(out["S_V"] - sv_true) <= max(4.0 * out["se"], 0.01 * sv_true), (name, out, sv_true)
    assert out["step"] == 0.5 and out["n_lines"] == 6000


def test_crofton_is_seeded_and_isotropic_not_axis_biased():
    L = 60.0
    label, sv_true = lab_slabs(L, (1, 0, 0))
    a = crofton_sv(label, L, 2000, 2 * L, 0.5, np.random.default_rng(1))
    b = crofton_sv(label, L, 2000, 2 * L, 0.5, np.random.default_rng(1))
    c = crofton_sv(label, L, 2000, 2 * L, 0.5, np.random.default_rng(2))
    assert a["S_V"] == b["S_V"] and a["S_V"] != c["S_V"]      # same seed -> bit-identical lines
    # axis-aligned lines along x would count 2 crossings per period (S_V * ... biased); isotropic does not
    assert abs(a["S_V"] - sv_true) / sv_true < 0.05
