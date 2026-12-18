"""Exact lattice algebra of the commensurate mode: Sigma3 coincidence lattice, CSL periods,
stacking rule, image periods (all decided with exact rationals, no tolerance)."""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

from grainsmith.errors import ConfigError
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.commensurate import bicrystal as bx
from grainsmith.tessellation.twins.commensurate import lattice as lat
from grainsmith.tessellation.twins.commensurate import plan as cplan

A = 3.615


def test_sigma3_csl_membership_3_divides_w_dot_v():
    """M v in D3  <=>  3 | (w.v) for every v in D3 (|v_i| <= 7, all four variants)."""
    vmax, tested = 7, 0
    for k, w in enumerate(lat.VARIANTS_INT):
        for v in itertools.product(range(-vmax, vmax + 1), repeat=3):
            if sum(v) % 2:
                continue
            tested += 1
            assert lat.in_d3(lat.matvec(lat.MIRRORS[k], v)) == (sum(a * b for a, b in zip(w, v, strict=True)) % 3 == 0)
    # (2 vmax + 1)^3 integer vectors, all but the origin pair up as +-v of equal parity: even-sum count
    assert tested == 4 * (((2 * vmax + 1) ** 3 - 1) // 2)


@pytest.mark.parametrize("G,edge", [(1, 3), (2, 9), (3, 27)])
def test_cubic_box_lattice_rule_3_to_the_G(G, edge):
    """Smallest cubic edge (cells) contained in every domain lattice of generation <= G."""
    def ok(n):
        v = [2 * n, 0, 0]
        return lat.in_d3(v) and all(lat.in_d3(lat.matvec(lat.seq_matrix(s).T, v)) for s in lat.sequences(G))
    first = next(n for n in range(1, 40) if ok(n))
    assert first == edge
    assert all(ok(n) == (n % edge == 0) for n in range(1, 2 * edge + 2))


@pytest.mark.parametrize("hk,sigma,theta,by,bz", [
    ((3, 1), 5, 36.8699, 5.7158, 3.615),
    ((5, 1), 13, 22.6199, 9.2165, 3.615),
    ((4, 1), 17, 28.0725, 14.9050, 3.615),
])
def test_csl_periods_and_sigma_of_symmetric_tilt_boundaries(hk, sigma, theta, by, bz):
    s = bx.tilt_spec(*hk)
    assert s.sigma == sigma and s.theta_deg == pytest.approx(theta, abs=1e-4)
    ly, lz = bx.lateral_base_multiples(s, 0)
    assert bx.vec_len_A(s.Ey, ly, A) == pytest.approx(by, abs=1e-4)
    assert bx.vec_len_A(s.Ez, lz, A) == pytest.approx(bz, abs=1e-4)
    # the lateral periods are lattice vectors of BOTH grains (exact rational test)
    for E, lam in ((s.Ey, ly), (s.Ez, lz)):
        v = [lam * x for x in E]
        assert lat.in_d3(v) and lat.in_d3(lat.matvec(lat.transpose(s.Q2), v))
    # a rescaled (incommensurate) lateral period is NOT a coincidence vector
    v = [Fr(137, 100) * ly * x for x in s.Ey]
    assert not (lat.in_d3(v) and lat.in_d3(lat.matvec(lat.transpose(s.Q2), v)))


def test_tilt_spec_rejects_non_symmetric_tilt_input():
    for hk in ((1, 3), (2, 2), (3, 0), (4, 2)):
        with pytest.raises(ValueError):
            bx.tilt_spec(*hk)


def test_grain_rotations_are_proper_and_mirror_related():
    R1, R2 = bx.rotations(bx.tilt_spec(3, 1))
    for R in (R1, R2):
        assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    # grain 2 = grain 1 rotated by 180 degrees about the boundary normal (lab x)
    assert np.allclose(R2, np.diag([1, -1, -1]) @ R1)


def test_image_period_layers_cubic_box():
    d = A / math.sqrt(3.0)
    n = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    vecs = [np.array([9 * A, 0, 0]), np.array([0, 9 * A, 0]), np.array([0, 0, 9 * A])]
    assert lat.image_period_layers(n, vecs, d) == 9
    assert lat.image_period_layers(n, [np.array([1.0, -1.0, 0]) * A], d) == 0     # plane contains the vector
    assert lat.image_period_layers(n, [np.array([A / 2, 0, 0])], d) is None      # not on a layer


@pytest.mark.parametrize("layers,ok", [
    ([6, 6, 6], True), ([4, 5, 4], True), ([3, 9, 3], True), ([5, 5, 5], False), ([4, 5, 5], False),
    ([4, 4, 4], False), ([7, 3, 4], False), ([6, 3, 6, 3, 6], True), ([4, 7, 4, 7, 6], True),
    ([5, 5, 5, 5, 5], False), ([3, 6, 3, 6, 3, 6, 3], True), ([6, 6], True), ([9, 6, 9, 6], True),
    ([6, 5], False), ([4, 5], False),
])
def test_stacking_rule_mod3(layers, ok):
    assert cplan.stacking_periodic(layers) is ok
    if ok:
        cplan.film_layers_check(layers, 3)
    else:
        with pytest.raises(ConfigError, match="mod-3|multiple of 3"):
            cplan.film_layers_check(layers, 3)


def test_film_thickness_below_smin_is_rejected():
    with pytest.raises(ConfigError, match="s_min"):
        cplan.film_layers_check([6, 2, 6], 3)


def test_random_layers_seeded_and_satisfy_the_rule():
    a = cplan.draw_layers(np.random.default_rng(7), 5, 60, 8.0, 0.4, 3)
    b = cplan.draw_layers(np.random.default_rng(7), 5, 60, 8.0, 0.4, 3)
    assert a == b and sum(a) == 60 and len(a) == 5 and min(a) >= 3 and cplan.stacking_periodic(a)
    assert cplan.draw_layers(np.random.default_rng(8), 5, 60, 8.0, 0.4, 3) != a
    with pytest.raises(ConfigError, match="no stack"):
        cplan.draw_layers(np.random.default_rng(0), 5, 14, 8.0, 0.4, 3, max_tries=50)


def test_nearest_fcc_and_misfit_zero_for_lattice_vectors():
    R = np.eye(3)
    for t in ([A, 0, 0], [A / 2, A / 2, 0], [0, 0, 3 * A]):
        assert np.allclose(xtal.misfit_vector_lab(R, np.array(t), A), 0.0, atol=1e-12)
    assert np.linalg.norm(xtal.misfit_vector_lab(R, np.array([A / 2, 0, 0]), A)) == pytest.approx(A / 2)
