"""WP-5 (review 3): orientation module.

K1   Miller indices of non-cubic crystals must use the lattice metric
     (plane normal of (hkl) is A^{-T} h, direction of [uvw] is A u; the
     deviation is the CARTESIAN angle).  Cubic output must stay bit-identical.
K2   ``fiber_texture`` samples a Gaussian kernel ON THE SPHERE (density per
     solid angle ∝ exp(-θ²/2σ²)), i.e. it carries the sin θ Jacobian.
YO-5 ``2·arccos(|w|)`` is rounding noise below ~1.7e-6°; near the identity
     the angle comes from atan2, ordinary angles stay bit-identical.
K-7  Non-isotropic Miller candidates: exhaustive primitive-triple scan
     (max_index <= 12) / floor+ceil corners (> 12), atan2 deviation.
S1   Hardening: spread / metric / quaternion-scale guards, and the Bunge
     (phi1, phi2) uniformity test that closes WP5-TEST-1.
"""
from __future__ import annotations

import itertools
import math
from functools import cache

import numpy as np
import pytest
from scipy import integrate, stats

from grainsmith.crystal.cell import cell_matrix
from grainsmith.crystal.pointgroup import proper_rotation_quaternions
from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops
from grainsmith.errors import ConfigError
from grainsmith.orientation import descriptors as D
from grainsmith.orientation import samplers as SMP
from grainsmith.orientation.misorientation import (
    disorientation,
    disorientation_angles,
)
from grainsmith.orientation.quaternion import (
    NEAR_IDENTITY_W,
    axis_angle_to_quat,
    quat_mul,
    quat_mul_batch,
    quat_to_axis_angle,
    quat_to_bunge,
    quat_to_matrix,
)
from grainsmith.orientation.samplers import (
    fiber_texture,
    odf_components,
    random_uniform,
)

# ---------------------------------------------------------------------------
# K1 — Miller indices with the lattice metric
# ---------------------------------------------------------------------------

NONCUBIC = {
    "anatase_tetragonal": (3.785, 3.785, 9.514, 90.0, 90.0, 90.0),
    "zn_hexagonal": (2.665, 2.665, 4.947, 90.0, 90.0, 120.0),
    "gypsum_monoclinic": (5.68, 15.18, 6.29, 90.0, 118.43, 90.0),
}
MAX_INDEX = 12


def _cart_angle(idx, target_cart, M):
    """Physical angle (deg) between the Cartesian vector M @ idx and target
    (sign-insensitive: Miller indices are defined up to ±)."""
    c = M @ np.asarray(idx, dtype=np.float64)
    cs = abs(c @ target_cart) / (np.linalg.norm(c) * np.linalg.norm(target_cart))
    return float(np.degrees(np.arccos(np.clip(cs, 0.0, 1.0))))


def _scan_candidates(v, max_index=MAX_INDEX):
    """The rationalize() candidate set, re-derived independently:
    round(d · v/‖v‖∞) for d = 1..max_index."""
    v = np.asarray(v, dtype=np.float64)
    v = v / np.max(np.abs(v))
    out = []
    for d in range(1, max_index + 1):
        c = np.round(v * d).astype(int)
        if np.any(c != 0):
            out.append(c)
    return out


@pytest.mark.parametrize("name", sorted(NONCUBIC))
def test_k1_reported_deviation_is_the_cartesian_angle(name):
    A = cell_matrix(*NONCUBIC[name])
    A_invT = np.linalg.inv(A).T
    rng = np.random.default_rng(20261208)
    for _ in range(200):
        n = rng.standard_normal(3)
        d = rng.standard_normal(3)
        hkl, dev_p = D.plane_miller(n, A)
        uvw, dev_d = D.direction_miller(d, A)
        assert dev_p == pytest.approx(_cart_angle(hkl, n, A_invT), abs=1e-9)
        assert dev_d == pytest.approx(_cart_angle(uvw, d, A), abs=1e-9)


@pytest.mark.parametrize("name", sorted(NONCUBIC))
def test_k1_selected_candidate_minimises_the_cartesian_angle(name):
    """The chosen indices are at least as good, by the physical angle, as the
    best of the old scan's candidates (old code: index-space angle). The R-5
    exhaustive Miller search may find a strictly better index, so <= not ==."""
    A = cell_matrix(*NONCUBIC[name])
    A_invT = np.linalg.inv(A).T
    rng = np.random.default_rng(7)
    for _ in range(200):
        n = rng.standard_normal(3)
        d = rng.standard_normal(3)
        _, dev_p = D.plane_miller(n, A)
        _, dev_d = D.direction_miller(d, A)
        best_p = min(_cart_angle(c, n, A_invT) for c in _scan_candidates(A.T @ n))
        best_d = min(_cart_angle(c, d, A)
                     for c in _scan_candidates(np.linalg.inv(A) @ d))
        assert dev_p <= best_p + 1e-9
        assert dev_d <= best_d + 1e-9


def test_k1_tetragonal_counterexample():
    """c/a = 2.5, d = [-0.1, -1.9, -0.6]: the index-space scan returns
    [-1 -12 -2] (5.31° from d); the physical scan returns [0 -8 -1] (2.88°)."""
    A = np.diag([3.0, 3.0, 7.5])
    d = np.array([-0.1, -1.9, -0.6])
    uvw, dev = D.direction_miller(d, A)
    assert uvw == [0, -8, -1]
    assert dev == pytest.approx(_cart_angle([0, -8, -1], d, A), abs=1e-9)
    assert dev < 3.0
    assert _cart_angle([-1, -12, -2], d, A) > 5.0   # what the old scan returned


@pytest.mark.parametrize("name", sorted(NONCUBIC))
def test_k1_grain_descriptors_deviations_are_physical(name):
    """grains.csv columns z_plane_dev_deg / x_dir_dev_deg of a non-cubic grain."""
    A = cell_matrix(*NONCUBIC[name])
    A_invT = np.linalg.inv(A).T
    for q in random_uniform(60, np.random.default_rng(3)):
        desc = D.grain_descriptors(q, A, MAX_INDEX)
        R = quat_to_matrix(q)
        hkl = [int(t) for t in desc["z_plane_hkl"][1:-1].split()]
        uvw = [int(t) for t in desc["x_dir_uvw"][1:-1].split()]
        n_cryst = R.T @ np.array([0.0, 0.0, 1.0])
        d_cryst = R.T @ np.array([1.0, 0.0, 0.0])
        assert desc["z_plane_dev_deg"] == pytest.approx(
            _cart_angle(hkl, n_cryst, A_invT), abs=1e-9)
        assert desc["x_dir_dev_deg"] == pytest.approx(
            _cart_angle(uvw, d_cryst, A), abs=1e-9)


@pytest.mark.parametrize("name", sorted(NONCUBIC))
def test_k1_exact_lattice_vectors_stay_exact(name):
    """Protective: an exact lattice direction / plane is recovered with ~0 dev."""
    A = cell_matrix(*NONCUBIC[name])
    uvw, dev = D.direction_miller(A @ np.array([1.0, -2.0, 3.0]), A)
    assert uvw == [1, -2, 3] and dev < 1e-6
    hkl, dev = D.plane_miller(np.linalg.inv(A).T @ np.array([2.0, 0.0, -1.0]), A)
    assert hkl == [2, 0, -1] and dev < 1e-6


def test_k1_isotropy_gate():
    assert D._metric_is_isotropic(cell_matrix(3.615, 3.615, 3.615, 90, 90, 90))
    assert D._metric_is_isotropic(3.6 * np.eye(3))
    assert not D._metric_is_isotropic(cell_matrix(3.0, 3.0, 3.0003, 90, 90, 90))
    assert not D._metric_is_isotropic(cell_matrix(3.0, 3.0, 3.0, 90, 90, 120))


def test_k1_cubic_is_bit_identical_to_the_index_space_scan():
    """Cubic (AᵀA ∝ I): plane_miller / direction_miller / rationalize(metric=A)
    take the original index-space path -> identical ints AND deviation floats
    (the floats land in the golden-pinned CSV columns)."""
    rot = quat_to_matrix(random_uniform(1, np.random.default_rng(1))[0])
    cubics = [cell_matrix(3.615, 3.615, 3.615, 90, 90, 90),
              4.05 * np.eye(3),
              3.6 * rot]                      # rotated cubic setting
    rng = np.random.default_rng(11)
    for A in cubics:
        Ainv = np.linalg.inv(A)
        for _ in range(100):
            n = rng.standard_normal(3)
            d = rng.standard_normal(3)
            assert D.plane_miller(n, A) == D.rationalize(A.T @ n)
            assert D.direction_miller(d, A) == D.rationalize(Ainv @ d)
            v = rng.standard_normal(3)
            assert D.rationalize(v, metric=A) == D.rationalize(v)
            assert D.rationalize(v, metric=Ainv.T) == D.rationalize(v)


def test_k1_cubic_deviation_float_pin_unchanged():
    """Same literal as tests/test_reports.py, reached through a cubic metric."""
    hkl, dev = D.rationalize([1.0, 0.49, 0.0], max_index=12,
                             metric=3.6 * np.eye(3))
    assert hkl == [2, 1, 0]
    assert repr(dev) == "0.4601971679794616"


# ---------------------------------------------------------------------------
# K2 — fiber texture: Gaussian kernel on S² (sin θ Jacobian)
# ---------------------------------------------------------------------------

Z = np.array([0.0, 0.0, 1.0])


def _fiber_u_and_azimuth(quats):
    """u = 1 - cos θ (θ = misalignment of the crystal [001] from lab z; equal
    steps in u are equal solid angles) and the azimuth of the crystal a-axis
    about lab z (uniform for a uniform spin about the fiber axis)."""
    w, x, y, z = quats.T
    u = 2.0 * (x * x + y * y)                    # 1 - R22
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    return u, np.arctan2(r10, r00)


def _expected_cap_probs(edges_u, sigma_rad):
    """P(u in bin) for density per solid angle ∝ exp(-θ²/2σ²); du = sin θ dθ."""
    def f(u):
        return np.exp(-np.arccos(np.clip(1.0 - u, -1.0, 1.0)) ** 2
                      / (2.0 * sigma_rad ** 2))
    tot = integrate.quad(f, 0.0, 2.0, limit=400)[0]
    return np.array([integrate.quad(f, a, b, limit=200)[0] / tot
                     for a, b in zip(edges_u[:-1], edges_u[1:], strict=True)])


def _cap_gof_pvalue(u, sigma_deg, n_bins=24, reach_sigma=4.0):
    """Chi-square p-value of the equal-solid-angle cap histogram against the
    analytic spherical-Gaussian cell probabilities (last bin = remainder)."""
    s = np.radians(sigma_deg)
    u_hi = min(1.0 - np.cos(reach_sigma * s), 2.0)
    edges = np.concatenate([np.linspace(0.0, u_hi, n_bins + 1), [2.0 + 1e-12]])
    p = _expected_cap_probs(edges, s)
    obs = np.histogram(u, bins=edges)[0].astype(float)
    exp = p * len(u)
    keep = exp >= 5.0
    chi2 = float(np.sum((obs[keep] - exp[keep]) ** 2 / exp[keep]))
    return stats.chi2.sf(chi2, df=int(keep.sum()) - 1)


@pytest.mark.parametrize("sigma_deg, n", [(10.0, 60_000), (30.0, 40_000)])
def test_k2_fiber_is_a_spherical_gaussian(sigma_deg, n):
    """Density per solid angle ∝ exp(-θ²/2σ²).  Old sampler (1-D half-normal
    tilt, no sin θ): density ∝ exp(-θ²/2σ²)/sin θ -> chi-square p ~ 0."""
    q = fiber_texture(n, [0, 0, 1], Z, sigma_deg, np.random.default_rng(20261208))
    u, _ = _fiber_u_and_azimuth(q)
    assert _cap_gof_pvalue(u, sigma_deg) > 1e-4


def test_k2_no_pole_singularity_at_the_fiber_axis():
    """Review measurement: 95.9 MRD in [0°, 0.01°) for σ = 10°, N = 1e5.
    The spherical Gaussian has density 1/(2π(1-cos 4σ...)) -- here: the mass
    inside θ < 0.5° must equal the analytic cap probability (≈ 1.25e-3), the
    old half-normal tilt put 4.0e-2 there (32x too much)."""
    sigma_deg, n, cap_deg = 10.0, 100_000, 0.5
    q = fiber_texture(n, [0, 0, 1], Z, sigma_deg, np.random.default_rng(5))
    u, _ = _fiber_u_and_azimuth(q)
    u_cap = 1.0 - np.cos(np.radians(cap_deg))
    p = _expected_cap_probs(np.array([0.0, u_cap, 2.0 + 1e-12]),
                            np.radians(sigma_deg))[0]
    k = int(np.sum(u < u_cap))
    assert abs(k - n * p) < 5.0 * np.sqrt(n * p * (1.0 - p))
    assert k < 3 * n * p            # nowhere near the old ~32x pile-up


def test_k2_spin_about_the_fiber_axis_is_uniform():
    """Protective (holds before and after): the azimuth of the crystal a-axis
    about lab z is uniform for a uniform spin about the fiber axis."""
    q = fiber_texture(24_000, [0, 0, 1], Z, 10.0, np.random.default_rng(9))
    _, az = _fiber_u_and_azimuth(q)
    obs = np.histogram(az, bins=12, range=(-np.pi, np.pi))[0].astype(float)
    exp = np.full(12, len(az) / 12.0)
    assert stats.chi2.sf(float(np.sum((obs - exp) ** 2 / exp)), df=11) > 1e-4


def test_k2_fiber_component_in_odf_components_uses_the_same_law():
    comps = [{"fiber": {"crystal_axis": [0.0, 0.0, 1.0], "sample_direction": "z",
                        "spread_deg": 10.0}, "weight": 1.0}]
    q = odf_components(40_000, comps, np.random.default_rng(21), weight_basis="count")
    u, _ = _fiber_u_and_azimuth(q)
    assert _cap_gof_pvalue(u, 10.0) > 1e-4


def test_k2_non_cubic_axis_still_lands_on_the_sample_direction():
    """The crystal axis <uvw> (through the cell metric) is the fiber axis."""
    A = cell_matrix(3.209, 3.209, 5.211, 90, 90, 120)
    q = fiber_texture(4000, [1, 0, 1], Z, 5.0, np.random.default_rng(2), A)
    ca = A @ np.array([1.0, 0.0, 1.0])
    ca /= np.linalg.norm(ca)
    lab = np.array([quat_to_matrix(x) @ ca for x in q])
    theta = np.degrees(np.arccos(np.clip(lab[:, 2], -1, 1)))
    # spherical Gaussian: E[θ²] = 2σ²(1 - small) for σ << 1 rad
    assert np.sqrt(np.mean(theta ** 2) / 2.0) == pytest.approx(5.0, rel=0.05)


def test_k2_zero_spread_is_exactly_on_axis_and_full_spread_runs():
    q0 = fiber_texture(50, [0, 0, 1], Z, 0.0, np.random.default_rng(1))
    u0, _ = _fiber_u_and_azimuth(q0)
    assert np.max(u0) < 1e-24
    q180 = fiber_texture(300, [0, 0, 1], Z, 180.0, np.random.default_rng(1))
    assert np.all(np.isfinite(q180)) and q180.shape == (300, 4)


def test_k2_uses_only_the_passed_generator_and_is_deterministic():
    a = fiber_texture(40, [1, 1, 1], Z, 8.0, np.random.default_rng(5))
    b = fiber_texture(40, [1, 1, 1], Z, 8.0, np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)
    rng = np.random.default_rng(5)
    state0 = rng.bit_generator.state
    fiber_texture(40, [1, 1, 1], Z, 8.0, rng)
    assert rng.bit_generator.state != state0


def test_k2_non_fiber_textures_untouched():
    """Literal pins recorded on HEAD ef08da5 before WP-5: the Haar-uniform
    sampler and an Euler/spread/random component mix (no fiber) -- values AND
    stream consumption -- are unchanged."""
    u = random_uniform(500, np.random.default_rng(7))
    comps = [{"weight": 1, "euler_bunge_deg": [10, 20, 30], "spread_deg": 5},
             {"weight": 1, "random": True},
             {"weight": 2, "euler_bunge_deg": [40, 50, 60]}]
    o = odf_components(300, comps, np.random.default_rng(8), weight_basis="count")
    np.testing.assert_allclose(
        u[0], [0.9101158256692538, -0.0012571213769568279,
               -0.3052947823033319, 0.2801476385953972], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        o[[0, 1, 299]],
        [[0.44198611841942714, 0.8521237367540402, -0.28021421677913727,
          -0.003660751249972181],
         [0.5825634160695854, 0.41619774072678345, -0.07338689100003823,
          0.6942720440148837],
         [0.5825634160695854, 0.41619774072678345, -0.07338689100003823,
          0.6942720440148837]], rtol=0, atol=1e-14)


# ---------------------------------------------------------------------------
# YO-5 — near-identity angles (arccos cancellation)
# ---------------------------------------------------------------------------

def _cubic_sym():
    A = cell_matrix(3.0, 3.0, 3.0, 90.0, 90.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(221))
    return proper_rotation_quaternions(A, rots)


def _old_angle_deg(w):
    return 2.0 * float(np.degrees(np.arccos(abs(float(np.clip(w, -1.0, 1.0))))))


@pytest.mark.parametrize("angle_deg", [1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 0.05])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_yo5_quat_to_axis_angle_resolves_tiny_rotations(angle_deg, sign):
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    q = sign * axis_angle_to_quat(axis, angle_deg)
    ax, ang = quat_to_axis_angle(q)
    assert ang == pytest.approx(angle_deg, rel=1e-12)
    np.testing.assert_allclose(ax, axis, atol=1e-12)
    assert np.linalg.norm(ax) == pytest.approx(1.0, abs=1e-14)


def test_yo5_exact_identity_still_returns_zhat():
    ax, ang = quat_to_axis_angle(np.array([1.0, 0.0, 0.0, 0.0]))
    assert ang == 0.0 and ax.tolist() == [0.0, 0.0, 1.0]
    ax, ang = quat_to_axis_angle(np.array([-1.0, 0.0, 0.0, 0.0]))
    assert ang == 0.0 and ax.tolist() == [0.0, 0.0, 1.0]


def test_yo5_atan2_and_arccos_agree_across_the_switch():
    """No visible step at the NEAR_IDENTITY_W hand-over (1e-3 rad)."""
    axis = np.array([0.0, 0.6, 0.8])
    theta0 = np.degrees(2.0 * np.arccos(NEAR_IDENTITY_W))      # ~0.0573 deg
    for theta in (theta0 * (1 - 1e-6), theta0 * (1 + 1e-6)):
        q = axis_angle_to_quat(axis, theta)
        assert quat_to_axis_angle(q)[1] == pytest.approx(theta, rel=1e-8)


def test_yo5_ordinary_angles_are_bit_identical_to_arccos():
    qs = random_uniform(2000, np.random.default_rng(4))
    for q in qs:
        if abs(q[0]) > NEAR_IDENTITY_W:
            continue
        assert quat_to_axis_angle(q)[1] == _old_angle_deg(q[0])


def test_yo5_disorientation_angles_of_symmetry_related_orientations():
    """Review: 177/1000 doubly-twinned identical cubic orientations came out
    above 1e-6° (max 3.42e-6°) through 2·arccos(|w|).  True value: 0."""
    sym = _cubic_sym()
    rng = np.random.default_rng(1)
    q_i = random_uniform(1000, rng)
    ia = rng.integers(0, len(sym), 1000)
    ib = rng.integers(0, len(sym), 1000)
    q_j = np.array([quat_mul(quat_mul(q, sym[a]), sym[b])
                    for q, a, b in zip(q_i, ia, ib, strict=True)])
    ang = disorientation_angles(q_i, q_j, sym)
    assert np.max(ang) < 1e-10


def test_yo5_disorientation_angles_resolve_a_tiny_true_misorientation():
    sym = _cubic_sym()
    axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    q_i = random_uniform(1, np.random.default_rng(6))[0]
    for theta in (1e-6, 1e-5, 1e-4):
        q_j = quat_mul(q_i, axis_angle_to_quat(axis, theta))
        got = disorientation_angles(q_i[None, :], q_j[None, :], sym)[0]
        assert got == pytest.approx(theta, rel=1e-6)


@pytest.mark.parametrize("pg", ["cubic", "hex"])
def test_yo5_disorientation_angles_ordinary_pairs_bit_identical(pg):
    """Every pair with angle > 1e-3 rad is exactly the pre-fix arccos value."""
    if pg == "cubic":
        sym = _cubic_sym()
    else:
        A = cell_matrix(3.0, 3.0, 5.0, 90.0, 90.0, 120.0)
        rots, _ = symmetry_ops(hall_from_international(194))
        sym = proper_rotation_quaternions(A, rots)
    rng = np.random.default_rng(99)
    qa, qb = random_uniform(3000, rng), random_uniform(3000, rng)
    inv_a = qa * np.array([1.0, -1.0, -1.0, -1.0])
    m = quat_mul_batch(inv_a, qb)
    cand = quat_mul_batch(m[:, None, :], sym[None, :, :])
    w_max = np.max(np.abs(cand[..., 0]), axis=1)
    old = 2.0 * np.degrees(np.arccos(np.clip(w_max, 0.0, 1.0)))
    new = disorientation_angles(qa, qb, sym)
    ordinary = w_max <= NEAR_IDENTITY_W
    assert ordinary.sum() > 2900
    np.testing.assert_array_equal(new[ordinary], old[ordinary])


def test_yo5_disorientation_identity_contract_unchanged():
    """disorientation() keeps its exact-identity contract (angle 0.0, axis z)
    for symmetry-related pairs (tests/test_misorientation.py)."""
    sym = _cubic_sym()
    rng = np.random.default_rng(2)
    for q in random_uniform(200, rng):
        d = disorientation(q, quat_mul(quat_mul(q, sym[5]), sym[17]), sym)
        assert d.angle_deg == 0.0
        assert d.axis_crystal.tolist() == [0.0, 0.0, 1.0]


# ---------------------------------------------------------------------------
# K-7 — exhaustive Miller candidates for a non-isotropic metric
# ---------------------------------------------------------------------------
#
# For a non-isotropic metric the physically nearest lattice vector need not be
# the componentwise round of v·d (measured misses: +1.57° HCP Zn, +1.54°
# monoclinic gypsum, +3.7° extreme triclinic, ~10° for c/a = 10).  max_index
# <= 12: exhaustive scan over every primitive integer triple in
# [-max_index, max_index]^3 (± identified, 6337 axes for 12); larger
# max_index: floor/ceil corners of v·d.  Deviation = atan2(|a×b|, |a·b|).

K7_CELLS = {
    "hcp_mg_ca1.624": (3.209, 3.209, 5.211, 90.0, 90.0, 120.0),
    "hcp_zn_ca1.856": (2.665, 2.665, 4.947, 90.0, 90.0, 120.0),
    "tetragonal_ca2.51": (3.785, 3.785, 9.50, 90.0, 90.0, 90.0),
    "rhombohedral_57.2": (4.0, 4.0, 4.0, 57.2, 57.2, 57.2),
    "monoclinic_118.4": (5.68, 15.18, 6.29, 90.0, 118.4, 90.0),
    "triclinic_68_112_73": (4.0, 5.0, 6.0, 68.0, 112.0, 73.0),
    "tetragonal_ca10": (3.0, 3.0, 30.0, 90.0, 90.0, 90.0),
    "triclinic_60_125_70": (4.0, 5.0, 6.0, 60.0, 125.0, 70.0),
}


@cache
def _brute_axes(max_index):
    """Every primitive triple in [-N, N]^3, ± identified (first non-zero > 0),
    built independently of the module under test (pure-Python gcd loop)."""
    out = []
    r = range(-max_index, max_index + 1)
    for x, y, z in itertools.product(r, r, r):
        if (x, y, z) == (0, 0, 0):
            continue
        if math.gcd(math.gcd(abs(x), abs(y)), abs(z)) != 1:
            continue
        if (x or y or z) < 0:
            continue
        out.append((x, y, z))
    return np.array(out, dtype=np.int64)


def _brute_min_angle(v_index, M, max_index=MAX_INDEX):
    """Brute-force minimum physical angle (deg) over all primitive triples."""
    C = _brute_axes(max_index).astype(np.float64) @ M.T
    v = M @ np.asarray(v_index, dtype=np.float64)
    ang = np.degrees(np.arctan2(np.linalg.norm(np.cross(C, v), axis=1),
                                np.abs(C @ v)))
    return float(ang.min())


def _phys_angle(idx, v_index, M):
    """Physical angle (deg) between M @ idx and M @ v_index, atan2 form."""
    c = M @ np.asarray(idx, dtype=np.float64)
    v = M @ np.asarray(v_index, dtype=np.float64)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(c, v)),
                                       abs(c @ v))))


def _k7_metrics(name):
    A = cell_matrix(*K7_CELLS[name])
    return {"dir": A, "plane": np.linalg.inv(A).T}


def test_k7_candidate_count_is_6337_for_max_index_12():
    assert len(_brute_axes(12)) == 6337
    axes = D._primitive_axes(12)
    assert axes.shape == (6337, 3)
    assert {tuple(t) for t in axes.tolist()} == {tuple(t) for t in _brute_axes(12).tolist()}
    for n in (1, 2, 5):
        assert {tuple(t) for t in D._primitive_axes(n).tolist()} == {
            tuple(t) for t in _brute_axes(n).tolist()}


@pytest.mark.parametrize("name", sorted(K7_CELLS))
def test_k7_result_is_the_brute_force_minimum(name):
    """New result == brute-force minimum over ALL primitive triples (to the
    1e-8° tie window of the scan), for planes and directions."""
    rng = np.random.default_rng(20261208)
    for kind, M in _k7_metrics(name).items():
        Minv = np.linalg.inv(M)
        for _ in range(120):
            v_idx = Minv @ rng.standard_normal(3)
            ints, dev = D.rationalize(v_idx, MAX_INDEX, metric=M)
            ref = _brute_min_angle(v_idx, M)
            assert ref - 1e-12 <= dev <= ref + 1e-8, (name, kind, ints, dev, ref)
            assert max(abs(i) for i in ints) <= MAX_INDEX
            assert math.gcd(math.gcd(abs(ints[0]), abs(ints[1])), abs(ints[2])) == 1
            assert dev == pytest.approx(_phys_angle(ints, v_idx, M), abs=1e-9)


@pytest.mark.parametrize("name", sorted(K7_CELLS))
def test_k7_never_worse_than_the_round_scan(name):
    rng = np.random.default_rng(31)
    for M in _k7_metrics(name).values():
        Minv = np.linalg.inv(M)
        for _ in range(120):
            v_idx = Minv @ rng.standard_normal(3)
            _, dev = D.rationalize(v_idx, MAX_INDEX, metric=M)
            best_round = min(_phys_angle(c, v_idx, M) for c in _scan_candidates(v_idx))
            assert dev <= best_round + 1e-9


def test_k7_strictly_improves_on_the_round_scan_where_it_missed():
    """The review's counter-example family: c/a = 10 (misses of several
    degrees) and monoclinic β = 118.4° planes."""
    for name, kind, gain in (("tetragonal_ca10", "plane", 5.0),
                             ("monoclinic_118.4", "plane", 1.0)):
        M = _k7_metrics(name)[kind]
        Minv = np.linalg.inv(M)
        rng = np.random.default_rng(5)
        best_gain = 0.0
        for _ in range(300):
            v_idx = Minv @ rng.standard_normal(3)
            _, dev = D.rationalize(v_idx, MAX_INDEX, metric=M)
            best_round = min(_phys_angle(c, v_idx, M) for c in _scan_candidates(v_idx))
            best_gain = max(best_gain, best_round - dev)
        assert best_gain > gain, (name, kind, best_gain)


@pytest.mark.parametrize("name", ["hcp_zn_ca1.856", "monoclinic_118.4",
                                  "triclinic_60_125_70", "tetragonal_ca10"])
def test_k7_exact_lattice_vectors_report_zero_deviation(name):
    """atan2(|a×b|, |a·b|), not arccos: an exact lattice direction / plane is
    recovered with deviation < 1e-12° (arccos left ~1.5e-6° of noise on
    5-12 % of them) and the integer triple itself."""
    A = cell_matrix(*K7_CELLS[name])
    Ainv_T = np.linalg.inv(A).T
    axes = _brute_axes(12)
    rng = np.random.default_rng(17)
    for t in axes[rng.integers(0, len(axes), 300)]:
        s = int(rng.choice([-1, 1]))
        t = (s * t).tolist()
        uvw, dev = D.direction_miller(A @ np.asarray(t, dtype=np.float64), A)
        assert uvw == t and dev < 1e-12, (name, t, uvw, dev)
        hkl, dev = D.plane_miller(Ainv_T @ np.asarray(t, dtype=np.float64), A)
        assert hkl == t and dev < 1e-12, (name, t, hkl, dev)


def test_k7_small_deviations_are_resolved_to_relative_precision():
    """1e-7° from a lattice direction: arccos(1 - 5e-21) is 0 or 1.5e-6°."""
    A = cell_matrix(*K7_CELLS["monoclinic_118.4"])
    d0 = A @ np.array([2.0, -3.0, 1.0])
    d0 /= np.linalg.norm(d0)
    ref_axis = np.cross(d0, [0.3, 0.5, 0.7])
    ref_axis /= np.linalg.norm(ref_axis)
    for eps_deg in (1e-7, 3e-6, 1e-4):
        eps = np.radians(eps_deg)
        d = d0 * np.cos(eps) + np.cross(ref_axis, d0) * np.sin(eps)
        uvw, dev = D.direction_miller(d, A)
        assert uvw == [2, -3, 1]
        assert dev == pytest.approx(eps_deg, rel=1e-6)


def test_k7_sign_follows_the_input_vector():
    M = _k7_metrics("triclinic_68_112_73")["dir"]
    rng = np.random.default_rng(23)
    for _ in range(50):
        v = rng.standard_normal(3)
        a, da = D.rationalize(v, MAX_INDEX, metric=M)
        b, db = D.rationalize(-v, MAX_INDEX, metric=M)
        assert b == [-x for x in a] and db == da
        assert D.rationalize(v, MAX_INDEX, metric=M) == (a, da)      # deterministic


def test_k7_tie_break_prefers_the_smaller_index_inside_the_tie_window():
    """The |Δangle| < 1e-8° tie-break (smallest ‖cand‖∞) is LIVE in the
    exhaustive scan.  Tetragonal metric diag(1,1,2), max_index = 2: the only
    close candidates of an in-plane direction between [1 0 0] and [2 1 0] are
    those two.  v is placed 1e-10° nearer to [2 1 0] (inside the window): the
    smaller-index [1 0 0] must win; with the window disabled the strictly
    nearer [2 1 0] wins."""
    M = np.diag([1.0, 1.0, 2.0])
    sep = math.atan2(1.0, 2.0)                      # angle between [1 0 0] and [2 1 0]
    phi = sep / 2.0 + math.radians(0.5e-10)         # 1e-10 deg nearer to [2 1 0]
    v = np.array([math.cos(phi), math.sin(phi), 0.0])
    ints, dev = D.rationalize(v, max_index=2, metric=M)
    assert ints == [1, 0, 0]
    assert dev == pytest.approx(math.degrees(phi), abs=1e-12)
    old = D.MILLER_TIE_DEG
    try:
        D.MILLER_TIE_DEG = 0.0
        ints0, _ = D.rationalize(v, max_index=2, metric=M)
    finally:
        D.MILLER_TIE_DEG = old
    assert ints0 == [2, 1, 0]


@pytest.mark.parametrize("name", ["tetragonal_ca10", "triclinic_60_125_70"])
def test_k7_floor_ceil_corners_above_max_index_12(name):
    """max_index > 12: floor/ceil corners of v·d (+ the round candidate):
    never worse than the round scan, strictly better somewhere, exact lattice
    vectors up to index 20 recovered with ~0 deviation."""
    M = _k7_metrics(name)["plane"]
    Minv = np.linalg.inv(M)
    rng = np.random.default_rng(41)
    n_better = 0
    for _ in range(150):
        v_idx = Minv @ rng.standard_normal(3)
        ints, dev = D.rationalize(v_idx, 20, metric=M)
        best_round = min(_phys_angle(c, v_idx, M) for c in _scan_candidates(v_idx, 20))
        assert dev <= best_round + 1e-9
        assert dev == pytest.approx(_phys_angle(ints, v_idx, M), abs=1e-9)
        n_better += dev < best_round - 1e-6
    assert n_better > 0
    for t in ([13, -17, 19], [20, 1, -7], [-11, 18, 5]):
        ints, dev = D.rationalize(np.asarray(t, dtype=np.float64), 20, metric=M)
        assert ints == t and dev < 1e-12


def test_k7_unit_candidate_matrix_is_cached_per_metric_and_bounded():
    M1 = _k7_metrics("hcp_zn_ca1.856")["dir"]
    M2 = _k7_metrics("monoclinic_118.4")["dir"]
    D._unit_candidates.cache_clear()
    assert D._unit_candidates.cache_info().maxsize is not None   # bounded LRU
    D.rationalize([0.3, 0.7, 1.0], 12, metric=M1)
    D.rationalize([0.2, 0.1, 1.0], 12, metric=M1)
    D.rationalize([0.3, 0.7, 1.0], 12, metric=M2)
    info = D._unit_candidates.cache_info()
    assert info.misses == 2 and info.hits >= 1
    U = D._unit_candidates(np.ascontiguousarray(M1).tobytes(), 12)
    assert U.shape == (6337, 3)
    np.testing.assert_allclose(np.linalg.norm(U, axis=1), 1.0, atol=1e-15)
    assert not U.flags.writeable


def test_k7_cubic_isotropic_and_none_paths_are_bit_identical_to_the_pre_k7_scan():
    """The index-space path (metric None / isotropic) is the original code:
    ints AND deviation floats (golden-pinned CSV columns) are unchanged.
    ``_frozen_index_space_scan`` is a verbatim copy of the pre-K-7 body."""
    def _frozen_index_space_scan(v, max_index=12):
        v = np.asarray(v, dtype=np.float64)
        m = float(np.max(np.abs(v)))
        if m < 1e-15:
            return [0, 0, 0], 0.0
        v = v / m
        v_unit = v / float(np.linalg.norm(v))
        denoms = np.arange(1, max_index + 1, dtype=np.float64)
        cand_i = np.round(v[None, :] * denoms[:, None]).astype(int)
        cand_f = cand_i.astype(np.float64)
        cand_norm = np.linalg.norm(cand_f, axis=1)
        valid = (~np.all(cand_i == 0, axis=1)) & (cand_norm >= 1e-12)
        dots = np.abs((cand_f * v_unit[None, :]).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.clip(dots / cand_norm, 0.0, 1.0)
        dev = np.degrees(np.arccos(cos))
        maxabs = np.max(np.abs(cand_i), axis=1)
        best_ints, best_dev, best_maxabs = [1, 0, 0], np.inf, 1
        for d in range(max_index):
            if not valid[d]:
                continue
            dv = float(dev[d])
            if (dv < best_dev or
                    (abs(dv - best_dev) < 1e-8 and int(maxabs[d]) < best_maxabs)):
                best_dev, best_ints, best_maxabs = dv, cand_i[d].tolist(), int(maxabs[d])
        g = math.gcd(*[abs(x) for x in best_ints if x != 0])
        if g > 1:
            best_ints = [x // g for x in best_ints]
        return best_ints, best_dev

    rng = np.random.default_rng(1)
    cubic = 3.615 * np.eye(3)
    rot = quat_to_matrix(random_uniform(1, np.random.default_rng(2))[0])
    for _ in range(4000):
        v = rng.standard_normal(3) * 10.0 ** rng.integers(-3, 4)
        for mi in (12, 7):
            ref = _frozen_index_space_scan(v, mi)
            assert D.rationalize(v, mi) == ref
            assert D.rationalize(v, mi, metric=cubic) == ref
            assert D.rationalize(v, mi, metric=3.6 * rot) == ref
    for v in ([0.0, 0.0, 0.0], [1, 0, 0], [12, 12, 1], [1.0, 0.49, 0.0]):
        assert D.rationalize(v) == _frozen_index_space_scan(v)


# ---------------------------------------------------------------------------
# S1 — orientation hardening
# ---------------------------------------------------------------------------

def test_s1_degenerate_metric_raises_instead_of_a_sentinel():
    """A singular / non-finite index→Cartesian map used to give
    ([1, 0, 0], inf) (v in the kernel) or pass as 'isotropic' (all zeros)."""
    flat = np.diag([1.0, 1.0, 0.0])                       # kernel = z
    for bad in (np.zeros((3, 3)), flat, np.diag([1.0, 1.0, 1e-14]),
                np.full((3, 3), np.nan), np.diag([1.0, np.inf, 1.0]),
                np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])):
        with pytest.raises(ValueError):
            D.rationalize([0.0, 0.0, 1.0], 12, metric=bad)
        with pytest.raises(ValueError):
            D.rationalize([0.3, 0.2, 0.1], 12, metric=bad)
        with pytest.raises(ValueError):
            D._metric_is_isotropic(bad)
    with pytest.raises(ValueError):
        D.rationalize([0.3, 0.2, 0.1], 12, metric=np.eye(2))


def test_s1_isotropy_gate_is_scale_free():
    """Normalised by the metric's scale: 1e-200·diag(1,1,2) underflowed MᵀM to
    0 and was declared isotropic."""
    assert not D._metric_is_isotropic(1e-200 * np.diag([1.0, 1.0, 2.0]))
    assert not D._metric_is_isotropic(1e200 * np.diag([1.0, 1.0, 2.0]))
    assert D._metric_is_isotropic(1e-200 * np.eye(3))
    assert D._metric_is_isotropic(1e150 * np.eye(3))
    rot = quat_to_matrix(random_uniform(1, np.random.default_rng(8))[0])
    assert D._metric_is_isotropic(3.615 * rot)


def test_s1_non_isotropic_branch_rejects_non_finite_direction_and_bad_max_index():
    M = cell_matrix(*K7_CELLS["hcp_zn_ca1.856"])
    for bad in ([np.nan, 0.0, 1.0], [np.inf, 0.0, 1.0]):
        with pytest.raises(ValueError):
            D.rationalize(bad, 12, metric=M)
    with pytest.raises(ValueError):
        D.rationalize([0.3, 0.2, 0.1], 0, metric=M)
    assert D.rationalize([0.0, 0.0, 0.0], 12, metric=M) == ([0, 0, 0], 0.0)


_BAD_SPREADS = [-90.0, -1e-9, float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("bad", _BAD_SPREADS)
def test_s1_fiber_spread_must_be_finite_and_non_negative(bad):
    """The YAML schema enforces 0 <= spread_deg <= 180; the direct Python API
    did not (-90° gave tilts of -239.6°/-100.9°; NaN/inf burned the whole
    max_proposals budget before failing).  Rejected before any draw."""
    rng = np.random.default_rng(3)
    state0 = rng.bit_generator.state
    with pytest.raises(ConfigError, match="spread"):
        fiber_texture(10, [0, 0, 1], Z, bad, rng)
    assert rng.bit_generator.state == state0
    with pytest.raises(ConfigError, match="spread"):
        SMP._fiber_tilt_angles(10, np.radians(bad), rng)
    assert rng.bit_generator.state == state0


@pytest.mark.parametrize("bad", _BAD_SPREADS)
def test_s1_haar_spread_must_be_finite_and_non_negative(bad):
    rng = np.random.default_rng(4)
    state0 = rng.bit_generator.state
    with pytest.raises(ConfigError, match="spread"):
        SMP._haar_gaussian_angles(10, np.radians(bad), rng)
    assert rng.bit_generator.state == state0
    for comp in ({"weight": 1.0, "euler_bunge_deg": [10, 20, 30], "spread_deg": bad},
                 {"weight": 1.0, "fiber": {"crystal_axis": [0, 0, 1],
                                           "sample_direction": "z", "spread_deg": bad}}):
        with pytest.raises(ConfigError, match="spread"):
            odf_components(10, [comp], np.random.default_rng(5), weight_basis="count")


def test_s1_zero_and_full_spread_remain_valid():
    rng = np.random.default_rng(6)
    assert SMP._fiber_tilt_angles(5, 0.0, rng).tolist() == [0.0] * 5
    assert np.all(np.isfinite(SMP._fiber_tilt_angles(50, np.pi, rng)))
    assert np.all(np.isfinite(SMP._haar_gaussian_angles(50, np.radians(30.0), rng)))


@pytest.mark.parametrize("scale", [1e-3, 0.5, 2.0, 1e3, -2.0])
def test_s1_quat_to_axis_angle_is_scale_invariant(scale):
    """clip(q0, -1, 1) made a scaled quaternion collapse to the identity
    (|w| > 1) or give a wrong angle (|q| < 1)."""
    for q in random_uniform(300, np.random.default_rng(12)):
        ax0, ang0 = quat_to_axis_angle(q)
        ax, ang = quat_to_axis_angle(scale * q)
        assert ang == pytest.approx(ang0, abs=1e-9)
        np.testing.assert_allclose(ax, ax0, atol=1e-9)
    # near the identity (atan2 branch) too
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    q = axis_angle_to_quat(axis, 1e-4)
    ax, ang = quat_to_axis_angle(scale * q)
    assert ang == pytest.approx(1e-4, rel=1e-9)
    np.testing.assert_allclose(ax, axis, atol=1e-9)


def test_s1_quat_to_axis_angle_unit_inputs_bit_identical_to_the_pre_s1_expression():
    """Unit (and rounding-noise-unit) quaternions are NOT renormalised: the
    result is the very same float as the original clip/arccos expression."""
    rng = np.random.default_rng(77)
    n_cmp = 0
    for q in random_uniform(5000, rng):
        if abs(q[0]) > NEAR_IDENTITY_W:
            continue
        w = float(np.clip(q[0], -1.0, 1.0))
        old_angle = 2.0 * np.degrees(np.arccos(abs(w)))
        s = np.sqrt(1.0 - w * w)
        axis = q[1:] / s
        if q[0] < 0:
            axis = -axis
        old_axis = axis / np.linalg.norm(axis)
        ax, ang = quat_to_axis_angle(q)
        assert ang == old_angle and ax.tolist() == old_axis.tolist()
        n_cmp += 1
    assert n_cmp > 4900


@pytest.mark.parametrize("sa, sb", [(2.0, 1.0), (0.5, 3.0), (1e3, 1e-3), (-2.0, 1.0)])
def test_s1_disorientation_is_scale_invariant(sa, sb):
    sym = _cubic_sym()
    rng = np.random.default_rng(15)
    qa, qb = random_uniform(300, rng), random_uniform(300, rng)
    ref = disorientation_angles(qa, qb, sym)
    np.testing.assert_allclose(disorientation_angles(sa * qa, sb * qb, sym), ref,
                               rtol=0, atol=1e-9)
    for i in range(25):
        d0 = disorientation(qa[i], qb[i], sym)
        d = disorientation(sa * qa[i], sb * qb[i], sym)
        assert d.angle_deg == pytest.approx(d0.angle_deg, abs=1e-9)
        np.testing.assert_allclose(d.axis_crystal, d0.axis_crystal, atol=1e-6)


# --- WP5-TEST-1: the fiber spin test could not see a constant _perp_to ---------

def _bunge_uniformity_pvalues(quats, bins=8):
    """p-values of: phi1 ~ U[0, 360), phi2 ~ U[0, 360), (phi1, phi2) jointly
    uniform on the torus (bins x bins chi-square), and phi1 + phi2 (the lab
    azimuth of the crystal a-axis — what the original K2 test measured)."""
    ang = np.array([quat_to_bunge(q) for q in quats])
    phi1, phi2 = ang[:, 0], ang[:, 2]
    n = len(phi1)
    exp = n / bins ** 2
    obs = np.histogram2d(phi1, phi2, bins=bins, range=[[0, 360], [0, 360]])[0]
    return {
        "phi1": stats.kstest(phi1 / 360.0, "uniform").pvalue,
        "phi2": stats.kstest(phi2 / 360.0, "uniform").pvalue,
        "joint": float(stats.chi2.sf(np.sum((obs - exp) ** 2 / exp), df=bins ** 2 - 1)),
        "sum": stats.kstest(((phi1 + phi2) % 360.0) / 360.0, "uniform").pvalue,
    }


def test_wp5_test1_fiber_bunge_phi1_phi2_are_jointly_uniform():
    """Fiber [001] || sample normal: R = Rz(az) Rz(β) Rx(θ) Rz(-β), hence
    Bunge φ1 = az + β, Φ = θ, φ2 = -β.  The spin about the sample normal (az)
    and the tilt-axis azimuth β are independent and uniform, so (φ1, φ2) must
    be uniform on [0, 360)² — a fixed _perp_to would give φ2 ≡ 0."""
    q = fiber_texture(8000, [0, 0, 1], Z, 12.0, np.random.default_rng(20261208))
    p = _bunge_uniformity_pvalues(q)
    assert min(p.values()) > 1e-4, p


def test_wp5_test1_detector_sees_a_constant_perpendicular_axis(monkeypatch):
    """Mutation guard: with _perp_to frozen to [1, 0, 0] the spin test of K2
    (lab azimuth, = 'sum' here) still looks uniform — the blind spot — while
    φ2 and the joint (φ1, φ2) distribution collapse."""
    monkeypatch.setattr(SMP, "_perp_to",
                        lambda v, rng: np.array([1.0, 0.0, 0.0]))
    q = fiber_texture(8000, [0, 0, 1], Z, 12.0, np.random.default_rng(20261208))
    p = _bunge_uniformity_pvalues(q)
    assert p["sum"] > 1e-4                      # what the old test could see
    assert p["phi2"] < 1e-12 and p["joint"] < 1e-12
