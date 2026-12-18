"""Voxel geometry and boundary curvature contracts (YY-8, K3 / YO-2, YO-3,
YD-4).

* YY-8 -- ``VoxelTessellation`` boundary normals.  The central difference of
  the staircase signed-distance field (stencil step = one voxel) carries an
  O(1) direction error on an EXACT planar boundary that does not shrink with
  the voxel size, and the stencil points sit on voxel faces, where the
  nearest-voxel lookup is ambiguous when L/N is not exactly representable.
  The normals of an imported label field now come from the gradient of the
  Gaussian-smoothed pair indicator; the analytic-margin tessellations keep
  the central-difference path bit for bit.
* K3 / YO-2 -- the voxel-face (staircase) area weight over-counts a smooth
  surface by ||n||_1, so every curvature integral carried a +50 % continuum
  bias (6 pi instead of 4 pi for a closed sphere).  The integrals now use
  area / ||n||_1 per sample.
* YO-3 -- the global signed mean curvature must not depend on how the grains
  happen to be numbered.
* YD-4 -- a 1-grain imported field needs a meaningful margin, and negative
  labels must be rejected by the loader.
"""
from __future__ import annotations

import numpy as np
import pytest

from grainsmith.analysis.boundaries import _mean_normal_and_spread, analyze_boundaries
from grainsmith.analysis.curvature import (
    CurvatureResult,
    PairCurvature,
    analyze_curvature,
    attach_curvature,
    global_curvature_rows,
    per_grain_gauss_bonnet,
)
from grainsmith.constants import MEMORY_HARD_LIMIT_BYTES
from grainsmith.errors import ConfigError
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.single import SingleCrystalTessellation
from grainsmith.tessellation.voxel import _gb_pair_normals, build_voxel_grid
from grainsmith.tessellation.voxel_import import (
    VoxelTessellation,
    load_label_field,
)

PER = [True, True, True]


# ---------------------------------------------------------------------------
# YY-8: boundary normals of an imported label field
# ---------------------------------------------------------------------------

# Plane normal of the exact bicrystal used throughout (the reported case).
_M120 = (1, 2, 0)
_PLANE_SHIFT = 0.0137   # keeps every voxel center off the plane (no ties)


def _plane_labels(n_xy: int, h: float, m=_M120, n_z: int = 12,
                  shift: float = _PLANE_SHIFT):
    """Periodic bicrystal whose boundary sheets lie on the exact planes
    ``m . x / L_xy + shift = k / 2`` (labels = digitised half-spaces).

    The plane normal has no z component, so only a thin z extent is needed;
    the box is (n_xy h, n_xy h, n_z h) and the voxels are cubic."""
    xs = (np.arange(n_xy) + 0.5) * h
    zs = (np.arange(n_z) + 0.5) * h
    X, Y, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    L_xy = n_xy * h
    s = ((m[0] * X + m[1] * Y + m[2] * Z) / L_xy + shift) % 1.0
    labels = np.floor(2.0 * s).astype(np.int32)
    box = np.array([L_xy, L_xy, n_z * h])
    return labels, box


def _plane_tess(n_xy: int, h: float, m=_M120):
    labels, box = _plane_labels(n_xy, h, m)
    return VoxelTessellation(labels, box, PER)


def _normal_errors_deg(tess, ref_normal) -> tuple[float, float]:
    """(area-weighted mean, max) angle in degrees between the local normals
    of pair (0, 1) and +-ref_normal (a plane normal is axial: the two sheets
    of a periodic bicrystal carry opposite signs)."""
    pts, normals, areas = tess.voxel_grid.gb_normals(PER)[(0, 1)]
    ref = np.asarray(ref_normal, dtype=np.float64)
    ref = ref / np.linalg.norm(ref)
    ang = np.degrees(np.arccos(np.clip(np.abs(normals @ ref), 0.0, 1.0)))
    return float(np.sum(areas * ang) / np.sum(areas)), float(ang.max())


# (grid points per xy edge, voxel edge): N = 60 / 100 / 200, with spacings
# that are exactly representable (0.5, 0.25) and that are not (1/3, 0.3).
_YY8_GRIDS = [(60, 1.0 / 3.0), (100, 0.5), (100, 0.3), (200, 0.25)]


@pytest.mark.parametrize("n_xy,h", _YY8_GRIDS)
def test_yy8_exact_plane_normal_error_vanishes(n_xy, h):
    """On an exactly planar (1,2,0) boundary the mean normal error was a
    persistent ~15 deg (max ~19 deg), independent of the resolution."""
    tess = _plane_tess(n_xy, h)
    mean_deg, max_deg = _normal_errors_deg(tess, _M120)
    assert mean_deg < 0.05, (n_xy, h, mean_deg)
    assert max_deg < 0.25, (n_xy, h, max_deg)


def test_yy8_normals_do_not_depend_on_the_length_unit():
    """The same label field in a box scaled by a non-dyadic factor must give
    the same directions: uniformly rescaling space cannot rotate a normal.
    (The old stencil points sat exactly on voxel faces, so the nearest-voxel
    floor flipped with the rounding of L/N and picked voxels 2 or 3 cells
    apart.)"""
    labels, box = _plane_labels(100, 0.5)
    t_a = VoxelTessellation(labels, box, PER)
    t_b = VoxelTessellation(labels, box * 0.6, PER)      # h = 0.3, not dyadic
    _, n_a, w_a = t_a.voxel_grid.gb_normals(PER)[(0, 1)]
    _, n_b, w_b = t_b.voxel_grid.gb_normals(PER)[(0, 1)]
    assert n_a.shape == n_b.shape
    cos = np.clip(np.sum(n_a * n_b, axis=1), -1.0, 1.0)
    assert np.degrees(np.arccos(cos)).max() < 1e-6


def test_yy8_unit_normals_oriented_from_i_to_j():
    """Convention preserved: unit normals pointing from grain i to grain j
    (here +(1,2,0)/sqrt5 on the x + 2y = const sheet that leaves grain 0)."""
    tess = _plane_tess(60, 0.5)
    pts, normals, areas = tess.voxel_grid.gb_normals(PER)[(0, 1)]
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
    ref = np.array(_M120, dtype=np.float64) / np.sqrt(5.0)
    sign = np.sign(normals @ ref)
    # the two antiparallel sheets (0 -> 1 along +ref, 0 -> 1 along -ref)
    assert set(np.unique(sign)) == {-1.0, 1.0}
    assert abs(float(np.sum(areas[sign > 0]) - np.sum(areas[sign < 0]))) \
        < 0.02 * float(np.sum(areas))


def _slab_plane_labels(n: int, h: float, normal, free=(True, True, False)):
    """Single planar sheet through the box center (free x/y faces)."""
    xs = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    c = n * h / 2.0 + 0.00137
    nrm = np.asarray(normal, dtype=np.float64)
    nrm = nrm / np.linalg.norm(nrm)
    d = (X - c) * nrm[0] + (Y - c) * nrm[1] + (Z - c) * nrm[2]
    return (d > 0.0).astype(np.int32), np.array([n * h] * 3), nrm


def test_yy8_single_sheet_normal_spread_is_small():
    """The reported symptom behind boundaries.csv: a perfectly planar sheet
    had an 'inflated' normal spread of 15 deg.  This sheet ends on two free
    walls, where the field is extended by its edge value, so faces within
    the kernel support of a wall are less accurate (measured: 2.4 deg spread
    and 0.9 deg mean-normal error on this 40^3 slab, shrinking as 1/N)."""
    n = 40
    labels, box, nrm = _slab_plane_labels(n, 0.5, _M120)
    per = [False, False, True]
    tess = VoxelTessellation(labels, box, per)
    _, normals, areas = tess.voxel_grid.gb_normals(per)[(0, 1)]
    n_hat, spread = _mean_normal_and_spread(normals, areas)
    assert spread < 4.0, spread
    assert np.degrees(np.arccos(np.clip(n_hat @ nrm, -1, 1))) < 1.5


def _boundary_report(labels, box, per, q_j):
    from grainsmith.crystal.cell import cell_matrix
    from grainsmith.crystal.pointgroup import proper_rotation_quaternions
    from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops

    A = cell_matrix(3.615, 3.615, 3.615, 90.0, 90.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(221))
    sym = proper_rotation_quaternions(A, rots)
    tess = VoxelTessellation(labels, box, per)
    quats = np.array([[1.0, 0.0, 0.0, 0.0], q_j])
    reps = analyze_boundaries(tess, quats, sym, A, box, per)
    assert len(reps) == 1
    return reps[0]


def test_yy8_twist_and_tilt_character_survives_the_normal_estimate():
    """A misorientation axis 13 deg from the plane normal is a twist
    (psi < 15 deg), one 77 deg from it a tilt (psi > 75 deg).  The old normal
    estimate of this z-invariant (1,2,0) sheet is rotated by -2.6 deg about z
    (measured), which moved both axes across a class limit ('mixed'); the
    axes below are placed on the side that the old error pushes outward."""
    from grainsmith.orientation.quaternion import axis_angle_to_quat

    n = 40
    labels, box, nrm = _slab_plane_labels(n, 0.5, _M120)
    per = [False, False, True]
    theta_n = np.degrees(np.arctan2(nrm[1], nrm[0]))
    for offset_deg, expect in ((+13.0, "twist"), (-77.0, "tilt"),
                               (-13.0, "twist"), (+77.0, "tilt")):
        th = np.radians(theta_n + offset_deg)
        axis = np.array([np.cos(th), np.sin(th), 0.0])
        rep = _boundary_report(labels, box, per, axis_angle_to_quat(axis, 20.0))
        assert rep.character == expect, (offset_deg, rep.character_angle_deg)
        assert abs(rep.character_angle_deg - abs(offset_deg)) < 1.5
        assert rep.normal_spread_deg < 4.0


# --- analytic-margin tessellations keep the central-difference path -------


def _reference_central_difference(tess, h_vec, i, j, pts):
    """Verbatim copy of the pre-change per-pair kernel (central difference
    of phi = margin_i - margin_j, step h_vec per axis)."""
    grad = np.empty((len(pts), 3), dtype=np.float64)
    for ax in range(3):
        step = np.zeros(3)
        step[ax] = h_vec[ax]
        phi_p = tess.margin(pts + step, i) - tess.margin(pts + step, j)
        phi_m = tess.margin(pts - step, i) - tess.margin(pts - step, j)
        grad[:, ax] = (phi_p - phi_m) / (2.0 * h_vec[ax])
    norm = np.linalg.norm(grad, axis=1)
    ok = norm > 1e-30
    normals = np.zeros_like(grad)
    normals[ok] = -grad[ok] / norm[ok, None]
    return normals, ok


def _analytic_tessellations():
    from grainsmith.tessellation.weighted import WeightedTessellation

    L = np.array([24.0, 24.0, 24.0])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(7)))
    seeds = rng.random((6, 3)) * L
    flat = FlatTessellation(seeds, L, PER)
    weighted = WeightedTessellation(
        seeds, L, PER, weights=np.array([0.0, 0.4, -0.3, 0.2, 0.1, -0.2]),
        connectivity_check=False)
    return L, {"flat": flat, "weighted": weighted}


@pytest.mark.parametrize("backend", ["flat", "weighted"])
def test_yy8_analytic_margin_normals_are_bit_identical(backend):
    """VoxelGrid.gb_normals / _gb_pair_normals is shared with every
    analytic-margin backend: for them the output must equal the old
    central-difference kernel bit for bit."""
    L, tessellations = _analytic_tessellations()
    tess = tessellations[backend]
    vg = build_voxel_grid(tess, L, grid_size=24)
    faces = vg.gb_face_samples(PER)
    assert faces
    got = vg.gb_normals(PER)
    for (i, j), (pts, _areas) in faces.items():
        want_n, want_ok = _reference_central_difference(tess, vg.h_vec, i, j, pts)
        np.testing.assert_array_equal(got[(i, j)][1], want_n[want_ok])
        np.testing.assert_array_equal(got[(i, j)][0], pts[want_ok])
        n2, ok2 = _gb_pair_normals(tess, vg.h_vec, i, j, pts)
        assert n2.tobytes() == want_n.tobytes()
        assert ok2.tobytes() == want_ok.tobytes()


def test_yy8_voxel_grid_with_foreign_spacing_uses_central_differences():
    """A VoxelGrid built on a different lattice than the label field (an
    explicit analysis grid) cannot use the label-lattice estimator; it keeps
    the generic path and still returns unit normals."""
    labels, box = _plane_labels(40, 0.5)
    tess = VoxelTessellation(labels, box, PER)
    vg = build_voxel_grid(tess, box, grid_size=20)
    got = vg.gb_normals(PER)[(0, 1)]
    pts, areas = vg.gb_face_samples(PER)[(0, 1)]
    want_n, want_ok = _reference_central_difference(tess, vg.h_vec, 0, 1, pts)
    np.testing.assert_array_equal(got[1], want_n[want_ok])


# --- realistic polycrystal: voxelised Voronoi vs the exact bisector normals


def _voronoi_case(n_grains=8, L=32.0, n=40, seed=3):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
    seeds = rng.random((n_grains, 3)) * L
    box = np.array([L, L, L])
    flat = FlatTessellation(seeds, box, PER)
    labels = build_voxel_grid(flat, box, grid_size=n).labels
    return seeds, box, labels


def _exact_bisector_normals(seeds, box, pts, i, j):
    """Unit normal i -> j of the Voronoi bisector at each boundary point
    (nearest periodic images of both seeds)."""
    def image(s):
        d = pts - s
        d = d - box * np.round(d / box)
        return pts - d
    v = image(seeds[j]) - image(seeds[i])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_yy8_voxelised_voronoi_polycrystal_normals():
    """Imported label field of a Voronoi polycrystal (planar facets of
    arbitrary orientation, triple lines): the exact bisector normals are
    known.  The old estimator was off by ~16 deg on average; the smoothed
    indicator gradient stays within a few degrees (the remainder is the
    staircase of high-index facets and the triple-line neighbourhoods)."""
    seeds, box, labels = _voronoi_case()
    tess = VoxelTessellation(labels, box, PER)
    angs, weights = [], []
    for (i, j), (pts, normals, areas) in tess.voxel_grid.gb_normals(PER).items():
        ex = _exact_bisector_normals(seeds, box, pts, i, j)
        cosang = np.clip(np.sum(normals * ex, axis=1), -1.0, 1.0)
        angs.append(np.degrees(np.arccos(cosang)))
        weights.append(areas)
    ang = np.concatenate(angs)
    w = np.concatenate(weights)
    assert float(np.sum(w * ang) / np.sum(w)) < 7.0
    assert float(np.percentile(ang, 90)) < 18.0


def test_yy8_analyze_boundaries_jobs_invariant_for_imported_field():
    """The process-parallel boundary driver pickles the VoxelTessellation and
    calls the same per-pair kernel: reports are identical for any jobs."""
    from grainsmith.crystal.cell import cell_matrix
    from grainsmith.crystal.pointgroup import proper_rotation_quaternions
    from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops
    from grainsmith.orientation.quaternion import axis_angle_to_quat

    seeds, box, labels = _voronoi_case(n_grains=5, L=24.0, n=24, seed=11)
    tess = VoxelTessellation(labels, box, PER)
    A = cell_matrix(3.615, 3.615, 3.615, 90.0, 90.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(221))
    sym = proper_rotation_quaternions(A, rots)
    quats = np.array([axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), 7.0 * k)
                      for k in range(tess.n_grains)])
    r1 = analyze_boundaries(tess, quats, sym, A, box, PER, jobs=1)
    r2 = analyze_boundaries(tess, quats, sym, A, box, PER, jobs=2)
    assert [(r.grain_i, r.grain_j) for r in r1] == [(r.grain_i, r.grain_j)
                                                    for r in r2]
    for a, b in zip(r1, r2, strict=True):
        assert np.asarray(a.mean_normal).tobytes() \
            == np.asarray(b.mean_normal).tobytes()
        assert a.normal_spread_deg == b.normal_spread_deg
        assert a.character == b.character


# ---------------------------------------------------------------------------
# K3 / YO-2: staircase area weight in the curvature integrals
# ---------------------------------------------------------------------------


class _SphereGrainTess:
    """Minimal tessellation-like object: grain 0 = ball of radius R, grain 1
    = complement; the margin is the exact signed distance to the sphere."""

    memory_limit_bytes = MEMORY_HARD_LIMIT_BYTES
    n_grains = 2

    def __init__(self, R, L):
        self.R = R
        self.center = np.full(3, L / 2.0)

    def _r(self, X):
        return np.linalg.norm(np.asarray(X, dtype=np.float64) - self.center,
                              axis=1)

    def margin(self, X, i):
        r = self._r(X)
        return (self.R - r) if i == 0 else (r - self.R)

    def grain_of(self, X):
        return np.where(self._r(X) < self.R, 0, 1).astype(np.int32)

    def adjacency(self):
        return [(0, 1)]


class _TiltedPlaneTess:
    """Grain 0 below the plane n.(x - x0) = 0 (normal n), grain 1 above."""

    memory_limit_bytes = MEMORY_HARD_LIMIT_BYTES
    n_grains = 2

    def __init__(self, normal, x0):
        n = np.asarray(normal, dtype=np.float64)
        self.n = n / np.linalg.norm(n)
        self.x0 = np.asarray(x0, dtype=np.float64)

    def _s(self, X):
        return (np.asarray(X, dtype=np.float64) - self.x0) @ self.n

    def margin(self, X, i):
        s = self._s(X)
        return -s if i == 0 else s

    def grain_of(self, X):
        return np.where(self._s(X) < 0.0, 0, 1).astype(np.int32)

    def adjacency(self):
        return [(0, 1)]


def _weights_of(pc):
    """Integration weight of a PairCurvature (areas unless it carries its
    own surface weights)."""
    w = getattr(pc, "weights", None)
    return pc.areas if w is None else w


_SPHERE_R, _SPHERE_L, _SPHERE_N = 20.0, 60.0, 64
# Measured: the corrected total is 1.0012 x 4 pi at N = 64 and 1.0010 at
# N = 128; the uncorrected staircase total is 1.503 / 1.501.
_K3_TOL = 0.02


def _sphere_result():
    tess = _SphereGrainTess(_SPHERE_R, _SPHERE_L)
    box = np.array([_SPHERE_L] * 3)
    vg = build_voxel_grid(tess, box, grid_size=_SPHERE_N)
    return analyze_curvature(tess, box, PER, vg=vg), vg


def test_k3_closed_sphere_gauss_bonnet_integral_is_4pi():
    """Analytic sphere (zero stencil error): sum K dA over the whole closed
    surface must be 4 pi.  With the staircase weight it converged to
    6 pi (+50 %)."""
    res, _ = _sphere_result()
    assert res.n_dropped == 0
    totals = per_grain_gauss_bonnet(res, 2)
    np.testing.assert_allclose(totals / (4.0 * np.pi), [1.0, 1.0],
                               atol=_K3_TOL)


def test_k3_sphere_weights_sum_to_the_true_area():
    res, _ = _sphere_result()
    pc = res.pairs[(0, 1)]
    a_true = 4.0 * np.pi * _SPHERE_R**2
    assert abs(float(_weights_of(pc).sum()) / a_true - 1.0) < _K3_TOL
    # the staircase face area itself is NOT the surface area (+50 %)
    assert 1.4 < float(pc.areas.sum()) / a_true < 1.6


def test_k3_tilted_plane_weights_equal_the_true_area():
    """A planar boundary through a non-periodic box: total weight = true
    area L^2 / n_z, within O(h) (the voxel-face area over-counts it by
    ||n||_1 = 1.27 here)."""
    L = 40.0
    nrm = np.array([0.2, 0.1, np.sqrt(1.0 - 0.05)])
    tess = _TiltedPlaneTess(nrm, [L / 2, L / 2, L / 2 + 0.0173])
    box = np.array([L, L, L])
    per = [False, False, False]
    vg = build_voxel_grid(tess, box, grid_size=48)
    res = analyze_curvature(tess, box, per, vg=vg)
    pc = res.pairs[(0, 1)]
    a_true = L * L / nrm[2]
    w_tot = float(_weights_of(pc).sum())
    assert abs(w_tot / a_true - 1.0) < 0.02, (w_tot, a_true)
    assert float(pc.areas.sum()) / a_true > 1.2          # staircase over-count
    # a plane carries no curvature
    np.testing.assert_allclose(pc.H, 0.0, atol=1e-9)
    np.testing.assert_allclose(pc.K, 0.0, atol=1e-9)


def test_k3_weights_feed_boundary_means_and_global_rows():
    """attach_curvature, global_curvature_rows and per_grain_gauss_bonnet
    all use the surface weights; PairCurvature.areas stays the raw voxel-face
    area (it is what gb_curvature.csv writes)."""
    from grainsmith.analysis.boundaries import BoundaryReport

    rep = BoundaryReport(
        grain_i=0, grain_j=1, seed_distance_A=1.0, misorientation_deg=10.0,
        axis_u=1, axis_v=0, axis_w=0, axis_dev_deg=0.0, area_A2=1.0,
        mean_normal_x=1.0, mean_normal_y=0.0, mean_normal_z=0.0,
        normal_spread_deg=0.0, plane_i_hkl="(100)", plane_i_dev_deg=0.0,
        plane_j_hkl="(100)", plane_j_dev_deg=0.0, character="twist",
        character_angle_deg=0.0, csl_sigma="", n_overlap_deleted=0)
    pc = PairCurvature(
        points=np.zeros((2, 3)),
        areas=np.array([1.0, 3.0]),
        H=np.array([0.1, -0.1]),
        K=np.array([0.01, 0.03]),
        weights=np.array([2.0, 2.0]))
    res = CurvatureResult(pairs={(0, 1): pc}, n_raw=2, n_dropped=0)
    attach_curvature([rep], res)
    assert abs(rep.H_mean_invA - 0.0) < 1e-15            # weights 2:2, not 1:3
    assert abs(rep.K_mean_invA2 - 0.02) < 1e-15
    totals = per_grain_gauss_bonnet(res, 2)
    np.testing.assert_allclose(totals, [0.08, 0.08], atol=1e-15)
    rows = dict((k, v) for (_, k, v) in global_curvature_rows(res))
    assert abs(rows["K_mean_invA2"] - 0.02) < 1e-15


def test_k3_weights_default_to_areas():
    """A PairCurvature without surface weights keeps the pre-change reading
    (areas are the weights): hand-built results behave as before."""
    pc = PairCurvature(points=np.zeros((2, 3)), areas=np.array([1.0, 3.0]),
                       H=np.array([0.1, -0.1]), K=np.array([0.01, 0.01]))
    assert pc.weights is None
    res = CurvatureResult(pairs={(0, 1): pc}, n_raw=2, n_dropped=0)
    totals = per_grain_gauss_bonnet(res, 2)
    np.testing.assert_allclose(totals, [0.04, 0.04], atol=1e-15)


def test_k3_flat_path_is_exact_and_unweighted():
    L = np.array([20.0, 20.0, 20.0])
    seeds = np.array([[5.0, 10.0, 10.0], [15.0, 10.0, 10.0]])
    tess = FlatTessellation(seeds, L, PER)
    res = analyze_curvature(tess, L, PER, vg=None)
    for pc in res.pairs.values():
        assert pc.weights is None                  # exact polygon areas
        assert not np.any(pc.H) and not np.any(pc.K)
    np.testing.assert_array_equal(per_grain_gauss_bonnet(res, 2), [0.0, 0.0])


def test_k3_raw_face_area_is_kept_beside_the_surface_weight():
    """PairCurvature.areas stays the raw voxel-face area per sample (h^2 on a
    cubic grid); the surface weight area/‖n̂‖₁ lies in [area/√3, area]."""
    res, vg = _sphere_result()
    pc = res.pairs[(0, 1)]
    np.testing.assert_allclose(pc.areas, vg.h_vec[0] ** 2, rtol=1e-12)
    w = _weights_of(pc)
    assert w is not pc.areas
    assert np.all(w <= pc.areas + 1e-12) and np.all(w >= pc.areas / np.sqrt(3.0) - 1e-12)


def test_k3_jobs_invariance_of_surface_weights():
    """The weights are a pure function of the same stencil values the
    kernel already computes: jobs=1 and jobs=2 agree to the byte."""
    class _Shell(_SphereGrainTess):
        n_grains = 3

        def margin(self, X, i):
            r = self._r(X)
            if i == 0:
                return 8.0 - r
            if i == 1:
                return np.minimum(r - 8.0, 15.0 - r)
            return r - 15.0

        def grain_of(self, X):
            r = self._r(X)
            return np.where(r < 8.0, 0, np.where(r < 15.0, 1, 2)).astype(
                np.int32)

        def adjacency(self):
            return [(0, 1), (1, 2)]

    tess = _Shell(8.0, 40.0)
    box = np.array([40.0] * 3)
    vg = build_voxel_grid(tess, box, grid_size=32)
    a = analyze_curvature(tess, box, PER, vg=vg, jobs=1)
    b = analyze_curvature(tess, box, PER, vg=vg, jobs=2)
    for key in a.pairs:
        wa, wb = _weights_of(a.pairs[key]), _weights_of(b.pairs[key])
        assert wa.tobytes() == wb.tobytes()
        assert a.pairs[key].areas.tobytes() == b.pairs[key].areas.tobytes()


# ---------------------------------------------------------------------------
# YO-3: label-order independence of the global signed mean curvature
# ---------------------------------------------------------------------------


class _InclusionsTess:
    """Matrix + a small and a medium spherical grain.  ``labels`` maps the
    roles ('matrix', 'small', 'medium') to grain ids, so the SAME geometry
    can be numbered in any order."""

    memory_limit_bytes = MEMORY_HARD_LIMIT_BYTES
    n_grains = 3
    _R_SMALL, _R_MEDIUM = 5.0, 8.0

    def __init__(self, labels, L=40.0):
        self.labels = dict(labels)
        self.c_small = np.array([0.30, 0.50, 0.50]) * L
        self.c_medium = np.array([0.70, 0.55, 0.50]) * L
        self.role_of = {v: k for k, v in self.labels.items()}

    def _d(self, X):
        X = np.asarray(X, dtype=np.float64)
        ds = np.linalg.norm(X - self.c_small, axis=1) - self._R_SMALL
        dm = np.linalg.norm(X - self.c_medium, axis=1) - self._R_MEDIUM
        return ds, dm

    def margin(self, X, i):
        ds, dm = self._d(X)
        role = self.role_of[i]
        if role == "small":
            return -ds
        if role == "medium":
            return -dm
        return np.minimum(ds, dm)

    def grain_of(self, X):
        ds, dm = self._d(X)
        out = np.full(len(ds), self.labels["matrix"], dtype=np.int32)
        out[ds < 0.0] = self.labels["small"]
        out[dm < 0.0] = self.labels["medium"]
        return out

    def adjacency(self):
        a, b = self.labels["matrix"], self.labels["small"]
        c = self.labels["medium"]
        return sorted([(min(a, b), max(a, b)), (min(a, c), max(a, c))])


_NUMBERINGS = {
    "matrix_first": {"matrix": 0, "small": 1, "medium": 2},
    "matrix_last": {"small": 0, "medium": 1, "matrix": 2},
    "matrix_middle": {"medium": 0, "matrix": 1, "small": 2},
}


def _inclusion_rows(numbering):
    tess = _InclusionsTess(_NUMBERINGS[numbering])
    box = np.array([40.0] * 3)
    vg = build_voxel_grid(tess, box, grid_size=40)
    res = analyze_curvature(tess, box, PER, vg=vg)
    return dict((k, v) for (_, k, v) in global_curvature_rows(res)), res


def test_yo3_global_mean_curvature_does_not_depend_on_numbering():
    rows = {name: _inclusion_rows(name)[0] for name in _NUMBERINGS}
    ref = rows["matrix_first"]
    for name, got in rows.items():
        # label-independent summaries stay put
        np.testing.assert_allclose(got["H_abs_mean_invA"],
                                   ref["H_abs_mean_invA"], rtol=1e-9)
        np.testing.assert_allclose(got["K_mean_invA2"], ref["K_mean_invA2"],
                                   rtol=1e-9)
        assert got["n_samples"] == ref["n_samples"]
        # ... and so does the signed mean
        np.testing.assert_allclose(got["H_mean_invA"], ref["H_mean_invA"],
                                   rtol=1e-9, err_msg=name)


def test_yo3_small_convex_grains_give_positive_global_mean_curvature():
    """Orientation rule: the normal points out of the SMALLER grain of each
    pair, so convex inclusions read positive whatever the numbering."""
    for name in _NUMBERINGS:
        rows, _ = _inclusion_rows(name)
        assert rows["H_mean_invA"] > 0.0, name
        # two spheres, R = 5 and 8: <H> is 1/R weighted by area -> between
        assert 1.0 / 8.0 * 0.9 < rows["H_mean_invA"] < 1.0 / 5.0 * 1.1
        # for a convex ball in a matrix |H| == H
        np.testing.assert_allclose(rows["H_mean_invA"],
                                   rows["H_abs_mean_invA"], rtol=1e-6)


def test_yo3_per_pair_h_keeps_the_i_lt_j_convention():
    """boundaries.csv / reports keep the documented i < j sign: H > 0 when
    the LOWER-numbered grain is locally convex."""
    from grainsmith.analysis.boundaries import BoundaryReport

    for name in ("matrix_first", "matrix_last"):
        _, res = _inclusion_rows(name)
        reports = [BoundaryReport(
            grain_i=i, grain_j=j, seed_distance_A=1.0, misorientation_deg=1.0,
            axis_u=0, axis_v=0, axis_w=0, axis_dev_deg=0.0, area_A2=1.0,
            mean_normal_x=0.0, mean_normal_y=0.0, mean_normal_z=1.0,
            normal_spread_deg=0.0, plane_i_hkl="", plane_i_dev_deg=0.0,
            plane_j_hkl="", plane_j_dev_deg=0.0, character="",
            character_angle_deg=0.0, csl_sigma="", n_overlap_deleted=0)
            for (i, j) in res.pairs]
        attach_curvature(reports, res)
        for r in reports:
            lower_is_matrix = (r.grain_i == _NUMBERINGS[name]["matrix"])
            assert (r.H_mean_invA < 0.0) == lower_is_matrix, (name, r.grain_i,
                                                               r.grain_j)


def test_yo3_tied_volumes_use_a_label_free_rule():
    """Exactly equal volumes leave the smaller-grain rule undecided; the
    tie is resolved by the pair's own mean (non-negative orientation), which
    does not look at the labels either."""
    for sign in (+1.0, -1.0):
        pc = PairCurvature(points=np.zeros((2, 3)),
                           areas=np.array([1.0, 1.0]),
                           H=sign * np.array([0.1, 0.3]),
                           K=np.array([0.0, 0.0]))
        res = CurvatureResult(pairs={(0, 1): pc}, n_raw=2, n_dropped=0,
                              grain_volumes=np.array([5.0, 5.0]))
        rows = dict((k, v) for (_, k, v) in global_curvature_rows(res))
        np.testing.assert_allclose(rows["H_mean_invA"], 0.2, atol=1e-15)


def test_yo3_orientation_flips_with_volume_order():
    pc = PairCurvature(points=np.zeros((1, 3)), areas=np.array([2.0]),
                       H=np.array([0.5]), K=np.array([0.0]))
    small_first = CurvatureResult(pairs={(0, 1): pc}, n_raw=1, n_dropped=0,
                                  grain_volumes=np.array([3.0, 9.0]))
    small_last = CurvatureResult(pairs={(0, 1): pc}, n_raw=1, n_dropped=0,
                                 grain_volumes=np.array([9.0, 3.0]))
    h_a = dict((k, v) for (_, k, v) in global_curvature_rows(small_first))
    h_b = dict((k, v) for (_, k, v) in global_curvature_rows(small_last))
    assert h_a["H_mean_invA"] == 0.5
    assert h_b["H_mean_invA"] == -0.5


def test_yo3_without_volumes_the_i_lt_j_convention_is_kept():
    """A result that carries no grain volumes (hand-built) keeps the old
    i < j reading, so existing consumers are unaffected."""
    pc = PairCurvature(points=np.zeros((1, 3)), areas=np.array([2.0]),
                       H=np.array([0.5]), K=np.array([0.0]))
    res = CurvatureResult(pairs={(0, 1): pc}, n_raw=1, n_dropped=0)
    assert res.grain_volumes is None
    rows = dict((k, v) for (_, k, v) in global_curvature_rows(res))
    assert rows["H_mean_invA"] == 0.5


def test_yo3_flat_result_carries_exact_zeros():
    """Flat geometry: cells of different volume (so some pairs are flipped
    by the orientation rule) still give +0.0, never "-0.0", in summary.csv."""
    L = np.array([20.0, 20.0, 20.0])
    seeds = np.array([[3.0, 10.0, 10.0], [8.0, 10.0, 10.0],
                      [16.0, 10.0, 10.0]])
    tess = FlatTessellation(seeds, L, PER)
    res = analyze_curvature(tess, L, PER, vg=None)
    assert len(set(np.round(res.grain_volumes, 6))) == 3     # unequal cells
    rows = dict((k, v) for (_, k, v) in global_curvature_rows(res))
    assert rows["H_mean_invA"] == 0.0 and not np.signbit(rows["H_mean_invA"])
    assert rows["K_mean_invA2"] == 0.0 and rows["H_abs_mean_invA"] == 0.0


# ---------------------------------------------------------------------------
# YD-4 (voxel parts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("periodic", [
    [True, True, True], [True, True, False], [True, False, False],
    [False, False, False],
])
def test_yd4_single_grain_margin_matches_the_single_crystal_backend(periodic):
    """A 1-grain label field has no label boundary, so the EDT margin was
    meaningless; it must read like the dedicated single-grain backend:
    distance to the periodic self-image seam at the box faces (finite
    stand-in when no axis is periodic)."""
    L = np.array([20.0, 14.0, 12.0])
    tess = VoxelTessellation(np.zeros((16, 12, 10), dtype=np.int32), L,
                             periodic)
    ref = SingleCrystalTessellation(L, periodic)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(2)))
    X = rng.random((200, 3)) * L
    np.testing.assert_allclose(tess.margin(X, 0), ref.margin(X, 0),
                               rtol=0, atol=1e-9)


def test_yd4_single_grain_margin_is_positive_inside_and_bounded():
    L = np.array([20.0, 20.0, 20.0])
    tess = VoxelTessellation(np.zeros((10, 10, 10), dtype=np.int32), L, PER)
    X = np.array([[10.0, 10.0, 10.0], [0.5, 10.0, 10.0], [19.5, 3.0, 4.0]])
    m = tess.margin(X, 0)
    np.testing.assert_allclose(m, [10.0, 0.5, 0.5], atol=1e-9)


def test_yd4_multi_grain_margin_unchanged():
    """Only the degenerate 1-grain case changed: signed EDT margins of a
    bicrystal are as before (centers of a 20^3 grid, h = 1)."""
    labels = np.zeros((20, 20, 20), dtype=np.int32)
    labels[10:] = 1
    tess = VoxelTessellation(labels, np.array([20.0] * 3), PER)
    X = np.array([[5.0, 5.0, 5.0], [15.0, 5.0, 5.0]])
    np.testing.assert_allclose(tess.margin(X, 0), [5.0, -5.0], atol=1e-9)
    np.testing.assert_allclose(tess.margin(X, 1), [-5.0, 5.0], atol=1e-9)


@pytest.mark.parametrize("relabel", [True, False])
def test_yd4_negative_labels_are_rejected_by_the_loader(tmp_path, relabel):
    labels = np.zeros((6, 6, 6), dtype=np.int32)
    labels[3:] = 1
    labels[0, 0, 0] = -7
    path = tmp_path / "neg_labels.npy"
    np.save(path, labels)
    with pytest.raises(ConfigError) as exc:
        load_label_field(path, relabel=relabel)
    msg = str(exc.value)
    assert "neg_labels.npy" in msg and "-7" in msg and "negative" in msg


def test_yd4_negative_feature_ids_never_index_the_euler_rows(tmp_path):
    """DREAM.3D path: the per-feature Euler rows are indexed by the original
    ids; a negative id used to pick rows from the END of the array."""
    h5py = pytest.importorskip("h5py")
    internal = np.ones((4, 3, 2), dtype=np.int32)
    internal[2:] = 2
    internal[0, 0, 0] = -1
    d3d = internal.transpose(2, 1, 0)[..., None]
    eulers = np.zeros((3, 3))
    eulers[1] = [0.1, 0.2, 0.3]
    eulers[2] = [1.0, 0.5, 0.25]
    path = tmp_path / "negative.dream3d"
    with h5py.File(path, "w") as fh:
        fh.create_dataset("DC/CellData/FeatureIds", data=d3d)
        fh.create_dataset("DC/Grain Data/AvgEulerAngles", data=eulers)
    with pytest.raises(ConfigError) as exc:
        load_label_field(path, dataset="DC/CellData/FeatureIds", relabel=True,
                         euler_dataset="DC/Grain Data/AvgEulerAngles")
    assert "negative.dream3d" in str(exc.value) and "-1" in str(exc.value)


def test_yd4_non_negative_labels_still_load(tmp_path):
    labels = np.zeros((4, 4, 4), dtype=np.uint8)
    labels[2:] = 5
    path = tmp_path / "ok.npy"
    np.save(path, labels)
    out, relabel_map, _ = load_label_field(path, relabel=True)
    assert relabel_map == {0: 0, 5: 1}
    assert out.min() == 0 and out.max() == 1


def test_k3_gb_curvature_csv_writes_the_surface_weight(tmp_path):
    """gb_curvature.csv area_A2 is the integration weight (not the raw face
    area), so Σ K·area_A2 over a grain's rows reproduces its G21 value."""
    import csv

    from grainsmith.io.reports import write_gb_curvature_csv

    res, _vg = _sphere_result()
    path = tmp_path / "gb_curvature.csv"
    write_gb_curvature_csv(res, path)
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    pc = res.pairs[(0, 1)]
    written = np.array([float(r["area_A2"]) for r in rows])
    np.testing.assert_allclose(written, pc.integration_weights, rtol=1e-12)
    assert not np.allclose(written, pc.areas)
    k = np.array([float(r["K_invA2"]) for r in rows])
    total = per_grain_gauss_bonnet(res, 2)
    assert float(np.sum(k * written)) == pytest.approx(total[0], rel=1e-9)
