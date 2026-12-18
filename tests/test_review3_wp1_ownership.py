"""WP-1 regression tests (review 3): perturbed / twin-sampled ownership frames and the atom fill.

Findings pinned here (third source review):

* K-1   ``PerturbedDistanceTessellation.grain_of`` / ``margin`` must be image-invariant: the
        field and the min-image distances live on the torus, so an unwrapped query point
        must give the same answer as its wrapped image (and never an uninitialised id).
* K-2   ``owns_c`` (twin-sampled construction) and ``fill_grain`` must use the parent's
        ``owns_home_frame`` when it exists, otherwise a G5-repaired voxel is claimed by every
        periodic image of the voxel.
* D-5   ``owns_home_frame`` on a free (non-periodic) axis indexes the voxel with ``clip``
        (as ``_apply_override_owns`` does), not ``divmod``.
* Y-4   ``margin`` honours the G5 repair table: its sign agrees with the repaired ownership.
* Y-2   ``TwinSampledTessellation.margin`` shifts into the TRD home frame.
* YY-5  ``fill_grain`` free-axis cut uses the single-crystal window tolerance.
* YK-2  explicit ``return_sorted=True`` (hardening, bit-identical).
"""
from __future__ import annotations

import numpy as np
import pytest

from grainsmith.constants import ETA_CLIP
from grainsmith.errors import TessellationError
from grainsmith.tessellation.perturbed import PerturbedDistanceTessellation, _eta_at
from tests.test_perturbed import _make, _rng

PER = [True, True, True]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _small_random_box(*, connectivity_check=False, periodic=None, n=8, L=30.0, amp=0.5,
                      msd=8.0, seed_geom=1, seed_field=5):
    """K-1 reproduction geometry: 30 A box, 8 random seeds, A=0.5, msd=8."""
    box = np.array([L, L, L])
    seeds = np.random.default_rng(seed_geom).random((n, 3)) * L
    t = PerturbedDistanceTessellation(
        seeds, box, list(periodic or PER), amplitude=amp, min_seed_distance=msd,
        rng=_rng(seed_field), grid_size=16, connectivity_check=connectivity_check,
        spectrum="gaussian", correlation_length=10.0)
    return t, box


def _brute_vals(tess, X):
    """(n_pts, n_grains) perturbed values d_pbc(x, s_j) - A*eta_j(x), dense brute force on the torus."""
    L, per = tess._L, tess._periodic
    Xw = np.array(X, dtype=np.float64, copy=True)
    for ax in range(3):
        if per[ax]:
            Xw[:, ax] = np.mod(Xw[:, ax], L[ax])
    d = Xw[:, None, :] - tess._seeds[None, :, :]
    for ax in range(3):
        if per[ax]:
            d[..., ax] -= np.round(d[..., ax] / L[ax]) * L[ax]
    dist = np.linalg.norm(d, axis=2)
    eta = np.stack([_eta_at(np.full(len(Xw), j, dtype=np.int64), Xw, tess._color_of_grain,
                            tess._fields, L, per, tess._grid_shape)
                    for j in range(tess._n)], axis=1)
    return dist - tess._amplitude * eta


# ---------------------------------------------------------------------------
# K-1: grain_of / margin are defined on the torus
# ---------------------------------------------------------------------------

_SHIFTS = [(1, 0, 0), (0, -1, 0), (1, 1, 1), (-2, -2, -2), (3, 0, -1), (-1, 2, 3), (2, -3, 1)]


@pytest.mark.parametrize("connectivity_check", [False, True])
def test_k1_grain_of_is_image_invariant(connectivity_check):
    """grain_of(X + k L) == grain_of(X) for every integer k, ids always in range, and the
    in-box answer equals a dense brute-force argmin (so the wrap does not change it)."""
    t, box = _small_random_box(connectivity_check=connectivity_check)
    X = np.random.default_rng(2).random((600, 3)) * box
    g0 = t.grain_of(X)
    assert ((g0 >= 0) & (g0 < t.n_grains)).all()
    if not connectivity_check:
        np.testing.assert_array_equal(g0, np.argmin(_brute_vals(t, X), axis=1))
    for k in _SHIFTS:
        g = t.grain_of(X + np.array(k) * box)
        assert ((g >= 0) & (g < t.n_grains)).all(), f"shift {k}: out-of-range grain ids"
        np.testing.assert_array_equal(g, g0, err_msg=f"shift {k}")


def test_k1_grain_of_image_invariant_g5_repaired_box():
    """Same property on a box whose G5 repair table is active (override looked up wrapped)."""
    t, seeds, box, *_ = _make(amplitude_frac=1.0, hurst=0.5, grid_size=20)
    assert t._override_labels is not None
    # the repair table is read at every point (600 random points alone never touch the single
    # repaired voxel of this fixture: they are 0/600 -- the test had no coverage of the lookup)
    X = np.vstack([np.random.default_rng(3).random((600, 3)) * box,
                   _touched_points(t, n_rand=20)])
    h = np.asarray(t._override_h)
    idx = np.clip(np.floor(X / h).astype(int), 0, np.array(t._override_shape) - 1)
    assert t._touched_mask[idx[:, 0], idx[:, 1], idx[:, 2]].sum() >= 20
    g0 = t.grain_of(X)
    for k in _SHIFTS:
        np.testing.assert_array_equal(t.grain_of(X + np.array(k) * box), g0, err_msg=f"shift {k}")


def test_k1_grain_of_image_invariant_mixed_periodicity():
    """Only the periodic axes are wrapped; a free axis keeps its coordinate."""
    per = [True, True, False]
    t, box = _small_random_box(periodic=per)
    X = np.random.default_rng(4).random((600, 3)) * box
    g0 = t.grain_of(X)
    assert ((g0 >= 0) & (g0 < t.n_grains)).all()
    np.testing.assert_array_equal(g0, np.argmin(_brute_vals(t, X), axis=1))
    for k in [(1, 0, 0), (0, -1, 0), (2, -3, 0), (-1, 1, 0)]:
        np.testing.assert_array_equal(t.grain_of(X + np.array(k) * box), g0, err_msg=f"shift {k}")


def test_k1_margin_is_image_invariant_and_matches_brute_force():
    t, box = _small_random_box()
    X = np.random.default_rng(6).random((400, 3)) * box
    vals = _brute_vals(t, X)
    for i in range(t.n_grains):
        m0 = t.margin(X, i)
        other = np.delete(vals, i, axis=1).min(axis=1)
        np.testing.assert_allclose(m0, (other - vals[:, i]) / 2.0, atol=1e-10, rtol=0)
        for k in _SHIFTS:
            np.testing.assert_allclose(t.margin(X + np.array(k) * box, i), m0, atol=1e-9, rtol=0,
                                       err_msg=f"grain {i} shift {k}")


def test_k1_unwrapped_inputs_do_not_mutate_the_caller_array():
    t, box = _small_random_box()
    X = np.random.default_rng(8).random((50, 3)) * box + 2.0 * box
    X_copy = X.copy()
    t.grain_of(X)
    t.margin(X, 0)
    np.testing.assert_array_equal(X, X_copy)


def test_k1_segment_argmin_refuses_rows_without_candidates():
    """A row with no candidate used to come back as uninitialised ``np.empty`` memory."""
    row = np.array([0, 0, 2])
    key = np.array([1.0, 0.5, 2.0])
    payload = np.array([7, 3, 9])
    with pytest.raises(TessellationError, match="no candidate"):
        PerturbedDistanceTessellation._segment_argmin(row, key, payload, 3)
    # complete rows are unaffected (stable first minimum per row)
    out = PerturbedDistanceTessellation._segment_argmin(
        np.array([0, 0, 1]), np.array([1.0, 0.5, 2.0]), np.array([7, 3, 9]), 2)
    np.testing.assert_array_equal(out, [3, 9])


# ---------------------------------------------------------------------------
# G5-repaired perturbed fixtures (the repair table is non-empty)
# ---------------------------------------------------------------------------

def _g5_parent():
    """6 grains, 80 A box, 8 voxels touched by G5 repair (same fixture family as
    tests/test_twins_sampled.py::_perturbed_twin_tessellation)."""
    parent, seeds, box, _msd, _amax = _make(n=6, L=80.0, amplitude_frac=1.0, hurst=0.5,
                                            grid_size=24, geom_seed=4, field_seed=104)
    assert parent._override_labels is not None and int(parent._touched_mask.sum()) > 0
    return parent, box


def _touched_points(parent, n_rand=2, seed=1):
    """Centres + random interior points of every repaired voxel (wrapped coordinates)."""
    h = np.asarray(parent._override_h)
    vox = np.argwhere(parent._touched_mask)
    rng = np.random.default_rng(seed)
    return np.vstack([(vox + 0.5) * h] + [(vox + rng.random(vox.shape)) * h for _ in range(n_rand)])


def _all_shifts(box):
    return [np.array(t) * box - box for t in np.ndindex(3, 3, 3)]


# ---------------------------------------------------------------------------
# K-2 / K4: construction (owns_c) and fill use the home-frame ownership
# ---------------------------------------------------------------------------

def test_k2_owns_c_gives_each_repaired_point_exactly_one_owning_image():
    from grainsmith.tessellation.twins.sampled import owns_c
    parent, box = _g5_parent()
    X = _touched_points(parent)
    cnt = np.zeros(len(X), int)
    for i in range(parent.n_grains):
        for s in _all_shifts(box):
            cnt += owns_c(parent, X + s, i)
    assert (cnt == 1).all(), f"owning-image count per point: min={cnt.min()} max={cnt.max()}"


def test_k2_owns_c_still_plain_owns_for_parents_without_home_frame():
    """Parents without ``owns_home_frame`` (flat, warp, weighted, ...) keep using ``owns``."""
    from grainsmith.tessellation.twins.sampled import owns_c

    class Stub:
        def owns(self, X, i):
            return X[:, 0] > i

    X = np.random.default_rng(0).random((20, 3)) * 3.0
    np.testing.assert_array_equal(owns_c(Stub(), X, 1), X[:, 0] > 1)


def test_k2_fill_grain_places_each_torus_point_once_inside_repaired_voxels():
    """With raw ``owns`` every periodic image of a repaired voxel is claimed, so the fill emitted
    the same wrapped lattice site several times (one per image inside the grain's lattice range)."""
    from grainsmith.atoms.fill import fill_grain
    parent, box = _g5_parent()
    a = 4.0
    A = a * np.eye(3)
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    h = np.asarray(parent._override_h)
    n_dup = 0
    n_in_repaired = 0
    for i in range(parent.n_grains):
        blk = fill_grain(i, parent, np.zeros((1, 3)), ["Cu"], [None], A, q_id, box, PER,
                         _rng(i))
        w = np.mod(blk.pos, box)
        keys = np.round(w, 5)
        _, counts = np.unique(keys, axis=0, return_counts=True)
        n_dup += int((counts - 1).sum())
        idx = np.clip(np.floor(w / h).astype(int), 0, np.array(parent._override_shape) - 1)
        n_in_repaired += int(parent._touched_mask[idx[:, 0], idx[:, 1], idx[:, 2]].sum())
    assert n_dup == 0, f"{n_dup} duplicated torus lattice sites"
    assert n_in_repaired > 0     # the repaired voxels are actually populated (test is not vacuous)


def test_k2_fill_grain_uses_owns_home_frame_when_the_tessellation_has_one():
    from grainsmith.atoms.fill import fill_grain
    from grainsmith.tessellation.flat import FlatTessellation

    class HomeFrame(FlatTessellation):
        """Flat Voronoi whose home-frame predicate additionally drops the x < 10 half."""
        def owns_home_frame(self, X, i):
            return self.owns(X, i) & (X[:, 0] >= 10.0)

    L = np.array([20.0, 20.0, 20.0])
    seeds = np.array([[10.0, 10.0, 10.0]])
    a = 4.0
    args = (np.zeros((1, 3)), ["Cu"], [None], a * np.eye(3), np.array([1.0, 0.0, 0.0, 0.0]),
            L, PER, _rng(0))
    plain = fill_grain(0, FlatTessellation(seeds, L, PER), *args)
    home = fill_grain(0, HomeFrame(seeds, L, PER), *args)
    assert len(plain) == 125                      # 5^3 sites (x = 2, 6, 10, 14, 18), one per torus point
    assert len(home) == 75                        # the 3 columns x = 10, 14, 18 survive the predicate
    assert (home.pos[:, 0] >= 10.0).all()
    keep = plain.pos[:, 0] >= 10.0
    np.testing.assert_array_equal(home.pos, plain.pos[keep])   # and nothing else changed
    # a predicate that rejects everything must be honoured (proves it is the one called)
    class Nothing(FlatTessellation):
        def owns_home_frame(self, X, i):
            return np.zeros(len(X), dtype=bool)
    assert len(fill_grain(0, Nothing(seeds, L, PER), *args)) == 0


# ---------------------------------------------------------------------------
# D-5: owns_home_frame on a free axis indexes the voxel with clip
# ---------------------------------------------------------------------------

def _slab_parent(*, n, geom_seed, field_seed):
    from tests.test_perturbed_kernel import _build_tess
    Lg = np.array([60.0, 60.0, 45.0])
    t, _seeds = _build_tess(Lg, [True, True, False], "self_affine", n, amplitude_frac=1.0,
                            hurst=0.5, geom_seed=geom_seed, field_seed=field_seed, grid_size=20)
    return t, Lg


def _images_owning(t, P, j, box):
    """How many of the (x, y) periodic images of the wall point P does owns_home_frame(., j) accept."""
    cnt = 0
    for kx in (-1, 0, 1):
        for ky in (-1, 0, 1):
            cnt += int(t.owns_home_frame(P + np.array([kx * box[0], ky * box[1], 0.0]), j)[0])
    return cnt


def test_d5_owns_home_frame_free_axis_top_wall_uses_the_top_voxel():
    """z == L_z on a free axis belongs to the TOP voxel (clip), not voxel 0 (divmod)."""
    t, box = _slab_parent(n=8, geom_seed=7, field_seed=104)
    nz = t._override_shape[2]
    top = [v for v in np.argwhere(t._touched_mask) if v[2] == nz - 1]
    assert top, "fixture lost its repaired top-layer voxel"
    v = top[0]
    j = int(t._override_labels[tuple(v)])
    h = np.asarray(t._override_h)
    P = np.array([[(v[0] + 0.5) * h[0], (v[1] + 0.5) * h[1], box[2]]])
    assert bool(t.owns(P, j)[0])                       # owns() already clips to the top voxel
    assert _images_owning(t, P, j, box) == 1           # exactly one owning periodic image
    P_in = P.copy()
    P_in[0, 2] = box[2] - 1e-6                         # same voxel, strictly inside
    assert _images_owning(t, P_in, j, box) == 1


def test_d5_owns_home_frame_free_axis_below_wall_uses_the_bottom_voxel():
    """z < 0 on a free axis clips to voxel 0 (as owns() does), it must not wrap to the top voxel."""
    t, box = _slab_parent(n=6, geom_seed=4, field_seed=104)
    bottom = [v for v in np.argwhere(t._touched_mask) if v[2] == 0]
    assert bottom, "fixture lost its repaired bottom-layer voxel"
    v = bottom[0]
    j = int(t._override_labels[tuple(v)])
    h = np.asarray(t._override_h)
    P = np.array([[(v[0] + 0.5) * h[0], (v[1] + 0.5) * h[1], -1e-9]])
    assert bool(t.owns(P, j)[0])
    assert _images_owning(t, P, j, box) == 1


# ---------------------------------------------------------------------------
# Y-4: margin honours the G5 repair table
# ---------------------------------------------------------------------------

def test_y4_margin_sign_agrees_with_repaired_ownership():
    """margin(x, i) >= 0 iff grain_of(x) == i, INCLUDING inside repaired voxels
    (the documented contract; grain_of/owns already read the repair table)."""
    parent, box = _g5_parent()
    X = np.vstack([_touched_points(parent, n_rand=6),
                   np.random.default_rng(11).random((1500, 3)) * box])
    g = parent.grain_of(X)
    bad = 0
    for i in range(parent.n_grains):
        m = parent.margin(X, i)
        assert np.isfinite(m).all()
        bad += int((m[g == i] < -1e-9).sum()) + int((m[g != i] > 1e-9).sum())
    assert bad == 0, f"{bad} (point, grain) pairs where margin's sign contradicts grain_of"


def _brute_own_gap(tess, X, i, reach=2):
    """(d2 - d1) over the periodic images of grain i's own seed (dense enumeration): the deficit to
    the grain's own second-nearest image (the field term is the same for every image of one grain)."""
    L, per = tess._L, tess._periodic
    steps = [np.arange(-reach, reach + 1) if per[ax] else np.zeros(1) for ax in range(3)]
    S = np.array(np.meshgrid(*steps, indexing="ij")).reshape(3, -1).T * L
    Xw = np.array(X, dtype=np.float64, copy=True)
    for ax in range(3):
        if per[ax]:
            Xw[:, ax] = np.mod(Xw[:, ax], L[ax])
    d = np.sort(np.linalg.norm(Xw[:, None, :] - (tess._seeds[i] + S)[None, :, :], axis=2), axis=1)
    return d[:, 1] - d[:, 0]


def test_y4_margin_outside_repaired_voxels_is_the_analytic_value():
    """Outside the repaired voxels the margin is the analytic value: half the deficit to the nearest
    competing replica, i.e. the nearest other grain or the grain's own other periodic image, which the
    fill cuts the grain against (YO-12(b): the own image was left out before)."""
    parent, box = _g5_parent()
    X = np.random.default_rng(12).random((1500, 3)) * box
    h = np.asarray(parent._override_h)
    shape = np.array(parent._override_shape)
    idx = np.clip(np.floor(X / h).astype(int), 0, shape - 1)
    free = ~parent._touched_mask[idx[:, 0], idx[:, 1], idx[:, 2]]
    assert free.sum() > 1000
    vals = _brute_vals(parent, X)
    for i in range(parent.n_grains):
        ref = np.minimum(np.delete(vals, i, axis=1).min(axis=1) - vals[:, i],
                         _brute_own_gap(parent, X, i)) / 2.0
        np.testing.assert_allclose(parent.margin(X, i)[free], ref[free], atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# YY-5: fill_grain free-axis cut is tolerance-consistent with SingleCrystalTessellation.owns
# ---------------------------------------------------------------------------

_FCC_FRAC = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])


def _fcc111_slab(a, n_layers_minus_1=6):
    """Commensurate FCC (111) slab: z free, thickness (n_layers-1)*d111, 8 atoms per layer
    (2x2 rectangular surface cells), x || [1-10], y || [11-2], z || [111]."""
    from grainsmith.atoms.fill import fill_grain
    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.single import SingleCrystalTessellation

    R = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0], [1.0, 1.0, 1.0]])
    R = R / np.linalg.norm(R, axis=1, keepdims=True)
    q = matrix_to_quat(R)      # rows = lab axes in crystal coords, i.e. v_lab = R v_crystal
    d111 = a / np.sqrt(3.0)
    L = np.array([a * np.sqrt(2.0), a * np.sqrt(6.0), n_layers_minus_1 * d111])
    periodic = [True, True, False]
    tess = SingleCrystalTessellation(L, periodic)
    blk = fill_grain(0, tess, _FCC_FRAC, ["Cu"] * 4, [None] * 4, a * np.eye(3), q, L, periodic,
                     _rng(0))
    return blk, L, periodic


# The fill keeps BOTH wall layers of a commensurate free-axis slab (the contract of
# SingleCrystalTessellation.owns, test_single_crystal.py::test_owns_free_axis_high_wall_owned) and clamps
# them onto the wall planes; gate G8 compares the volume-equivalent count N_eff = sum 2^(-k_i) with rho*V
# (decision K-6; tests/test_review3_wp4_gates.py::test_k6_*).
@pytest.mark.parametrize("a", [4.05, 4.08, 3.52, 3.615])
def test_yy5_commensurate_fcc111_slab_keeps_every_surface_layer(a):
    """Al / Au / Ni (+Cu): 7 layers x 8 atoms = 56.  The cut at z = 0 / z = L_z used exact
    comparisons, so a plane at -8.9e-16 (or L_z + 1e-15) was deleted although the tessellation
    window [-tol, 1+tol] owns it."""
    from grainsmith.constants import SINGLE_WINDOW_TOL
    blk, L, periodic = _fcc111_slab(a)
    assert len(blk) == 56, f"a={a}: {len(blk)} atoms != 56"
    z = blk.pos[:, 2]
    assert z.min() >= -SINGLE_WINDOW_TOL * L[2] and z.max() <= L[2] * (1.0 + SINGLE_WINDOW_TOL)
    # both wall layers present, 8 atoms each; no duplicated site on the torus
    layers = np.round(z / (a / np.sqrt(3.0))).astype(int)
    np.testing.assert_array_equal(np.bincount(layers), np.full(7, 8))
    w = np.round(np.where(periodic, np.mod(blk.pos, L), blk.pos), 6)
    assert len(np.unique(w, axis=0)) == len(blk)


def test_yy5_fill_cut_is_bit_identical_for_atoms_inside_the_box():
    """The free-axis cut (the tolerance window ``[-tol L, (1+tol) L]`` plus the clamp onto the wall,
    K-6) must not change a single atom strictly inside the box.  The reference is
    derived independently of ``fill_grain``: the lattice sites ``seed + a k`` filtered by the
    tessellation's ``owns`` and the exact ``0 <= z <= L``; the fill must return exactly these atoms,
    coordinates bit for bit (the old assertion -- z within [0, L], block non-empty -- was true by
    construction of the cut itself)."""
    from grainsmith.atoms.fill import fill_grain
    from grainsmith.tessellation.flat import FlatTessellation
    L = np.array([22.1, 22.1, 22.1])
    periodic = [True, True, False]
    tess = FlatTessellation(np.array([[11.0, 11.0, 11.0]]), L, periodic)
    a = 3.7
    blk = fill_grain(0, tess, np.zeros((1, 3)), ["Cu"], [None], a * np.eye(3),
                     np.array([1.0, 0.0, 0.0, 0.0]), L, periodic, _rng(0))
    ax = 11.0 + a * np.arange(-5, 6)
    sites = np.array(np.meshgrid(ax, ax, ax, indexing="ij")).reshape(3, -1).T
    ref = sites[tess.owns(sites, 0) & (sites[:, 2] >= 0.0) & (sites[:, 2] <= L[2])]
    assert 0 < len(ref) < len(sites)
    order = lambda P: P[np.lexsort(P.T[::-1])]                                   # noqa: E731
    np.testing.assert_allclose(order(blk.pos), order(ref), atol=1e-12, rtol=0)
    assert len(blk) == len(ref)


# ---------------------------------------------------------------------------
# Y-2: TwinSampledTessellation.margin lives in the TRD home frame
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def twin_tess():
    """Small perturbed-parent twin tessellation (23 pieces of 3 TRDs, built in ~2 s)."""
    pytest.importorskip("skimage")
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.twins.params import CroftonParams
    from grainsmith.tessellation.twins.sampled import build_sampled
    from tests.twins_common import params

    parent, _seeds, box, _msd, _amax = _make(n=3, L=50.0, amplitude_frac=0.6, hurst=0.5,
                                              grid_size=20, geom_seed=4, field_seed=104)
    R = Rotation.random(3, rng=np.random.default_rng(3)).as_matrix()
    q = np.array([matrix_to_quat(r) for r in R])
    res = build_sampled(parent, q, params(f3_target=0.3, crofton=CroftonParams(n_lines=2000)),
                        np.random.default_rng(5), box)
    return parent, res.tess, box


def _old_margin(tt, Y, i):
    """The pre-fix formula, evaluated as given (correct only for a home-frame point)."""
    m = tt._parent.margin(Y, int(tt._trd[i]))
    for nv, off, _strict in tt._hs[i]:
        m = np.minimum(m, off - Y @ nv)
    return m


def _home_image_points(tt, W, g, box):
    """The unwrapped image Y of each wrapped point W[k] that piece g[k] actually owns."""
    from grainsmith.tessellation.twins.sampled import SHIFTS
    Y = np.empty_like(W)
    done = np.zeros(len(W), bool)
    for s in SHIFTS:
        for i in np.unique(g[~done]):
            sel = np.nonzero((g == i) & ~done)[0]
            ok = tt.owns(W[sel] + s * box, int(i))
            Y[sel[ok]] = W[sel[ok]] + s * box
            done[sel[ok]] = True
    assert done.all()
    return Y


def test_y2_margin_of_a_wrapped_interior_point_equals_its_home_frame_margin(twin_tess):
    _parent, tt, box = twin_tess
    W = np.random.default_rng(0).random((1500, 3)) * box
    g = tt.grain_of(W)
    Y = _home_image_points(tt, W, g, box)
    assert np.abs(Y - W).max() > 0.0                  # some points genuinely live in another image
    worst = 0.0
    for i in np.unique(g):
        sel = g == i
        ref = _old_margin(tt, Y[sel], int(i))         # exact: Y is in the home frame
        got = tt.margin(W[sel], int(i))
        worst = max(worst, float(np.abs(got - ref).max()))
    assert worst < 1e-9, f"wrapped vs home-frame margin differ by up to {worst:.3f} A"


def test_y2_margin_sign_agrees_with_ownership_for_wrapped_points(twin_tess):
    _parent, tt, box = twin_tess
    W = np.random.default_rng(1).random((800, 3)) * box
    g = tt.grain_of(W)
    for i in range(tt.n_grains):
        m = tt.margin(W, i)
        assert np.isfinite(m).all()
        assert (m[g == i] >= -1e-9).all(), f"piece {i}: negative margin inside the piece"
        assert (m[g != i] <= 1e-9).all(), f"piece {i}: positive margin outside the piece"


def test_y2_margin_unchanged_for_points_already_in_the_home_frame(twin_tess):
    """The shift is the identity for a point the TRD already owns: bit-identical to the old value."""
    _parent, tt, box = twin_tess
    W = np.random.default_rng(2).random((1500, 3)) * box
    g = tt.grain_of(W)
    Y = _home_image_points(tt, W, g, box)
    for i in np.unique(g):
        sel = g == i
        np.testing.assert_array_equal(tt.margin(Y[sel], int(i)), _old_margin(tt, Y[sel], int(i)))


# ---------------------------------------------------------------------------
# Y-4 (magnitude) and YK-2 (explicit sorted candidate lists)
# ---------------------------------------------------------------------------

def test_y4_margin_inside_repaired_voxels_is_the_analytic_value_clipped_at_zero():
    """Sign forced to the repaired owner, magnitude never inflated: |margin| <= |analytic|."""
    parent, box = _g5_parent()
    X = _touched_points(parent, n_rand=6)
    g = parent.grain_of(X)
    n_changed = 0
    for i in range(parent.n_grains):
        ana = parent._margin_analytic(X, i)
        got = parent.margin(X, i)
        expect = np.where(g == i, np.maximum(ana, 0.0), np.minimum(ana, 0.0))
        np.testing.assert_array_equal(got, expect)
        assert (np.abs(got) <= np.abs(ana) + 1e-15).all()
        n_changed += int((got != ana).sum())
    assert n_changed > 0                    # the repair table actually changed something here


def test_yk2_every_candidate_search_asks_for_sorted_lists():
    """scipy sorts multi-point ball queries by default; the tie-break contract of the kernels
    (stable first minimum over ascending replica index) is now stated explicitly."""
    import inspect

    import grainsmith.tessellation.perturbed as mod
    src = inspect.getsource(mod)
    calls = src.count("self._tree.query_ball_point(")
    assert calls == 6
    assert src.count("self._tree.query_ball_point(Xc, r=radius, return_sorted=True)") == calls
    # and the returned lists really are ascending
    t, box = _small_random_box()
    X = np.random.default_rng(9).random((200, 3)) * box
    d1, _ = t._home_tree_query(X)
    cand = t._tree.query_ball_point(X, r=d1 + 2.0 * t._amplitude * ETA_CLIP + 1e-9,
                                    return_sorted=True)
    assert all(c == sorted(c) for c in cand)


# ===========================================================================
# R-1 (repairs to the WP-1 changes)
# ===========================================================================
#
# B1  TwinSampledTessellation.margin: continuity across TRD boundaries and exact home-image search
# B2  fill_grain bypassed tests/test_perturbed_kernel.py::_CompareOwnsBothPaths
# B3  the -1e-17 wrap inconsistency in the repair-table lookups (zero-cover hole)
# S2  NumPy / numba guard parity; blind spots of the WP-1 tests themselves
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402


def _synthetic_twin(parent, box, *, seed=0, planes_through_seed=True):
    """A real ``TwinSampledTessellation`` over *parent* without the twin engine: every TRD is cut by
    ONE flat plane through its seed into two pieces (``2t`` below the plane, ``2t + 1`` above).
    Fast (no engine build), and the exact piece of a point is known from the plane alone.
    Returns ``(tt, normals, offsets)`` of the TRD planes (``n . x < off`` is piece ``2t``)."""
    from grainsmith.tessellation.twins.sampled import TwinSampledTessellation
    rng = np.random.default_rng(seed)
    seeds = parent.seeds
    n_trd = parent.n_grains
    pieces, origin, trd_of, normals, offsets = [], [], [], [], []
    for t in range(n_trd):
        nv = rng.normal(size=3)
        nv /= np.linalg.norm(nv)
        off = float(nv @ seeds[t])
        normals.append(nv)
        offsets.append(off)
        for sgn, strict in ((1.0, True), (-1.0, False)):
            pieces.append(SimpleNamespace(hs=[(sgn * nv, sgn * off, strict)],
                                          Pa=np.zeros((0, 3)), Pb=np.zeros((0, 3))))
            origin.append(seeds[t])
            trd_of.append(t)
    m = len(pieces)
    result = SimpleNamespace(
        n_pieces=m, origin=np.array(origin), trd_of=np.array(trd_of),
        old_to_new={k: k for k in range(m)},
        contacts={"a": [], "b": []})
    engine = SimpleNamespace(pieces=pieces, h_p=1.0)
    tt = TwinSampledTessellation(parent, result, engine, np.asarray(box, dtype=np.float64))
    return tt, np.array(normals), np.array(offsets)


def _tdr_crossings(parent, box, n_cross, *, seed=0, eps=1e-7):
    """``n_cross`` pairs ``(xa, xb)`` of points ``2*eps`` apart that straddle a TRD boundary of
    *parent* (lines through the box, bisected on ``parent.grain_of``)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_cross:
        p0 = rng.random(3) * box
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        t = np.linspace(0.0, 30.0, 601)
        g = parent.grain_of(p0 + t[:, None] * u)
        for k in np.nonzero(g[1:] != g[:-1])[0][:2]:
            a, b = t[k], t[k + 1]
            for _ in range(45):
                mid = 0.5 * (a + b)
                if parent.grain_of((p0 + mid * u)[None])[0] == g[k]:
                    a = mid
                else:
                    b = mid
            xs = p0 + 0.5 * (a + b) * u
            xa, xb = xs - eps * u, xs + eps * u
            if parent.grain_of(xa[None])[0] != parent.grain_of(xb[None])[0]:
                out.append((xa, xb))
    return out[:n_cross]


# ---------------------------------------------------------------------------
# B1 (i): the piece margin is a continuous function across a TRD boundary
# ---------------------------------------------------------------------------

def test_b1_margin_is_continuous_across_a_trd_boundary(twin_tess):
    """``found == False`` rows (outside the TRD in every image) used to drop the cut-plane
    half-spaces: crossing the TRD boundary the margin of a piece jumped by tens of A (audit:
    -45.07 A -> -0.00 A over dx = 3.6e-11 A).  The margin is Lipschitz (parent margin: 1 + A|grad eta|
    <~ 2, planes: 1): over a gap of 2e-7 A it may change by ~1e-6, never by the plane distance."""
    parent, tt, box = twin_tess
    pairs = _tdr_crossings(parent, box, 24, seed=3)
    assert len(pairs) == 24
    xa = np.array([p[0] for p in pairs])
    xb = np.array([p[1] for p in pairs])
    gap = np.linalg.norm(xb - xa, axis=1)
    assert (parent.grain_of(xa) != parent.grain_of(xb)).all()
    worst = 0.0
    for i in range(tt.n_grains):
        dm = np.abs(tt.margin(xa, i) - tt.margin(xb, i))
        worst = max(worst, float((dm / gap).max()))
    assert worst < 5.0, f"margin changes by up to {worst:.3g} A per A across a TRD boundary"


# ---------------------------------------------------------------------------
# B1 (ii): parents whose cells reach beyond the first image shell
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aniso_twin():
    """Anisotropic parent: one metric for all grains, semi-axis ratio 10, long axis rotated 35 deg
    about z.  Its home cells reach 2+ box lengths from the seed (the 27 image shifts of the twin
    tessellation then miss part of every cell)."""
    from scipy.spatial.transform import Rotation

    from grainsmith.tessellation.weighted import AnisotropicTessellation
    L = 50.0
    box = np.full(3, L)
    n = 4
    seeds = np.random.default_rng(1).uniform(0.0, 1.0, (n, 3)) * box
    Rz = Rotation.from_euler("z", 35.0, degrees=True).as_matrix()
    M = Rz.T @ np.diag(1.0 / np.array([10.0, 1.0, 1.0]) ** 2) @ Rz
    parent = AnisotropicTessellation(seeds, box, PER, metrics=[M] * n, connectivity_check=False)
    tt, normals, offsets = _synthetic_twin(parent, box, seed=2)
    return parent, tt, box, M, normals, offsets


def _aniso_home_images(parent, M, box, W, trd, reach=8):
    """Reference home image of every wrapped point W (all inside the torus cell of grain ``trd``):
    the replica of the grain's seed that is nearest in the metric M -- exhaustive over |s| <= reach
    (independent of the implementation's shift logic)."""
    seed = parent.seeds[trd]
    ks = np.arange(-reach, reach + 1)
    S = np.array(np.meshgrid(ks, ks, ks, indexing="ij")).reshape(3, -1).T      # (S, 3)
    best = np.empty((len(W), 3))
    for k in range(len(W)):
        d = W[k][None, :] + S * box - seed
        q = np.einsum("si,ij,sj->s", d, M, d)
        best[k] = W[k] + S[int(np.argmin(q))] * box
    return best


def test_b1_aniso_parent_pieces_follow_the_home_frame_exactly(aniso_twin):
    """grain_of and the margin sign contract hold for a high-aspect-ratio parent: the piece of a
    point is decided in the image that the TRD owns, found over a provable reach, not over a fixed
    27-shift block (155/3000 interior points were 'not found' and every piece of the TRD then
    returned ``+parent.margin > 0``)."""
    parent, tt, box, M, normals, offsets = aniso_twin
    W = np.random.default_rng(0).random((1200, 3)) * box
    pg = parent.grain_of(W)
    ref_piece = np.empty(len(W), dtype=np.int64)
    Y_ref = np.empty_like(W)
    for t in range(parent.n_grains):
        sel = np.nonzero(pg == t)[0]
        Y = _aniso_home_images(parent, M, box, W[sel], t)
        Y_ref[sel] = Y
        ref_piece[sel] = 2 * t + (Y @ normals[t] >= offsets[t]).astype(np.int64)
    assert np.abs(Y_ref - W).max() > 1.5 * box[0]               # genuinely beyond the 27-shift block
    g = tt.grain_of(W)
    np.testing.assert_array_equal(g, ref_piece)
    viol = 0
    for i in range(tt.n_grains):
        m = tt.margin(W, i)
        assert np.isfinite(m).all()
        viol += int((m[g == i] < -1e-9).sum()) + int((m[g != i] > 1e-9).sum())
    assert viol == 0, f"{viol} (point, piece) pairs with the wrong margin sign"
    # inside the TRD the value is min(parent margin, plane slack) evaluated in the reference image
    for i in range(tt.n_grains):
        t = i // 2
        sel = pg == t
        nv, off, _ = tt._hs[i][0]
        ref = np.minimum(parent.margin(Y_ref[sel], t), off - Y_ref[sel] @ nv)
        np.testing.assert_allclose(tt.margin(W[sel], i), ref, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------
# B3: -1e-17 (a tiny negative coordinate rounds to L under mod/divmod) on a repaired boundary voxel
# ---------------------------------------------------------------------------

def _boundary_voxel_points(parent, box, *, n_in=40, seed=0):
    """Points inside the G5-repaired voxel that touches the low face of an axis (index 0),
    with the face coordinate at the rounding-sensitive values -1e-17, +1e-17, L - 1e-17, 0, -1e-300."""
    h = np.asarray(parent._override_h)
    cands = [(v, ax) for v in np.argwhere(parent._touched_mask) for ax in range(3) if v[ax] == 0]
    assert cands, "fixture has no repaired voxel on a low box face"
    v, ax = cands[0]
    assert parent._touched_mask[tuple(v)]              # the voxel the points are drawn in is repaired
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(n_in):
        base = (v + rng.random(3)) * h
        for face in (-1e-17, 1e-17, box[ax] - 1e-17, 0.0, -1e-300):
            p = base.copy()
            p[ax] = face
            pts.append(p)
    return np.array(pts), int(ax)


def _owner_counts(parent, box, P):
    """Number of (grain, periodic image) pairs whose home-frame ownership accepts each point."""
    cnt = np.zeros(len(P), dtype=int)
    for i in range(parent.n_grains):
        for s in _all_shifts(box):
            cnt += parent.owns_home_frame(P + s, i)
    return cnt


def test_b3_boundary_voxel_points_at_rounding_values_have_exactly_one_owner():
    """-1e-17 % L == L: the override helpers looked such a point up in the TOP voxel while the
    analytic search (and ``_wrap_periodic``) put it at 0, and ``owns_home_frame`` took its image as
    -1.  In the repaired boundary voxel of this fixture 46 of 54 points at y = -1e-17 then had NO
    owning image (a zero-cover hole), and grain_of changed with the image."""
    parent, box = _g5_parent()
    P, ax = _boundary_voxel_points(parent, box)
    assert len(P) == 200 and ax in (0, 1, 2)
    cnt = _owner_counts(parent, box, P)
    assert (cnt == 1).all(), f"owner count per point: {np.bincount(cnt)} (0 = hole, 2+ = overlap)"


def test_b3_boundary_voxel_k1_and_y4_hold_at_rounding_values():
    """K-1 (grain_of is image-invariant) and Y-4 (margin >= 0 iff grain_of == i) on the same
    points, for every periodic image."""
    parent, box = _g5_parent()
    P, _ax = _boundary_voxel_points(parent, box)
    g0 = parent.grain_of(P)
    bad_k1 = sum(int((parent.grain_of(P + s) != g0).sum()) for s in _all_shifts(box))
    assert bad_k1 == 0, f"{bad_k1} grain_of image mismatches"
    bad_y4 = 0
    for s in _all_shifts(box):
        g = parent.grain_of(P + s)
        for i in range(parent.n_grains):
            m = parent.margin(P + s, i)
            bad_y4 += int((m[g == i] < -1e-9).sum()) + int((m[g != i] > 1e-9).sum())
    assert bad_y4 == 0, f"{bad_y4} (point, grain) pairs with a margin sign contradicting grain_of"


def test_b3_fold_periodic_follows_the_wrap_periodic_convention():
    parent, box = _g5_parent()
    L = parent._L
    # tiny negative / exactly L / 2L-eps / far images
    for v, (q_exp, r_exp) in [(-1e-17, (0.0, 0.0)), (-1e-300, (0.0, 0.0)), (L[0], (1.0, 0.0)),
                              (L[0] - 1e-17, (1.0, 0.0)), (-L[0] - 1e-17, (-1.0, 0.0)),
                              (0.5 * L[0], (0.0, 0.5 * L[0])), (-0.25 * L[0], (-1.0, 0.75 * L[0]))]:
        q, r = parent._fold_periodic(np.array([[v, 1.0, 2.0]]))
        assert (q[0, 0], r[0, 0]) == (q_exp, r_exp), (v, q[0, 0], r[0, 0])
        assert 0.0 <= r[0, 0] < L[0]
    # agrees with _wrap_periodic on the periodic axes, and in-range values are untouched bit for bit
    X = np.random.default_rng(1).uniform(-3.0, 4.0, (5000, 3)) * L
    X[:20] = np.random.default_rng(2).choice([-1e-17, 1e-17, 0.0, -0.0, L[0], -L[0]], (20, 3))
    np.testing.assert_array_equal(parent._fold_periodic(X)[1], parent._wrap_periodic(X))
    Xin = np.random.default_rng(3).random((500, 3)) * L
    q, r = parent._fold_periodic(Xin)
    np.testing.assert_array_equal(r, Xin)
    assert (q == 0).all()


def test_b3_fold_periodic_free_axis_is_clipped_without_image():
    t, box = _slab_parent(n=6, geom_seed=4, field_seed=104)
    q, r = t._fold_periodic(np.array([[-1e-17, 5.0, box[2] + 3.0], [3.0, 7.0, -2.0], [3.0, 7.0, 9.0]]))
    assert (q[:, 2] == 0).all()
    np.testing.assert_array_equal(r[:, 2], [box[2], 0.0, 9.0])
    assert (q[0, 0], r[0, 0]) == (0.0, 0.0)          # periodic axis: next image's 0


# ---------------------------------------------------------------------------
# B2: fill_grain's owns_home_frame call must go through the numba-vs-NumPy comparison wrapper
# ---------------------------------------------------------------------------

def test_b2_fill_grain_through_the_both_paths_wrapper_is_actually_compared():
    """``fill_grain`` asks for ``owns_home_frame`` (K-2); the wrapper of
    tests/test_perturbed_kernel.py forwarded that attribute straight to the inner tessellation, so the
    comparison saw 0 candidates (6 fast kernel tests failed with numba installed, the 1M-atom replay
    passed vacuously).  Without numba both 'paths' are NumPy, so a non-zero candidate count and an
    unchanged atom block are what is checked here; the real comparison is exercised in the
    fake-njit run reported with R-1."""
    import grainsmith.tessellation.perturbed as perturbed_mod
    from grainsmith.atoms.fill import fill_grain
    from tests.test_perturbed_kernel import _CompareOwnsBothPaths

    parent, box = _g5_parent()
    assert parent._override_labels is not None
    args = (np.zeros((1, 3)), ["Cu"], [None], 4.0 * np.eye(3), np.array([1.0, 0.0, 0.0, 0.0]),
            box, PER)
    comp = _CompareOwnsBothPaths(parent)
    saved = perturbed_mod._USE_NUMBA
    try:
        blk = fill_grain(3, comp, *args, _rng(0))
    finally:
        perturbed_mod._USE_NUMBA = saved
    assert comp.total_candidates > 0, "owns_home_frame bypassed the comparison wrapper"
    assert comp.total_mismatches == 0, comp.mismatch_examples
    ref = fill_grain(3, parent, *args, _rng(0))
    np.testing.assert_array_equal(blk.pos, ref.pos)
    assert len(blk) > 0


def test_b2_wrapper_keeps_plain_owns_for_a_backend_without_a_home_frame():
    from grainsmith.atoms.fill import fill_grain
    from grainsmith.tessellation.flat import FlatTessellation
    from tests.test_perturbed_kernel import _CompareOwnsBothPaths

    L = np.array([20.0, 20.0, 20.0])
    flat = FlatTessellation(np.array([[10.0, 10.0, 10.0]]), L, PER)
    comp = _CompareOwnsBothPaths(flat)
    assert getattr(comp, "owns_home_frame", None) is None
    blk = fill_grain(0, comp, np.zeros((1, 3)), ["Cu"], [None], 4.0 * np.eye(3),
                     np.array([1.0, 0.0, 0.0, 0.0]), L, PER, _rng(0))
    assert comp.total_candidates > 0 and len(blk) == 125


# ---------------------------------------------------------------------------
# S2: the NumPy and the numba path of perturbed.py raise on the same degenerate rows
# ---------------------------------------------------------------------------

def _perturbed_module_with_fake_numba():
    """A private copy of ``perturbed.py`` executed with a stub ``numba`` whose ``njit`` is the identity:
    the K1/K2/K3 kernels then run as plain Python (slowly, but with their exact semantics), so the
    numba branch of the module can be compared with the NumPy branch on a machine without numba."""
    import importlib.util
    import sys
    import types

    import grainsmith.tessellation.perturbed as real
    name = "grainsmith_tessellation_perturbed_fakenumba"
    spec = importlib.util.spec_from_file_location(name, real.__file__)
    mod = importlib.util.module_from_spec(spec)
    stub = types.ModuleType("numba")
    stub.njit = lambda *a, **k: (lambda f: f)
    saved = sys.modules.get("numba")
    sys.modules["numba"] = stub
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            sys.modules.pop("numba", None)
        else:
            sys.modules["numba"] = saved
        sys.modules.pop(name, None)
    assert mod._HAVE_NUMBA and mod._owns_kernel_perturbed is not None
    return mod


class _FilteredTree:
    """``cKDTree`` look-alike whose ball queries drop candidates (``keep(replica_col)``): a synthetic
    row without (competing) candidates, which a real query never produces for a finite point."""

    def __init__(self, tree, keep):
        self._tree, self._keep = tree, keep

    def query(self, *args, **kw):
        return self._tree.query(*args, **kw)

    def query_ball_point(self, X, r, return_sorted=False):
        cand = self._tree.query_ball_point(X, r=r, return_sorted=True)
        return [[c for c in lst if self._keep(c)] for lst in cand]


@pytest.fixture(scope="module")
def fake_numba_tess():
    mod = _perturbed_module_with_fake_numba()
    box = np.array([30.0, 30.0, 30.0])
    seeds = np.random.default_rng(1).random((8, 3)) * 30.0
    t = mod.PerturbedDistanceTessellation(
        seeds, box, list(PER), amplitude=0.5, min_seed_distance=8.0, rng=_rng(5), grid_size=16,
        connectivity_check=False, spectrum="gaussian", correlation_length=10.0)
    return mod, t, box


@pytest.mark.parametrize("use_numba", [False, True], ids=["numpy", "numba-kernel"])
def test_s2_owns_with_no_candidate_raises_on_both_paths(fake_numba_tess, use_numba):
    """A row with no candidate seed has no owner at all: NumPy raised (``_segment_argmin``), the numba
    kernel returned a silent False -- the same degenerate row now raises on both paths."""
    mod, t, box = fake_numba_tess
    X = np.random.default_rng(3).random((4, 3)) * box
    real_tree = t._tree
    t._tree = _FilteredTree(real_tree, keep=lambda col: False)
    saved = mod._USE_NUMBA
    mod._USE_NUMBA = use_numba
    try:
        with pytest.raises(TessellationError, match="no candidate"):
            t._owns_analytic(X, 0)
    finally:
        mod._USE_NUMBA = saved
        t._tree = real_tree


@pytest.mark.parametrize("use_numba", [False, True], ids=["numpy", "numba-kernel"])
def test_s2_margin_with_only_the_own_grain_as_candidate_raises_on_both_paths(fake_numba_tess, use_numba):
    """The numba kernel raised ``TessellationError`` for a row whose only candidate is grain *i*
    (no competitor: margin would be +inf), the NumPy path returned ``[+inf]``.  No finite margin
    exists for such a row (``_d1_excluding`` guarantees a competitor within the radius for every
    finite point), so both paths raise."""
    mod, t, box = fake_numba_tess
    i = 2
    X = t._seeds[i] + 0.5 * np.random.default_rng(4).normal(size=(4, 3))   # grain i is in range
    real_tree = t._tree
    t._tree = _FilteredTree(real_tree, keep=lambda col: col % t._n == i)
    saved = mod._USE_NUMBA
    mod._USE_NUMBA = use_numba
    try:
        with pytest.raises(TessellationError, match="no competing candidate"):
            t._margin_analytic(X, i)
    finally:
        mod._USE_NUMBA = saved
        t._tree = real_tree


def test_s2_both_paths_agree_bit_for_bit_on_regular_points(fake_numba_tess):
    """Sanity for the fake-njit harness itself (and the guards added above): on regular points
    owns / margin / grain_of are identical on the two paths, wrapped or not."""
    mod, t, box = fake_numba_tess
    rng = np.random.default_rng(5)
    X = np.vstack([rng.random((40, 3)) * box, rng.uniform(-1.0, 2.0, (20, 3)) * box])
    saved = mod._USE_NUMBA
    try:
        res = {}
        for flag in (False, True):
            mod._USE_NUMBA = flag
            res[flag] = (t.grain_of(X), [t.owns(X, i) for i in range(3)],
                         [t.margin(X, i) for i in range(3)])
    finally:
        mod._USE_NUMBA = saved
    np.testing.assert_array_equal(res[False][0], res[True][0])
    for a, b in zip(res[False][1], res[True][1], strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(res[False][2], res[True][2], strict=True):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# B1 (iii): level-set curvature of a flat coherent twin plane (exact answer H = K = 0)
# ---------------------------------------------------------------------------

def test_b1_flat_twin_plane_curvature_is_small_next_to_the_trd_boundary(twin_tess):
    """The boundary between two pieces of ONE TRD is a flat coherent twin plane: H = K = 0.  The
    level-set curvature of phi = margin_i - margin_j is evaluated by 19-point stencils; where a
    stencil reached outside the TRD the old margin (cut planes dropped there) jumped by the plane
    distance, which produced |K| up to ~3 1/A^2 and |H| ~ 2 1/A at voxel-resolution samples of this
    fixture (max over 5788 samples; fixed: 0.30 and 0.57, left over from the kink of
    min(parent margin, plane slack) -- an intrinsic voxel-resolution effect)."""
    from grainsmith.analysis.curvature import _pair_curvature
    from grainsmith.tessellation.voxel import build_voxel_grid
    _parent, tt, box = twin_tess
    vg = build_voxel_grid(tt, box, 32)
    faces = vg.gb_face_samples(PER)
    Hs, Ks = [], []
    for (i, j), (pts, _areas) in faces.items():
        if tt._trd[i] != tt._trd[j] or not len(pts):
            continue
        H, K, ok = _pair_curvature(tt, i, j, pts, vg.h_vec)
        Hs.append(H[ok])
        Ks.append(K[ok])
    H, K = np.concatenate(Hs), np.concatenate(Ks)
    assert len(H) > 3000                                  # twin-plane samples really are there
    assert np.abs(K).max() < 1.0, f"max |K| = {np.abs(K).max():.3f} 1/A^2 on flat twin planes"
    assert np.abs(H).max() < 1.0, f"max |H| = {np.abs(H).max():.3f} 1/A on flat twin planes"
    assert (np.abs(K) > 0.3).mean() < 0.002


def test_b1_image_shifts_are_the_27_for_compact_parents_and_a_superset_for_long_cells(twin_tess, aniso_twin):
    """``reach_shifts``: the 27 images in their historical order first (a search that ends in the
    first shell is bit-identical to the old loop), farther shells after them, nothing twice; the
    reach follows ``bounding_radius(t) / L`` of the parent (a compact perturbed parent keeps exactly
    the 27, the elongated anisotropic one needs more)."""
    from grainsmith.tessellation.twins.sampled import SHIFTS, reach_shifts
    assert reach_shifts((1, 1, 1)) is SHIFTS
    sh = reach_shifts((2, 1, 3))
    np.testing.assert_array_equal(sh[:27], SHIFTS)
    assert len(sh) == len({tuple(r) for r in sh}) == 5 * 3 * 7
    assert np.abs(sh).max(axis=0).tolist() == [2, 1, 3]
    assert (np.abs(sh[27:]).max(axis=1) > 1).all()
    parent, tt, box = twin_tess
    assert parent.bounding_radius(0) < box.min()          # compact: the first shell suffices
    assert all(tt._image_shifts(int(t)) is SHIFTS for t in np.unique(tt._trd))
    parent_a, tt_a, box_a, *_ = aniso_twin
    n_far = [len(tt_a._image_shifts(int(t))) for t in np.unique(tt_a._trd)]
    assert min(n_far) > 27, n_far
