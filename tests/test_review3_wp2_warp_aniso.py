"""WP-2 regression tests (review round 3): warp free-surface
holes (YK-1) and the anisotropic replica-set limits (YY-1 ``owns`` double fill,
O-5 ``_home_dists`` 27-image limit).

Every test here either reproduces a measured defect (red before the fix) or pins
a configuration that the fix must leave bit-identical (green before and after).
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grainsmith.tessellation import weighted as weighted_mod
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.warp import WarpTessellation
from grainsmith.tessellation.weighted import (
    AnisotropicTessellation,
    WeightedTessellation,
    _WeightedBase,
)

# ---------------------------------------------------------------------------
# YK-1: WarpTessellation on a free (non-periodic) axis
# ---------------------------------------------------------------------------

_SLAB_L = np.array([40.0, 40.0, 40.0])
_SLAB_PER = [True, True, False]


def _slab_warp(*, per=None, connectivity_check=False, seed_rng=3, amplitude=2.0,
               correlation_length=12.0):
    """Reproduction case: 8 grains, 40 A box, free z, A=2, ell=12."""
    per = list(_SLAB_PER if per is None else per)
    seeds = np.random.default_rng(7).uniform(0, 40, (8, 3))
    base = FlatTessellation(seeds, _SLAB_L, per)
    w = WarpTessellation(
        base, _SLAB_L, per, amplitude=amplitude,
        correlation_length=correlation_length, min_seed_distance=10.0,
        rng=np.random.default_rng(seed_rng), connectivity_check=connectivity_check)
    return base, w


def _owner_count(tess, pts, L, n, xy_shifts=(-1, 0, 1)):
    """(count, owner) per point over n grains x periodic xy images."""
    cnt = np.zeros(len(pts), dtype=int)
    who = np.full(len(pts), -1)
    for i in range(n):
        for sx in xy_shifts:
            for sy in xy_shifts:
                m = tess.owns(pts + np.array([sx, sy, 0.0]) * L, i)
                cnt += m
                who[m] = i
    return cnt, who


def test_warp_free_axis_owns_tiles_box_and_agrees_with_grain_of():
    """YK-1: on a free axis the warped map must not push points through the
    wall.  Before the fix the flat base's wall mirrors won for x+u outside the
    box, so owns() was False for EVERY grain (1.4 % of the box, ~9 % of the
    wall layers) while grain_of() folded the mirror back to a real grain."""
    base, w = _slab_warp()
    pts = np.random.default_rng(11).uniform(0, 40, (20000, 3))
    pts[:200, 2] = 0.0                    # exactly on the free surfaces
    pts[200:400, 2] = 40.0
    wall = (pts[:, 2] < 3.0) | (pts[:, 2] > 37.0)

    cnt_f, _ = _owner_count(base, pts, _SLAB_L, 8)
    assert np.all(cnt_f == 1)            # the flat base itself tiles the slab

    cnt, who = _owner_count(w, pts, _SLAB_L, 8)
    assert int((cnt == 0).sum()) == 0, (
        f"{int((cnt == 0).sum())} unowned points, "
        f"{int((cnt[wall] == 0).sum())} of them in the wall layers")
    assert int((cnt > 1).sum()) == 0
    np.testing.assert_array_equal(who, w.grain_of(pts))


def test_warp_free_axis_displacement_keeps_box_invariant():
    """The free surface stays a planar wall: x + u(x) never leaves [0, L] on a
    free axis, and the wall-normal displacement vanishes ON the wall."""
    _, w = _slab_warp()
    rng = np.random.default_rng(5)
    pts = rng.uniform(0, 40, (20000, 3))
    pts[:200, 2] = 0.0
    pts[200:400, 2] = 40.0
    u = w._displacement(pts)
    z = pts[:, 2] + u[:, 2]
    assert z.min() >= 0.0 and z.max() <= 40.0
    assert np.all(u[:200, 2] == 0.0) and np.all(u[200:400, 2] == 0.0)
    # tangential (periodic) components are the untapered interpolated field
    raw = w._interpolate_u(pts)
    np.testing.assert_array_equal(u[:, :2], raw[:, :2])
    # |u| never exceeds the (clipped) raw displacement => bounding_radius holds
    assert np.all(np.linalg.norm(u, axis=1) <= np.linalg.norm(raw, axis=1) + 1e-12)


def test_warp_free_axis_interior_is_untapered():
    """Away from the walls (z in [D, L-D]) the map is the original one; the
    stored field and its RNG consumption never depend on periodicity."""
    base, w = _slab_warp()
    _, w_per = _slab_warp(per=[True, True, True])
    np.testing.assert_array_equal(w.field, w_per.field)
    D = max(12.0, 2.0 * w._u_max)
    rng = np.random.default_rng(6)
    pts = rng.uniform(0, 40, (5000, 3))
    pts[:, 2] = rng.uniform(D, 40.0 - D, 5000) if 40.0 - 2 * D > 0 else 20.0
    np.testing.assert_array_equal(
        w.grain_of(pts), base.grain_of(pts + w._interpolate_u(pts)))


def test_warp_fully_periodic_is_bit_identical_to_plain_warp_formula():
    """Fully periodic runs keep the original map bit-for-bit:
    grain_of/owns/margin(x) == base.*(x + u(x)) with the interpolated field."""
    seeds = np.random.default_rng(2).uniform(0, 40, (8, 3))
    L = np.array([40.0, 40.0, 40.0])
    per = [True, True, True]
    base = FlatTessellation(seeds, L, per)
    w = WarpTessellation(base, L, per, amplitude=2.0, correlation_length=12.0,
                         min_seed_distance=10.0, rng=np.random.default_rng(3),
                         connectivity_check=False)
    pts = np.random.default_rng(4).uniform(-20, 60, (6000, 3))
    Y = pts + w._interpolate_u(pts)
    np.testing.assert_array_equal(w.grain_of(pts), base.grain_of(Y))
    for i in range(8):
        np.testing.assert_array_equal(w.owns(pts, i), base.owns(Y, i))
        np.testing.assert_array_equal(w.margin(pts, i), base.margin(Y, i))


def test_warp_grad_guard_is_evaluated_on_the_tapered_field():
    """G6: a constant wall-normal field has zero raw gradient; the taper that
    brings it to zero at the wall creates a gradient u0*|w'|.  The guard must
    measure it (grad_max of the field actually used)."""
    N = (8, 8, 24)
    L = np.array([40.0, 40.0, 120.0])
    field = np.zeros((3,) + N)
    field[2] = 2.0                               # u_z = 2 A everywhere
    w = WarpTessellation.__new__(WarpTessellation)
    w._field = field
    w._grid_shape = N
    w._L = L
    w._periodic = [True, True, False]
    assert w._compute_grad_max() == 0.0          # untapered contract unchanged
    D = 4.0                                      # short taper => steep
    g = w._compute_grad_max(taper_len=D)
    assert g == pytest.approx(2.0 * 1.5 / D, rel=0.15)   # max of u0 * S'(t)/D
    assert g > 0.5                               # would trip the G6 limit


def test_warp_margin_consistent_with_owner_on_slab():
    """margin of the owning grain is >= 0 and <= 0 for every other grain."""
    _, w = _slab_warp()
    pts = np.random.default_rng(8).uniform(0, 40, (4000, 3))
    owner = w.grain_of(pts)
    for i in range(8):
        m = w.margin(pts, i)
        assert np.all(m[owner == i] >= -1e-9)
        assert np.all(m[owner != i] <= 1e-9)


def test_warp_bounding_radius_still_covers_owned_points():
    base, w = _slab_warp()
    pts = np.random.default_rng(9).uniform(0, 40, (20000, 3))
    owner = w.grain_of(pts)
    for i in range(8):
        d = pts[owner == i] - base.seeds[i]
        d[:, :2] -= np.round(d[:, :2] / 40.0) * 40.0
        assert np.all(np.linalg.norm(d, axis=1) <= w.bounding_radius(i) + 1e-9)


# ---------------------------------------------------------------------------
# YY-1 / O-5: AnisotropicTessellation owns() and the replica-set limit
# ---------------------------------------------------------------------------


def _rep_metric(ar, angle=35.0):
    R = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    return R @ np.diag([1.0, 1.0 / ar**2, 1.0]) @ R.T


def _repro_aniso(ar):
    L = np.array([30.0, 30.0, 30.0])
    seeds = np.array([[7.0, 8.0, 9.0], [22.0, 21.0, 20.0]])
    M = _rep_metric(ar)
    at = AnisotropicTessellation(seeds, L, [True] * 3, metrics=[M, M],
                                 connectivity_check=False,
                                 rng=np.random.default_rng(0))
    return at, L


def _brute_winner(at, pts, reach=7):
    """Metric-nearest image over (2*reach+1)^3 images of every seed:
    returns (grain, integer image shift t) per point (first-minimum rule)."""
    L = at._L
    ts = np.array(list(itertools.product(range(-reach, reach + 1), repeat=3)))
    reps = (at._seeds[None] + (ts * L)[:, None]).reshape(-1, 3)
    ids = np.tile(np.arange(at.n_grains), len(ts))
    best_g = np.empty(len(pts), dtype=int)
    best_t = np.empty((len(pts), 3), dtype=int)
    for s in range(0, len(pts), 200):
        d = at._metric_dists(pts[s:s + 200], reps, ids, min_image=False)
        k = np.argmin(d, axis=1)
        best_g[s:s + 200] = k % at.n_grains
        best_t[s:s + 200] = ts[k // at.n_grains]
    return best_g, best_t


@pytest.mark.parametrize("ar", [3.0, 5.0])
def test_aniso_owns_unique_owner_and_agrees_with_grain_of(ar):
    """YY-1: every torus point has exactly one (grain, image) owner and that
    grain is the one grain_of names (reproduction case: ar=5 gave 71/500 points
    owned more than once, ar=3 gave 1/500)."""
    at, L = _repro_aniso(ar)
    pts = np.random.default_rng(1).uniform(0, 1, (500, 3)) * L
    cnt = np.zeros(len(pts), dtype=int)
    who = np.full(len(pts), -1)
    for i in range(at.n_grains):
        for sh in itertools.product(range(-3, 4), repeat=3):
            m = at.owns(pts + np.array(sh) * L, i)
            cnt += m
            who[m] = i
    assert int((cnt > 1).sum()) == 0
    assert int((cnt == 0).sum()) == 0
    np.testing.assert_array_equal(who, at.grain_of(pts))


def test_aniso_owns_matches_brute_force_image_argmin():
    """owns(X, i) is True exactly for the image the infinite-replica argmin
    picks, wherever that image lies relative to the queried (unwrapped) X:
    (i, 0) owns X = P + sh*L  iff  the brute-force winner of P is (i, -sh)."""
    at, L = _repro_aniso(5.0)
    pts = np.random.default_rng(2).uniform(0, 1, (400, 3)) * L
    g, t = _brute_winner(at, pts)
    assert np.abs(t).max() <= 3            # the shift grid below contains every owner
    n_true = 0
    for sh in itertools.product(range(-3, 4), repeat=3):
        sh = np.array(sh)
        for i in range(at.n_grains):
            got = at.owns(pts + sh * L, i)
            exp = (g == i) & (t == -sh).all(axis=1)
            np.testing.assert_array_equal(got, exp)
            n_true += int(exp.sum())
    assert n_true == len(pts)


def test_aniso_owns_exact_path_keeps_the_first_minimum_tie_rule():
    """Exact ties (query on a bisector between periodic images) go to the lowest
    replica index.  The exact (re-deciding) path must give the very answer the
    shared implementation gives where that one is already exact."""
    L = np.array([10.0, 10.0, 10.0])
    at = AnisotropicTessellation(np.array([[5.0, 5.0, 5.0]]), L, [True] * 3,
                                 metrics=[np.eye(3)], connectivity_check=False)
    faces = np.array(list(itertools.product((0.0, 5.0, 10.0), repeat=3)))
    faces = faces[(faces != 5.0).any(axis=1)]          # tie surfaces (and corners)
    X = np.vstack([faces, faces + np.array([10.0, 0.0, -10.0])])   # + other images
    dr = X - at._seeds[0]
    d_home = np.sqrt((dr ** 2).sum(axis=1))
    np.testing.assert_array_equal(at._owns_exact(X, 0, d_home),
                                  _WeightedBase.owns(at, X, 0))
    assert at.owns(X, 0).sum() > 0


def _fill_like_candidates(at, i, n=4000, seed=0):
    """Candidate sites a fill would query: uniform in the bounding ball of
    seed i (unwrapped)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = at.bounding_radius(i) * rng.uniform(0, 1, n) ** (1 / 3)
    return at._seeds[i] + v * r[:, None]


@pytest.mark.parametrize("seed,n,box", [(0, 10, 100.0), (1, 14, 80.0), (2, 9, 120.0)])
def test_aniso_owns_default_aspect_ratio_bit_identical(seed, n, box):
    """Default aspect_ratio_range=(1,2) in a box where the replica set was
    already sufficient: the new owns() equals the previous implementation
    (the shared base-class owns over the 27 replicas) on fill-like candidates,
    and the old implementation was a tiling there (<=1 owner per site)."""
    Lg = np.array([box] * 3)
    rng = np.random.default_rng(seed)
    seeds = rng.uniform(0, 1, (n, 3)) * Lg
    at = AnisotropicTessellation(seeds, Lg, [True] * 3, rng=rng,
                                 connectivity_check=False)
    for i in range(n):
        X = _fill_like_candidates(at, i, n=3000, seed=seed + i)
        old = _WeightedBase.owns(at, X, i)
        new = at.owns(X, i)
        np.testing.assert_array_equal(new, old)


def test_aniso_owns_free_axis_unchanged_when_replicas_sufficient():
    Lg = np.array([90.0, 90.0, 60.0])
    per = [True, True, False]
    rng = np.random.default_rng(4)
    seeds = rng.uniform(0, 1, (12, 3)) * Lg
    at = AnisotropicTessellation(seeds, Lg, per, aspect_ratio_range=(1.0, 3.0),
                                 rng=rng, connectivity_check=False)
    for i in range(12):
        X = _fill_like_candidates(at, i, n=2000, seed=i)
        np.testing.assert_array_equal(at.owns(X, i), _WeightedBase.owns(at, X, i))


def test_aniso_owns_thin_box_default_aspect_ratio_tiles():
    """Notes 3: a thin periodic box ([20, 60, 60] A, 4 grains) with the DEFAULT
    aspect_ratio_range=(1, 2) double-filled before the fix (25/500 torus points
    owned by more than one (grain, image) pair for this seed; the rate is seed
    dependent, 0/500 for several other seeds)."""
    Lg = np.array([20.0, 60.0, 60.0])
    rng = np.random.default_rng(17)
    seeds = rng.uniform(0, 1, (4, 3)) * Lg
    at = AnisotropicTessellation(seeds, Lg, [True] * 3, rng=rng,
                                 connectivity_check=False)
    pts = rng.uniform(0, 1, (500, 3)) * Lg
    cnt = np.zeros(len(pts), dtype=int)
    who = np.full(len(pts), -1)
    for i in range(4):
        for sh in itertools.product(range(-3, 4), range(-2, 3), range(-2, 3)):
            m = at.owns(pts + np.array(sh) * Lg, i)
            cnt += m
            who[m] = i
    assert np.all(cnt == 1)
    np.testing.assert_array_equal(who, at.grain_of(pts))


# ---------------------------------------------------------------------------
# O-5: the 27-image limit of the metric minimum image (grain_of / margin)
# ---------------------------------------------------------------------------


def _o5_tess(trial):
    """2 grains, 20 A cubic box, semi-axes (1, 10, 1) with random rotations:
    the cell is far longer than the box (s_max = 10)."""
    rng = np.random.default_rng(100 + trial)
    L = np.array([20.0, 20.0, 20.0])
    seeds = rng.uniform(0, 1, (2, 3)) * L
    Ms = []
    for _ in range(2):
        R = Rotation.random(random_state=rng).as_matrix()
        Ms.append(R.T @ np.diag([1.0, 1.0 / 100.0, 1.0]) @ R)
    at = AnisotropicTessellation(seeds, L, [True] * 3, metrics=Ms,
                                 connectivity_check=False)
    return at, L, rng


@pytest.mark.parametrize("trial", range(4))
def test_aniso_grain_of_exact_when_27_images_are_not_enough(trial):
    at, L, rng = _o5_tess(trial)
    pts = rng.uniform(0, 1, (600, 3)) * L
    g, _ = _brute_winner(at, pts, reach=6)
    np.testing.assert_array_equal(at.grain_of(pts), g)
    np.testing.assert_array_equal(at.grain_of(pts + np.array([1.0, -2.0, 3.0]) * L), g)
    # margin sign is consistent with the owner
    for i in range(2):
        m = at.margin(pts, i)
        assert np.all(m[g == i] >= -1e-9)
        assert np.all(m[g != i] <= 1e-9)


@pytest.mark.parametrize("trial", range(2))
def test_aniso_owns_consistent_with_grain_of_when_27_images_are_not_enough(trial):
    at, L, rng = _o5_tess(trial)
    pts = rng.uniform(0, 1, (150, 3)) * L
    g, t = _brute_winner(at, pts, reach=6)
    np.testing.assert_array_equal(at.grain_of(pts), g)
    for row_t in {tuple(x) for x in t}:
        rows = np.flatnonzero((t == np.array(row_t)).all(axis=1))
        X = pts[rows] - np.array(row_t) * L
        for i in range(2):
            np.testing.assert_array_equal(at.owns(X, i), g[rows] == i)


def _old_home_dists_numpy(at, X):
    """Verbatim copy of the pre-fix numpy reference of _home_dists (27 images
    of every seed after the Euclidean minimum image)."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    d = at._metric_dists(X, at._seeds, np.arange(at._n), min_image=True)
    Xw = X.copy()
    for ax in range(3):
        if at._periodic[ax]:
            Xw[:, ax] -= np.floor(Xw[:, ax] / at._L[ax]) * at._L[ax]
            Xw[Xw[:, ax] >= at._L[ax], ax] = 0.0
    n = at._n
    n_blocks = len(at._rep_seeds) // n
    reps = at._rep_seeds.reshape(n_blocks, n, 3)
    for j in range(n):
        dr = Xw[:, None, :] - reps[None, :, j, :]
        q = np.einsum('cbi,ij,cbj->cb', dr, at._M[j], dr)
        dt = np.sqrt(q.min(axis=1))
        better = dt < d[:, j] * (1.0 - 1e-12)
        d[better, j] = dt[better]
    return d


@pytest.mark.parametrize("per_seed", [True, False])
def test_aniso_home_dists_bit_identical_when_27_images_suffice(per_seed, monkeypatch):
    """Where the 27 replicas are provably sufficient (the production regime)
    _home_dists returns the old values bit-for-bit (NumPy reference path)."""
    monkeypatch.setattr(weighted_mod, "_USE_NUMBA", False)
    Lg = np.array([160.0, 160.0, 160.0])
    rng = np.random.default_rng(61)
    seeds = rng.uniform(0, 1, (8, 3)) * Lg
    at = AnisotropicTessellation(seeds, Lg, [True] * 3, aspect_ratio_range=(1.0, 2.5),
                                 rng=rng, connectivity_check=False)
    pts = rng.uniform(-0.3, 1.3, (3000, 3)) * Lg
    np.testing.assert_array_equal(at._home_dists(pts, per_seed=per_seed),
                                  _old_home_dists_numpy(at, pts))


# ---------------------------------------------------------------------------
# O-5 / R-2 (audit B4): with per_seed=True EVERY column must be exact, not only
# the two nearest ones.  All the O-5 tests above use N = 2 grains, where the
# second-best distance is the largest one and the old certificate (built on it)
# covered both columns; with N >= 3 the columns of rank >= 2 could stay wrong
# beyond the 27 replicas.
# ---------------------------------------------------------------------------


def _brute_columns(at, X, reach=6):
    """Reference: metric minimum image of EVERY grain over (2*reach+1)^3 shifts
    of its seed (periodic axes), a (C, N) array independent of the code under
    test (its own loop, its own image set)."""
    opts = [range(-reach, reach + 1) if at._periodic[a] else [0] for a in range(3)]
    ts = np.array(list(itertools.product(*opts)), dtype=np.float64)
    out = np.empty((len(X), at.n_grains))
    for j in range(at.n_grains):
        c = at._seeds[j][None, :] + ts * at._L[None, :]
        for s in range(0, len(X), 250):
            dr = X[s:s + 250, None, :] - c[None, :, :]
            q = np.einsum('cbi,ij,cbj->cb', dr, at._M[j], dr)
            out[s:s + 250, j] = np.sqrt(q.min(axis=1))
    return out


def _brute_own_second(at, X, i, reach=6):
    """Reference: metric distance to the SECOND-nearest image of grain i's own seed over
    (2*reach+1)^3 shifts (periodic axes), its own loop and image set."""
    opts = [range(-reach, reach + 1) if at._periodic[a] else [0] for a in range(3)]
    ts = np.array(list(itertools.product(*opts)), dtype=np.float64)
    c = at._seeds[i][None, :] + ts * at._L[None, :]
    out = np.empty(len(X))
    for s in range(0, len(X), 250):
        dr = X[s:s + 250, None, :] - c[None, :, :]
        q = np.sort(np.einsum('cbi,ij,cbj->cb', dr, at._M[i], dr), axis=1)
        out[s:s + 250] = np.sqrt(q[:, 1]) if q.shape[1] > 1 else np.inf
    return out


def _brute_margin(cols, i, own_second=None):
    """margin(x, i) = (min(min_{j != i} d_j, d_i^(2)) - d_i) / 2 from exact columns, ``d_i^(2)`` the
    distance to grain i's own second-nearest image (YO-12(b)); without it, the other grains only."""
    other = np.delete(cols, i, axis=1).min(axis=1)
    if own_second is not None:
        other = np.minimum(other, own_second)
    return (other - cols[:, i]) / 2.0


# (L, N, aspect_ratio_range, seed, periodic): boxes thinner than the elongated
# cells, N >= 3.  The first is the DEFAULT aspect_ratio_range=(1, 2) (notes 3: thin
# periodic box); the last has a free axis.  For every one of these the pre-fix
# _home_dists(per_seed=True) had wrong entries in columns of rank >= 2 (seeds picked
# from a scan: 11/8000, 33/6000 ... 197/8000 wrong entries, up to several A).
_ALL_PER = (True, True, True)
_N3_CONFIGS = [
    pytest.param([20.0, 60.0, 60.0], 8, (1.0, 2.0), 28, _ALL_PER, id="thin_20_60_60_N8_default_ar"),
    pytest.param([15.0, 50.0, 50.0], 6, (1.0, 5.0), 1, _ALL_PER, id="thin_15_50_50_N6_ar5"),
    pytest.param([20.0, 20.0, 20.0], 4, (1.0, 20.0), 3, _ALL_PER, id="cubic_20_N4_ar20"),
    pytest.param([20.0, 20.0, 20.0], 3, (1.0, 20.0), 18, _ALL_PER, id="cubic_20_N3_ar20"),
    pytest.param([15.0, 50.0, 40.0], 5, (1.0, 5.0), 5, (True, True, False), id="slab_free_z_N5_ar5"),
]


def _n3_tess(L, n, ar, seed, npts, periodic=_ALL_PER):
    rng = np.random.default_rng(seed)
    L = np.asarray(L, dtype=np.float64)
    seeds = rng.uniform(0, 1, (n, 3)) * L
    at = AnisotropicTessellation(seeds, L, list(periodic), aspect_ratio_range=ar,
                                 rng=rng, connectivity_check=False)
    return at, L, rng.uniform(0, 1, (npts, 3)) * L


@pytest.mark.parametrize("L,n,ar,seed,periodic", _N3_CONFIGS)
def test_aniso_home_dists_every_column_exact_for_n_ge_3(L, n, ar, seed, periodic, monkeypatch):
    """per_seed=True: each of the N columns equals the brute-force metric minimum
    image, whatever its rank (audit B4: the 3rd and later columns were wrong by
    up to several A beyond the 27 replicas)."""
    monkeypatch.setattr(weighted_mod, "_USE_NUMBA", False)
    at, L, pts = _n3_tess(L, n, ar, seed, npts=1000, periodic=periodic)
    ref = _brute_columns(at, pts)
    got = at._home_dists(pts, per_seed=True)
    # an off-origin query must give the same exact columns (periodic-invariant)
    shift = np.where(periodic, np.array([1.0, -2.0, 3.0]), 0.0) * L
    got_shift = at._home_dists(pts + shift, per_seed=True)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(got_shift, ref, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("L,n,ar,seed,periodic", _N3_CONFIGS)
def test_aniso_grain_of_and_owns_need_only_the_winning_column(L, n, ar, seed, periodic, monkeypatch):
    """Scope check for B4: per_seed=False (grain_of) and owns() depend on the
    global minimum only -- the winner and its column are exact even where the
    other columns are only upper bounds -- so they were never affected by the
    rank-2 certificate.  (Green before and after the fix.)"""
    monkeypatch.setattr(weighted_mod, "_USE_NUMBA", False)
    at, L, pts = _n3_tess(L, n, ar, seed, npts=600, periodic=periodic)
    ref = _brute_columns(at, pts)
    d = at._home_dists(pts, per_seed=False)
    win = np.argmin(ref, axis=1)
    np.testing.assert_array_equal(np.argmin(d, axis=1), win)
    np.testing.assert_array_equal(at.grain_of(pts), win)
    np.testing.assert_allclose(d[np.arange(len(pts)), win], ref[np.arange(len(pts)), win],
                               rtol=0.0, atol=1e-9)
    # no column may undercut its exact value (an upper bound, never an over-shoot)
    assert np.all(d >= ref - 1e-9)
    # owns(): the (grain, image) that owns each point is the brute-force winner
    cnt = np.zeros(len(pts), dtype=int)
    who = np.full(len(pts), -1)
    for i in range(at.n_grains):
        for sh in itertools.product(*[range(-3, 4) if p else [0] for p in periodic]):
            m = at.owns(pts + np.array(sh) * L, i)
            cnt += m
            who[m] = i
    assert np.all(cnt == 1)
    np.testing.assert_array_equal(who, win)


@pytest.mark.parametrize("L,n,ar,seed,periodic", _N3_CONFIGS)
def test_aniso_margin_of_every_grain_is_exact_for_n_ge_3(L, n, ar, seed, periodic, monkeypatch):
    """End to end through margin(): margin(x, i) for EVERY grain i (not only the
    owner) equals the brute-force value, its sign is the ownership indicator,
    and the pair level-set function phi = margin_i - margin_j that gb_mesh /
    curvature / the voxel boundary normals read has the exact sign (audit B4:
    283 zero-level sign flips in gb_mesh, 6503 wrong voxels)."""
    monkeypatch.setattr(weighted_mod, "_USE_NUMBA", False)
    at, L, pts = _n3_tess(L, n, ar, seed, npts=800, periodic=periodic)
    ref = _brute_columns(at, pts)
    win = np.argmin(ref, axis=1)
    m = np.stack([at.margin(pts, i) for i in range(n)], axis=1)
    # the competitors include the grain's own other periodic images (YO-12(b)): in these thin boxes the
    # elongated cells meet their own images
    m_ref = np.stack([_brute_margin(ref, i, _brute_own_second(at, pts, i)) for i in range(n)], axis=1)
    np.testing.assert_allclose(m, m_ref, rtol=0.0, atol=1e-9)
    # margin > 0 only in the owning grain (ties aside), <= 0 elsewhere
    gap = np.sort(ref, axis=1)
    safe = (gap[:, 1] - gap[:, 0]) > 1e-6
    for i in range(n):
        assert np.all(m[safe & (win == i), i] > 0.0)
        assert np.all(m[safe & (win != i), i] < 0.0)
    for i, j in itertools.combinations(range(n), 2):
        phi = m[:, i] - m[:, j]
        phi_ref = m_ref[:, i] - m_ref[:, j]
        np.testing.assert_allclose(phi, phi_ref, rtol=0.0, atol=1e-9)
        far = np.abs(phi_ref) > 1e-6
        np.testing.assert_array_equal(np.sign(phi[far]), np.sign(phi_ref[far]))


def test_aniso_first_shell_certificate_is_the_same_for_one_and_two_dimensional_rho():
    """The per-column certificate evaluates _first_shell_suffices on a (C, N)
    radius array; it must equal the (C,) call column by column (non-finite
    radii count as certified in both)."""
    at, L, pts = _n3_tess([20.0, 60.0, 60.0], 8, (1.0, 2.0), 28, npts=400)
    rng = np.random.default_rng(0)
    rho = rng.uniform(0.0, 3.0 * L.max(), (len(pts), at.n_grains))
    rho[3, 2] = np.inf
    rho[5, 0] = np.nan
    got = at._first_shell_suffices(pts, rho)
    assert got.shape == rho.shape
    for j in range(at.n_grains):
        np.testing.assert_array_equal(got[:, j], at._first_shell_suffices(pts, rho[:, j]))


@pytest.mark.parametrize("Lbox,n,seed", [(160.0, 40, 5), (90.0, 40, 6), (160.0, 60, 7)])
@pytest.mark.parametrize("per_seed", [True, False])
def test_aniso_home_dists_bit_identical_in_resolved_boxes_with_many_grains(
        Lbox, n, seed, per_seed, monkeypatch):
    """Production regime, default aspect_ratio_range=(1, 2), many grains: some
    far-grain ENTRIES (a few in 10^3) do fail the per-column certificate and go
    through the completion; they are already exact there, so _home_dists keeps
    the bits of the old 27-image NumPy reference."""
    monkeypatch.setattr(weighted_mod, "_USE_NUMBA", False)
    Lg = np.array([Lbox] * 3)
    rng = np.random.default_rng(seed)
    seeds = rng.uniform(0, 1, (n, 3)) * Lg
    at = AnisotropicTessellation(seeds, Lg, [True] * 3, rng=rng, connectivity_check=False)
    pts = rng.uniform(-0.3, 1.3, (3000, 3)) * Lg
    np.testing.assert_array_equal(at._home_dists(pts, per_seed=per_seed),
                                  _old_home_dists_numpy(at, pts))


# ---------------------------------------------------------------------------
# Additive weights: same unwrapped-query pattern, check whether it is defective
# ---------------------------------------------------------------------------


def test_additive_owns_fill_region_is_a_tiling():
    """Scope check for YY-1: WeightedTessellation (additive) keeps the base
    class owns(); within the region fill_grain queries it already gives one
    owner per torus point."""
    L = np.array([30.0, 30.0, 30.0])
    rng = np.random.default_rng(5)
    seeds = rng.uniform(0, 1, (4, 3)) * L
    wt = WeightedTessellation(seeds, L, [True] * 3, sigma_w=1.0,
                              rng=np.random.default_rng(6),
                              connectivity_check=False)
    pts = rng.uniform(0, 1, (400, 3)) * L
    cnt = np.zeros(len(pts), dtype=int)
    for i in range(4):
        for sh in itertools.product(range(-2, 3), repeat=3):
            X = pts + np.array(sh) * L
            inside = np.linalg.norm(X - wt._seeds[i], axis=1) <= wt.bounding_radius(i)
            cnt += (wt.owns(X, i) & inside)
    assert np.all(cnt == 1)
