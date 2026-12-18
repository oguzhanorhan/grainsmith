"""WP-10b regression tests: sampled twins on parents whose cells are long (anisotropic, warp).

Findings pinned here:

* F-2   ``env_surface`` / ``_find_partner`` looped the fixed 27 image shifts: for a parent whose cells are
        longer than the box half-width the partner cell of an envelope patch lies beyond the first shell and
        the patch was dropped silently (and the Crofton calibration of the remaining patches with it).
* F-3   ``TwinSampledTessellation.grain_of`` fell back to ``pieces[0]`` for a point no piece claims.
        Reproducible on a legal configuration: at an exact tie ``parent.grain_of`` (lowest grain id) and
        ``parent.owns`` (lowest replica index) name different TRDs, so no image of the first TRD owns the
        point.  The label now follows the ownership predicate; a point that no image of any TRD owns raises.
* F-1 / A4(b)
        The margin of a piece next to a TRD boundary jumped by the plane distance (tens of A) for a TRD whose
        cell is longer than half the box (anisotropic, a few warp cases): the point outside the TRD was taken
        to the minimum image about the seed, which is not the image next to the cell.
        ``AnisotropicTessellation.nearest_image_shift`` (metric minimum image) is the hook the twin wrapper
        uses; a warp parent is evaluated in its warped frame.
* YO-12(b) (weighted part): ``_WeightedBase.margin`` counts the grain's own other periodic images among
        the competitors (the fill cuts the grain against them); a value they do not undercut keeps its bits.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grainsmith.errors import TessellationError
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.warp import WarpTessellation
from grainsmith.tessellation.weighted import AnisotropicTessellation, WeightedTessellation

pytest.importorskip("skimage")

from grainsmith.tessellation.twins import sampled as sm  # noqa: E402
from grainsmith.tessellation.twins.sampled import SHIFTS, TwinSampledTessellation  # noqa: E402

PER = [True, True, True]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _aniso_parent(aspect, *, L=50.0, n=4, seed=1, angle=35.0, cls=AnisotropicTessellation):
    """One metric for all grains: semi-axes (aspect, 1, 1), the long axis rotated by ``angle`` about z."""
    box = np.full(3, float(L))
    seeds = np.random.default_rng(seed).uniform(0.0, 1.0, (n, 3)) * box
    Rz = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    M = Rz.T @ np.diag(1.0 / np.array([aspect, 1.0, 1.0]) ** 2) @ Rz
    return cls(seeds, box, PER, metrics=[M] * n, connectivity_check=False), box, M


def _synthetic_twin(parent, box, *, seed=0):
    """A real ``TwinSampledTessellation`` over *parent* without the twin engine: every TRD is cut by one
    flat plane through its seed into two pieces (``2t``: ``n.x < off``, ``2t + 1``: the rest)."""
    rng = np.random.default_rng(seed)
    seeds = parent.seeds
    pieces, origin, trd_of = [], [], []
    for t in range(parent.n_grains):
        nv = rng.normal(size=3)
        nv /= np.linalg.norm(nv)
        off = float(nv @ seeds[t])
        for sgn, strict in ((1.0, True), (-1.0, False)):
            pieces.append(SimpleNamespace(hs=[(sgn * nv, sgn * off, strict)],
                                          Pa=np.zeros((0, 3)), Pb=np.zeros((0, 3))))
            origin.append(seeds[t])
            trd_of.append(t)
    m = len(pieces)
    result = SimpleNamespace(n_pieces=m, origin=np.array(origin), trd_of=np.array(trd_of),
                             old_to_new={k: k for k in range(m)}, contacts={"a": [], "b": []})
    engine = SimpleNamespace(pieces=pieces, h_p=1.0)
    return TwinSampledTessellation(parent, result, engine, np.asarray(box, dtype=np.float64))


def _crossings(parent, box, n_cross, *, seed=0, eps=1e-7, span=60.0):
    """``n_cross`` pairs ``(xa, xb)`` of points ``2*eps`` apart that straddle a TRD boundary of *parent*."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_cross:
        p0 = rng.random(3) * box
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        t = np.linspace(0.0, span, 1201)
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


def _worst_jump(parent, tt, box, *, n_cross=40, seed=3):
    """Largest ``|margin(xa) - margin(xb)| / |xa - xb|`` over the pieces of the two TRDs that meet at a
    crossing (the Lipschitz constant of the margin is ~1: parent margin <= 1, plane slack = 1)."""
    pairs = _crossings(parent, box, n_cross, seed=seed)
    xa = np.array([p[0] for p in pairs])
    xb = np.array([p[1] for p in pairs])
    gap = np.linalg.norm(xb - xa, axis=1)
    ga, gb = parent.grain_of(xa), parent.grain_of(xb)
    assert (ga != gb).all()
    worst = 0.0
    for i in range(tt.n_grains):
        rel = (tt._trd[i] == ga) | (tt._trd[i] == gb)
        dm = np.abs(tt.margin(xa, i) - tt.margin(xb, i))
        worst = max(worst, float((dm / gap)[rel].max()))
    return worst


def _legacy_find_partner(tess, P, i, L):
    """The pre-WP-10b partner search: the fixed 27 image shifts, an unresolved row marked unfound."""
    j = sm.grain_of_c(tess, P).astype(int)
    ts = np.zeros((len(P), 3))
    ok = np.zeros(len(P), dtype=bool)
    for jj in np.unique(j):
        todo = np.where(j == jj)[0]
        for s in SHIFTS:
            if not len(todo):
                break
            hit = sm.owns_c(tess, P[todo] - L * s, int(jj))
            ts[todo[hit]] = s
            ok[todo[hit]] = True
            todo = todo[~hit]
    return j, ts, ok


def _legacy_margin(tt, X, i):
    """The pre-WP-10b ``TwinSampledTessellation.margin``: an unowned point is taken to the Euclidean minimum
    image about the TRD seed."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    t = int(tt._trd[i])
    owned = tt._parent_owns(X, t)
    Y = X.copy()
    if not owned.all():
        todo = np.nonzero(~owned)[0]
        W = X[todo] % tt._L
        W[W >= tt._L] = 0.0
        inside = tt._parent.grain_of(W) == t
        res, Wr = todo[inside], W[inside]
        found = owned.copy()
        for s in tt._image_shifts(t):
            if not len(res):
                break
            Ys = Wr + s * tt._L
            ok = tt._parent_owns(Ys, t)
            Y[res[ok]] = Ys[ok]
            found[res[ok]] = True
            res, Wr = res[~ok], Wr[~ok]
        out = np.nonzero(~found)[0]
        if len(out):
            seed = tt._parent.seeds[t]
            Y[out] = X[out] - np.round((X[out] - seed) / tt._L) * tt._L
    m = tt._parent.margin(Y, t)
    for nv, off, _strict in tt._hs[i]:
        m = np.minimum(m, off - Y @ nv)
    return m


# ---------------------------------------------------------------------------
# F-2: partner / envelope search over a provable image reach
# ---------------------------------------------------------------------------

def _raw_mesh_area(parent, box, h=2.0):
    """Sum of the marching-cubes areas of every home cell: each physical patch is seen from both sides."""
    return sum(float(sm._tri_area(sm._mc_cell_mesh(parent, i, parent.seeds[i], box, h)).sum())
               for i in range(parent.n_grains))


@pytest.mark.parametrize("aspect", [5.0, 10.0])
def test_f2_env_surface_keeps_every_patch_of_a_long_cell_parent(aspect):
    """Each physical patch of the envelope is kept exactly once, so the kept area is half of the area seen
    from the cells (0.995 of it for a compact cell, 0.99 +- 0.01 here; the partner search that stopped at the
    first shell kept 0.889 / 0.748 of it for aspect 5 / 10)."""
    parent, box, _M = _aniso_parent(aspect)
    assert parent.bounding_radius(0) > box[0]                    # the cells reach past the first shell
    env = sm.env_surface(parent, parent.seeds, box, 2.0, 4.0)
    ratio = float(env["w"].sum()) / (0.5 * _raw_mesh_area(parent, box))
    assert 0.97 < ratio < 1.03, f"kept envelope area is {ratio:.3f} of the mesh area"


def test_f2_find_partner_returns_the_unique_owning_image_beyond_the_first_shell():
    """A row's partner image is the shift ``s`` with ``owns(P - L s, j)`` -- found over a provable reach, so
    one beyond the 27 first-shell images is found too."""
    parent, box, _M = _aniso_parent(5.0)
    P = np.random.default_rng(0).uniform(-1.5, 2.5, (400, 3)) * box
    j, ts, ok = sm._find_partner(parent, P, 0, box)
    assert ok.all()
    assert np.abs(ts).max() >= 2                                 # genuinely beyond the 27-shift block
    for jj in np.unique(j):
        sel = j == jj
        assert parent.owns(P[sel] - box * ts[sel], int(jj)).all()
    # unique: no other image of the same grain owns a row (exhaustive reference over |s| <= 8)
    ks = np.arange(-8, 9)
    S = np.array(np.meshgrid(ks, ks, ks, indexing="ij")).reshape(3, -1).T.astype(float)
    for r in range(0, len(P), 20):
        assert int(parent.owns(P[r][None, :] - box * S, int(j[r])).sum()) == 1


def test_f2_compact_parent_is_bit_identical_to_the_27_shift_loop(monkeypatch):
    """For a compact parent the reach is (1, 1, 1): ``reach_shifts`` is ``SHIFTS`` itself, every row is
    resolved in the first shell, and ``env_surface`` returns exactly what the fixed loop returned."""
    L = 60.0
    box = np.full(3, L)
    seeds = np.random.default_rng(2).uniform(0, 1, (6, 3)) * box
    parent = WeightedTessellation(seeds, box, PER, weights=np.random.default_rng(3).normal(0, 2.0, 6),
                                  connectivity_check=False)
    assert all(parent.bounding_radius(t) < L for t in range(6))
    new = sm.env_surface(parent, seeds, box, 3.0, 6.0)
    monkeypatch.setattr(sm, "_find_partner", _legacy_find_partner)
    old = sm.env_surface(parent, seeds, box, 3.0, 6.0)
    assert set(new) == set(old) and len(new["w"]) > 500
    for k in old:
        np.testing.assert_array_equal(new[k], old[k], err_msg=k)
    # and the shift table itself: reach (1,1,1) is the historical block, in its historical order
    assert sm.reach_shifts((1, 1, 1)) is SHIFTS


def test_f2_unresolvable_partner_fails_closed():
    """A parent whose ``bounding_radius`` under-reports its cells (a contract violation) used to lose the
    unresolved patches silently; the envelope build now refuses instead of calibrating on a partial mesh."""
    parent, box, _M = _aniso_parent(5.0)
    parent.bounding_radius = lambda i: 0.05 * box[0]             # the home cells are far longer
    with pytest.raises(TessellationError, match="partner"):
        sm.env_surface(parent, parent.seeds, box, 2.0, 4.0)


# ---------------------------------------------------------------------------
# F-3: grain_of never guesses
# ---------------------------------------------------------------------------

def _symmetric_pair(kind):
    """Two grains on the line y = z = 20 of a 40 A box, symmetric about x = 0 and x = 20: the points
    (0, y, z) and (20, y, z) are exact ties between the two grains."""
    L = 40.0
    box = np.full(3, L)
    seeds = np.array([[10.0, 20.0, 20.0], [30.0, 20.0, 20.0]])
    if kind == "aniso":
        M = np.diag([0.25, 1.0, 1.0])
        return AnisotropicTessellation(seeds, box, PER, metrics=[M, M], connectivity_check=False), box
    return WeightedTessellation(seeds, box, PER, weights=np.zeros(2), connectivity_check=False), box


def _owner_by_ownership(tt, X, box, reach=1):
    """Piece that owns each point in some periodic image (the exact tiling the atom fill relies on)."""
    ks = np.arange(-reach, reach + 1)
    S = np.array(np.meshgrid(ks, ks, ks, indexing="ij")).reshape(3, -1).T
    lab = np.full(len(X), -1)
    cnt = np.zeros(len(X), dtype=int)
    for i in range(tt.n_grains):
        for s in S:
            o = tt.owns(X + s * box, i)
            lab[o] = i
            cnt += o
    assert (cnt == 1).all(), "ownership is not an exact tiling at these points"
    return lab


@pytest.mark.parametrize("kind", ["aniso", "additive"])
def test_f3_exact_tie_point_follows_the_ownership_predicate(kind):
    """``parent.grain_of`` breaks an exact tie by the lowest grain id, ``parent.owns`` by the lowest replica
    index: at (0, 20, 20) the first says TRD 0 but only TRD 1 (image +x) owns the point, so no image of
    TRD 0 owns it and the old loop kept ``pieces[0]`` of TRD 0.  The label must be that of the owner."""
    parent, box = _symmetric_pair(kind)
    tt = _synthetic_twin(parent, box, seed=2)
    X = np.array([[0.0, 20.0, 20.0], [0.0, 13.0, 27.0], [40.0, 20.0, 20.0], [20.0, 20.0, 20.0],
                  [20.0, 5.0, 5.0], [7.0, 11.0, 30.0], [33.0, 9.0, 4.0]])
    assert (parent.grain_of(X)[:3] == 0).all()                  # the parent names TRD 0 at the ties
    lab = _owner_by_ownership(tt, X, box)
    np.testing.assert_array_equal(tt.grain_of(X), lab)
    assert (tt._trd[lab[:3]] == 1).all()                         # the owner is TRD 1


def test_f3_grain_of_raises_when_no_piece_owns_the_point():
    """No image of any TRD owns a point (``bounding_radius`` under-reports the cells): fail closed.  The old
    loop gave such a point ``pieces[0]`` of its TRD, a piece it need not touch."""
    parent, box, _M = _aniso_parent(10.0)
    tt = _synthetic_twin(parent, box, seed=2)
    X = np.random.default_rng(1).random((3000, 3)) * box
    g = tt.grain_of(X)                                            # sound while the radius is right
    assert (g >= 0).all()
    parent.bounding_radius = lambda i: 0.05 * box[0]
    tt._shift_cache.clear()
    with pytest.raises(TessellationError, match="no periodic image"):
        tt.grain_of(X)


def test_f3_image_shifts_are_a_proof_for_a_seed_outside_the_box():
    """The wrapped point lies in [0, L) but the seed need not: ``|s_ax| L <= R + max |W_ax - seed_ax|``."""
    L = 50.0
    stub_parent = SimpleNamespace(bounding_radius=lambda t: 0.6 * L,
                                  seeds=np.array([[-1.3 * L, 0.4 * L, 2.2 * L]]))
    tt = TwinSampledTessellation.__new__(TwinSampledTessellation)
    tt._parent, tt._L, tt._shift_cache = stub_parent, np.full(3, L), {}
    sh = tt._image_shifts(0)
    W = np.random.default_rng(0).random((20000, 3)) * L
    seed = stub_parent.seeds[0]
    ks = np.arange(-5, 6)
    S = np.array(np.meshgrid(ks, ks, ks, indexing="ij")).reshape(3, -1).T
    need = set()
    for s in S:
        if (np.linalg.norm(W + s * L - seed, axis=1) <= 0.6 * L).any():
            need.add(tuple(s.astype(int)))
    have = {tuple(r.astype(int)) for r in sh}
    assert need <= have, sorted(need - have)[:5]
    np.testing.assert_array_equal(sh[:27], SHIFTS)               # the historical block stays first


# ---------------------------------------------------------------------------
# F-1 / A4(b): the margin does not jump at a TRD boundary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("aspect", [3.0, 10.0])
def test_f1_margin_is_continuous_across_a_trd_boundary_of_long_anisotropic_cells(aspect):
    """A point just outside a TRD whose cell is longer than half the box was taken to the Euclidean minimum
    image about the seed, not to the image next to the cell: the plane slack of the wrong image made the
    margin jump by tens of A across the boundary (35 / 51 / 87 A for aspect 3 / 5 / 10, slope up to 4e8)."""
    parent, box, _M = _aniso_parent(aspect)
    tt = _synthetic_twin(parent, box, seed=2)
    worst = _worst_jump(parent, tt, box)
    assert worst < 5.0, f"margin changes by up to {worst:.3g} A per A across a TRD boundary"


def test_f1_margin_is_continuous_across_a_trd_boundary_of_a_warp_parent():
    """A4(b): the same jump with a warp parent whose warped cells reach the +-L/2 faces about the seed (two
    grains in a 50 A box, amplitude 4 A): the home image follows the WARPED point x + u(x)."""
    box = np.full(3, 50.0)
    seeds = np.random.default_rng(2).uniform(0, 1, (2, 3)) * box
    base = FlatTessellation(seeds, box, PER)
    parent = WarpTessellation(base, box, PER, amplitude=4.0, correlation_length=32.0,
                              min_seed_distance=17.0, rng=np.random.default_rng(12),
                              connectivity_check=False)
    tt = _synthetic_twin(parent, box, seed=2)
    worst = _worst_jump(parent, tt, box, n_cross=60, seed=5)
    assert worst < 5.0, f"margin changes by up to {worst:.3g} A per A across a TRD boundary"


def test_f1_margin_is_bit_identical_where_the_image_was_already_right():
    """Owned points never change; an unowned point of a parent without a metric hook (additive weights:
    the Euclidean minimum image IS the home image) is evaluated exactly as before; so are the unowned
    points of an isotropic 'anisotropic' parent."""
    rng = np.random.default_rng(5)
    box = np.full(3, 60.0)
    seeds = rng.uniform(0, 1, (6, 3)) * box
    additive = WeightedTessellation(seeds, box, PER, weights=rng.normal(0, 2.0, 6),
                                    connectivity_check=False)
    iso, box2, _ = _aniso_parent(1.0)
    for parent, bx in ((additive, box), (iso, box2)):
        tt = _synthetic_twin(parent, bx, seed=2)
        X = np.vstack([rng.uniform(-1.0, 2.0, (1500, 3)) * bx, rng.random((500, 3)) * bx])
        for i in range(tt.n_grains):
            np.testing.assert_array_equal(tt.margin(X, i), _legacy_margin(tt, X, i))
    # the long-cell parent: owned rows are untouched at any aspect ratio
    parent, bx, _M = _aniso_parent(5.0)
    tt = _synthetic_twin(parent, bx, seed=2)
    X = rng.uniform(-1.0, 2.0, (800, 3)) * bx
    for i in range(tt.n_grains):
        t = int(tt._trd[i])
        owned = tt._parent_owns(X, t)
        assert 0 < owned.sum() < len(X)
        np.testing.assert_array_equal(tt.margin(X, i)[owned], _legacy_margin(tt, X, i)[owned])


def test_f1_unowned_point_margin_is_read_in_the_exhaustive_metric_image():
    """For a point outside the TRD in every image the margin is ``min(parent margin, plane slacks)`` read in
    the image of the point nearest to the seed in the grain's metric -- checked against an exhaustive search
    over |s| <= 9 that does not use the hook.  (The Euclidean minimum image gave a different image, hence a
    different plane slack, for 40-60 % of these points.)"""
    parent, box, M = _aniso_parent(5.0)
    tt = _synthetic_twin(parent, box, seed=2)
    X = np.random.default_rng(4).uniform(-1.0, 2.0, (600, 3)) * box
    n_unowned = n_differs = 0
    for i in range(tt.n_grains):
        t = int(tt._trd[i])
        unowned = ~tt._parent_owns(X, t)
        # (a point of the TRD's torus cell that no image of the first shell owns is also 'found' by search)
        _Y, found = tt._home_image(X, t)
        rows = np.flatnonzero(~found)
        Yref = X[rows] + _metric_nearest_shift(parent, X[rows], t) * box
        ref = parent.margin(Yref, t)
        for nv, off, _strict in tt._hs[i]:
            ref = np.minimum(ref, off - Yref @ nv)
        np.testing.assert_allclose(tt.margin(X[rows], i), ref, atol=1e-9, rtol=0)
        n_unowned += len(rows)
        n_differs += int((np.abs(_legacy_margin(tt, X[rows], i) - ref) > 1e-6).sum())
        assert unowned.sum() >= len(rows)
    assert n_unowned > 1000
    assert n_differs > 0.2 * n_unowned                             # the old image really was another one


def _image_switches(parent, tt, box, n_cross, seed):
    """Number of (crossing, TRD) pairs for which the image the margin reads the cut planes in differs between
    the two sides of a TRD boundary (the two points are 2e-7 A apart), and the number of such pairs."""
    pairs = _crossings(parent, box, n_cross, seed=seed)
    n = n_sw = 0
    for xa, xb in pairs:
        X = np.array([xa, xb])
        for t in (int(parent.grain_of(xa[None])[0]), int(parent.grain_of(xb[None])[0])):
            Y, _found = tt._home_image(X, t)
            sh = np.round((Y - X) / box)
            n += 1
            n_sw += int(not np.array_equal(sh[0], sh[1]))
    return n_sw, n


@pytest.mark.parametrize("aspect", [3.0, 5.0])
def test_f1_the_image_does_not_change_across_a_trd_boundary_anisotropic(aspect):
    """Brute force over 150 crossings: the cut planes of a TRD are read in the SAME periodic image on both
    sides of its boundary (the owned image inside, the metric-nearest image outside are one and the same at
    the boundary).  The Euclidean minimum image changed the image at 17 % (aspect 3) to 34 % (aspect 5)
    of the (crossing, TRD) pairs of a long-cell parent: a step of the margin by the plane distance."""
    parent, box, _M = _aniso_parent(aspect)
    tt = _synthetic_twin(parent, box, seed=2)
    n_sw, n = _image_switches(parent, tt, box, 150, seed=21)
    assert n_sw == 0, f"the image changes across the boundary in {n_sw} of {n} (crossing, TRD) pairs"


def test_f1_the_image_does_not_change_across_a_trd_boundary_warp():
    box = np.full(3, 50.0)
    seeds = np.random.default_rng(2).uniform(0, 1, (2, 3)) * box
    parent = WarpTessellation(FlatTessellation(seeds, box, PER), box, PER, amplitude=4.0,
                              correlation_length=32.0, min_seed_distance=17.0,
                              rng=np.random.default_rng(12), connectivity_check=False)
    tt = _synthetic_twin(parent, box, seed=2)
    n_sw, n = _image_switches(parent, tt, box, 150, seed=22)
    assert n_sw == 0, f"the image changes across the boundary in {n_sw} of {n} (crossing, TRD) pairs"


# ---------------------------------------------------------------------------
# the metric-aware hook of weighted.py
# ---------------------------------------------------------------------------

def _metric_nearest_shift(parent, X, i, reach=9):
    """Exhaustive reference: the image of X nearest to the seed of grain i in grain i's metric."""
    ks = np.arange(-reach, reach + 1)
    S = np.array(np.meshgrid(ks, ks, ks, indexing="ij")).reshape(3, -1).T.astype(float)
    M = parent._M[i]
    c = parent.seeds[i]
    out = np.empty((len(X), 3))
    for r in range(len(X)):
        d = X[r][None, :] + S * parent._L - c
        out[r] = S[int(np.argmin(np.einsum("si,ij,sj->s", d, M, d)))]
    return out


@pytest.mark.parametrize("aspect", [1.0, 3.0, 10.0])
def test_nearest_image_shift_is_the_exhaustive_metric_minimum_image(aspect):
    parent, box, _M = _aniso_parent(aspect)
    X = np.random.default_rng(0).uniform(-2.0, 3.0, (300, 3)) * box
    for i in range(parent.n_grains):
        got = parent.nearest_image_shift(X, i)
        ref = _metric_nearest_shift(parent, X, i)
        # compare the metric distances (a tie may pick a different shift of the same distance)
        c, M = parent.seeds[i], parent._M[i]
        dg = X + got * box - c
        dr = X + ref * box - c
        qg = np.einsum("ni,ij,nj->n", dg, M, dg)
        qr = np.einsum("ni,ij,nj->n", dr, M, dr)
        np.testing.assert_allclose(qg, qr, rtol=1e-12)
        assert (got == np.round(got)).all()


def test_nearest_image_shift_is_the_home_image_of_the_grain():
    """For a point of the grain's torus cell the metric minimum image of its seed IS the image the
    anisotropic home cell owns (the fact the twin wrapper relies on)."""
    parent, box, _M = _aniso_parent(5.0)
    W = np.random.default_rng(1).random((3000, 3)) * box
    g = parent.grain_of(W)
    for i in range(parent.n_grains):
        sel = g == i
        Y = W[sel] + parent.nearest_image_shift(W[sel], i) * box
        assert sel.sum() > 100
        assert parent.owns(Y, i).all()


def test_nearest_image_shift_keeps_the_euclidean_image_when_it_is_the_nearest():
    parent, box, _M = _aniso_parent(1.0)                          # isotropic metric
    X = np.random.default_rng(2).uniform(-2.0, 3.0, (500, 3)) * box
    for i in range(parent.n_grains):
        ref = -np.round((X - parent.seeds[i]) / box)
        np.testing.assert_array_equal(parent.nearest_image_shift(X, i), ref)


# ---------------------------------------------------------------------------
# YO-12(b), weighted part: the own periodic images (adopted: margin sees them)
# ---------------------------------------------------------------------------

def _reference_margin(parent, X, i, *, own_images, reach=3):
    """Brute-force margin of grain i at points X given in grain i's home frame: half the gap between the
    distance to the home replica and the nearest OTHER replica.  ``own_images=True`` counts the grain's own
    other periodic images among the others (the own-image-aware margin); ``False`` excludes them (what ships)."""
    ks = np.arange(-reach, reach + 1)
    S = np.array(np.meshgrid(ks, ks, ks, indexing="ij")).reshape(3, -1).T.astype(float)
    L = parent._L
    seeds = parent.seeds
    aniso = isinstance(parent, AnisotropicTessellation)
    w = np.zeros(len(seeds)) if aniso else parent.weights
    best_other = np.full(len(X), np.inf)
    d_home = np.full(len(X), np.inf)
    for j in range(len(seeds)):
        d = X[:, None, :] - (seeds[j][None, :] + S * L)[None, :, :]                  # (n, S, 3)
        if aniso:
            dist = np.sqrt(np.einsum("nsi,ij,nsj->ns", d, parent._M[j], d))
        else:
            dist = np.linalg.norm(d, axis=2) - w[j]
        if j == i:
            order = np.sort(dist, axis=1)
            d_home = np.minimum(d_home, order[:, 0])
            if own_images:
                best_other = np.minimum(best_other, order[:, 1])                      # the own other image
        else:
            best_other = np.minimum(best_other, dist.min(axis=1))
    return (best_other - d_home) / 2.0


def _home_frame(parent, box, X, i):
    """The image of X nearest to the seed of grain i in the metric of the diagram (exhaustive reference)."""
    if isinstance(parent, AnisotropicTessellation):
        return X + _metric_nearest_shift(parent, X, i) * box
    return X - np.round((X - parent.seeds[i]) / box) * box


def _own_image_fixture(kind):
    """Two grains in a 30 A box: each cell reaches the own-image faces, which are nearer than the other grain
    for many points."""
    L = 30.0
    box = np.full(3, L)
    seeds = np.array([[7.0, 15.0, 15.0], [22.0, 15.0, 15.0]])
    if kind == "aniso":
        M = np.diag([1.0, 1.0, 1.0 / 9.0])                         # long along z: own images along z
        return AnisotropicTessellation(seeds, box, PER, metrics=[M, M], connectivity_check=False), box
    return WeightedTessellation(seeds, box, PER, weights=np.array([0.0, 1.0]),
                                connectivity_check=False), box


@pytest.mark.parametrize("kind", ["aniso", "additive"])
def test_yo12b_margin_keeps_its_bits_where_the_own_image_is_farther(kind):
    """Where the grain's own second image is not nearer than the nearest other grain, the margin is the
    pre-YO-12(b) value ``(min over OTHER grains of d - d_i) / 2`` to the bit."""
    parent, box = _own_image_fixture(kind)
    X = np.random.default_rng(0).random((1500, 3)) * box
    g = parent.grain_of(X)
    n_kept = 0
    for i in range(2):
        Xi = _home_frame(parent, box, X[g == i], i)
        d = parent._wdist_home(Xi)
        d_i = d[:, i].copy()
        d[:, i] = np.inf
        old = (d.min(axis=1) - d_i) / 2.0
        keep = ~(_reference_margin(parent, Xi, i, own_images=True)
                 < _reference_margin(parent, Xi, i, own_images=False) - 1e-9)
        n_kept += int(keep.sum())
        np.testing.assert_array_equal(parent.margin(Xi, i)[keep], old[keep])
    assert n_kept > 0


@pytest.mark.parametrize("kind", ["aniso", "additive"])
def test_yo12b_own_image_aware_margin_matches_the_brute_force_reference(kind):
    """An own-image-aware margin is the half gap to the nearest other replica, the grain's own other images
    included.  Next to an own-image interface it is smaller than the shipped value."""
    parent, box = _own_image_fixture(kind)
    X = np.random.default_rng(0).random((1500, 3)) * box
    g = parent.grain_of(X)
    n_closer = 0
    for i in range(2):
        Xi = _home_frame(parent, box, X[g == i], i)
        ref = _reference_margin(parent, Xi, i, own_images=True)
        n_closer += int((ref < _reference_margin(parent, Xi, i, own_images=False) - 1e-9).sum())
        np.testing.assert_allclose(parent.margin(Xi, i), ref, atol=1e-9, rtol=0)
    assert n_closer > 0                                           # the fixture does have own-image-nearer points
