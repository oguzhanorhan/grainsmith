"""Regression tests: local ownership, margins, the perturbed conflict graph, the warp G6 slope and
the Hurst estimate.

Findings pinned here:

* YY-9   ``FlatTessellation.owns`` / ``PowerTessellation.owns`` (the local-neighbour certificate of
         ``_local_owns``) must give one owner for a point on a degenerate vertex of the seed
         arrangement (cospherical seeds: cubic / BCC / FCC lattices), and the same answer as the
         global reference ``_owns_global`` (first-minimum tie rule).  ``_local_owns`` must also honour
         ``GRAINSMITH_NO_NUMBA`` as ``weighted.py`` and ``perturbed.py`` do.
* O8     ``PowerTessellation.margin`` against a brute-force distance to the cell boundary
         (pins the min-image-about-the-seed reduction; see the docstring there).
* YO-12  ``PerturbedDistanceTessellation.margin``: the boundary with the grain's own periodic image.
* YO-11  G6: ``WarpTessellation._compute_grad_max`` bounds the slope of the interpolant the code uses.
* YD-4   ``estimate_hurst`` keeps the mode on the upper band edge.
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
import types

import numpy as np
import pytest

import grainsmith.tessellation._local_owns as local_owns_mod
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.power import PowerTessellation

PER = [True, True, True]


def _rng(seed=0):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


# ---------------------------------------------------------------------------
# YY-9: ownership at degenerate (cospherical) points
# ---------------------------------------------------------------------------

def _sc_lattice(n, spacing=30.0):
    """n x n x n simple-cubic seed lattice, box side n*spacing; its cell corners are 8-fold cospherical."""
    pts = np.array([[spacing * (i + 0.5), spacing * (j + 0.5), spacing * (k + 0.5)]
                    for i, j, k in itertools.product(range(n), repeat=3)])
    return pts, np.full(3, n * spacing)


def _bcc_lattice(n, a=40.0):
    base = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
    pts = np.array([(np.array([i, j, k]) + b) * a + 0.25 * a
                    for i, j, k in itertools.product(range(n), repeat=3) for b in base])
    return pts, np.full(3, n * a)


def _fcc_lattice(n, a=40.0):
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    pts = np.array([(np.array([i, j, k]) + b) * a + 0.25 * a
                    for i, j, k in itertools.product(range(n), repeat=3) for b in base])
    return pts, np.full(3, n * a)


def _tie_points(seeds, L):
    """The torus points equidistant (within roundoff) from >= 4 seeds: every Voronoi vertex of the
    periodic arrangement, taken from the stored home cells and folded into the box."""
    flat = FlatTessellation(seeds, L, PER)
    verts = np.vstack([c.vertices + seeds[c.grain_id] for c in flat.cells])
    verts = np.mod(np.round(verts, 8), L)
    verts[verts >= L - 1e-7] = 0.0
    return np.unique(np.round(verts, 7), axis=0)


def _claims(tess, X, L):
    """Number of (grain, image) claims on every torus point of ``X``: ``owns`` is image-exact, so
    each of the 27 translates of a point is asked of every grain."""
    total = np.zeros(len(X), dtype=int)
    for s in itertools.product((-1, 0, 1), repeat=3):
        for i in range(tess.n_grains):
            total += tess.owns(X + np.array(s) * L, i)
    return total


_CASES = {
    "sc2": lambda: _sc_lattice(2),
    "sc3": lambda: _sc_lattice(3),
    "bcc2": lambda: _bcc_lattice(2),
    "fcc2": lambda: _fcc_lattice(2),
}


@pytest.mark.parametrize("cls", [FlatTessellation, PowerTessellation])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_yy9_cospherical_vertices_have_exactly_one_owner(cls, case):
    """A lattice vertex shared by 8 (sc), 8/6 (bcc) or 12 (fcc) cells is claimed once over the torus:
    twice means two grains fill the same position (duplicate atoms), never means a hole."""
    seeds, L = _CASES[case]()
    # the order of the grains must not matter: a permutation puts neighbours of a corner at both
    # ends of the index range (the shape of the failure: no lower-index grain in the face set)
    for perm_seed in range(6):
        perm = _rng(perm_seed).permutation(len(seeds))
        tess = cls(seeds[perm], L, PER)
        X = _tie_points(seeds[perm], L)
        counts = _claims(tess, X, L)
        assert (counts >= 1).all(), f"{case}/{perm_seed}: {int((counts == 0).sum())} unowned vertex(es)"
        assert (counts == 1).all(), (
            f"{case}/{perm_seed}: {int((counts > 1).sum())} of {len(X)} vertices claimed more than once "
            f"(max {int(counts.max())})")


@pytest.mark.parametrize("cls", [FlatTessellation, PowerTessellation])
@pytest.mark.parametrize("case", sorted(_CASES))
def test_yy9_local_owns_equals_the_global_reference_at_ties(cls, case):
    seeds, L = _CASES[case]()
    for perm_seed in range(4):
        perm = _rng(100 + perm_seed).permutation(len(seeds))
        tess = cls(seeds[perm], L, PER)
        X = np.vstack([_tie_points(seeds[perm], L),
                       _rng(perm_seed).uniform(-0.3, 1.3, (400, 3)) * L])
        for i in range(tess.n_grains):
            got = tess.owns(X, i)
            ref = tess._owns_global(X, i)
            assert np.array_equal(got, ref), (
                f"{case}/{perm_seed} grain {i}: {int((got != ref).sum())} / {len(X)} rows differ")


def test_yy9_two_by_two_by_two_corner_is_owned_once():
    """The reported case: the common corner (30, 30, 30) of the 2x2x2 cubic seed lattice.  The grain
    order that exposed it (a diagonal neighbour has the lower index and is not a face neighbour)."""
    seeds, L = _sc_lattice(2)
    perm = np.array([1, 2, 6, 3, 5, 4, 7, 0])
    tess = FlatTessellation(seeds[perm], L, PER)
    X = np.array([[30.0, 30.0, 30.0]])
    owners = [i for i in range(8) if tess.owns(X, i)[0]]
    assert owners == [i for i in range(8) if tess._owns_global(X, i)[0]]
    assert len(owners) == 1


@pytest.mark.parametrize("cls", [FlatTessellation, PowerTessellation])
def test_yy9_owner_agrees_with_grain_of_off_the_ties(cls):
    """Away from the tie set the unique owner IS ``grain_of`` (a tie itself is a KD-tree order in
    ``grain_of`` and the lowest replica index in ``owns``: the two rules only differ on that set)."""
    seeds, L = _bcc_lattice(2)
    tess = cls(seeds, L, PER)
    X = _rng(5).uniform(0.0, 1.0, (3000, 3)) * L
    ties = _tie_points(seeds, L)
    keep = np.min(np.linalg.norm(X[:, None, :] - ties[None, :, :], axis=2), axis=1) > 1e-3
    X = X[keep]
    owner = np.full(len(X), -1)
    for i in range(tess.n_grains):
        m = tess.owns(X, i)
        assert not (owner[m] >= 0).any(), "double ownership off the ties"
        owner[m] = i
    # points of the box are owned by the grain that holds them in the compact frame: compare through
    # the torus (every translate of the query, one of them is claimed)
    claimed = np.zeros(len(X), dtype=int)
    got = np.full(len(X), -1)
    for s in itertools.product((-1, 0, 1), repeat=3):
        for i in range(tess.n_grains):
            m = tess.owns(X + np.array(s) * L, i)
            claimed += m
            got[m] = i
    assert (claimed == 1).all()
    assert np.array_equal(got, tess.grain_of(X))


# ---------------------------------------------------------------------------
# YY-9 (b): GRAINSMITH_NO_NUMBA in _local_owns
# ---------------------------------------------------------------------------

def _local_owns_with_fake_numba(monkeypatch, env):
    """A private copy of ``_local_owns`` executed with a stub ``numba`` whose ``njit`` is the identity:
    the kernel runs as plain Python with its exact semantics, so the numba branch is exercised on a
    machine without numba.  ``env`` is the value of ``GRAINSMITH_NO_NUMBA`` (None: unset)."""
    if env is None:
        monkeypatch.delenv("GRAINSMITH_NO_NUMBA", raising=False)
    else:
        monkeypatch.setenv("GRAINSMITH_NO_NUMBA", env)
    stub = types.ModuleType("numba")
    stub.njit = lambda *a, **k: (lambda f: f)
    name = "grainsmith_tessellation_local_owns_fakenumba"
    spec = importlib.util.spec_from_file_location(name, local_owns_mod.__file__)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "numba", stub)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    assert mod._HAVE_NUMBA and mod._owns_kernel is not None
    return mod


@pytest.mark.parametrize("env,expected", [(None, True), ("0", True), ("", True),
                                          ("1", False), ("true", False), ("YES", False), ("on", False)])
def test_yy9_local_owns_honours_grainsmith_no_numba(monkeypatch, env, expected):
    """``_local_owns._USE_NUMBA`` is what dispatches the kernel; ``provenance`` reports
    ``weighted._USE_NUMBA`` (which reads the variable): a run with ``GRAINSMITH_NO_NUMBA=1`` must not
    still use the numba kernel here."""
    mod = _local_owns_with_fake_numba(monkeypatch, env)
    assert mod._USE_NUMBA is expected


def test_yy9_fake_numba_kernel_equals_the_numpy_path_on_ties(monkeypatch):
    """What can be tested without numba: the kernel source, run as plain Python, is the same mask as the
    NumPy path on the degenerate lattices (the compiled kernel itself is not run here)."""
    mod = _local_owns_with_fake_numba(monkeypatch, None)
    seeds, L = _bcc_lattice(2)
    tess = FlatTessellation(seeds[_rng(3).permutation(len(seeds))], L, PER)
    X = _tie_points(tess.seeds, L)[:300]
    home = int(tess._identity_block * tess._n)
    for i in range(tess.n_grains):
        nbr = tess._cell_nbr_idx[i]
        P = tess._all_pts[nbr]
        tol = 1e-9 * float(L.max())
        args = (X, P, nbr, home + i, tol, len(tess._all_pts), 50_000)
        a = mod.local_owns(*args, use_numba=True, is_mirror=tess._is_mirror[nbr])
        b = mod.local_owns(*args, use_numba=False, is_mirror=tess._is_mirror[nbr])
        assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# O8: PowerTessellation.margin (pin: the min-image reduction about the seed is exact)
# ---------------------------------------------------------------------------

def _brute_power_margin(t, X, i):
    """min over every non-mirror replica j != home of the plane distance of x to the (i, j)
    power bisector, maximised over the 27 periodic translates of x (the one inside the cell)."""
    home = t._identity_block * t._n + i
    ci, wi = t._all_pts[home], t._rep_w[home]
    best = None
    shifts = [np.array(s) * t._L * np.array(t._periodic, float)
              for s in itertools.product((-1, 0, 1), repeat=3)]
    for sh in shifts:
        Y = X + sh
        m = np.full(len(Y), np.inf)
        for j in range(len(t._all_pts)):
            if j == home or t._is_mirror[j]:
                continue
            cj, wj = t._all_pts[j], t._rep_w[j]
            sep = np.linalg.norm(cj - ci)
            d = ((Y - cj) ** 2).sum(1) - wj - (((Y - ci) ** 2).sum(1) - wi)
            m = np.minimum(m, d / (2.0 * sep))
        best = m if best is None else np.maximum(best, m)
    return best


@pytest.mark.parametrize("periodic", [PER, [True, True, False]], ids=["torus", "slab"])
def test_o8_power_margin_is_the_exact_boundary_distance_for_large_weight_spreads(periodic):
    """A power cell lies inside the cube of side L about its own seed (the bisector with its own
    periodic image has the same weight on both sides, so it is the plane at L/2 whatever the
    weight), so the min-image reduction about the seed is exact even where the seed is outside the
    cell.  The margin equals the brute-force boundary distance at every owned point, and owned
    points have margin >= 0, for weight spreads up to the cell scale."""
    L = np.array([60.0, 60.0, 60.0])
    from grainsmith.seeding import seed_grains

    n_seed_outside = 0
    n_checked = 0
    for trial in range(6):
        n = 4 + 2 * trial
        seeds = seed_grains(n, L, periodic, _rng(trial))
        w = _rng(trial + 50).uniform(0.0, 0.6 * L[0] ** 2, n)
        try:
            t = PowerTessellation(seeds, L, periodic, weights=w)
        except Exception:                                     # weights beyond what a diagram allows
            continue
        X = _rng(trial + 7).uniform(0.0, 1.0, (400, 3)) * L
        g = t.grain_of(X)
        for i in range(n):
            n_seed_outside += int(not t.owns(seeds[i:i + 1], i)[0])
            sel = g == i
            if not sel.any():
                continue
            m = t.margin(X[sel], i)
            assert (m >= -1e-9).all()
            np.testing.assert_allclose(m, _brute_power_margin(t, X[sel], i), rtol=0, atol=1e-9)
            n_checked += int(sel.sum())
    assert n_checked > 300
    assert n_seed_outside >= 1, "the fixtures must include a cell that does not contain its seed"


# ---------------------------------------------------------------------------
# YO-11: G6 bounds the slope of the field the warp actually evaluates
# ---------------------------------------------------------------------------

def _warp_shell(field, L, periodic, taper_len=None):
    """A ``WarpTessellation`` with only the attributes ``_interpolate_u`` / ``_displacement`` /
    ``_compute_grad_max`` read (the constructor would also synthesize and guard the field)."""
    from grainsmith.tessellation.warp import WarpTessellation

    w = WarpTessellation.__new__(WarpTessellation)
    w._field = np.asarray(field, dtype=np.float64)
    w._grid_shape = tuple(w._field.shape[1:])
    w._L = np.asarray(L, dtype=np.float64)
    w._periodic = list(periodic)
    w._free_axes = tuple(ax for ax in range(3) if not periodic[ax])
    w._taper_len = float(taper_len) if (taper_len is not None and w._free_axes) else 0.0
    return w


def _slope_of_the_used_field(w, pts, eps):
    """max Frobenius norm of the Jacobian of ``w._displacement`` at ``pts``: one-sided difference
    quotients of the function the tessellation evaluates (``grain_of`` reads exactly this), taken
    inside a single trilinear cell, so they are exact derivatives of the interpolant."""
    base = w._displacement(pts)
    g2 = np.zeros(len(pts))
    for ax in range(3):
        step = np.zeros(3)
        step[ax] = eps
        g2 += np.sum(((w._displacement(pts + step) - base) / eps) ** 2, axis=1)
    return float(np.sqrt(g2.max()))


def test_yo11_nyquist_pattern_is_not_invisible():
    """u_x alternating between +1 and -1 on consecutive voxels (lambda = 2h): the central difference
    of the grid values is 0 everywhere, the trilinear interpolant has slope 2/h in every cell."""
    N = (8, 8, 8)
    L = np.array([16.0, 16.0, 16.0])                       # h = 2
    field = np.zeros((3,) + N)
    field[0] = (-1.0) ** np.arange(8)[:, None, None]
    w = _warp_shell(field, L, PER)
    assert w._compute_grad_max() == pytest.approx(2.0 / 2.0, rel=1e-12)   # 2 * a / h
    # and that is the slope of the interpolant the code evaluates
    rng = _rng(1)
    pts = rng.uniform(0.0, 16.0, (4000, 3))
    ref = _slope_of_the_used_field(w, pts, 1e-4)
    assert ref <= w._compute_grad_max() * (1 + 1e-9)
    assert ref >= 0.99 * w._compute_grad_max()


@pytest.mark.parametrize("m", [3, 5, 6])
def test_yo11_g6_is_the_sup_of_the_interpolant_slope(m):
    """A sinusoid with m periods on 16 voxels (lambda/h = 16/m): the guard must be the true supremum
    over all points of the interpolant (reached at cell vertices), not the central difference
    ``a k cos(...)`` that under-reports by ``cos(k h / 2)``-like factors."""
    N = (16, 4, 4)
    L = np.array([32.0, 8.0, 8.0])                         # h = 2 on every axis
    j = np.arange(16)
    field = np.zeros((3,) + N)
    field[0] = np.sin(2.0 * np.pi * m * j / 16.0)[:, None, None] * 0.4
    w = _warp_shell(field, L, PER)
    got = w._compute_grad_max()
    # reference: dense one-sided slopes of the interpolant at points just inside every cell corner
    h = 2.0
    eps = 1e-6
    corners = np.array([[a, b, c] for a in range(16) for b in range(4) for c in range(4)], float) * h
    inner = corners + 0.5 * h * 1e-3                       # inside the cell above/right of the node
    cell_vertex_ref = _slope_of_the_used_field(w, inner, eps)
    rand = _rng(2).uniform(0.0, 32.0, (20000, 3)) * np.array([1.0, 0.25, 0.25])
    rand_ref = _slope_of_the_used_field(w, rand, eps)
    assert got >= rand_ref * (1 - 1e-6)                    # never an under-estimate (fd step 1e-6)
    assert got == pytest.approx(cell_vertex_ref, rel=2e-3)  # and it IS the supremum
    central = float(np.max(np.abs(np.roll(field[0], -1, 0) - np.roll(field[0], 1, 0))) / (2 * h))
    assert got > central * 1.02                             # the old stencil is lower


def test_yo11_free_axis_taper_peak_between_voxel_centres_is_not_missed():
    """u_z constant, tapered at the walls: the slope peak u0 * 1.5 / D sits at x = D/2, which falls
    between two voxel centres; sampling w' at the centres reports 0.94 of it.  u0 = 1.4, D = 4:
    the true peak 0.525 is above the G6 limit 0.5, the centre samples (0.492) are below."""
    N = (8, 8, 24)
    L = np.array([40.0, 40.0, 120.0])
    field = np.zeros((3,) + N)
    field[2] = 1.4
    D = 4.0
    w = _warp_shell(field, L, [True, True, False], taper_len=D)
    got = w._compute_grad_max(taper_len=D)
    pts = np.column_stack([np.full(40001, 10.0), np.full(40001, 10.0), np.linspace(0.0, 120.0, 40001)])
    ref = _slope_of_the_used_field(w, pts, 1e-6)
    assert ref == pytest.approx(1.4 * 1.5 / D, rel=1e-3)
    assert got >= ref * (1 - 1e-9)
    assert got >= 0.5                                        # the guard now trips, as it must
    assert got <= 1.05 * ref                                 # and it is tight for this field


def test_yo11_free_axis_taper_bound_holds_for_a_random_field():
    """A random field in a slab: the guard is an upper bound on the slope of the tapered interpolant
    at every sampled point (it is a certificate, not a fit), and not far above the measured peak."""
    N = (10, 10, 14)
    L = np.array([30.0, 30.0, 42.0])
    rng = _rng(7)
    field = rng.normal(size=(3,) + N) * 0.35
    D = 9.0
    w = _warp_shell(field, L, [True, True, False], taper_len=D)
    got = w._compute_grad_max(taper_len=D)
    pts = _rng(8).uniform(0.0, 1.0, (60000, 3)) * L
    ref = _slope_of_the_used_field(w, pts, 1e-7)
    assert got >= ref * (1 - 1e-9)
    assert got <= 1.5 * ref


# ---------------------------------------------------------------------------
# YD-4 (warp): the Hurst estimate keeps the mode on the upper band edge
# ---------------------------------------------------------------------------

def test_yd4_estimate_hurst_includes_the_upper_band_edge():
    """A mode at exactly k = 2*pi/l_min is inside the band (``band`` is closed) but the last shell
    bin was open on the right, so it entered no shell.  L = 64, l_min = 8: the six modes (+-8, 0, 0)
    and permutations sit exactly on the edge."""
    from grainsmith.tessellation.warp import estimate_hurst

    n = 32
    L = np.array([64.0, 64.0, 64.0])
    l_min, l_max, nb = 8.0, 32.0, 4
    k1 = np.fft.fftfreq(n) * n / L[0] * 2.0 * np.pi
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    k_lo, k_hi = 2.0 * np.pi / l_max, 2.0 * np.pi / l_min
    amp = np.zeros_like(kmag)
    inband = (kmag >= k_lo) & (kmag <= k_hi)
    amp[inband] = kmag[inband] ** (-(3.0 + 2.0 * 0.6) / 2.0)
    edge = inband & (kmag == k_hi)
    assert edge.sum() == 6                                   # the edge modes exist on this grid
    amp[edge] *= 8.0                                         # make them visible in the fit
    white = np.fft.fftn(_rng(3).standard_normal((n, n, n)))
    field = np.fft.ifftn(white * amp).real[None]

    got = estimate_hurst(field, L, l_min, l_max, n_bins=nb)

    # independent reference with the last shell closed on the right
    power = np.abs(np.fft.fftn(field[0])) ** 2
    edges = np.geomspace(k_lo, k_hi, nb + 1)
    lk, lp = [], []
    for b in range(nb):
        hi = (kmag <= edges[b + 1]) if b == nb - 1 else (kmag < edges[b + 1])
        sel = inband & (power > 0) & (kmag >= edges[b]) & hi
        if sel.any():
            lk.append(np.log(kmag[sel].mean()))
            lp.append(np.log(power[sel].mean()))
    ref = -(np.polyfit(lk, lp, 1)[0] + 3.0) / 2.0
    assert got == pytest.approx(ref, abs=1e-9)


# ---------------------------------------------------------------------------
# YO-12 (b): the boundary between a grain and its own periodic image
# ---------------------------------------------------------------------------

def _two_grain_box(amp=0.05, periodic=None):
    """Two grains in a 30 A box: each cell reaches its own periodic image across the y and z faces
    (a seed at the middle of the box has its image 30 A away on both), and the x faces are shared
    with the other grain."""
    from grainsmith.tessellation.perturbed import PerturbedDistanceTessellation

    box = np.array([30.0, 30.0, 30.0])
    seeds = np.array([[8.0, 15.0, 15.0], [22.0, 15.0, 15.0]])
    return PerturbedDistanceTessellation(
        seeds, box, list(periodic or PER), amplitude=amp, min_seed_distance=14.0,
        rng=_rng(5), grid_size=16, connectivity_check=False, spectrum="gaussian",
        correlation_length=10.0), box


def _brute_margin_with_images(t, X, i):
    """(min over every replica but the nearest replica of grain i of val - val_i) / 2, with
    val = d - A * eta, on the torus: the margin including the boundary with the own image."""
    from grainsmith.tessellation.perturbed import _eta_at

    L, per = t._L, t._periodic
    Xw = np.array(X, dtype=np.float64)
    for ax in range(3):
        if per[ax]:
            Xw[:, ax] = np.mod(Xw[:, ax], L[ax])
    out = np.empty(len(Xw))
    for r, x in enumerate(Xw):
        d = np.linalg.norm(t._rep_seeds - x, axis=1)
        gid = np.arange(len(t._rep_seeds)) % t._n
        eta = _eta_at(gid, np.broadcast_to(x, (len(gid), 3)).copy(), t._color_of_grain, t._fields,
                      L, per, t._grid_shape)
        val = d - t._amplitude * eta
        own = np.where(gid == i)[0]
        home = own[np.argmin(val[own])]
        val[home] = np.inf
        out[r] = (val.min() - (d[home] - t._amplitude * eta[home])) / 2.0
    return out


@pytest.mark.parametrize("use_numba", [False, True], ids=["numpy", "numba-kernel"])
def test_yo12b_margin_sees_the_own_image_boundary(use_numba):
    """Grain 0 reaches the plane y = 0 (= its own image's bisector) 1 A from the point (4, 1, 15):
    the margin there is ~(d_image - d_home)/2 = 1, not the distance to the other grain (~5)."""
    import grainsmith.tessellation.perturbed as perturbed_mod

    t, box = _two_grain_box()
    X = np.array([[4.0, 1.0, 15.0], [4.0, 29.0, 15.0], [4.0, 15.0, 0.5], [6.0, 15.0, 15.0],
                  [4.0, 7.0, 21.0]])
    ref = np.stack([_brute_margin_with_images(t, X, i) for i in range(2)])
    saved = perturbed_mod._USE_NUMBA
    perturbed_mod._USE_NUMBA = use_numba and perturbed_mod._HAVE_NUMBA
    try:
        got = np.stack([t.margin(X, i) for i in range(2)])
    finally:
        perturbed_mod._USE_NUMBA = saved
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)


def test_yo12b_margin_agrees_with_the_brute_force_on_random_systems():
    from grainsmith.tessellation.perturbed import PerturbedDistanceTessellation

    for seed in range(4):
        box = np.array([36.0, 30.0, 30.0])
        n = 3 + seed
        seeds = _rng(seed).uniform(0.0, 1.0, (n, 3)) * box
        try:
            t = PerturbedDistanceTessellation(
                seeds, box, PER, amplitude=0.3, min_seed_distance=7.0, rng=_rng(seed + 9),
                grid_size=16, connectivity_check=False, spectrum="gaussian", correlation_length=10.0)
        except Exception:                                    # seeds closer than the guard allows
            continue
        X = _rng(seed + 20).uniform(-0.2, 1.2, (60, 3)) * box
        for i in range(n):
            np.testing.assert_allclose(t.margin(X, i), _brute_margin_with_images(t, X, i),
                                       rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# YO-12 (a) / B7: the conflict graph must hold every pair that can touch
# ---------------------------------------------------------------------------
#
# Two grains of one colour share one field, so their boundary is the flat bisector.  The colouring
# therefore has to separate every pair that can be in contact for SOME admissible field.  A pair
# (i, j) touches at a point x only if both are within 2*A*ETA_CLIP of the nearest seed distance at x
# ("co-competitive").  With k the flat owner of x (d_k(x) <= r_k):
#     D_ij <= d_i(x) + d_j(x) <= 2 r_k + 4 A E     and     D_ik <= 2 r_k + 2 A E,
# which involves the radius of the THIRD grain k, not only r_i + r_j.

def _legacy_first_order_edges(seeds, L, periodic, flat_radii, a_max):
    """The first-order test (ridge pairs + ``r_i + r_j + 4 A E``) as it was before the third-grain term."""
    from grainsmith.constants import ETA_CLIP
    from grainsmith.tessellation import perturbed as P

    edges = P._flat_conflict_edges(seeds, L, periodic)
    D = P._min_image_dist_matrix(seeds, L, periodic)
    thresh = flat_radii[:, None] + flat_radii[None, :] + 4.0 * a_max * ETA_CLIP
    edges.update((int(i), int(j)) for i, j in np.argwhere(np.triu(D <= thresh, k=1)))
    return edges


def _b7_case(n=80, side=150.0, periodic=(False, False, False), seed=35):
    """N seeds from the library's own seeding in a cube, and everything the graph is built from."""
    from grainsmith.constants import ETA_CLIP, PERTURBED_DISTANCE_SAFETY
    from grainsmith.seeding import seed_grains, wigner_seitz_radius
    from grainsmith.tessellation import perturbed as P

    L = np.full(3, side)
    per = list(periodic)
    seeds = seed_grains(n, L, per, _rng(seed))
    D = P._min_image_dist_matrix(seeds, L, per)
    np.fill_diagonal(D, np.inf)
    msd = min(wigner_seitz_radius(float(np.prod(L)), n), float(D.min()))
    np.fill_diagonal(D, 0.0)
    a_max = PERTURBED_DISTANCE_SAFETY * msd / (2.0 * ETA_CLIP)
    ft = FlatTessellation(seeds, L, per)
    radii = np.array([ft.bounding_radius(i) for i in range(n)])
    return seeds, L, per, msd, a_max, radii, D


def _co_competitive_pairs(seeds, L, per, two_ae, n_grid=40):
    """Pairs that are both within ``two_ae`` of the nearest seed distance at one point of a grid."""
    g = (np.arange(n_grid) + 0.5) * (L[0] / n_grid)
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    d = X[:, None, :] - seeds[None, :, :]
    for ax in range(3):
        if per[ax]:
            d[..., ax] -= np.round(d[..., ax] / L[ax]) * L[ax]
    dist = np.sqrt((d ** 2).sum(axis=2))
    near = (dist - dist.min(axis=1)[:, None]) <= two_ae
    pairs = set()
    for row in np.where(near.sum(axis=1) >= 2)[0]:
        idx = np.where(near[row])[0]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                pairs.add((int(idx[a]), int(idx[b])))
    return pairs


def test_yo12a_conflict_graph_holds_every_co_competitive_pair():
    from grainsmith.constants import ETA_CLIP
    from grainsmith.tessellation import perturbed as P

    seeds, L, per, msd, a_max, radii, _ = _b7_case()
    edges = P.build_conflict_graph(seeds, L, per, radii, a_max)
    pairs = _co_competitive_pairs(seeds, L, per, 2.0 * a_max * ETA_CLIP)
    missing = sorted(p for p in pairs if p not in edges)
    assert not missing, f"co-competitive pairs absent from the conflict graph: {missing}"


def test_yo12a_the_pair_that_touches_through_a_larger_third_grain_is_in_the_graph():
    from grainsmith.tessellation import perturbed as P

    seeds, L, per, msd, a_max, radii, D = _b7_case()
    i, j = 0, 36
    from grainsmith.constants import ETA_CLIP

    first_order = radii[i] + radii[j] + 4.0 * a_max * ETA_CLIP
    assert D[i, j] > first_order, "premise: the first-order radius test does not reach this pair"
    assert (i, j) in P.build_conflict_graph(seeds, L, per, radii, a_max)


def test_yo12a_same_colour_grains_do_not_touch_in_the_guard_ceiling_realization():
    """Grains 0 and 36 share a colour under the first-order graph and touch on the top face of the box
    for the field realised by ``_rng(5089)`` at the guard-ceiling amplitude; that contact would be a
    flat facet between two grains.  Whatever the colouring, a touching pair must not share a colour."""
    from grainsmith.tessellation.perturbed import PerturbedDistanceTessellation

    seeds, L, per, msd, a_max, _, _ = _b7_case()
    t = PerturbedDistanceTessellation(
        seeds, L, per, amplitude=a_max, min_seed_distance=msd, rng=_rng(5089), grid_size=64,
        connectivity_check=False, spectrum="gaussian", correlation_length=6.0)
    i, j = 0, 36
    n = seeds[j] - seeds[i]
    n = n / np.linalg.norm(n)
    mid = 0.5 * (seeds[i] + seeds[j])
    a = np.cross(n, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    uv = _rng(7).uniform(-L[0] / 2, L[0] / 2, (60000, 2))
    Y = mid + uv[:, :1] * a + uv[:, 1:] * b
    Y = Y[np.all((Y >= 0.0) & (Y <= L[0]), axis=1)]
    lab = t.grain_of(Y)
    on = (lab == i) | (lab == j)
    touching = False
    if on.any():
        lm, lp = t.grain_of(Y[on] - 0.05 * n), t.grain_of(Y[on] + 0.05 * n)
        touching = bool(np.any((lm == i) & (lp == j)))
    col = t._color_of_grain
    assert not (touching and col[i] == col[j]), (
        f"grains {i} and {j} touch and share colour {int(col[i])}: a flat facet inside a curved structure")


def _proper(color, edges):
    return all(color[i] != color[j] for i, j in edges)


def test_yo12a_colouring_is_unchanged_wherever_the_first_order_colouring_is_proper():
    """Published realizations depend on the colouring (one field per colour, one random stream), so it
    must not move when the larger graph adds no conflicting edge."""
    from grainsmith.tessellation import perturbed as P

    for n, side, per, seed in [(12, 100.0, (True, True, True), 3), (30, 120.0, (True, True, True), 4),
                               (20, 100.0, (True, True, False), 5)]:
        seeds, L, per_l, msd, a_max, radii, _ = _b7_case(n, side, per, seed)
        first, full = P._conflict_edge_sets(seeds, L, per_l, radii, a_max)
        old = P.greedy_color_grains(n, first)
        if not _proper(old, full):
            continue
        np.testing.assert_array_equal(P.color_conflict_graph(n, first, full), old)


def test_yo12a_repair_moves_only_the_grains_in_conflict_and_leaves_a_proper_colouring():
    from grainsmith.tessellation import perturbed as P

    n = 80
    seeds, L, per, msd, a_max, radii, _ = _b7_case(n)
    first, full = P._conflict_edge_sets(seeds, L, per, radii, a_max)
    old = P.greedy_color_grains(n, first)
    new = P.color_conflict_graph(n, first, full)
    clash = [(i, j) for i, j in full if old[i] == old[j]]
    assert clash, "premise: the established colouring has a monochromatic edge in the larger graph"
    assert _proper(new, full)
    moved = np.flatnonzero(new != old)
    assert 0 < len(moved) <= len(clash)
    assert set(moved.tolist()) <= {v for e in clash for v in e}
    assert int(new.max()) <= int(old.max()) + len(moved)             # a moved grain adds at most one colour
    np.testing.assert_array_equal(new, P.color_conflict_graph(n, first, full))      # deterministic


def test_yo12a_repair_is_a_noop_on_a_proper_colouring_and_never_creates_a_conflict():
    from grainsmith.tessellation import perturbed as P

    edges = {(0, 1), (1, 2), (2, 3), (0, 3), (1, 3)}
    proper = np.array([0, 1, 0, 2], dtype=np.int32)
    np.testing.assert_array_equal(P.repair_coloring(proper, edges), proper)
    bad = np.array([0, 0, 0, 0], dtype=np.int32)
    out = P.repair_coloring(bad, edges)
    assert _proper(out, edges) and bad.tolist() == [0, 0, 0, 0]       # input untouched
    rng = _rng(11)
    for _ in range(20):
        m = 25
        e = {(int(a), int(b)) for a, b in rng.integers(0, m, (60, 2)) if a < b}
        c = rng.integers(0, 3, m).astype(np.int32)
        assert _proper(P.repair_coloring(c, e), e)


def test_yo12a_tessellation_uses_the_repaired_colouring():
    from grainsmith.tessellation import perturbed as P
    from grainsmith.tessellation.perturbed import PerturbedDistanceTessellation

    seeds, L, per, msd, a_max, radii, _ = _b7_case()
    t = PerturbedDistanceTessellation(
        seeds, L, per, amplitude=a_max, min_seed_distance=msd, rng=_rng(1), grid_size=24,
        connectivity_check=False, spectrum="gaussian", correlation_length=15.0)
    first, full = P._conflict_edge_sets(seeds, L, per, radii, a_max)
    np.testing.assert_array_equal(t._color_of_grain, P.color_conflict_graph(len(seeds), first, full))
    assert _proper(t._color_of_grain, full)
