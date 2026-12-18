"""WP-3a (review 3): analysis statistics -- K-3, YY-6, Y-6 handover, YO-4.

Every test here was written RED against the unmodified ``analysis/statistics.py`` first (the finding
reproduced), then the smallest fix was applied.

K-3   a grain that touches its own periodic image is, in the universal cover, an infinite slab / column /
      network: the Wadell sphericity is undefined.  Both old answers were wrong (voxel: Psi = 1.523 for a
      periodic bicrystal, impossible by the isoperimetric inequality; flat: a box-size dependent number built
      from the artificial self-image cut faces).  Such a grain gets Psi = NaN on every path, is left out of
      the sphericity statistics and is counted in a separate ``n_percolating`` row (written only when > 0).
YY-6  ``triple_line_length_flat`` dropped half of L_V on a small torus (two different edges joining the same
      two wrapped nodes collapsed to one key).
Y-6   the twin tessellation hands the physical triple-line length to the statistics.
YO-4  ``faces_per_grain`` reported distinct neighbours, not faces.
"""
from __future__ import annotations

import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from grainsmith.analysis.statistics import (
    compute_statistics,
    equivalent_diameters,
    grain_surface_areas_flat,
    grain_surface_areas_voxel,
    sphericity,
    triple_line_length_flat,
    triple_line_length_voxel,
)
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.single import SingleCrystalTessellation
from grainsmith.tessellation.voxel import VoxelGrid, build_voxel_grid

REPO = Path(__file__).resolve().parents[1]
ALL = [True, True, True]
FREE = [False, False, False]
L40 = np.array([40.0, 40.0, 40.0])


class _Rep:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _greps(n, n_neighbors=1):
    return [_Rep(n_neighbors=n_neighbors) for _ in range(n)]


_BREPS = [_Rep(area_A2=1600.0, misorientation_deg=10.0, character="tilt",
               csl_sigma="", phase_i="", phase_j="")]


def _flat_stats(seeds, L, periodic, **kw):
    tess = FlatTessellation(np.asarray(seeds, dtype=float), np.asarray(L, dtype=float), periodic)
    vols = np.array([c.volume for c in tess.cells])
    st = compute_statistics(tess, vols, _greps(len(vols)), _BREPS, np.asarray(L, dtype=float),
                            periodic, **kw)
    return tess, st


def _vg(lab, L=L40):
    lab = np.ascontiguousarray(lab, dtype=np.int32)
    return VoxelGrid(lab, np.asarray(L, dtype=float), lab.shape, int(lab.max()) + 1)


def _voxel_stats(lab, periodic, n_declared=None, L=L40, **kw):
    vg = _vg(lab, L)
    n = vg.n_grains if n_declared is None else n_declared
    vg.n_grains = n
    vox = float(np.prod(vg.h_vec))
    vols = np.bincount(lab.ravel(), minlength=n).astype(float) * vox
    return vg, vols, compute_statistics(object(), vols, _greps(n, 2), _BREPS, np.asarray(L, float),
                                        periodic, voxel_grid=vg, **kw)


def _slabs_z(n=8, k=2):
    lab = np.zeros((n, n, n), dtype=np.int32)
    edges = np.linspace(0, n, k + 1).astype(int)
    for g in range(k):
        lab[:, :, edges[g]:edges[g + 1]] = g
    return lab


def _cubic_2x2x2(L=20.0):
    c = [L / 4.0, 3.0 * L / 4.0]
    return np.array([[x, y, z] for x in c for y in c for z in c])


def _octant_labels(n=8, shift=0):
    i = (np.arange(n) // (n // 2))
    lab = (i[:, None, None] + 2 * i[None, :, None] + 4 * i[None, None, :]).astype(np.int32)
    if shift:
        lab = np.roll(lab, shift, axis=(0, 1, 2))
    return lab


# ======================================================================================
# K-3  sphericity of percolating grains
# ======================================================================================

def test_k3_flat_periodic_bicrystal_has_no_sphericity_and_counts_both_grains():
    for Lx in (60.0, 120.0):                # the old value depended on the box size (0.7616 -> 0.6909)
        seeds = [[Lx / 4, 20.0, 20.0], [3 * Lx / 4, 20.0, 20.0]]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, st = _flat_stats(seeds, [Lx, 40.0, 40.0], ALL)
        sec = st["sphericity"]
        assert sec["n_percolating"] == 2
        assert "n_unresolved" not in sec
        assert sec["estimator"] == "exact"
        for k in ("mean", "std", "min", "max"):
            assert np.isnan(sec[k]), (Lx, k)
        # grain size is not affected (volumes are exact)
        assert st["grain_size"]["n_grains"] == 2


def test_k3_voxel_periodic_bicrystal_psi_above_one_is_gone():
    lab = _slabs_z(8, 2)
    vg = _vg(lab)
    vols = np.bincount(lab.ravel(), minlength=2) * float(np.prod(vg.h_vec))
    legacy = sphericity(vols, grain_surface_areas_voxel(vg, ALL))
    assert np.all(legacy > 1.0)             # the impossible old answer (1.523)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, st = _voxel_stats(lab, ALL)
    sec = st["sphericity"]
    assert sec["n_percolating"] == 2
    assert np.isnan(sec["mean"]) and np.isnan(sec["min"]) and np.isnan(sec["max"])


def test_k3_percolating_grains_are_excluded_and_compact_grains_keep_their_value():
    """Grain 0 is a compact block, grain 1 is the background around it (percolating), grain 2 is absent
    (unresolved): never counted in both rows."""
    lab = np.ones((8, 8, 8), dtype=np.int32)
    lab[2:6, 2:6, 2:6] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        vg, vols, st = _voxel_stats(lab, ALL, n_declared=3)
    sec = st["sphericity"]
    assert sec["n_percolating"] == 1
    assert sec["n_unresolved"] == 1
    cube = (np.pi / 6.0) ** (1.0 / 3.0)
    assert sec["mean"] == pytest.approx(cube, rel=1e-12) and sec["min"] == sec["max"] == sec["mean"]
    assert list(sec) == ["estimator", "mean", "std", "min", "max", "n_unresolved", "n_percolating"]


def test_k3_every_grain_excluded_leaves_a_well_formed_section_without_warning():
    lab = _slabs_z(8, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, st = _voxel_stats(lab, ALL, n_declared=3)      # grain 2 absent: unresolved
    sec = st["sphericity"]
    assert sec["n_percolating"] == 2 and sec["n_unresolved"] == 1
    assert sec["estimator"] == "voxel"
    assert all(np.isnan(sec[k]) for k in ("mean", "std", "min", "max"))


def test_k3_per_phase_sections_carry_their_own_n_percolating():
    lab = _slabs_z(8, 3)                    # three periodic z-slabs: all percolate
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, _, st = _voxel_stats(lab, ALL, phase_of=np.array([0, 1, 1]), phase_names=["a", "b"])
    assert st["sphericity"]["n_percolating"] == 3
    assert st["sphericity:a"]["n_percolating"] == 1
    assert st["sphericity:b"]["n_percolating"] == 2


def test_k3_no_percolating_grain_keeps_the_section_schema_and_values_bit_for_bit():
    """Compact grains (a 3x3x2 grid, free z): no ``n_percolating`` row, Psi is the unchanged formula."""
    rng = np.random.default_rng(3)
    seeds = [[(i + 0.5) * 20.0 + rng.uniform(-2, 2), (j + 0.5) * 20.0 + rng.uniform(-2, 2),
              (k + 0.5) * 15.0 + rng.uniform(-2, 2)]
             for i in range(3) for j in range(3) for k in range(2)]
    tess, st = _flat_stats(seeds, [60.0, 60.0, 30.0], [True, True, False])
    assert list(st["sphericity"]) == ["estimator", "mean", "std", "min", "max"]
    vols = np.array([c.volume for c in tess.cells])
    psi = sphericity(vols, grain_surface_areas_flat(tess))
    assert st["sphericity"]["mean"] == float(np.mean(psi))
    assert st["sphericity"]["min"] == float(np.min(psi))
    assert np.all(np.isfinite(psi)) and np.all(psi < 1.0)


# ---- the winding-number criterion (voxel) ----------------------------------------------------------------

def _perc(lab, periodic):
    from grainsmith.analysis.statistics import percolating_grains_voxel
    return [bool(v) for v in percolating_grains_voxel(_vg(lab), periodic)]


def test_k3_voxel_slabs_percolate_exactly_through_their_periodic_axes():
    lab = _slabs_z(8, 2)
    assert _perc(lab, ALL) == [True, True]
    assert _perc(lab, [True, True, False]) == [True, True]          # the slab spans x and y
    assert _perc(lab, [False, False, True]) == [False, False]       # z wraps onto the OTHER slab
    assert _perc(lab, FREE) == [False, False]


def test_k3_voxel_columns_percolate_only_along_their_axis():
    lab = np.zeros((8, 8, 8), dtype=np.int32)
    lab[4:, :4, :] = 1
    lab[:4, 4:, :] = 2
    lab[4:, 4:, :] = 3
    assert _perc(lab, ALL) == [True] * 4                            # each column spans z
    assert _perc(lab, [True, True, False]) == [False] * 4           # x, y wrap only onto other columns


def test_k3_a_compact_grain_cut_by_the_periodic_wall_is_not_percolating():
    """The pitfall of the cheap test ``lab[0] == lab[-1]``: grains straddling the walls satisfy it."""
    lab = _octant_labels(8, shift=2)
    assert np.any(lab[0] == lab[-1])         # the cheap test would call these grains percolating
    assert _perc(lab, ALL) == [False] * 8


def test_k3_a_ball_on_the_box_corner_is_compact_its_background_percolates():
    n = 12
    idx = np.arange(n)
    d = np.minimum(idx, n - idx).astype(float)                      # periodic distance to the corner
    r2 = d[:, None, None] ** 2 + d[None, :, None] ** 2 + d[None, None, :] ** 2
    lab = (r2 > 3.2 ** 2).astype(np.int32)                          # 0 = ball (8 wall pieces), 1 = background
    assert 0 < np.count_nonzero(lab == 0) < lab.size // 4
    assert _perc(lab, ALL) == [False, True]


def test_k3_a_helical_loop_through_a_chain_of_components_is_found_by_its_winding():
    """A staircase of voxels closing on itself through the walls with winding (1, 1, 0): the loop is
    one grain made of two face-connected pieces; the conflict between the winding assigned to the second
    piece along x and along y is the only evidence of the self contact."""
    n = 8
    lab = np.ones((n, n, n), dtype=np.int32)
    for i in range(n):
        lab[i, i, 0] = 0
        lab[(i + 1) % n, i, 0] = 0
    assert _perc(lab, ALL)[0] is True
    assert _perc(lab, [True, False, False])[0] is False             # y free: the loop does not close


def test_k3_one_grain_filling_the_box_and_degenerate_axis_lengths():
    assert _perc(np.zeros((6, 6, 6), dtype=np.int32), ALL) == [True]
    assert _perc(np.zeros((6, 6, 6), dtype=np.int32), FREE) == [False]
    lab = np.zeros((1, 6, 6), dtype=np.int32)                       # one voxel along x: touches itself
    assert _perc(lab, [True, False, False]) == [True]
    lab2 = np.zeros((2, 6, 6), dtype=np.int32)                      # two voxels along x, same grain: wraps
    assert _perc(lab2, [True, False, False]) == [True]


def _tiling_oracle(lab, periodic, n_lab, reach=2):
    """Independent percolation test: tile the grain mask periodically (``2 reach + 1`` copies per periodic
    axis), label the 6-connected components of the tiling, and look for a voxel connected to its own
    translate by a lattice vector with components in ``[-reach, reach]``."""
    from scipy.ndimage import label
    shape = np.array(lab.shape)
    out = np.zeros(n_lab, dtype=bool)
    reps = [2 * reach + 1 if p else 1 for p in periodic]
    offs = [reach * shape[a] if periodic[a] else 0 for a in range(3)]
    windings = [w for w in product(*[range(-reach, reach + 1) if p else range(1) for p in periodic])
                if w != (0, 0, 0)]
    for g in range(n_lab):
        mask = lab == g
        if not mask.any():
            continue
        cc, _ = label(np.tile(mask, reps))
        ids = cc[tuple(slice(offs[a], offs[a] + shape[a]) for a in range(3))]
        for w in windings:
            sh = tuple(slice(offs[a] + w[a] * shape[a], offs[a] + (w[a] + 1) * shape[a]) for a in range(3))
            if np.any((ids > 0) & (ids == cc[sh])):
                out[g] = True
                break
    return out


def test_k3_voxel_winding_search_matches_an_independent_tiling_oracle():
    """Arbitrary label fields (grains cut by the walls in every way, many components per grain, helices):
    the winding-number search and the brute-force periodic tiling agree on every grain, for every choice
    of periodic axes."""
    from scipy.ndimage import gaussian_filter

    from grainsmith.analysis.statistics import percolating_grains_voxel
    rng = np.random.default_rng(20261209)
    n_checked = n_perc = 0
    for trial in range(30):
        shape = tuple(int(rng.integers(6, 12)) for _ in range(3))
        n_cls = int(rng.integers(1, 9))
        kind = trial % 3
        if kind == 0:        # nearest seed WITHOUT periodic distance: walls cut grains arbitrarily
            pts = rng.uniform(0, 1, size=(n_cls, 3)) * np.array(shape)
            g = np.stack(np.meshgrid(*[np.arange(s) + 0.5 for s in shape], indexing="ij"), -1)
            lab = ((g[..., None, :] - pts) ** 2).sum(-1).argmin(-1)
        elif kind == 1:      # smooth periodic random field cut into classes
            f = gaussian_filter(rng.normal(size=shape), sigma=1.2, mode="wrap")
            lab = np.digitize(f, np.quantile(f, np.linspace(0, 1, n_cls + 1)[1:-1])) if n_cls > 1 \
                else np.zeros(shape)
        else:                # voxel noise: very many components per grain
            lab = rng.integers(0, max(2, n_cls), size=shape)
        lab = np.ascontiguousarray(lab, dtype=np.int32)
        n_lab = int(lab.max()) + 1
        for periodic in (ALL, [True, True, False], [True, False, False], [False, True, True]):
            got = percolating_grains_voxel(VoxelGrid(lab, np.array(shape, dtype=float), shape, n_lab), periodic)
            want = _tiling_oracle(lab, periodic, n_lab)
            assert np.array_equal(got, want), (trial, shape, periodic, got, want)
            n_checked += n_lab
            n_perc += int(want.sum())
    assert n_perc > n_checked // 10          # the comparison has both outcomes in quantity
    assert n_perc < n_checked - n_checked // 10


def _percolating_voxel_reference(vg, periodic):
    """The first implementation of ``percolating_grains_voxel`` (one sparse graph over ALL candidate voxels:
    ~6 index pairs per voxel, +3.6 to +6.4 GB at 384^3), kept here verbatim as the reference that the
    bounding-box implementation must reproduce exactly."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lab = np.asarray(vg.labels)
    n_lab = max(int(vg.n_grains), int(lab.max()) + 1 if lab.size else 0)
    out = np.zeros(n_lab, dtype=bool)
    wrap = []
    cand_labels = []
    for ax in range(3):
        if not periodic[ax]:
            continue
        lo = np.take(lab, 0, axis=ax)
        hi = np.take(lab, lab.shape[ax] - 1, axis=ax)
        same = lo == hi
        if same.any():
            wrap.append((ax, same))
            cand_labels.append(np.unique(lo[same]))
    if not wrap:
        return out[:vg.n_grains]
    flag = np.zeros(n_lab, dtype=bool)
    flag[np.concatenate(cand_labels)] = True
    cand = flag[lab]
    vid = np.full(lab.shape, -1, dtype=np.int32)
    n_cand = int(np.count_nonzero(cand))
    vid[cand] = np.arange(n_cand, dtype=np.int32)
    rows, cols = [], []
    for ax in range(3):
        lo_sl = [slice(None)] * 3
        hi_sl = [slice(None)] * 3
        lo_sl[ax] = slice(0, -1)
        hi_sl[ax] = slice(1, None)
        lo_ix, hi_ix = tuple(lo_sl), tuple(hi_sl)
        m = cand[lo_ix] & (lab[lo_ix] == lab[hi_ix])
        rows.append(vid[lo_ix][m])
        cols.append(vid[hi_ix][m])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n_cand, n_cand))
    del rows, cols, r, c
    _, comp = connected_components(graph, directed=False)
    adj = {}
    grain_of_comp = {}
    for ax, same in wrap:
        a_c = comp[np.take(vid, lab.shape[ax] - 1, axis=ax)[same]]
        b_c = comp[np.take(vid, 0, axis=ax)[same]]
        g = np.take(lab, 0, axis=ax)[same]
        edges = np.unique(np.stack([a_c, b_c, g], axis=1), axis=0)
        for a_i, b_i, g_i in edges.tolist():
            adj.setdefault(a_i, []).append((b_i, ax, +1))
            adj.setdefault(b_i, []).append((a_i, ax, -1))
            grain_of_comp[a_i] = grain_of_comp[b_i] = g_i
    winding = {}
    for root in adj:
        if root in winding:
            continue
        winding[root] = (0, 0, 0)
        stack = [root]
        while stack:
            a_i = stack.pop()
            w = winding[a_i]
            for b_i, ax, sgn in adj[a_i]:
                wb = w[:ax] + (w[ax] + sgn,) + w[ax + 1:]
                known = winding.get(b_i)
                if known is None:
                    winding[b_i] = wb
                    stack.append(b_i)
                elif known != wb:
                    out[grain_of_comp[a_i]] = True
    return out[:vg.n_grains]


_PERIODIC_CHOICES = (ALL, [True, True, False], [True, False, False], [False, True, True],
                     [False, False, True], FREE)


def _voronoi_labels(rng, n, n_seeds):
    """Periodic Voronoi label field of ``n_seeds`` random seeds on an n^3 grid (exact periodic distance)."""
    from scipy.spatial import cKDTree
    seeds = rng.uniform(0.0, 1.0, size=(n_seeds, 3))
    g = (np.arange(n) + 0.5) / n
    x = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return np.ascontiguousarray(cKDTree(seeds, boxsize=1.0).query(x)[1].reshape(n, n, n), dtype=np.int32)


def test_k3_voxel_bbox_implementation_equals_the_reference_on_random_and_voronoi_fields():
    """The per-grain bounding-box search must give exactly the booleans of the whole-grid sparse-graph
    reference: arbitrary label fields (walls cut grains in every way, many components, helices, absent
    labels) and periodic Voronoi fields, for every choice of periodic axes."""
    from scipy.ndimage import gaussian_filter

    from grainsmith.analysis.statistics import percolating_grains_voxel
    rng = np.random.default_rng(20261210)
    n_checked = n_perc = 0

    def check(lab, n_grains):
        nonlocal n_checked, n_perc
        vg = VoxelGrid(lab, np.array(lab.shape, dtype=float), lab.shape, n_grains)
        for periodic in _PERIODIC_CHOICES:
            got = percolating_grains_voxel(vg, periodic)
            want = _percolating_voxel_reference(vg, periodic)
            assert got.dtype == bool and got.shape == (n_grains,)
            assert np.array_equal(got, want), (lab.shape, periodic, got, want)
            n_checked += n_grains
            n_perc += int(want.sum())

    for trial in range(48):
        shape = tuple(int(rng.integers(1 if trial % 16 == 0 else 3, 13)) for _ in range(3))
        n_cls = int(rng.integers(1, 9))
        kind = trial % 3
        if kind == 0:
            pts = rng.uniform(0, 1, size=(n_cls, 3)) * np.array(shape)
            g = np.stack(np.meshgrid(*[np.arange(s) + 0.5 for s in shape], indexing="ij"), -1)
            lab = ((g[..., None, :] - pts) ** 2).sum(-1).argmin(-1)
        elif kind == 1:
            f = gaussian_filter(rng.normal(size=shape), sigma=1.2, mode="wrap")
            lab = np.digitize(f, np.quantile(f, np.linspace(0, 1, n_cls + 1)[1:-1])) if n_cls > 1 \
                else np.zeros(shape)
        else:
            lab = rng.integers(0, max(2, n_cls), size=shape)
        lab = np.ascontiguousarray(lab, dtype=np.int32)
        check(lab, int(lab.max()) + 1 + (trial % 4))       # declared grains that own no voxel
    for n, n_seeds in ((16, 2), (20, 3), (24, 4), (24, 6), (28, 8), (32, 10), (32, 14), (40, 20)):
        for _ in range(3):
            check(_voronoi_labels(rng, n, n_seeds), n_seeds)
    assert n_perc > n_checked // 10 and n_perc < n_checked - n_checked // 10


def _octants_cut_by_the_walls(n):
    """8 compact cubes whose boundaries sit at n/4 and 3n/4, so that one of them straddles all three
    periodic walls (its non-wrapped bounding box is the whole box), plus one percolating slab."""
    i = np.arange(n) // (n // 2)
    lab = (i[:, None, None] + 2 * i[None, :, None] + 4 * i[None, None, :]).astype(np.int32)
    lab = np.ascontiguousarray(np.roll(lab, n // 4, axis=(0, 1, 2)))
    lab[:, n // 2:n // 2 + 8, :] = 8                    # a slab: percolates along x and z
    return lab


def test_k3_voxel_percolation_search_memory_is_bounded_by_the_grain_bounding_box():
    """Peak extra memory of the search (tracemalloc traces numpy buffers) must stay a small multiple of the
    label array, not a multiple of the number of voxels: the first implementation built a sparse graph over
    every candidate voxel (25.6 x the labels at 160^3, measured: row/col lists, COO, CSR and its transpose;
    the bounding-box search: 1.3 x)."""
    import tracemalloc

    from grainsmith.analysis.statistics import percolating_grains_voxel
    n = 160
    lab = _octants_cut_by_the_walls(n)
    vg = VoxelGrid(lab, np.array([float(n)] * 3), lab.shape, 9)
    tracemalloc.start()
    try:
        got = percolating_grains_voxel(vg, ALL)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert list(got) == [False] * 8 + [True]
    assert peak <= MEM_BOUND_FACTOR * lab.nbytes, (peak / lab.nbytes)


MEM_BOUND_FACTOR = 3.0        # new: 1.27 x, first implementation: 25.6 x (160^3 octant field)


def test_k3_flat_criterion_is_the_self_image_face():
    from grainsmith.analysis.statistics import percolating_grains_flat
    t = FlatTessellation(_cubic_2x2x2(20.0), np.array([20.0] * 3), ALL)
    assert list(percolating_grains_flat(t)) == [False] * 8
    t2 = FlatTessellation(np.array([[10.0, 20.0, 20.0], [30.0, 20.0, 20.0]]), L40, ALL)
    assert list(percolating_grains_flat(t2)) == [True, True]
    # a film: periodic xy, free z.  An x-split of the film leaves every grain spanning y
    t3 = FlatTessellation(np.array([[10.0, 20.0, 10.0], [30.0, 20.0, 10.0]]),
                          np.array([40.0, 40.0, 20.0]), [True, True, False])
    assert list(percolating_grains_flat(t3)) == [True, True]


@pytest.mark.parametrize("n_grains", [2, 3, 4, 6, 8, 10, 14])
def test_k3_flat_and_voxel_criteria_agree_on_the_same_geometry(n_grains):
    """Random periodic Voronoi configurations: the exact flat criterion (a self-image face) and the voxel
    winding search give the same flags.  They can differ only below the voxel resolution (a self contact
    smaller than a voxel face, or a gap thinner than a voxel: ~0.3 % of the grains of 30 random 40 A
    configurations per N at 64 voxels); the cases here are pinned deterministic
    seeds clear of that."""
    from grainsmith.analysis.statistics import percolating_grains_flat, percolating_grains_voxel
    n_perc = 0
    for s in range(5):
        rng = np.random.default_rng(1000 * n_grains + s)
        t = FlatTessellation(rng.uniform(0.0, 40.0, size=(n_grains, 3)), L40, ALL)
        pf = percolating_grains_flat(t)
        pv = percolating_grains_voxel(build_voxel_grid(t, L40, 64), ALL)
        assert np.array_equal(pf, pv), (n_grains, s, pf, pv)
        n_perc += int(pf.sum())
    if n_grains <= 8:
        assert n_perc > 0                  # the comparison is not vacuous


# ---- single crystal ---------------------------------------------------------------------------------------

def _single_stats(periodic, box=(36.15, 36.15, 36.15)):
    L = np.array(box)
    tess = SingleCrystalTessellation(L, periodic)
    vols = np.array([tess.total_volume()])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return compute_statistics(tess, vols, _greps(1, 0), [], L, periodic)


@pytest.mark.parametrize("periodic", [[True, True, True], [True, False, False], [False, False, True],
                                      [True, True, False]])
def test_k3_single_crystal_with_a_periodic_axis_has_no_sphericity(periodic):
    sec = _single_stats(periodic)["sphericity"]
    assert sec["n_percolating"] == 1
    assert all(np.isnan(sec[k]) for k in ("mean", "std", "min", "max"))


def test_k3_free_single_crystal_keeps_the_exact_parallelepiped_value():
    sec = _single_stats(FREE)["sphericity"]
    assert "n_percolating" not in sec
    assert sec["mean"] == pytest.approx((np.pi / 6.0) ** (1.0 / 3.0), rel=1e-12)
    # a non-cubic free box: Psi = pi^(1/3) (6V)^(2/3) / A
    a, b, c = 20.0, 30.0, 50.0
    sec2 = _single_stats(FREE, (a, b, c))["sphericity"]
    expect = np.pi ** (1 / 3) * (6 * a * b * c) ** (2 / 3) / (2 * (a * b + b * c + a * c))
    assert sec2["mean"] == pytest.approx(expect, rel=1e-12)


def test_k3_golden_config_all_four_grains_percolate(tmp_path, monkeypatch):
    """The author's note: golden_config (N = 4, 40^3 periodic) becomes 4/4 percolating."""
    from grainsmith.config.resolve import load_config
    from grainsmith.pipeline import run
    monkeypatch.chdir(tmp_path)
    res = run(load_config(REPO / "tests" / "data" / "golden" / "golden_config.yaml"))
    sec = res.statistics["sphericity"]
    assert sec["n_percolating"] == 4
    assert all(np.isnan(sec[k]) for k in ("mean", "std", "min", "max"))
    rows = (res.outdir / "statistics.csv").read_text(encoding="utf-8").splitlines()
    assert "sphericity,n_percolating,4" in rows and "sphericity,mean,nan" in rows
    assert res.statistics["topology"]["faces_per_grain_mean"] > 0.0


# ======================================================================================
# YY-6  triple-line length on a small torus
# ======================================================================================

def test_yy6_cubic_2x2x2_torus_flat_equals_voxel_equals_240():
    """8 cubes of side 10 on a 20 A torus: 24 distinct edges of 10 A, every one a 4-grain junction.
    The edges [0, L/2] and [L/2, L = 0] join the same two wrapped nodes: they are two edges."""
    L = np.array([20.0] * 3)
    t = FlatTessellation(_cubic_2x2x2(20.0), L, ALL)
    flat = triple_line_length_flat(t, L, ALL)
    lab = _octant_labels(8)
    vox = triple_line_length_voxel(_vg(lab, L), ALL)
    assert vox == pytest.approx(240.0, rel=1e-12)
    assert flat == pytest.approx(240.0, rel=1e-9)
    vols = np.array([c.volume for c in t.cells])
    st = compute_statistics(t, vols, _greps(8, 3), _BREPS, L, ALL)
    assert st["triple_junctions"]["length_total_A"] == pytest.approx(240.0, rel=1e-9)
    assert st["triple_junctions"]["L_V_per_A2"] == pytest.approx(240.0 / 20.0 ** 3, rel=1e-9)


def test_yy6_the_old_pins_still_hold():
    """Bicrystal: no junction; three columns: exactly 6 Lz (the torus Euler formula, test_statistics)."""
    t = FlatTessellation(np.array([[20.0, 20.0, 10.0], [20.0, 20.0, 30.0]]), L40, ALL)
    assert triple_line_length_flat(t, L40, ALL) == 0.0
    t3 = FlatTessellation(np.array([[5.0, 7.0, 20.0], [25.0, 13.0, 20.0], [14.0, 31.0, 20.0]]), L40, ALL)
    assert triple_line_length_flat(t3, L40, ALL) == pytest.approx(240.0, rel=1e-9)


@pytest.mark.parametrize("n_grains", [14, 50])
def test_yy6_generic_configurations_keep_the_endpoint_keyed_length(n_grains):
    """In a generic (large) configuration nothing collapses: the midpoint does not split an edge."""
    rng = np.random.default_rng(n_grains)
    t = FlatTessellation(rng.uniform(0.0, 60.0, size=(n_grains, 3)), np.array([60.0] * 3), ALL)
    flat = triple_line_length_flat(t, np.array([60.0] * 3), ALL)
    # guard (green before and after): edges that are unique by their endpoints keep the old length bit
    # for bit -- the midpoint only separates edges that the endpoint key merged
    from grainsmith.analysis import statistics as S
    legacy = _legacy_endpoint_key_length(S, t, np.array([60.0] * 3), ALL)
    assert flat == pytest.approx(legacy, rel=1e-12)


def _legacy_endpoint_key_length(S, tess, L, periodic):
    """The pre-fix estimator (endpoint pair only), reproduced here as the reference for edges that are
    unique by their endpoints."""
    from grainsmith.constants import EULER_TOL
    tol = EULER_TOL * float(np.max(L))
    n_q = [max(1, int(round(L[a] / tol))) for a in range(3)]

    def key(v):
        return tuple((int(round((v[a] % L[a]) / tol)) % n_q[a]) if periodic[a] else int(round(v[a] / tol))
                     for a in range(3))
    edges = {}
    for cell in tess.cells:
        for f in cell.faces:
            if f.neighbor_id < 0:
                continue
            m = len(f.vertices)
            for k in range(m):
                a, b = f.vertices[k], f.vertices[(k + 1) % m]
                ln = float(np.linalg.norm(b - a))
                if ln < tol:
                    continue
                ka, kb = key(a), key(b)
                ek = (ka, kb) if ka <= kb else (kb, ka)
                rec = edges.setdefault(ek, (ln, set()))
                rec[1].add(cell.grain_id)
                rec[1].add(int(f.neighbor_id))
    return float(sum(ln for ln, g in edges.values() if len(g) >= 3))


# ======================================================================================
# Y-6 handover  twin tessellations
# ======================================================================================

def test_y6_statistics_use_the_physical_triple_line_length_of_a_twin_tessellation():
    t = FlatTessellation(np.array([[5.0, 7.0, 20.0], [25.0, 13.0, 20.0], [14.0, 31.0, 20.0]]), L40, ALL)
    vols = np.array([c.volume for c in t.cells])
    plain = compute_statistics(t, vols, _greps(3, 2), _BREPS, L40, ALL)["triple_junctions"]
    assert plain["length_total_A"] == pytest.approx(240.0, rel=1e-9)        # existing edge count
    t.triple_line_length_A = 123.5
    tj = compute_statistics(t, vols, _greps(3, 2), _BREPS, L40, ALL)["triple_junctions"]
    assert tj == {"estimator": "exact", "length_total_A": 123.5, "L_V_per_A2": 123.5 / 40.0 ** 3}
    t.triple_line_length_A = 0.0                                              # 0.0 is a value, not 'absent'
    tj0 = compute_statistics(t, vols, _greps(3, 2), _BREPS, L40, ALL)["triple_junctions"]
    assert tj0["length_total_A"] == 0.0
    t.triple_line_length_A = None                                             # None: the existing path
    again = compute_statistics(t, vols, _greps(3, 2), _BREPS, L40, ALL)["triple_junctions"]
    assert again == plain


def _build_twin_sc(families):
    from types import SimpleNamespace as NS

    from grainsmith.tessellation.twins import commensurate as comm
    from grainsmith.tessellation.twins.params import TwinParams
    from tests.twins_commensurate_common import A_CU
    cfg = NS(kind="single_crystal", cells=[12, 12, 12], random_families=None, lateral_cells=None,
             layers=None, families=[NS(**f) for f in families])
    params = TwinParams(a=A_CU, f3_target=None)
    plan = comm.make_plan(cfg, A_CU, params.s_min)
    return comm.build_commensurate(plan, cfg, params, np.random.default_rng(0)), A_CU


def test_y6_twin_pieces_report_the_physical_line_not_the_ghost_lines_of_the_pieces():
    res, a = _build_twin_sc([dict(grain=0, variant="111", period_layers=12, thickness_layers=6,
                                  offset_layers=0)])
    L = np.array([12 * a] * 3)
    t = res.tess
    vols = np.array([c.volume for c in t.cells])
    assert triple_line_length_flat(t, L, ALL) > 0.0                     # ghost lines at the box faces
    tj = compute_statistics(t, vols, _greps(len(vols), 2), _BREPS, L, ALL)["triple_junctions"]
    assert tj["estimator"] == "exact"
    assert tj["length_total_A"] == 0.0 and tj["L_V_per_A2"] == 0.0     # parallel lamellae: no triple line
    res2, a = _build_twin_sc([dict(grain=0, variant="111", period_layers=12, thickness_layers=6, offset_layers=0),
                              dict(grain=0, variant="-111", period_layers=12, thickness_layers=6,
                                   offset_layers=0)])
    t2 = res2.tess
    vols2 = np.array([c.volume for c in t2.cells])
    tj2 = compute_statistics(t2, vols2, _greps(len(vols2), 2), _BREPS, L, ALL)["triple_junctions"]
    assert tj2["length_total_A"] == pytest.approx(8 * a * 12 * np.sqrt(2.0), rel=1e-9)


def _twin_example_stats(name, tmp_path, monkeypatch):
    import yaml

    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    raw = yaml.safe_load((REPO / "examples" / "twins" / name).read_text(encoding="utf-8"))
    raw["output"]["directory"] = str(tmp_path / "out")
    raw.setdefault("meta", {})["verbose"] = 0
    monkeypatch.chdir(tmp_path)
    return run(resolve_config(raw)).statistics


def test_y6_example_single_crystal_twins_has_no_triple_line(tmp_path, monkeypatch):
    st = _twin_example_stats("cu_commensurate_single_crystal_twins.yaml", tmp_path, monkeypatch)
    assert st["triple_junctions"]["estimator"] == "exact"
    assert st["triple_junctions"]["length_total_A"] == 0.0              # was 158.95 (ghost lines)


def test_y6_example_s5_twins_physical_triple_line_length(tmp_path, monkeypatch):
    st = _twin_example_stats("cu_commensurate_bicrystal_s5_twins.yaml", tmp_path, monkeypatch)
    assert st["triple_junctions"]["length_total_A"] == pytest.approx(383.51, abs=0.01)   # was 965.76


# ======================================================================================
# YO-4  faces per grain
# ======================================================================================

def test_yo4_periodic_bicrystal_has_two_faces_per_grain_not_one():
    """The two grains are each other's neighbour through TWO distinct periodic images (z = L/2 and
    z = 0 = L): two faces per grain; the four self-image faces (x, y) are no grain faces."""
    seeds = [[20.0, 20.0, 10.0], [20.0, 20.0, 30.0]]
    tess, st = _flat_stats(seeds, L40, ALL)
    assert all(len([f for f in c.faces if f.neighbor_id == c.grain_id]) == 4 for c in tess.cells)
    assert st["topology"] == {"faces_per_grain_mean": 2.0, "faces_per_grain_min": 2,
                              "faces_per_grain_max": 2, "n_grains_with_2_faces": 2}


def test_yo4_cubic_2x2x2_has_six_faces_but_three_distinct_neighbours():
    t, st = _flat_stats(_cubic_2x2x2(20.0), [20.0] * 3, ALL)
    assert st["topology"]["n_grains_with_6_faces"] == 8
    assert st["topology"]["faces_per_grain_mean"] == 6.0
    assert len(t.adjacency()) == 12                                     # 8 grains x 3 neighbours / 2


def test_yo4_flat_path_is_exact_from_the_cells_not_from_the_reports():
    seeds = [[20.0, 20.0, 10.0], [20.0, 20.0, 30.0]]
    tess = FlatTessellation(np.array(seeds), L40, ALL)
    vols = np.array([c.volume for c in tess.cells])
    st = compute_statistics(tess, vols, _greps(2, 99), _BREPS, L40, ALL)
    assert st["topology"]["faces_per_grain_max"] == 2


def test_yo4_wall_faces_and_self_image_faces_are_not_grain_faces():
    # film: periodic xy, free z; x-split.  Each grain: 2 contact faces (x = 20 and x = 0 = 40), 2 y self
    # image faces, 2 wall faces (z).
    t, st = _flat_stats([[10.0, 20.0, 10.0], [30.0, 20.0, 10.0]], [40.0, 40.0, 20.0], [True, True, False])
    for c in t.cells:
        kinds = sorted(("wall" if f.neighbor_id < 0 else "self" if f.neighbor_id == c.grain_id else "gb")
                       for f in c.faces)
        assert kinds == ["gb", "gb", "self", "self", "wall", "wall"]
    assert st["topology"]["n_grains_with_2_faces"] == 2
    # a single grain meets only itself: no faces
    t1, st1 = _flat_stats([[20.0, 20.0, 20.0]], L40, ALL)
    assert st1["topology"]["faces_per_grain_max"] == 0 and st1["topology"]["n_grains_with_0_faces"] == 1


def test_yo4_voxel_path_keeps_the_distinct_neighbour_count():
    lab = _octant_labels(8, shift=2)
    _, _, st = _voxel_stats(lab, ALL)             # stub reports: n_neighbors = 2 for every grain
    assert st["topology"] == {"faces_per_grain_mean": 2.0, "faces_per_grain_min": 2,
                              "faces_per_grain_max": 2, "n_grains_with_2_faces": 8}


def test_yo4_faces_equal_distinct_face_neighbours_when_every_pair_touches_once():
    """Generic jittered 3x3x3 arrangement (3 grains per axis: a pair never meets through two images): F is
    the number of distinct neighbours that the cell faces themselves name."""
    rng = np.random.default_rng(5)
    seeds = [[(i + 0.5) * 20.0 + rng.uniform(-1, 1), (j + 0.5) * 20.0 + rng.uniform(-1, 1),
              (k + 0.5) * 20.0 + rng.uniform(-1, 1)]
             for i, j, k in product(range(3), repeat=3)]
    t, st = _flat_stats(seeds, [60.0] * 3, ALL)
    faces = np.array([sum(1 for f in c.faces if f.neighbor_id >= 0 and f.neighbor_id != c.grain_id)
                      for c in t.cells])
    named = np.array([len({f.neighbor_id for f in c.faces if f.neighbor_id >= 0
                           and f.neighbor_id != c.grain_id}) for c in t.cells])
    assert np.array_equal(faces, named)
    assert st["topology"]["faces_per_grain_mean"] == float(np.mean(faces))
    assert st["topology"]["faces_per_grain_max"] == int(faces.max())


def test_unaffected_helpers_are_still_exported():
    assert equivalent_diameters(np.array([np.pi / 6.0]))[0] == pytest.approx(1.0)
