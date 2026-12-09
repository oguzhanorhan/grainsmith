"""Review-3 WP-3c: the flat-Voronoi adjacency is the set of grain pairs that share a
positive-area face -- no ghost pairs from the truncated replica set.

Root cause (``FlatTessellation._build_adjacency``): the Voronoi diagram is computed on the
3^k replica set (translations on periodic axes, wall mirrors on free axes) and the adjacency was
taken from EVERY Qhull ridge between two replica points.  The replicas on the outer shell of that
set are truncated (the points beyond them are missing), so their cells are too large and touch
cells they do not touch in the real tiling: the ridge between two outer replicas of grains a and
b made (a, b) an "adjacent pair" although no home cell has a face with the other.  The pair then
appeared as a zero-area ``undefined`` row of ``boundaries.csv`` and inflated ``n_neighbors``,
``n_boundaries`` and every number-weighted boundary summary (flat N = 50 in a 70 A periodic box:
470 rows, 87 of them ghosts; N = 14: 4 of 84).

What is pinned here
-------------------
* ``adjacency()`` equals the set of pairs that a home cell reports as a positive-area face with a
  grain neighbour (``cells[i].faces``: ``neighbor_id >= 0``, not the grain itself), for periodic,
  slab [T, T, F] and fully free boxes and N = 2 ... 50;
* the same set comes out of an INDEPENDENT oracle (own replica construction on a 5^k set, which a
  home cell cannot see the truncation of; own polygon area; nothing imported from the module under
  test), so the check does not share a possible error with ``cells``;
* mirror (wall) contacts and a grain's own periodic image are not pairs;
* end to end: ``boundaries.csv`` of a flat N = 50 run has no zero-area row, one row per
  true pair, and ``grains.csv`` ``n_neighbors`` is the number of distinct neighbour grains.
"""
from __future__ import annotations

import csv
import itertools

import numpy as np
import pytest
from scipy.spatial import Voronoi, cKDTree

from grainsmith.config.resolve import resolve_config
from grainsmith.pipeline import run
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.power import PowerTessellation

GEOMETRIES = {
    "periodic": [True, True, True],
    "slab": [True, True, False],
    "free": [False, False, False],
}
SIZES = (2, 3, 4, 8, 14, 27, 50)


# ---------------------------------------------------------------------------
# helpers (nothing below uses grainsmith code except the object under test)
# ---------------------------------------------------------------------------
def _seeds(n, L, periodic, seed):
    """n uniform random seeds in [0, L)^3, no two closer than 0.25 of the mean spacing (min-image
    on periodic axes), none on a free wall."""
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float)
    spacing = (float(np.prod(L)) / n) ** (1.0 / 3.0)
    out: list[np.ndarray] = []
    while len(out) < n:
        p = rng.random(3) * L
        if any(not periodic[a] and not (0.05 * spacing < p[a] < L[a] - 0.05 * spacing)
               for a in range(3)):
            continue
        ok = True
        for q in out:
            d = p - q
            for a in range(3):
                if periodic[a]:
                    d[a] -= L[a] * round(d[a] / L[a])
            if np.linalg.norm(d) < 0.25 * spacing:
                ok = False
                break
        if ok:
            out.append(p)
    return np.array(out)


def _face_pairs(tess):
    """Pairs a home cell reports as a positive-area face with another grain."""
    pairs = set()
    for cell in tess.cells:
        for face in cell.faces:
            j = face.neighbor_id
            if j >= 0 and j != cell.grain_id and face.area > 0.0:
                pairs.add((min(cell.grain_id, j), max(cell.grain_id, j)))
    return pairs


def _polygon_area(v, normal):
    c = v.mean(axis=0)
    u = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(normal, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    w = np.cross(normal, u)
    order = np.argsort(np.arctan2((v - c) @ w, (v - c) @ u))
    v = v[order]
    cross = sum(np.cross(v[k] - v[0], v[k + 1] - v[0]) for k in range(1, len(v) - 1))
    return 0.5 * float(np.linalg.norm(cross))


def _oracle_pairs(seeds, L, periodic, reach=2):
    """Grain pairs with a positive-area face, from a Voronoi diagram of a (2*reach+1)^k replica
    set (periodic axes: translations -reach..+reach; free axes: the seed and its two wall
    mirrors, which are walls and never pairs).  Only ridges that start at a HOME point are read,
    and a home cell is 'reach' boxes away from the truncated outer shell."""
    L = np.asarray(L, float)
    n = len(seeds)
    options = []
    for a in range(3):
        if periodic[a]:
            options.append([(1.0, k * L[a]) for k in range(-reach, reach + 1)])
        else:
            options.append([(1.0, 0.0), (-1.0, 0.0), (-1.0, 2.0 * L[a])])
    pts, gid, home, mirror = [], [], [], []
    for combo in itertools.product(*options):
        is_home = all(s == 1.0 and off == 0.0 for s, off in combo)
        is_mirror = any(s < 0 for s, _ in combo)
        shifted = np.empty_like(seeds)
        for a, (s, off) in enumerate(combo):
            shifted[:, a] = s * seeds[:, a] + off
        for g in range(n):
            pts.append(shifted[g])
            gid.append(g)
            home.append(is_home)
            mirror.append(is_mirror)
    pts = np.array(pts)
    vor = Voronoi(pts, qhull_options="Qbb Qc Qz")
    pairs = set()
    for (p, q), ridge in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
        if not (home[p] or home[q]) or mirror[p] or mirror[q] or gid[p] == gid[q]:
            continue
        assert -1 not in ridge, "a home cell must be bounded in the oracle"
        verts = vor.vertices[ridge]
        if len(verts) < 3:
            continue
        normal = pts[q] - pts[p]
        normal /= np.linalg.norm(normal)
        if _polygon_area(verts, normal) > 0.0:
            pairs.add((min(gid[p], gid[q]), max(gid[p], gid[q])))
    return pairs


CASES = [(g, n, s) for g in GEOMETRIES for n in SIZES for s in (1, 2)]
IDS = [f"{g}-N{n}-s{s}" for g, n, s in CASES]


# ---------------------------------------------------------------------------
# the adjacency is the set of positive-area face pairs
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("geometry,n,seed", CASES, ids=IDS)
def test_adjacency_is_the_set_of_positive_area_face_pairs(geometry, n, seed):
    periodic = GEOMETRIES[geometry]
    L = np.array([60.0, 60.0, 60.0])
    tess = FlatTessellation(_seeds(n, L, periodic, seed), L, periodic)
    adj = tess.adjacency()
    assert adj == sorted(set(adj)) and all(0 <= i < j < n for i, j in adj)
    ghosts = sorted(set(adj) - _face_pairs(tess))
    assert not ghosts, f"{len(ghosts)} adjacency pair(s) without a face: {ghosts[:5]}"
    assert set(adj) == _face_pairs(tess)


@pytest.mark.parametrize("geometry,n,seed", CASES, ids=IDS)
def test_adjacency_equals_an_independent_replica_voronoi_oracle(geometry, n, seed):
    periodic = GEOMETRIES[geometry]
    L = np.array([60.0, 60.0, 60.0])
    seeds = _seeds(n, L, periodic, seed)
    tess = FlatTessellation(seeds, L, periodic)
    oracle = _oracle_pairs(seeds, L, periodic)
    assert set(tess.adjacency()) == oracle


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
@pytest.mark.parametrize("n", [14, 27, 50])
def test_power_diagram_with_zero_weights_has_the_flat_adjacency(geometry, n):
    """The power backend reads its adjacency from its own faces (it never had the ghost pairs); with
    all weights zero it is the Voronoi diagram, so the two backends must agree pair for pair."""
    periodic = GEOMETRIES[geometry]
    L = np.array([60.0, 60.0, 60.0])
    seeds = _seeds(n, L, periodic, 3)
    flat = FlatTessellation(seeds, L, periodic)
    power = PowerTessellation(seeds, L, periodic)
    assert power.adjacency() == flat.adjacency()
    assert set(power.adjacency()) == _face_pairs(power)


def test_the_oracle_would_have_seen_the_known_ghosts():
    """Control for the oracle itself: in a fully periodic box with 50 grains the number of true
    pairs is well below the number of pairs the OLD ridge scan of the 3^3 replica set reported
    (here reconstructed from the oracle's own replica construction with reach 1: the truncated
    shell makes extra ridges between outer replicas)."""
    L = np.array([70.0, 70.0, 70.0])
    seeds = _seeds(50, L, [True] * 3, 4242)
    true_pairs = _oracle_pairs(seeds, L, [True] * 3, reach=2)
    old_style = set()
    pts = np.array([seeds + np.array(t) * L for t in itertools.product((-1, 0, 1), repeat=3)])
    gid = np.tile(np.arange(50), 27)
    vor = Voronoi(pts.reshape(-1, 3), qhull_options="Qbb Qc Qz")
    for p, q in vor.ridge_points:
        if gid[p] != gid[q]:
            old_style.add((min(gid[p], gid[q]), max(gid[p], gid[q])))
    assert true_pairs < old_style and len(old_style) - len(true_pairs) >= 20


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
def test_walls_and_a_grains_own_image_are_not_pairs(geometry):
    periodic = GEOMETRIES[geometry]
    L = np.array([30.0, 30.0, 30.0])
    # one grain: the only contacts are its own periodic images / the walls
    t1 = FlatTessellation(np.array([[11.0, 13.0, 17.0]]), L, periodic)
    assert t1.adjacency() == []
    # two grains: exactly the one real pair, whatever the periodicity
    t2 = FlatTessellation(np.array([[8.0, 15.0, 15.0], [22.0, 15.0, 15.0]]), L, periodic)
    assert t2.adjacency() == [(0, 1)]


def test_dense_grid_labels_never_show_a_pair_the_adjacency_lacks():
    """Second independent check, no Qhull: label a dense grid of the box by the nearest seed
    (minimum image on periodic axes) and collect the pairs of face-adjacent labelled cells --
    every one of them must be in the adjacency (grid contacts are the large faces)."""
    L = np.array([60.0, 60.0, 60.0])
    for geometry in ("periodic", "slab"):
        periodic = GEOMETRIES[geometry]
        seeds = _seeds(14, L, periodic, 5)
        tess = FlatTessellation(seeds, L, periodic)
        m = 90
        h = L / m
        ax = [(np.arange(m) + 0.5) * h[a] for a in range(3)]
        X = np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1).reshape(-1, 3)
        reps, ids = [], []                      # seeds + their translated copies on periodic axes
        for t in itertools.product(*[(-1, 0, 1) if p else (0,) for p in periodic]):
            reps.append(seeds + np.array(t) * L)
            ids.append(np.arange(len(seeds)))
        lab = np.concatenate(ids)[cKDTree(np.vstack(reps)).query(X)[1]]
        lab = lab.reshape(m, m, m)
        seen = set()
        for a in range(3):
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[a], hi[a] = slice(0, m - 1), slice(1, m)
            x, y = lab[tuple(lo)].ravel(), lab[tuple(hi)].ravel()
            sel = x != y
            seen |= {(int(min(p, q)), int(max(p, q))) for p, q in zip(x[sel], y[sel], strict=True)}
        assert seen <= set(tess.adjacency()), (geometry, sorted(seen - set(tess.adjacency())))
        assert len(seen) >= 0.8 * len(tess.adjacency())     # the grid sees nearly all of them


# ---------------------------------------------------------------------------
# end to end: boundaries.csv / grains.csv of a flat N = 50 run
# ---------------------------------------------------------------------------
def _raw(out, n=50, box=70.0, seed=4242):
    return {
        "seed": {"mode": "fixed", "value": seed},
        "box": {"lengths": [box] * 3, "periodic": [True] * 3},
        "grains": {"number": n},
        "crystal": {"space_group": {"number": 225}, "lattice": {"a": 3.615},
                    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]},
        "analysis": {"voxel_grid": "auto", "gb_character": True, "csl": False},
        "output": {"directory": str(out)},
    }


def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def flat50(tmp_path_factory):
    res = run(resolve_config(_raw(tmp_path_factory.mktemp("flat50") / "o")))
    return res, res.outdir


def test_flat50_boundaries_csv_has_one_row_per_true_pair_and_no_zero_area_row(flat50):
    res, outdir = flat50
    rows = _rows(outdir / "boundaries.csv")
    areas = np.array([float(r["area_A2"]) for r in rows])
    assert len(rows) > 300 and (areas > 0.0).all(), \
        f"{int((areas <= 0.0).sum())} zero-area row(s) of {len(rows)}"
    assert {r["character"] for r in rows}.isdisjoint({"undefined"})
    got = {(int(r["grain_i"]), int(r["grain_j"])) for r in rows}
    L = np.asarray(res.config.box.lengths, float)
    assert got == _oracle_pairs(res.tess.seeds, L, res.config.box.periodic)
    assert got == _face_pairs(res.tess)
    # the rows carry the exact face area of their pair (a pair may meet through several images)
    by_pair: dict[tuple[int, int], float] = {}
    for cell in res.tess.cells:
        for f in cell.faces:
            if f.neighbor_id >= 0 and f.neighbor_id != cell.grain_id:
                p = (min(cell.grain_id, f.neighbor_id), max(cell.grain_id, f.neighbor_id))
                by_pair[p] = by_pair.get(p, 0.0) + 0.5 * f.area      # seen from both cells
    for r in rows:
        assert float(r["area_A2"]) == pytest.approx(by_pair[(int(r["grain_i"]), int(r["grain_j"]))],
                                                    rel=1e-9)


def test_flat50_n_neighbors_counts_the_distinct_face_neighbours(flat50):
    res, outdir = flat50
    grains = _rows(outdir / "grains.csv")
    for cell, row in zip(res.tess.cells, grains, strict=True):
        nbrs = {f.neighbor_id for f in cell.faces
                if f.neighbor_id >= 0 and f.neighbor_id != cell.grain_id and f.area > 0.0}
        assert int(row["n_neighbors"]) == len(nbrs)
    n_rows = len(_rows(outdir / "boundaries.csv"))
    assert sum(int(r["n_neighbors"]) for r in grains) == 2 * n_rows


def test_flat50_summary_and_statistics_boundary_counts_follow_the_rows(flat50):
    _, outdir = flat50
    n_rows = len(_rows(outdir / "boundaries.csv"))
    summary = {(r["section"], r["key"]): r["value"] for r in _rows(outdir / "summary.csv")}
    assert int(summary[("boundaries", "number")]) == n_rows
    assert int(summary[("statistics:boundaries", "n_boundaries")]) == n_rows
    assert int(summary[("statistics:mdf", "n_boundaries")]) == n_rows
