"""Twin junction lines and the separation gate of crystal domains.

N-1  the random-TRD branch of ``triple_lines`` counts views whose two contacts lead to ONE neighbouring piece
     (two periodic images of it) or to the piece itself: a kink of a boundary between two grains, no junction;
     lines where four or more pieces meet are counted once per piece that sees them.
A1   ``tess.triple_line_length_A`` is set for every twin build (random TRDs included), from those lines.
A2   the partner search of ``domain_separations`` / the construction gate reaches every box translation
     under which a partner can overlap a face, whatever spanning-tree frame the pieces sit in, and takes the
     smallest separation among the coplanar candidates.
A3   three domains that meet along a line pairwise share a boundary there (``adjacent`` of a degree-3 line).

The length oracle is a conformity-free brute force: every face edge of the finished polyhedral tessellation is
split at the end points of all collinear edges in the 27 periodic images, and a sub-interval counts when it is
seen by at least three distinct grains, weighted by 1 / (number of edges covering it).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grainsmith.orientation.quaternion import matrix_to_quat
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins import diagnostics
from grainsmith.tessellation.twins.builder import build_exact
from grainsmith.tessellation.twins.engine import Contact, TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from tests.test_review3_wp6_commensurate import (
    V111,
    VM111,
    _crossing_bicrystal,
    build_sc,
    fam_spec,
)
from tests.twins_commensurate_common import A_CU
from tests.twins_common import make_flat, params

D111 = A_CU / math.sqrt(3.0)
PZ = np.array([0.0, 0.0, 1.0])
PARAMS = TwinParams(a=A_CU, f3_target=None)          # s_min = m_min = 3


# ---------------------------------------------------------------------------------------------------------
# oracle
# ---------------------------------------------------------------------------------------------------------
_SHIFTS27 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)


def sweep_lengths(tess, L, label_of_grain=None, tol=1e-6):
    """``{number of distinct grains: line length}`` of the polyhedral tessellation ``tess`` on the torus ``L``
    (grains mapped through ``label_of_grain`` when given: crystal domains instead of pieces)."""
    lab = (lambda g: g) if label_of_grain is None else (lambda g: label_of_grain[g])
    L = np.asarray(L, dtype=float)
    A, B, G1, G2 = [], [], [], []
    for cell in tess.cells:
        for f in cell.faces:
            nb = int(f.neighbor_id)
            if nb < 0:
                continue
            V = np.asarray(f.vertices, dtype=float)
            for k in range(len(V)):
                a, b = V[k], V[(k + 1) % len(V)]
                if np.linalg.norm(b - a) < tol:
                    continue
                A.append(a)
                B.append(b)
                G1.append(lab(int(cell.grain_id)))
                G2.append(lab(nb))
    A, B, G1, G2 = np.array(A), np.array(B), np.array(G1), np.array(G2)
    SL = _SHIFTS27 * L
    out: dict[int, float] = {}
    for e in range(len(A)):
        a, d = A[e], B[e] - A[e]
        le = float(np.linalg.norm(d))
        u = d / le
        dc = A[None, :, :] + SL[:, None, :] - a                        # (27, E, 3)
        dd = B[None, :, :] + SL[:, None, :] - a
        pc = dc - (dc @ u)[..., None] * u
        pd = dd - (dd @ u)[..., None] * u
        col = (np.linalg.norm(pc, axis=2) < tol) & (np.linalg.norm(pd, axis=2) < tol)
        s_idx, j_idx = np.nonzero(col)
        t0 = np.minimum(dc[s_idx, j_idx] @ u, dd[s_idx, j_idx] @ u)
        t1 = np.maximum(dc[s_idx, j_idx] @ u, dd[s_idx, j_idx] @ u)
        keep = (t1 > tol) & (t0 < le - tol)
        acc = [(x0, x1, G1[j], G2[j]) for j, x0, x1 in zip(j_idx[keep], t0[keep], t1[keep], strict=True)]
        cuts = sorted({0.0, le, *[min(max(x, 0.0), le) for r in acc for x in r[:2]]})
        for c0, c1 in zip(cuts[:-1], cuts[1:], strict=True):
            if c1 - c0 < tol:
                continue
            m = 0.5 * (c0 + c1)
            cov = [r for r in acc if r[0] <= m <= r[1]]
            gs = {r[2] for r in cov} | {r[3] for r in cov}
            if len(gs) >= 3:
                out[len(gs)] = out.get(len(gs), 0.0) + (c1 - c0) / len(cov)
    return out


def oracle_total(tess, L, label_of_grain=None):
    return float(sum(sweep_lengths(tess, L, label_of_grain).values()))


def domain_labels(res):
    """``{grain id of the tessellation: crystal-domain label}`` of a twin result."""
    label, _off = res.engine.crystal_domains()
    return {new: label[old] for old, new in res.old_to_new.items()}


# ---------------------------------------------------------------------------------------------------------
# N-1: kinks are no junctions
# ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def rtrd_kinks():
    """8 power-diagram TRDs, 60 A box, seed 2, f3 = 0.3: 51 of the 768 views of the piece-level path see two
    periodic images of ONE neighbouring piece (a kink of a two-grain boundary)."""
    tess, q, L, rng = make_flat(8, 60.0, 2, True)
    return build_exact(tess, q, params(f3_target=0.3), rng), L


def test_n1_a_row_needs_three_distinct_pieces(rtrd_kinks):
    res, _L = rtrd_kinks
    tl = diagnostics.triple_lines(res.engine)
    n_distinct = np.array([len(set(r)) for r in tl["ids"].tolist()])
    assert (n_distinct == 3).all(), f"{int((n_distinct < 3).sum())} of {len(n_distinct)} rows have < 3 pieces"


def test_n1_the_length_of_the_lines_is_the_exact_junction_length(rtrd_kinks):
    res, L = rtrd_kinks
    tl = diagnostics.triple_lines(res.engine)
    ref = oracle_total(res.tess, L)
    assert ref == pytest.approx(2254.276030592, rel=1e-9)               # recorded value of this oracle
    assert float(np.sum(tl["length"])) == pytest.approx(ref, rel=1e-9)


def test_n1_the_line_count_and_the_j_bins_see_only_junction_lines(rtrd_kinks):
    res, _L = rtrd_kinks
    eng, rep = res.engine, res.report
    tl = diagnostics.triple_lines(eng)
    assert tl["n_lines"] * 3 == pytest.approx(tl["n_views"])
    assert rep["junction_n_lines"] == pytest.approx(tl["n_lines"])
    assert rep["junction_J0"] + rep["junction_J1"] + rep["junction_J2"] + rep["junction_J3"] == pytest.approx(
        rep["junction_n_lines"])
    # independent count: the physical lines are the components of the views of the kept rows
    ent = diagnostics._piece_surface_entries(eng)
    views = [v for pid, e in ent.items() for v in diagnostics._views_of_piece(pid, e)
             if len({v[0], v[1][0], v[2][0]}) == 3]
    keys = [tuple(sorted((v[0], v[1][0], v[2][0]))) for v in views]
    comps = diagnostics._torus_components([(v[3], v[4]) for v in views], eng.L, tags=keys)
    assert len(comps) == pytest.approx(rep["junction_n_lines"])
    assert rep["junction_n_lines"] < 256.0                              # the 256 of the kinked count


def test_n1_the_fixture_does_contain_kink_views(rtrd_kinks):
    """Guard of the case: 51 views (170.632 A in all) have fewer than three distinct pieces."""
    res, _L = rtrd_kinks
    ent = diagnostics._piece_surface_entries(res.engine)
    kinks = [v for pid, e in ent.items() for v in diagnostics._views_of_piece(pid, e)
             if len({v[0], v[1][0], v[2][0]}) < 3]
    assert len(kinks) == 51
    assert sum(float(np.linalg.norm(v[4] - v[3])) for v in kinks) / 3.0 == pytest.approx(170.632, abs=1e-3)


# ---- lines where four pieces meet --------------------------------------------------------------------------
def _cubic_grid_build(n=3, box=60.0, seed=3, f3=1.0e-4):
    """Seeds on a cubic lattice: n^3 cubes, four of them meet along every edge (a degenerate parent that the
    random branch can be handed through the API); f3 target so small that no piece is cut."""
    L = np.full(3, float(box))
    g = (np.arange(n) + 0.5) * box / n
    pts = np.array([(x, y, z) for x in g for y in g for z in g])
    R = Rotation.random(len(pts), rng=np.random.default_rng(seed)).as_matrix()
    q = np.array([matrix_to_quat(r) for r in R])
    tess = FlatTessellation(pts, L, [True] * 3)
    return build_exact(tess, q, params(f3_target=f3), np.random.default_rng(0)), L


@pytest.fixture(scope="module")
def cubic_grid():
    return _cubic_grid_build()


def test_n1_four_pieces_meeting_along_an_edge_are_one_line_of_degree_four(cubic_grid):
    """3 x 3 x 3 cubes: 3 * 27 = 81 edges of 20 A, each shared by four cubes.  Every cube sees the edge, so the
    per-piece views count it four times (108 lines, 2160 A) unless the views of one line are merged."""
    res, L = cubic_grid
    assert res.n_pieces == 27
    ref = sweep_lengths(res.tess, L)
    assert set(ref) == {4} and ref[4] == pytest.approx(81 * 20.0, rel=1e-9)
    tl = diagnostics.triple_lines(res.engine)
    assert len(tl["length"]) == 81 and tl["n_lines"] == pytest.approx(81.0)
    assert list(tl["degree"]) == [4] * 81
    assert float(np.sum(tl["length"])) == pytest.approx(ref[4], rel=1e-9)
    assert np.allclose(tl["length"], 20.0)
    for doms, adj, row in zip(tl["domains"], tl["adjacent"], tl["ids"].tolist(), strict=True):
        assert len(doms) == 4 and set(row) <= set(doms)
        assert len(adj) == 4 and {sum(d in p for p in adj) for d in doms} == {2}       # a 4-cycle


def test_n1_lines_of_four_pieces_are_counted_not_binned(cubic_grid):
    res, _L = cubic_grid
    rep = res.report
    assert rep["junction_n_lines"] == pytest.approx(81.0)
    assert rep["junction_n_multi"] == pytest.approx(81.0)
    assert (rep["junction_J0"], rep["junction_J1"], rep["junction_J2"], rep["junction_J3"]) == (0, 0, 0, 0)
    assert rep["junction_strict_testable"] == 0 and rep["junction_brandon_testable"] == 0
    assert res.tess.triple_line_length_A == pytest.approx(81 * 20.0, rel=1e-9)


def test_n1_ordinary_triple_lines_keep_degree_three_and_the_view_weights(rtrd_kinks):
    res, _L = rtrd_kinks
    tl = diagnostics.triple_lines(res.engine)
    assert (tl["degree"] == 3).all() and "junction_n_multi" not in res.report
    assert np.sum(tl["length"]) == pytest.approx(np.sum(tl["length_view"]) / 3.0)
    assert np.allclose(tl["weight"], tl["nlines_view"] / 3.0)


# ---------------------------------------------------------------------------------------------------------
# A1: the tessellation carries the physical junction length for random TRDs
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n, box, seed, f3, live, ref", [
    (8, 60.0, 0, 0.3, True, 2459.600368018),
    (8, 60.0, 1, 0.3, True, 2819.396584775),
    (8, 120.0, 2, 0.4, False, 6891.967261798),
    (12, 110.0, 1, 0.35, False, 6995.045617322),
])
def test_a1_random_twin_tessellation_carries_the_exact_junction_length(n, box, seed, f3, live, ref):
    tess, q, L, rng = make_flat(n, box, seed, True)
    res = build_exact(tess, q, params(f3_target=f3), rng)
    assert not res.engine.perfect_contacts()
    if live:
        assert oracle_total(res.tess, L) == pytest.approx(ref, rel=1e-9)
    assert res.tess.triple_line_length_A is not None
    assert res.tess.triple_line_length_A == pytest.approx(ref, rel=1e-9)


def test_a1_the_statistics_read_the_value_the_builder_sets():
    """The piece-level edge matching of ``triple_line_length_flat`` drops segments on faces that do not conform
    (a twin plane cuts a shared TRD line at different points in the two neighbouring TRDs); the statistic uses
    the tessellation's value whenever it is set."""
    from grainsmith.analysis.statistics import triple_line_length_flat

    tess, q, L, rng = make_flat(8, 60.0, 0, True)
    res = build_exact(tess, q, params(f3_target=0.3), rng)
    phys = getattr(res.tess, "triple_line_length_A", None)
    assert phys is not None
    flat = triple_line_length_flat(res.tess, L, [True] * 3)
    assert flat < 0.99 * phys                                     # the piece-level count is short of the physical one


@pytest.mark.parametrize("cells, fams, expected", [
    ((6, 6, 6), [dict(variant=V111, P=6, h=3), dict(variant=VM111, P=6, h=3)], 245.394),
    ((12, 12, 12), [dict(variant=V111, P=12, h=6), dict(variant=VM111, P=12, h=6)], 490.789),
    ((12, 12, 12), [dict(variant=V111, P=12, h=6)], 0.0),
])
def test_a1_commensurate_single_crystals_keep_their_physical_length(cells, fams, expected):
    res = build_sc([fam_spec(f["variant"], 0, P=f["P"], h=f["h"]) for f in fams], cells=cells)
    assert res.tess.triple_line_length_A == pytest.approx(expected, abs=5e-4)


def test_a1_commensurate_domain_length_matches_the_oracle():
    res = build_sc([fam_spec(V111, 0, P=6, h=3), fam_spec(VM111, 0, P=6, h=3)], cells=(6, 6, 6))
    ref = oracle_total(res.tess, res.engine.L, domain_labels(res))
    assert ref == pytest.approx(245.394, abs=5e-4)
    assert res.tess.triple_line_length_A == pytest.approx(ref, rel=1e-9)


@pytest.mark.parametrize("off1, expected", [(1, 162.313), (0, 324.626)])
def test_a1_sigma5_crossing_and_separate_lines_keep_their_length(off1, expected):
    res = _crossing_bicrystal(off1)
    assert res.tess.triple_line_length_A == pytest.approx(expected, abs=5e-4)


# ---------------------------------------------------------------------------------------------------------
# A3: adjacent pairs of a degree-3 line
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cells, fams", [
    ((6, 6, 6), [fam_spec(V111, 0, P=6, h=3), fam_spec(VM111, 0, P=6, h=3)]),
    ((12, 12, 12), [fam_spec(V111, 0), fam_spec(VM111, 0)]),
])
def test_a3_three_domains_along_a_line_pairwise_share_a_boundary(cells, fams):
    tl = diagnostics.triple_lines(build_sc(fams, cells=cells).engine)
    assert len(tl["length"]) == 8
    for deg, doms, adj in zip(tl["degree"], tl["domains"], tl["adjacent"], strict=True):
        assert deg == 3 and len(doms) == 3
        a, b, c = doms
        assert sorted(adj) == [(a, b), (a, c), (b, c)], (doms, adj)


def test_a3_four_domains_keep_the_pairs_derived_from_the_views():
    tl = diagnostics.triple_lines(_crossing_bicrystal(1).engine)
    for doms, adj in zip(tl["domains"], tl["adjacent"], strict=True):
        assert len(doms) == 4 and len(adj) == 4


# ---------------------------------------------------------------------------------------------------------
# A2: the separation gate does not depend on the spanning-tree frame
# ---------------------------------------------------------------------------------------------------------
def _face(x0, x1, z, y0=0.0, y1=10.0):
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=float)


def _stub_engine(L):
    eng = TwinEngine.__new__(TwinEngine)
    eng.P, eng.fcc, eng.L = PARAMS, xtal.Fcc(A_CU), np.asarray(L, dtype=float)
    eng.contacts, eng.pc = {}, {}
    return eng


def _add_contact(eng, cid, a, b, poly, n, delta=1, s=(0.0, 0.0, 0.0), coh=True, perfect=False):
    c = Contact(a=a, b=b, s=np.asarray(s, dtype=float), poly=poly, n=np.asarray(n, dtype=float), kind="split")
    c.coh, c.delta, c.cid, c.perfect = coh, delta, cid, perfect
    eng.contacts[cid] = c
    eng.pc.setdefault(a, set()).add(cid)
    eng.pc.setdefault(b, set()).add(cid)
    return c


def _placed_domain(faces, offsets, L):
    """ONE crystal domain of the pieces in ``offsets`` (piece -> integer box vector of its spanning-tree frame),
    every ``(piece, n, polygon, delta)`` of ``faces`` a coherent contact with a private outside piece (the outward
    normal ``n`` points from the piece out).  The pairing logic is the object under test: no lattice is built."""
    eng = _stub_engine(L)
    label = dict.fromkeys(offsets, min(offsets))
    for i, (pid, n, poly, delta) in enumerate(faces):
        _add_contact(eng, i, pid, 100 + i, poly, n, delta)
        label[100 + i] = 100 + i
    eng.pieces = {pid: object() for pid in label}
    off = {pid: np.array(offsets.get(pid, (0, 0, 0)), dtype=np.int64) for pid in label}
    eng.crystal_domains = lambda: (label, off)
    return eng


LONG = (130.0, 21.0, 21.0)          # the (36, 6, 6)-cell box in A


def test_a2_a_thin_slab_whose_partner_sits_three_boxes_away_is_found():
    """Pieces 0 and 1 are one crystal; the spanning tree placed piece 1 three box vectors along x, so its bottom
    face (x 0..10 in its own frame) overlaps the top face of piece 0 (x 0..10) only after a translation of
    -3 box vectors: beyond the [-2, 2] shifts the search used to try.  The slab between them is 1 layer thick."""
    z = 20.0
    faces = [(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(0, 10, z - D111), +1)]
    eng = _placed_domain(faces, {0: (0, 0, 0), 1: (3, 0, 0)}, LONG)
    assert eng.domain_separations() == [2], "separation 2 < s_min = 3 not measured"


@pytest.mark.parametrize("shift", [(-3, 0, 0), (4, 0, 0), (0, 5, 0), (0, 0, -4), (3, -3, 3), (-5, 5, 0)])
def test_a2_the_separations_do_not_depend_on_the_frame_of_the_partner(shift):
    z = 20.0
    faces = [(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(0, 10, z - 4 * D111), +1)]
    eng = _placed_domain(faces, {0: (0, 0, 0), 1: shift}, LONG)
    assert eng.domain_separations() == [5], shift                   # gap 4 layers + 0.5 (1 + 1)


def _gate_engine(offset_k, partner_gap_layers):
    """Domain of pieces 0 and 1 (a perfect contact whose frame shift is ``offset_k`` box vectors) with a coherent
    face of piece 0; the plan adds the opposite face on piece 1.  Returns (engine, added)."""
    eng = _stub_engine(LONG)
    z = 20.0
    _add_contact(eng, 0, 0, 100, _face(0, 10, z), PZ, +1)
    _add_contact(eng, 1, 0, 1, np.zeros((3, 3)), PZ, 0, s=np.array(offset_k) * np.asarray(LONG), coh=False,
                 perfect=True)
    new = Contact(a=1, b=101, s=np.zeros(3), poly=_face(0, 10, z - partner_gap_layers * D111), n=-PZ, kind="split")
    new.coh, new.delta, new.cid, new.perfect = True, +1, 2, False
    return eng, [new]


@pytest.mark.parametrize("k", [(3, 0, 0), (-3, 0, 0), (0, 4, 0), (3, 3, -3)])
def test_a2_the_construction_gate_refuses_the_thin_slab_it_cannot_place_near(k):
    eng, added = _gate_engine(k, 1)
    assert eng._stack_ok(added, {}, []) is False


@pytest.mark.parametrize("k", [(3, 0, 0), (0, 4, 0)])
def test_a2_the_construction_gate_still_accepts_a_legal_slab_far_in_the_frame(k):
    eng, added = _gate_engine(k, 3)                                 # separation 4 >= s_min
    assert eng._stack_ok(added, {}, []) is True


@pytest.mark.parametrize("k", [(3, 0, 0), (0, 4, 0)])
def test_a2_gate_and_final_measure_agree_on_the_far_slab(k):
    """The plan the gate refuses, once committed, is the violation the final measurement reports."""
    eng, added = _gate_engine(k, 1)
    for c in added:
        eng.contacts[c.cid] = c
        eng.pc.setdefault(c.a, set()).add(c.cid)
        eng.pc.setdefault(c.b, set()).add(c.cid)
    label = {0: 0, 1: 0, 100: 100, 101: 101}
    off = {0: np.zeros(3, dtype=np.int64), 1: np.array(k, dtype=np.int64), 100: np.zeros(3, dtype=np.int64),
           101: np.zeros(3, dtype=np.int64)}
    eng.pieces = {pid: object() for pid in label}
    eng.crystal_domains = lambda: (label, off)
    assert [s for s in eng.domain_separations() if s < eng.P.s_min] == [2]


def test_a2_coplanar_faces_of_the_other_mirror_parity_are_not_skipped():
    """Two faces of one plane that differ in the mirror parity ``delta`` are separate records with the same gap.
    Each of the two top faces overlaps both bottom faces; the pair of the two delta = -1 faces is the thinnest
    (separation gap - 1 = 2), and the search used to stop at the first overlapping candidate."""
    z = 20.0
    top, bot = z, z - 3 * D111
    faces = [(0, PZ, _face(0, 10, top, 0, 10), +1),                  # i1
             (1, PZ, _face(10, 20, top, 0, 10), -1),                 # i2
             (2, -PZ, _face(0, 20, bot, 0, 5), +1),                  # j1
             (3, -PZ, _face(0, 20, bot, 5, 10), -1)]                 # j2
    eng = _placed_domain(faces, dict.fromkeys(range(4), (0, 0, 0)), (200.0, 200.0, 200.0))
    seps = eng.domain_separations()
    assert min(seps) == 2, seps


def test_a2_valid_stacks_are_measured_as_before():
    """Faces that overlap in place keep the pairs and the values of the nearest-partner rule (no shift needed)."""
    z = 20.0
    eng = _placed_domain([(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(5, 15, z - D111), +1)],
                         {0: (0, 0, 0), 1: (0, 0, 0)}, (200.0, 200.0, 200.0))
    assert eng.domain_separations() == [2]
    eng = _placed_domain([(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(20, 30, z - D111), +1),
                          (4, -PZ, _face(0, 10, z - 7 * D111), +1)],
                         {0: (0, 0, 0), 1: (0, 0, 0), 4: (0, 0, 0)}, (200.0, 200.0, 200.0))
    assert eng.domain_separations() == [8]


def test_a2_real_domain_separations_do_not_depend_on_the_spanning_tree():
    """(36, 6, 6) cells, one family: the pieces of the matrix and of the twin sit in a spanning-tree frame of
    up to five box vectors.  Every other frame of the same domains (any root, breadth- or depth-first) must give
    the same separations."""
    res = build_sc([fam_spec(V111, 0, P=6, h=3)], cells=(36, 6, 6))
    eng = res.engine
    ref = sorted(eng.domain_separations())
    assert ref == [3, 3]
    adj = {pid: [] for pid in eng.pieces}
    for cid in sorted(eng.perfect_contacts()):
        c = eng.contacts[cid]
        k = np.rint(c.s / eng.L).astype(np.int64)
        adj[c.a].append((c.b, k))
        adj[c.b].append((c.a, -k))
    for depth_first in (False, True):
        for root in sorted(eng.pieces):
            label, off = {}, {}
            for r0 in sorted(eng.pieces, key=lambda p: (p != root, p)):
                if r0 in label:
                    continue
                label[r0], off[r0] = r0, np.zeros(3, dtype=np.int64)
                todo = [r0]
                while todo:
                    u = todo.pop() if depth_first else todo.pop(0)
                    for v, k in adj[u]:
                        if v not in label:
                            label[v], off[v] = r0, off[u] + k
                            todo.append(v)
            low = {}
            for p, r in label.items():
                low[r] = min(low.get(r, p), p)
            label = {p: low[r] for p, r in label.items()}
            eng.crystal_domains = lambda label=label, off=off: (label, off)
            assert sorted(eng.domain_separations()) == ref, (depth_first, root)
