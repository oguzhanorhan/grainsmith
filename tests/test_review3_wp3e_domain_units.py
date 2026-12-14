"""The crystal domain as the unit of the grain statistics of a twinned microstructure.

The pieces of a twin tessellation are the construction fragments of the twin engine.  Pieces joined by
``identity_perfect`` contacts (one orientation, lattices that continue each other exactly) form ONE crystal, a
crystal DOMAIN, and the contact between them is no interface.  The sphericity is a property of the domain
(``test_review3_k3_domain_sphericity.py``); this file pins the same unit for the other grain statistics.
Decisions pinned here:

1. Grain size.  The ``grain_size`` section (and ``grain_size:<phase>``) has one entry per domain:
   V = sum of the member volumes, d_eq = (6V/pi)^(1/3), unresolved iff V <= 0.  A percolating domain keeps its
   d_eq (a volume is defined, only the sphericity is not).  ``grains.csv`` ``volume_A3`` stays per piece.
2. Topology.  The ``topology`` section counts domains, once each.  Exact (polytope) twin path: F of a domain is
   the number of distinct (neighbour domain E, relative lattice image) pairs with positive contact area; a
   contact between member a of D and piece b of E with box shift k (``x_a = y_b + k L``) has the relative image
   ``off[a] + k - off[b]`` in the spanning-tree frames of the two domains.  A contact between two members of D
   is interior, a contact of D with its own image is a self-image face, and neither counts; coplanar faces that
   one physical face of D splits into (because a member boundary crosses it) share the key and count once.
   Voxel twin path: the number of distinct neighbour domains (the union of the members' neighbour domains minus
   D).  ``grains.csv`` ``n_neighbors`` of a piece counts the pieces across a real boundary: a member of its own
   domain (a pair that meets only through ``identity_perfect`` contacts) is no neighbour.
3. Percolation of a domain on the voxel path: the winding test of the voxel grid OR the exact flag of the engine
   (``CrystalDomains.percolating``): the voxel test misses a contact thinner than one voxel.
4. A run in which every domain is one piece is measured piece by piece, byte for byte as before.

Fixtures: stub tessellations whose geometry is written down here (a periodic box tiled by boxes, the same body cut
in different ways), real builds (random-TRD polytope runs with perfect contacts, the commensurate single crystal)
and a sampled-engine build with a box-aligned grain.  Every test that pins a changed value was RED against the
piece-level statistics first.
"""
from __future__ import annotations

import csv
import math
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from grainsmith.analysis.grains import analyze_grains, grain_volumes
from grainsmith.analysis.statistics import (
    compute_statistics,
    equivalent_diameters,
    grain_face_counts_flat,
)
from grainsmith.tessellation.twins.engine import Contact, CrystalDomains, TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.tessellation import TwinFlatTessellation
from tests.twins_commensurate_common import A_CU

PER = [True, True, True]
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "twins"
PARAMS = TwinParams(a=A_CU, f3_target=None)


# ---------------------------------------------------------------------------------------------------------
# a periodic box tiled by boxes: stub engine + real TwinFlatTessellation
# ---------------------------------------------------------------------------------------------------------
def _rect(axis, coord, lo, hi):
    """Axis-aligned rectangle (4 x 3, counter-clockwise seen from +axis) on ``x[axis] = coord``."""
    u, v = [k for k in range(3) if k != axis]
    out = np.zeros((4, 3))
    for row, (a, b) in enumerate(((lo[u], lo[v]), (hi[u], lo[v]), (hi[u], hi[v]), (lo[u], hi[v]))):
        out[row, axis], out[row, u], out[row, v] = coord, a, b
    return out


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


class _Tiling:
    """A periodic cubic box tiled by convex boxes ('pieces'); every piece carries a crystal id.  Two pieces of one
    crystal that share a face (in any periodic image) are joined by an ``identity_perfect`` contact, every other
    shared face is a grain boundary.  Contacts are the exact face-sharing pairs ``x_a = y_b + s`` of the tiling
    (one contact per physical face; a piece touching its own image has ``a == b`` and ``s != 0``).

    ``old_of`` gives the ENGINE id of every piece (default: the final id): the tessellation and the statistics
    work with the final ids, the engine with its own."""

    def __init__(self, L=100.0):
        self.L = np.full(3, float(L))
        self.boxes: list[tuple[np.ndarray, np.ndarray, int]] = []

    def add(self, lo, hi, crystal) -> int:
        self.boxes.append((np.asarray(lo, float), np.asarray(hi, float), int(crystal)))
        return len(self.boxes) - 1

    def build(self, old_of=None):
        L = self.L
        n = len(self.boxes)
        old_of = list(range(n)) if old_of is None else list(old_of)
        eng = TwinEngine.__new__(TwinEngine)
        eng.P, eng.L = PARAMS, L.copy()
        eng.contacts, eng.pc = {}, {}
        eng.pieces = {old_of[i]: NS(hs=[], verts=_corners(lo, hi), vol=float(np.prod(hi - lo)))
                      for i, (lo, hi, _c) in enumerate(self.boxes)}
        perfect: set[int] = set()
        cid = 0
        for a in range(n):
            for b in range(a, n):
                for sh in product((-1, 0, 1), repeat=3):
                    if a == b and sh <= (0, 0, 0):
                        continue                  # one contact per physical self-image face
                    s = np.array(sh, float) * L
                    c = self._contact(a, b, s)
                    if c is None:
                        continue
                    poly, nrm, area = c
                    ct = Contact(a=old_of[a], b=old_of[b], s=s, poly=poly, n=nrm, kind="split")
                    ct.area, ct.cid = area, cid
                    eng.contacts[cid] = ct
                    if self.boxes[a][2] == self.boxes[b][2]:
                        perfect.add(cid)
                    cid += 1
        eng.perfect_contacts = lambda: perfect
        parent = NS(_L=L.copy(), _periodic=list(PER))
        res = NS(n_pieces=n, origin=np.zeros((n, 3)), trd_of=np.zeros(n, dtype=np.int64),
                 old_to_new={old_of[i]: i for i in range(n)}, engine=eng)
        return TwinFlatTessellation(parent, res, eng), eng, res

    def _contact(self, a, b, s):
        """(polygon in a's frame, unit normal a -> b, area) if box b (shifted by s, in a's frame) shares a face with a."""
        alo, ahi, _ = self.boxes[a]
        blo, bhi, _ = self.boxes[b]
        lo = np.maximum(alo, blo + s)
        hi = np.minimum(ahi, bhi + s)
        width = hi - lo
        touching = [ax for ax in range(3) if abs(width[ax]) < 1e-9]
        if len(touching) != 1 or (np.delete(width, touching[0]) < 1e-9).any():
            return None
        ax = touching[0]
        up = abs(ahi[ax] - (blo[ax] + s[ax])) < 1e-9          # b sits above a along ax
        nrm = np.zeros(3)
        nrm[ax] = 1.0 if up else -1.0
        poly = _rect(ax, float(lo[ax]), lo, hi)
        area = float(np.prod(np.delete(width, ax)))
        return poly, nrm, area


CUTS = ([0.0, 30.0, 60.0, 100.0], [0.0, 25.0, 65.0, 100.0], [0.0, 20.0, 70.0, 100.0])    # 3 x 3 x 3 cells
CENTRE = (30.0, 25.0, 20.0), (60.0, 65.0, 70.0)


def _grid(split=(), column=False):
    """The 3 x 3 x 3 tiling of ``CUTS`` (27 cells, each its own crystal).  The centre cell is cut by the planes
    ``split = [(axis, coordinate), ...]`` into pieces of ONE crystal; with ``column`` the whole column of cells
    through the centre along z is that crystal (it wraps through the periodic z walls).  Returns the tiling and
    the ids of the pieces of the special domain."""
    t = _Tiling()
    members = []
    crystal = 0
    for i, j, k in product(range(3), repeat=3):
        lo = np.array([CUTS[0][i], CUTS[1][j], CUTS[2][k]])
        hi = np.array([CUTS[0][i + 1], CUTS[1][j + 1], CUTS[2][k + 1]])
        special = (i, j) == (1, 1) and (column or k == 1)
        if special:
            pieces = [(lo, hi)]
            if (i, j, k) == (1, 1, 1):
                for ax, x in split:
                    pieces = [q for lo_, hi_ in pieces for q in _cut(lo_, hi_, ax, x)]
            for lo_, hi_ in pieces:
                members.append(t.add(lo_, hi_, 1000))
        else:
            t.add(lo, hi, crystal)
            crystal += 1
    return t, members


def _cut(lo, hi, axis, x):
    if not lo[axis] < x < hi[axis]:
        return [(lo, hi)]
    h1, l2 = hi.copy(), lo.copy()
    h1[axis], l2[axis] = x, x
    return [(lo, h1), (l2, hi)]


def _stats(tess, **kw):
    L = np.asarray(tess._L, dtype=np.float64)
    return compute_statistics(tess, grain_volumes(tess, L), [], [], L, PER, character=False, **kw)


def _legacy_size(volumes):
    """The piece-level grain-size scalars, written down independently of the code under test."""
    d = equivalent_diameters(volumes)
    return {"n_grains": len(d), "d_eq_mean_A": float(np.mean(d)), "d_eq_std_A": float(np.std(d, ddof=1)),
            "d_eq_min_A": float(np.min(d)), "d_eq_max_A": float(np.max(d))}


def _topology_of(faces):
    faces = np.asarray(faces)
    out = {"faces_per_grain_mean": float(np.mean(faces)), "faces_per_grain_min": int(np.min(faces)),
           "faces_per_grain_max": int(np.max(faces))}
    for k in np.unique(faces):
        out[f"n_grains_with_{int(k)}_faces"] = int(np.sum(faces == k))
    return out


# ---------------------------------------------------------------------------------------------------------
# 1. a compact two-piece domain: one entry, d_eq of the union, F of the union, whatever the cut
# ---------------------------------------------------------------------------------------------------------
V_CENTRE = 30.0 * 40.0 * 50.0
CUT_VARIANTS = [[], [(0, 45.0)], [(1, 40.0)], [(2, 33.0)], [(0, 40.0), (0, 50.0)], [(0, 45.0), (1, 40.0)]]
N_MEMBERS = [1, 2, 2, 2, 3, 4]


@pytest.mark.parametrize("split,n_members", list(zip(CUT_VARIANTS, N_MEMBERS, strict=True)))
def test_e1_precondition_the_centre_cell_is_one_compact_domain_whatever_the_cut(split, n_members):
    t, members = _grid(split)
    tess, _eng, _res = t.build()
    assert len(members) == n_members and tess.n_grains == 26 + n_members
    dom = tess.crystal_domains()
    assert len(set(dom.label[members].tolist())) == 1
    assert not dom.percolating.any()
    assert len(set(dom.label.tolist())) == 27                       # 27 domains


@pytest.mark.parametrize("split", CUT_VARIANTS[1:])
def test_e1_a_domain_cut_into_pieces_is_one_grain_of_the_union_volume(split):
    ref = _stats(_grid()[0].build()[0])["grain_size"]
    tess = _grid(split)[0].build()[0]
    st = _stats(tess)["grain_size"]
    assert ref["n_grains"] == 27 and "n_unresolved" not in ref
    assert st["n_grains"] == 27 and tess.n_grains > 27                  # 27 grains in more than 27 pieces
    for key in ("d_eq_mean_A", "d_eq_std_A", "d_eq_min_A", "d_eq_max_A", "lognormal_mu_hat", "lognormal_sigma_hat"):
        assert st[key] == pytest.approx(ref[key], rel=1e-12), key


def test_e1_d_eq_of_the_union_enters_the_section():
    t, members = _grid([(0, 45.0)])
    tess = t.build()[0]
    vol = grain_volumes(tess, tess._L)
    assert float(np.sum(vol[members])) == pytest.approx(V_CENTRE, rel=1e-12)
    d = np.cbrt(6.0 * np.append(np.delete(vol, members), V_CENTRE) / math.pi)
    st = _stats(tess)["grain_size"]
    assert st["n_grains"] == 27
    assert st["d_eq_mean_A"] == pytest.approx(float(np.mean(d)), rel=1e-12)
    assert st["d_eq_std_A"] == pytest.approx(float(np.std(d, ddof=1)), rel=1e-12)
    assert st["d_eq_max_A"] == pytest.approx(float(np.max(d)), rel=1e-12)
    assert st["d_eq_min_A"] == pytest.approx(float(np.min(d)), rel=1e-12)


@pytest.mark.parametrize("split", CUT_VARIANTS)
def test_e1_a_domain_has_the_faces_of_the_same_body_built_as_one_piece(split):
    """F of the centre domain is 6 however the engine cut it: the four lateral neighbours touch both halves of a
    cut, and their coplanar faces are one face of the domain (one key); every domain of the section has 6."""
    tess = _grid(split)[0].build()[0]
    assert _stats(tess)["topology"] == {"faces_per_grain_mean": 6.0, "faces_per_grain_min": 6,
                                        "faces_per_grain_max": 6, "n_grains_with_6_faces": 27}


def test_e1_the_face_count_of_a_domain_follows_the_engine_ids_not_the_final_ids():
    t, _ = _grid([(0, 45.0), (1, 40.0)])
    n = len(t.boxes)
    ref = _stats(t.build()[0])["topology"]
    tess, eng, res = t.build(old_of=[(7 * i + 3) % n for i in range(n)])      # a permutation of the engine ids
    assert len(set(res.old_to_new)) == n and sorted(res.old_to_new.values()) == list(range(n))
    assert _stats(tess)["topology"] == ref
    counts = eng.domain_face_counts(res.old_to_new)
    assert counts.tolist() == [6] * n


# ---------------------------------------------------------------------------------------------------------
# 2. a wrapping domain: d_eq defined, Psi NaN (unchanged), no self-image face
# ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def column():
    """The central column of cells through the box along z: 3 pieces of one crystal, perfect contacts inside the
    box and through the periodic z walls (the domain touches its own image)."""
    t, members = _grid(column=True)
    tess, eng, res = t.build()
    return tess, eng, res, members


def test_e2_precondition_the_column_is_one_percolating_domain(column):
    tess, eng, _res, members = column
    assert len(members) == 3
    dom = tess.crystal_domains()
    assert dom.label[members].tolist() == [members[0]] * 3
    assert dom.percolating[members].all() and int(dom.percolating.sum()) == 3
    label, off = eng.crystal_domains()
    wraps = [c for c in eng.contacts.values()
             if label[c.a] == label[c.b] and (off[c.a] + np.rint(c.s / eng.L).astype(int) - off[c.b]).any()]
    assert len(wraps) == 1                                             # the contact through the z wall


def test_e2_a_percolating_domain_keeps_its_d_eq(column):
    tess, _eng, _res, members = column
    st = _stats(tess)
    vol = grain_volumes(tess, tess._L)
    v_col = float(np.sum(vol[members]))
    assert v_col == pytest.approx(30.0 * 40.0 * 100.0, rel=1e-12)
    others = np.delete(vol, members)
    d = np.cbrt(6.0 * np.append(others, v_col) / math.pi)
    gs = st["grain_size"]
    assert gs["n_grains"] == 25 and "n_unresolved" not in gs
    assert gs["d_eq_max_A"] == pytest.approx(float(np.max(d)), rel=1e-12)
    assert gs["d_eq_mean_A"] == pytest.approx(float(np.mean(d)), rel=1e-12)
    assert gs["d_eq_std_A"] == pytest.approx(float(np.std(d, ddof=1)), rel=1e-12)
    # the sphericity is the unchanged one: the column is NaN and counted once
    assert st["sphericity"]["n_percolating"] == 1
    assert np.isfinite(st["sphericity"]["mean"])                       # the 24 compact cells


def test_e2_the_self_image_contact_is_no_face_of_the_domain(column):
    """F = 12 distinct neighbour pieces (4 lateral cells in each of the 3 layers); the contact of the column with
    its own image through the z wall is no face, and neither are the contacts between its members."""
    tess, eng, res, members = column
    counts = eng.domain_face_counts(res.old_to_new)
    assert counts[members].tolist() == [12, 12, 12]
    topo = _stats(tess)["topology"]
    assert topo["n_grains_with_12_faces"] == 1 and topo["n_grains_with_6_faces"] == 24
    assert topo["faces_per_grain_max"] == 12 and topo["faces_per_grain_min"] == 6
    assert topo["faces_per_grain_mean"] == pytest.approx((24 * 6 + 12) / 25, rel=1e-14)


def test_e2_a_neighbour_met_through_two_images_contributes_two_faces():
    """Two slabs of different crystals in a periodic box: the interface at x = 40 and the one at x = 0 = 100 are
    two faces of each domain (the bicrystal rule of the piece-level count), however the first slab is cut."""
    for cuts in ([], [15.0], [10.0, 25.0]):
        t = _Tiling()
        edges = [0.0, *cuts, 40.0]
        for x0, x1 in zip(edges[:-1], edges[1:], strict=True):
            t.add((x0, 0.0, 0.0), (x1, 100.0, 100.0), 0)
        t.add((40.0, 0.0, 0.0), (100.0, 100.0, 100.0), 1)
        tess, eng, res = t.build()
        assert eng.domain_face_counts(res.old_to_new).tolist() == [2] * len(t.boxes)
        st = _stats(tess)
        assert st["topology"] == {"faces_per_grain_mean": 2.0, "faces_per_grain_min": 2,
                                  "faces_per_grain_max": 2, "n_grains_with_2_faces": 2}
        assert st["grain_size"]["n_grains"] == 2


def _two_slabs(cuts_d, cuts_e):
    """Two crystals, slabs through the periodic y and z walls (x in [0, 40] and [40, 100]), each cut into pieces by
    planes y = const.  Both domains percolate; the interfaces are x = 40 and x = 0 = 100."""
    t = _Tiling()
    for cuts, (x0, x1), crystal in ((cuts_d, (0.0, 40.0), 0), (cuts_e, (40.0, 100.0), 1)):
        edges = [0.0, *cuts, 100.0]
        for y0, y1 in zip(edges[:-1], edges[1:], strict=True):
            t.add((x0, y0, 0.0), (x1, y1, 100.0), crystal)
    return t


@pytest.mark.parametrize("cuts_d,cuts_e", [([30.0], [60.0]), ([20.0, 55.0], [35.0]), ([], [50.0, 80.0]),
                                           ([10.0, 40.0, 70.0], [25.0, 90.0])])
def test_e2_the_faces_of_percolating_domains_do_not_depend_on_where_the_spanning_tree_starts(cuts_d, cuts_e):
    """Both slabs have F = 2 (the interface at x = 40 and the one at x = 0 = 100), however the pieces are cut
    and numbered: the spanning-tree frame of a percolating domain places each piece in one of the images that
    the domain's own windings map onto each other, so the relative image is read modulo those windings.  The
    exact image of the plain rule would count the one sheet of an interface once for every piece that the tree
    placed one image away."""
    t = _two_slabs(cuts_d, cuts_e)
    n = len(t.boxes)
    for old_of in (list(range(n)), list(range(n))[::-1], [(5 * i + 2) % n for i in range(n)]):
        if sorted(old_of) != list(range(n)):
            continue
        tess, eng, res = t.build(old_of=old_of)
        assert tess.crystal_domains().percolating.all()
        counts = eng.domain_face_counts(res.old_to_new)
        assert counts.tolist() == [2] * n, (cuts_d, cuts_e, old_of)
    st = _stats(t.build()[0])
    assert st["grain_size"]["n_grains"] == 2
    assert st["topology"] == {"faces_per_grain_mean": 2.0, "faces_per_grain_min": 2, "faces_per_grain_max": 2,
                              "n_grains_with_2_faces": 2}


# ---------------------------------------------------------------------------------------------------------
# 3. single-piece domains: the statistics sections are the piece-level ones, bit for bit
# ---------------------------------------------------------------------------------------------------------
def _flat_no_perfect(seed):
    from tests.twins_common import make_flat, params

    from grainsmith.tessellation.twins.builder import build_exact

    tess, q, L, rng = make_flat(5, 70.0, seed, False)
    res = build_exact(tess, q, params(f3_target=0.3), rng)
    assert not res.engine.perfect_contacts()
    return res, L


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_e3_without_perfect_contacts_the_sections_are_the_piece_level_ones_bit_for_bit(seed):
    res, L = _flat_no_perfect(seed)
    t = res.tess
    vol = grain_volumes(t, L)
    st = compute_statistics(t, vol, [], [], L, PER, character=False)
    assert {k: v for k, v in st["grain_size"].items() if k.startswith(("n_", "d_eq"))} == _legacy_size(vol)
    assert "n_unresolved" not in st["grain_size"]
    assert st["topology"] == _topology_of(grain_face_counts_flat(t))


@pytest.mark.parametrize("seed", [3, 4, 5, 6])
def test_e3_the_domain_face_count_of_single_piece_domains_is_the_piece_face_count(seed):
    """Two convex polytopes share at most one face per relative translation, so the number of distinct
    (neighbour, image) pairs of a piece is its number of positive-area grain-grain faces."""
    res, _ = _flat_no_perfect(seed)
    np.testing.assert_array_equal(res.engine.domain_face_counts(res.old_to_new), grain_face_counts_flat(res.tess))
    np.testing.assert_array_equal(res.tess.domain_face_counts(), grain_face_counts_flat(res.tess))


def test_e3_a_non_twin_tessellation_is_measured_piece_by_piece():
    from grainsmith.tessellation.flat import FlatTessellation

    L = np.array([60.0, 70.0, 80.0])
    tess = FlatTessellation(np.random.default_rng(2).random((9, 3)) * L, L, PER)
    assert not hasattr(tess, "crystal_domains")
    vol = grain_volumes(tess, L)
    st = compute_statistics(tess, vol, [], [], L, PER, character=False)
    assert {k: v for k, v in st["grain_size"].items() if k.startswith(("n_", "d_eq"))} == _legacy_size(vol)
    assert st["topology"] == _topology_of(grain_face_counts_flat(tess))


@pytest.fixture(scope="module", params=[0, 35, 41])
def rtrd(request):
    from tests.test_review3_k3_domain_sphericity import _random_trd

    res = _random_trd(request.param)
    return res, np.asarray(res.tess._L, dtype=np.float64)


def test_e3_random_trd_run_counts_domains_and_keeps_single_piece_domains(rtrd):
    """Random TRDs with perfect contacts (compact multi-piece domains): one entry per domain, the single-piece
    domains that touch only single-piece domains keep their piece-level face count."""
    res, L = rtrd
    dom = res.tess.crystal_domains()
    first = dom.label == np.arange(res.n_pieces)
    n_dom = int(first.sum())
    assert n_dom < res.n_pieces
    vol = grain_volumes(res.tess, L)
    st = compute_statistics(res.tess, vol, [], [], L, PER, character=False)
    assert st["grain_size"]["n_grains"] == n_dom
    v_dom = np.bincount(dom.label, weights=vol, minlength=res.n_pieces)[first]
    d = np.cbrt(6.0 * v_dom / math.pi)
    assert st["grain_size"]["d_eq_mean_A"] == pytest.approx(float(np.mean(d)), rel=1e-12)
    assert st["grain_size"]["d_eq_min_A"] == pytest.approx(float(np.min(d)), rel=1e-12)
    assert st["grain_size"]["d_eq_max_A"] == pytest.approx(float(np.max(d)), rel=1e-12)
    topo = st["topology"]
    assert sum(v for k, v in topo.items() if k.startswith("n_grains_with_")) == n_dom
    counts = res.tess.domain_face_counts()
    piece = grain_face_counts_flat(res.tess)
    multi = np.bincount(dom.label)[dom.label] > 1
    nb_multi = np.zeros(res.n_pieces, dtype=bool)
    for c in res.tess.cells:
        nb_multi[c.grain_id] = any(multi[f.neighbor_id] for f in c.faces if f.neighbor_id >= 0)
    plain = ~multi & ~nb_multi
    assert plain.any()
    np.testing.assert_array_equal(counts[plain], piece[plain])
    # every member of a domain carries the value of its domain; the section reads one piece per domain
    for root in np.flatnonzero(first):
        assert len(set(counts[dom.label == root].tolist())) == 1
    assert topo["faces_per_grain_mean"] == pytest.approx(float(np.mean(counts[first])), rel=1e-14)
    assert topo["faces_per_grain_max"] == int(counts[first].max())


# ---------------------------------------------------------------------------------------------------------
# 4. per-phase sections count domains
# ---------------------------------------------------------------------------------------------------------
def test_e4_per_phase_sections_count_domains():
    t, members = _grid([(0, 45.0)])
    tess = t.build()[0]
    n = len(t.boxes)
    phase_of = np.ones(n, dtype=int)                 # phase b everywhere ...
    phase_of[members] = 0                            # ... but the centre domain (2 pieces), phase a
    st = _stats(tess, phase_of=phase_of, phase_names=["a", "b"])
    assert st["grain_size"]["n_grains"] == 27
    assert st["grain_size:a"]["n_grains"] == 1
    assert st["grain_size:a"]["d_eq_mean_A"] == pytest.approx(float(np.cbrt(6.0 * V_CENTRE / math.pi)), rel=1e-12)
    assert st["grain_size:b"]["n_grains"] == 26
    vol = grain_volumes(tess, tess._L)
    others = np.delete(vol, members)
    assert st["grain_size:b"]["d_eq_mean_A"] == pytest.approx(float(np.mean(np.cbrt(6.0 * others / math.pi))), rel=1e-12)


def test_e4_an_unresolved_domain_is_counted_once_per_domain():
    """A domain without volume is not a grain of the section (n_unresolved counts domains, not pieces)."""
    t, members = _grid([(0, 45.0)])
    tess = t.build()[0]
    vol = grain_volumes(tess, tess._L)
    vol[members] = 0.0
    st = compute_statistics(tess, vol, [], [], np.asarray(tess._L), PER, character=False)
    assert st["grain_size"]["n_grains"] == 26 and st["grain_size"]["n_unresolved"] == 1


# ---------------------------------------------------------------------------------------------------------
# 5. the voxel path: neighbour domains, and the percolation flag is voxel OR engine
# ---------------------------------------------------------------------------------------------------------
class _VoxelTwin:
    """A voxel-path twin tessellation stub: ``crystal_domains()`` and ``adjacency()`` are all the statistics read."""

    def __init__(self, label, percolating, adjacency):
        self._dom = CrystalDomains(np.asarray(label, dtype=np.int64), np.asarray(percolating, dtype=bool))
        self._adj = adjacency

    def crystal_domains(self):
        return self._dom

    def adjacency(self):
        return list(self._adj)


def _vgrid(lab, L=40.0):
    from grainsmith.tessellation.voxel import VoxelGrid

    lab = np.ascontiguousarray(lab, dtype=np.int32)
    return VoxelGrid(lab, np.full(3, float(L)), lab.shape, int(lab.max()) + 1)


def _voxel_run(tess, lab, **kw):
    vg = _vgrid(lab)
    vols = np.bincount(lab.ravel(), minlength=vg.n_grains).astype(float) * float(np.prod(vg.h_vec))
    reps = [NS(n_neighbors=99) for _ in range(vg.n_grains)]          # the per-piece counts must not be read
    return vg, compute_statistics(tess, vols, reps, [], np.full(3, 40.0), PER, voxel_grid=vg, character=False, **kw)


def _cube_labels(n=8):
    """Two compact grains in a periodic box: a cube (label 1) in the matrix (label 0)."""
    lab = np.zeros((n, n, n), dtype=np.int32)
    lab[2:6, 2:6, 2:6] = 1
    return lab


def test_e5_a_contact_thinner_than_a_voxel_percolates_by_the_engine_flag():
    """The voxel winding test sees a compact cube (and the matrix, which meets the periodic walls); the engine
    knows that the cube domain meets its own image through a contact of less than one voxel."""
    lab = _cube_labels()
    _vg_, st = _voxel_run(_VoxelTwin([0, 1], [False, False], [(0, 1)]), lab)
    sp = st["sphericity"]
    assert sp["n_percolating"] == 1 and np.isfinite(sp["mean"])          # the matrix, by the voxel winding test
    _vg_, st = _voxel_run(_VoxelTwin([0, 1], [False, True], [(0, 1)]), lab)
    sp = st["sphericity"]
    assert sp["n_percolating"] == 2 and "n_unresolved" not in sp         # + the cube, by the engine flag
    assert np.isnan(sp["mean"]) and np.isnan(sp["min"]) and np.isnan(sp["max"])


def test_e5_the_voxel_flag_alone_still_counts():
    """A grain that the voxel test finds percolating stays so when the engine says it does not."""
    lab = _cube_labels()
    lab[:, :, :] = 0
    lab[:, 3:, :] = 1                                                    # two slabs through the periodic box
    _vg_, st = _voxel_run(_VoxelTwin([0, 1], [False, False], [(0, 1)]), lab)
    assert st["sphericity"]["n_percolating"] == 2


def test_e5_the_engine_flag_of_a_multi_piece_domain_marks_every_member_once():
    lab = _cube_labels()
    lab[2:6, 2:4, 2:6] = 2                                              # the cube is cut in two pieces
    tess = _VoxelTwin([0, 1, 1], [False, True, True], [(0, 1), (0, 2), (1, 2)])
    _vg_, st = _voxel_run(tess, lab)
    assert st["sphericity"]["n_percolating"] == 2                      # matrix (voxel test) + the cube domain, once
    assert st["grain_size"]["n_grains"] == 2


def test_e5_neighbour_domains_are_the_faces_of_a_voxel_domain():
    """Pieces 0, 1, 2 are one domain, pieces 3, 4, 5 are other grains.  F(domain) = the distinct neighbour domains
    of its members ({3, 4}); the pairs inside the domain are interior.  The per-piece counts of the reports (99)
    are not read."""
    lab = np.zeros((6, 6, 6), dtype=np.int32)
    for g in range(6):
        lab[:, :, g] = g
    label = [0, 0, 0, 3, 4, 5]
    adjacency = [(0, 1), (1, 2), (0, 3), (1, 3), (2, 3), (3, 4), (0, 4), (4, 5)]
    _vg_, st = _voxel_run(_VoxelTwin(label, [False] * 6, adjacency), lab)
    assert st["grain_size"]["n_grains"] == 4
    # domain {0,1,2}: {3, 4} = 2; piece 3: {domain, 4} = 2; piece 4: {3, domain, 5} = 3; piece 5: {4} = 1
    assert st["topology"] == {"faces_per_grain_mean": 2.0, "faces_per_grain_min": 1, "faces_per_grain_max": 3,
                              "n_grains_with_1_faces": 1, "n_grains_with_2_faces": 2, "n_grains_with_3_faces": 1}


def test_e5_a_voxel_run_without_a_multi_piece_domain_reads_the_piece_neighbour_counts():
    lab = np.zeros((6, 6, 6), dtype=np.int32)
    lab[:, :, 3:] = 1
    _vg_, st = _voxel_run(_VoxelTwin([0, 1], [False, False], [(0, 1)]), lab)
    assert st["topology"]["faces_per_grain_max"] == 99                  # the reports: the unchanged path
    assert st["grain_size"]["n_grains"] == 2


# ---------------------------------------------------------------------------------------------------------
# 6. a sampled-engine build: perfect contacts, domains, neighbour counts
# ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sampled():
    """Two additively weighted TRDs in a 14 a box, TRD 0 box-aligned (identity), TRD 1 random: 12 pieces in 7
    crystal domains, one of 4 pieces and one of 3 pieces (see test_review3_k3_domain_sphericity)."""
    pytest.importorskip("skimage")
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.twins.params import CroftonParams
    from grainsmith.tessellation.twins.sampled import build_sampled
    from grainsmith.tessellation.weighted import WeightedTessellation

    n, seed = 2, 0
    L = np.full(3, 14 * A_CU)
    seeds = np.random.default_rng(seed).random((n, 3)) * L
    parent = WeightedTessellation(seeds, L, PER, sigma_w=1.0, rng=np.random.default_rng(seed),
                                  connectivity_check=False)
    R = Rotation.random(n, rng=np.random.default_rng(seed)).as_matrix()
    R[0] = np.eye(3)
    q = np.array([matrix_to_quat(r) for r in R])
    res = build_sampled(parent, q, TwinParams(a=A_CU, f3_target=0.3, crofton=CroftonParams(n_lines=4000)),
                        np.random.default_rng(seed + 5), L)
    return res, L, res.tess.voxel_grid(), q


def _domain_groups(dom):
    groups: dict[int, list[int]] = {}
    for i, lab in enumerate(dom.label.tolist()):
        groups.setdefault(lab, []).append(i)
    return groups


def test_e6_the_sampled_build_has_perfect_contacts_between_members(sampled):
    res, _, _, _ = sampled
    groups = _domain_groups(res.tess.crystal_domains())
    assert max(len(m) for m in groups.values()) > 1 and len(groups) < res.n_pieces
    ct = res.contacts
    perfect = {(min(int(a), int(b)), max(int(a), int(b)))
               for a, b, lab in zip(ct["a"], ct["b"], ct["label"], strict=True)
               if str(lab) == "identity_perfect" and int(a) != int(b)}
    real = {(min(int(a), int(b)), max(int(a), int(b)))
            for a, b, lab in zip(ct["a"], ct["b"], ct["label"], strict=True)
            if str(lab) != "identity_perfect" and int(a) != int(b)}
    assert perfect - real                                              # pairs that meet only through perfect contacts
    # the adjacency is the set of pairs with a real boundary contact: perfect-only pairs are one crystal
    assert set(res.tess.adjacency()) == real
    assert set(res.tess.boundary_adjacency()) == real


def test_e6_n_neighbors_of_a_piece_counts_the_pieces_across_a_real_boundary(sampled):
    """A pair of pieces that meets only through ``identity_perfect`` contacts is one crystal: no neighbours."""
    res, L, vg, q = sampled
    ct = res.contacts
    real: set[tuple[int, int]] = set()
    for a, b, lab in zip(ct["a"], ct["b"], ct["label"], strict=True):
        if int(a) != int(b) and str(lab) != "identity_perfect":
            real.add((int(min(a, b)), int(max(a, b))))
    perfect = {(int(min(a, b)), int(max(a, b))) for a, b, lab in zip(ct["a"], ct["b"], ct["label"], strict=True)
               if int(a) != int(b) and str(lab) == "identity_perfect"}
    only_perfect = perfect - real
    assert only_perfect                                                  # the fixture has such pairs
    assert set(res.tess.adjacency()) == real
    expect = np.zeros(res.n_pieces, dtype=int)
    for i, j in real:
        expect[i] += 1
        expect[j] += 1
    from grainsmith.crystal.cell import cell_matrix
    A = cell_matrix(A_CU, A_CU, A_CU, 90.0, 90.0, 90.0)
    reps = analyze_grains(res.tess, res.quats, A, L, volumes=vg.volumes())
    assert [g.n_neighbors for g in reps] == expect.tolist()
    dom = res.tess.crystal_domains()
    for i, j in only_perfect:
        assert dom.label[i] == dom.label[j]


def test_e6_the_voxel_path_counts_domains(sampled):
    res, L, vg, q = sampled
    from grainsmith.crystal.cell import cell_matrix
    A = cell_matrix(A_CU, A_CU, A_CU, 90.0, 90.0, 90.0)
    vol = vg.volumes()
    reps = analyze_grains(res.tess, res.quats, A, L, volumes=vol)
    st = compute_statistics(res.tess, vol, reps, [], L, PER, voxel_grid=vg, character=False)
    dom = res.tess.crystal_domains()
    groups = _domain_groups(dom)
    # grain size: one entry per domain, V = sum of the members' voxel volumes (a domain without volume is unresolved)
    v_dom = np.array([float(np.sum(vol[m])) for m in groups.values()])
    ok = v_dom > 0.0
    d = np.cbrt(6.0 * v_dom[ok] / math.pi)
    gs = st["grain_size"]
    assert gs["n_grains"] == int(ok.sum()) and gs.get("n_unresolved", 0) == int((~ok).sum())
    assert gs["d_eq_mean_A"] == pytest.approx(float(np.mean(d)), rel=1e-12)
    assert gs["d_eq_max_A"] == pytest.approx(float(np.max(d)), rel=1e-12)
    # topology: distinct neighbour domains from the contact table (independent of adjacency())
    ct = res.contacts
    nbr: dict[int, set[int]] = {r: set() for r in groups}
    for a, b in zip(ct["a"], ct["b"], strict=True):
        da, db = int(dom.label[int(a)]), int(dom.label[int(b)])
        if da != db:
            nbr[da].add(db)
            nbr[db].add(da)
    faces = np.array([len(nbr[r]) for r in groups], dtype=int)
    topo = st["topology"]
    assert topo["faces_per_grain_mean"] == pytest.approx(float(np.mean(faces)), rel=1e-14)
    assert topo["faces_per_grain_min"] == int(faces.min()) and topo["faces_per_grain_max"] == int(faces.max())
    assert sum(v for k, v in topo.items() if k.startswith("n_grains_with_")) == len(groups)


def test_e6_the_engine_flag_is_or_ed_into_the_voxel_flag(sampled):
    res, L, vg, q = sampled
    from grainsmith.analysis.statistics import _sphericity_pass

    dom = res.tess.crystal_domains()
    sp = _sphericity_pass(res.tess, vg.volumes(), PER, vg)
    assert (sp.percolating | ~dom.percolating).all()                     # the engine flag implies the result


# ---------------------------------------------------------------------------------------------------------
# 7. end to end: the commensurate examples
# ---------------------------------------------------------------------------------------------------------
def _run_example(tmp_path, name):
    import yaml

    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    raw = yaml.safe_load((EXAMPLES / name).read_text(encoding="utf-8"))
    raw["meta"]["verbose"] = 0
    raw["output"]["directory"] = str(tmp_path / "out")
    return run(resolve_config(raw))


def _rows(res):
    with open(res.outdir / "statistics.csv", newline="") as fh:
        return {(r["section"], r["key"]): r["value"] for r in csv.DictReader(fh)}


def test_e7_commensurate_single_crystal_example_has_two_grains_of_two_faces(tmp_path):
    """7 pieces, 2 crystal domains (matrix band, twin lamella), each touching the other through two interfaces."""
    res = _run_example(tmp_path, "cu_commensurate_single_crystal_twins.yaml")
    st = res.statistics
    assert res.twins.n_pieces == 7
    assert st["grain_size"]["n_grains"] == 2
    assert st["topology"] == {"faces_per_grain_mean": 2.0, "faces_per_grain_min": 2, "faces_per_grain_max": 2,
                              "n_grains_with_2_faces": 2}
    rows = _rows(res)
    assert rows[("grain_size", "n_grains")] == "2" and rows[("topology", "n_grains_with_2_faces")] == "2"
    with open(res.outdir / "grains.csv", newline="") as fh:
        grains = list(csv.DictReader(fh))
    assert len(grains) == 7                                            # grains.csv stays per piece
    assert sum(float(g["volume_fraction"]) for g in grains) == pytest.approx(1.0, rel=1e-12)


def test_e7_commensurate_film_example_has_only_single_piece_domains(tmp_path):
    res = _run_example(tmp_path, "cu_commensurate_film.yaml")
    assert res.twins.n_pieces == 4 and res.statistics["grain_size"]["n_grains"] == 4
    faces = grain_face_counts_flat(res.tess)
    assert res.statistics["topology"] == _topology_of(faces)
