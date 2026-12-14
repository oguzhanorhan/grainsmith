"""K-3 at the level of the crystal domain: the sphericity of a twinned microstructure.

The Wadell sphericity Psi = pi^(1/3) (6 V)^(2/3) / A is a property of a crystal BODY.  In a twinned
microstructure the body is the crystal DOMAIN: the union of the pieces that are joined by ``identity_perfect``
contacts (one orientation, lattices that continue each other exactly: the contact is no interface, the pieces are
only the engine's convex construction fragments).  Decision pinned here:

1. Psi of a piece is the Psi of its domain: V = sum of the member volumes, A = the surface of the domain (a
   contact between two members is interior and does not count, every other face does).
2. A domain that touches its own periodic image percolates: Psi = NaN for every member, the domain is left out
   of the statistics and counted once in ``n_percolating``.  Exact test: in the spanning-tree frame of the domain
   (``TwinEngine.crystal_domains``) the winding ``off[a] + k - off[b]`` of a contact between two members a, b
   (any identity class, a == b included) with box shift ``k`` is non-zero for at least one contact.
3. The sphericity section counts each domain once (per phase likewise).
4. Without a multi-piece domain every output is byte-identical to the piece-level computation.

Fixtures: real builds (the commensurate single crystal with a periodic twin family: wrapping domains; random-TRD
polytope runs with perfect contacts: compact domains; a sampled-engine build with a box-aligned grain: the voxel
path) and stub engines whose geometry is written down here, so that the SAME body can be cut in different ways.
Every test that pins a changed value was RED against the piece-level baseline first.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from grainsmith.analysis.grains import grain_volumes
from grainsmith.analysis.statistics import (
    compute_statistics,
    grain_surface_areas_flat,
    grain_surface_areas_voxel,
    percolating_grains_flat,
    percolating_grains_voxel,
    sphericity,
)
from grainsmith.tessellation.twins import commensurate as comm
from grainsmith.tessellation.twins.engine import Contact, TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.tessellation import TwinFlatTessellation
from tests.twins_commensurate_common import A_CU

PER = [True, True, True]
EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "twins"
PARAMS = TwinParams(a=A_CU, f3_target=None)
PSI_CUBE = (math.pi / 6.0) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------------------------------------
# helpers: real builds
# ---------------------------------------------------------------------------------------------------------
def _build_sc(families, cells):
    fams = [NS(grain=0, variant=v, period_layers=p, thickness_layers=h, offset_layers=o)
            for v, p, h, o in families]
    cfg = NS(kind="single_crystal", cells=list(cells), random_families=None, lateral_cells=None,
             layers=None, families=fams or None)
    plan = comm.make_plan(cfg, A_CU, PARAMS.s_min)
    return comm.build_commensurate(plan, cfg, PARAMS, np.random.default_rng(0))


def _random_trd(seed, n=5, box=45.0):
    """Random-TRD polytope tessellation, bsp mode, three generations (the 'crasher' builds of WP-6: every one has
    perfect contacts, hence multi-piece domains that do not wrap)."""
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.flat import FlatTessellation
    from grainsmith.tessellation.twins.builder import build_exact

    L = np.full(3, box)
    pts = np.random.default_rng(seed).random((n, 3)) * L
    q = np.array([matrix_to_quat(r)
                  for r in Rotation.random(n, rng=np.random.default_rng(seed)).as_matrix()])
    tess = FlatTessellation(pts, L, PER)
    p = TwinParams(a=A_CU, f3_target=0.65, mode="bsp", max_generation=3)
    return build_exact(tess, q, p, np.random.default_rng(seed))


def _members(res):
    """{final lowest piece id of the domain: [final ids of its pieces]} from the ENGINE (old ids), independent of
    the tessellation accessor under test."""
    label, _off = res.engine.crystal_domains()
    groups: dict[int, list[int]] = {}
    for old, lab in label.items():
        groups.setdefault(lab, []).append(res.old_to_new[old])
    return {min(m): sorted(m) for m in groups.values()}


def _windings_percolating(eng):
    """Independent re-implementation of the exact winding test on the ENGINE: {old domain label: bool}."""
    label, off = eng.crystal_domains()
    out = dict.fromkeys(set(label.values()), False)
    for c in eng.contacts.values():
        if label[c.a] != label[c.b] or not c.area > 0.0:
            continue
        w = off[c.a] + np.rint(c.s / eng.L).astype(np.int64) - off[c.b]
        if w.any():
            out[label[c.a]] = True
    return out


def _sphericity_pass(*args, **kw):
    """The per-piece sphericity pass (imported late: the module's other tests need only ``compute_statistics``)."""
    from grainsmith.analysis import statistics
    return statistics._sphericity_pass(*args, **kw)


def _domain_grid(*args, **kw):
    from grainsmith.analysis import statistics
    return statistics._domain_grid(*args, **kw)


def _run_example(tmp_path, name):
    import yaml

    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    raw = yaml.safe_load((EXAMPLES / name).read_text(encoding="utf-8"))
    raw["meta"]["verbose"] = 0
    raw["output"]["directory"] = str(tmp_path / "out")
    return run(resolve_config(raw))


def _stats(tess, L, volumes=None, **kw):
    vol = grain_volumes(tess, L) if volumes is None else volumes
    return compute_statistics(tess, vol, [], [], L, PER, character=False, **kw)


def _psi_of(volume, area):
    return float(np.pi ** (1.0 / 3.0) * np.cbrt((6.0 * volume) ** 2) / area)


# ---------------------------------------------------------------------------------------------------------
# helpers: stub twin tessellations (a body of boxes in a periodic box, written down here)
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


def _unit(axis, sign=1.0):
    n = np.zeros(3)
    n[axis] = sign
    return n


class _Stub:
    """Stub TwinEngine + real TwinFlatTessellation: a periodic box with ONE matrix piece ('W', id 0, optionally
    percolating through its own box faces) and any number of box-shaped bodies, each cut into slabs along ``axis``.

    A slab ``(lo, hi)`` is stored in its own frame; ``frame_shift`` (box vectors) says how far the stored slab sits
    from the unwrapped body.  Contacts between neighbouring slabs are ``identity_perfect``; every other face of a
    slab is a contact with the matrix piece (a different crystal)."""

    def __init__(self, L=100.0, matrix_percolates=True):
        self.L = np.full(3, float(L))
        self.pieces = [("W", None)]
        self.contacts: list[tuple] = []          # (a, b, s, poly, n, perfect)
        self.matrix_percolates = matrix_percolates
        self.body_of: list[int] = [-1]

    def add_body(self, slabs, axis=0, spans_box=False):
        """``slabs``: [(lo, hi, frame_shift_vector)], consecutive slabs share a face on ``axis``.  With
        ``spans_box`` the last slab also touches the first one through the periodic wall of ``axis``."""
        ids = []
        for lo, hi, _sh in slabs:
            self.pieces.append(("B", (np.asarray(lo, float), np.asarray(hi, float))))
            self.body_of.append(len(set(self.body_of)) - 1)
            ids.append(len(self.pieces) - 1)
        n_s = len(slabs)
        for j in range(n_s):
            lo, hi = (np.asarray(slabs[j][0], float), np.asarray(slabs[j][1], float))
            a = ids[j]
            for ax in range(3):
                for side, coord, sgn in ((0, lo[ax], -1.0), (1, hi[ax], 1.0)):
                    if ax == axis and ((side == 1 and j < n_s - 1) or (side == 0 and j > 0)):
                        continue                  # shared with the neighbouring slab
                    if ax == axis and spans_box and ((side == 1 and j == n_s - 1) or (side == 0 and j == 0)):
                        continue                  # wrapped onto the first / last slab
                    self.contacts.append((a, 0, np.zeros(3), _rect(ax, coord, lo, hi), _unit(ax, sgn), False))
        for j in range(n_s - 1):
            a, b = ids[j], ids[j + 1]
            lo, hi = (np.asarray(slabs[j][0], float), np.asarray(slabs[j][1], float))
            lo_b = np.asarray(slabs[j + 1][0], float)
            s = np.zeros(3)
            s[axis] = hi[axis] - lo_b[axis]       # x_a = y_b + s on the shared plane
            self.contacts.append((a, b, s, _rect(axis, hi[axis], lo, hi), _unit(axis), True))
        if spans_box:
            a, b = ids[-1], ids[0]
            lo_a, hi_a = (np.asarray(slabs[-1][0], float), np.asarray(slabs[-1][1], float))
            lo_b = np.asarray(slabs[0][0], float)
            s = np.zeros(3)
            s[axis] = hi_a[axis] - lo_b[axis]
            self.contacts.append((a, b, s, _rect(axis, hi_a[axis], lo_a, hi_a), _unit(axis), True))
        return ids

    def build(self):
        L = self.L
        M = len(self.pieces)
        eng = TwinEngine.__new__(TwinEngine)
        eng.P, eng.L = PARAMS, L.copy()
        eng.contacts, eng.pc = {}, {}
        pcs = {}
        vol_body = 0.0
        for i, (kind, geo) in enumerate(self.pieces):
            if kind == "B":
                lo, hi = geo
                v = float(np.prod(hi - lo))
                vol_body += v
                pcs[i] = NS(hs=[], verts=_corners(lo, hi), vol=v)
        if self.matrix_percolates:
            for ax in range(3):                   # the matrix touches its own image through every box face
                lo = np.zeros(3)
                hi = L.copy()
                self.contacts.append((0, 0, _unit(ax) * L[ax], _rect(ax, L[ax], lo, hi), _unit(ax), False))
        pcs[0] = NS(hs=[], verts=_corners(np.zeros(3), L), vol=float(np.prod(L)) - vol_body)
        eng.pieces = pcs
        perfect = set()
        for cid, (a, b, s, poly, n, is_perfect) in enumerate(self.contacts):
            c = Contact(a=a, b=b, s=np.asarray(s, float), poly=poly, n=n, kind="split")
            c.area = float(0.5 * np.linalg.norm(np.cross(poly[2] - poly[0], poly[3] - poly[1])))
            c.cid = cid
            eng.contacts[cid] = c
            if is_perfect:
                perfect.add(cid)
        eng.perfect_contacts = lambda: perfect
        parent = NS(_L=L.copy(), _periodic=list(PER))
        res = NS(n_pieces=M, origin=np.zeros((M, 3)), trd_of=np.zeros(M, dtype=np.int64),
                 old_to_new={i: i for i in range(M)}, engine=eng)
        tess = TwinFlatTessellation(parent, res, eng)
        return tess, eng, res


def _slab_body(stub, lo, hi, cuts, axis=0):
    """Box ``[lo, hi]`` cut at the coordinates ``cuts`` of ``axis`` into slabs; every slab is stored in place."""
    edges = [lo[axis], *cuts, hi[axis]]
    slabs = []
    for x0, x1 in zip(edges[:-1], edges[1:], strict=True):
        a, b = np.array(lo, float), np.array(hi, float)
        a[axis], b[axis] = x0, x1
        slabs.append((a, b, np.zeros(3)))
    return stub.add_body(slabs, axis)


# ---------------------------------------------------------------------------------------------------------
# 1. a wrapping domain: NaN for every member piece, ONE n_percolating per domain
# ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sc9():
    """examples/twins/cu_commensurate_single_crystal_twins.yaml: 9 x 9 x 9 cells, one periodic {111} family
    (period 9, lamella 3): 7 pieces in 2 crystal domains (matrix band 4 pieces, twin lamella 3 pieces), both
    slabs that wrap laterally."""
    res = _build_sc([("111", 9, 3, 0)], (9, 9, 9))
    return res, np.asarray(res.tess._L, dtype=np.float64)


def test_k3_precondition_sc9_has_two_multi_piece_wrapping_domains(sc9):
    res, _ = sc9
    groups = _members(res)
    assert sorted(len(m) for m in groups.values()) == [3, 4] and res.n_pieces == 7
    assert all(_windings_percolating(res.engine).values())


def test_k3_wrapping_multi_piece_domains_are_nan_for_every_member_piece(sc9):
    res, L = sc9
    sp = _sphericity_pass(res.tess, grain_volumes(res.tess, L), PER)
    assert np.isnan(sp.psi).all()
    assert sp.percolating.all()
    assert not sp.unresolved.any()


def test_k3_one_n_percolating_per_domain_not_per_piece(sc9):
    res, L = sc9
    st = _stats(res.tess, L)["sphericity"]
    assert st["n_percolating"] == 2                                  # 2 domains (7 pieces)
    assert all(np.isnan(st[k]) for k in ("mean", "std", "min", "max"))
    assert "n_unresolved" not in st


def test_k3_the_percolating_flag_is_the_winding_test_of_the_domain(sc9):
    """The accessor of the tessellation and an independent re-implementation of the winding rule agree."""
    res, _ = sc9
    dom = res.tess.crystal_domains()
    groups = _members(res)
    perc_old = _windings_percolating(res.engine)
    label, _ = res.engine.crystal_domains()
    for lo_id, members in groups.items():
        old_label = label[next(o for o, n in res.old_to_new.items() if n == members[0])]
        for m in members:
            assert dom.label[m] == lo_id
            assert bool(dom.percolating[m]) == perc_old[old_label]


def test_k3_end_to_end_commensurate_single_crystal_example(tmp_path):
    """examples/twins/cu_commensurate_single_crystal_twins.yaml: 7 pieces, 2 wrapping domains (the baseline gave
    all 7 pieces a finite Psi)."""
    res = _run_example(tmp_path, "cu_commensurate_single_crystal_twins.yaml")
    st = res.statistics["sphericity"]
    assert res.twins.n_pieces == 7
    assert st["n_percolating"] == 2 and np.isnan(st["mean"])


def test_k3_end_to_end_commensurate_s5_bicrystal_example(tmp_path):
    """examples/twins/cu_commensurate_bicrystal_s5_twins.yaml: 18 pieces, 4 wrapping domains (the baseline gave
    all 18 pieces a finite Psi)."""
    res = _run_example(tmp_path, "cu_commensurate_bicrystal_s5_twins.yaml")
    st = res.statistics["sphericity"]
    assert res.twins.n_pieces == 18
    assert st["n_percolating"] == 4 and np.isnan(st["mean"])
    rows = {(r["section"], r["key"]): r["value"]
            for r in __import__("csv").DictReader(open(res.outdir / "statistics.csv", newline=""))}
    assert rows[("sphericity", "n_percolating")] == "4"


def test_k3_end_to_end_single_piece_domains_are_unchanged(tmp_path):
    """examples/twins/cu_commensurate_film.yaml: every domain is one piece (a film layer that wraps laterally)."""
    res = _run_example(tmp_path, "cu_commensurate_film.yaml")
    st = res.statistics["sphericity"]
    assert res.twins.n_pieces == 4 and st["n_percolating"] == 4


# ---------------------------------------------------------------------------------------------------------
# 2. a compact multi-piece domain: Psi of the union, whatever the fragmentation
# ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", params=[0, 35, 41])
def rtrd(request):
    res = _random_trd(request.param)
    return res, np.asarray(res.tess._L, dtype=np.float64)


def test_k3_random_trd_precondition_compact_multi_piece_domains(rtrd):
    res, _ = rtrd
    groups = _members(res)
    multi = [m for m in groups.values() if len(m) > 1]
    assert multi and not any(_windings_percolating(res.engine).values())


def test_k3_compact_domain_psi_is_the_psi_of_the_union_for_every_member(rtrd):
    """V = sum of the member volumes, A = the contact area with OTHER domains, from the contact table alone."""
    res, L = rtrd
    vol = grain_volumes(res.tess, L)
    sp = _sphericity_pass(res.tess, vol, PER)
    ct = res.contacts
    for members in _members(res).values():
        if len(members) == 1:
            continue
        mset = set(members)
        area = sum(float(ar) for a, b, ar in zip(ct["a"], ct["b"], ct["area"], strict=True)
                   if (int(a) in mset) != (int(b) in mset))
        expect = _psi_of(float(np.sum(vol[members])), area)
        assert expect <= 1.0 + 1e-12                                     # isoperimetric inequality
        for m in members:
            assert sp.psi[m] == pytest.approx(expect, rel=1e-12)


def test_k3_compact_domain_psi_differs_from_the_fragment_values_of_the_baseline(rtrd):
    res, L = rtrd
    vol = grain_volumes(res.tess, L)
    piece = sphericity(vol, grain_surface_areas_flat(res.tess))
    sp = _sphericity_pass(res.tess, vol, PER)
    for members in _members(res).values():
        if len(members) > 1:
            assert not np.allclose(piece[members], sp.psi[members], rtol=1e-6)


def test_k3_single_piece_domains_keep_their_piece_value_bit_for_bit(rtrd):
    res, L = rtrd
    vol = grain_volumes(res.tess, L)
    piece = sphericity(vol, grain_surface_areas_flat(res.tess))
    perc = percolating_grains_flat(res.tess)
    sp = _sphericity_pass(res.tess, vol, PER)
    single = [m[0] for m in _members(res).values() if len(m) == 1]
    expect = np.where(perc[single], np.nan, piece[single])
    np.testing.assert_array_equal(sp.psi[single], expect)
    np.testing.assert_array_equal(sp.percolating[single], perc[single])


def test_k3_section_counts_each_domain_once(rtrd):
    res, L = rtrd
    vol = grain_volumes(res.tess, L)
    sp = _sphericity_pass(res.tess, vol, PER)
    st = _stats(res.tess, L)["sphericity"]
    groups = _members(res)
    per_domain = np.array([sp.psi[m[0]] for m in groups.values()])
    per_domain = per_domain[np.isfinite(per_domain)]
    assert st["mean"] == pytest.approx(float(np.mean(per_domain)), rel=1e-12)
    assert st["min"] == pytest.approx(float(np.min(per_domain)), rel=1e-12)
    assert st["max"] == pytest.approx(float(np.max(per_domain)), rel=1e-12)
    assert st["std"] == pytest.approx(float(np.std(per_domain, ddof=1)), rel=1e-12)
    assert int(sp.first.sum()) == len(groups) < res.n_pieces


# ---------------------------------------------------------------------------------------------------------
# 3. the same body, cut in different ways (stub geometry)
# ---------------------------------------------------------------------------------------------------------
BODY_LO, BODY_HI = (20.0, 30.0, 40.0), (50.0, 60.0, 70.0)      # a 30 A cube


def _body_stub(cuts, axis=0, matrix_percolates=True):
    stub = _Stub(matrix_percolates=matrix_percolates)
    _slab_body(stub, BODY_LO, BODY_HI, cuts, axis)
    return stub.build()


@pytest.mark.parametrize("cuts,axis", [([], 0), ([35.0], 0), ([25.0, 45.0], 0), ([40.0], 1), ([45.0, 50.0, 55.0], 2),
                                       ([31.0], 1)])
def test_k3_the_same_cube_cut_in_any_way_has_the_psi_of_the_cube(cuts, axis):
    tess, _eng, _res = _body_stub(cuts, axis)
    L = tess._L
    sp = _sphericity_pass(tess, grain_volumes(tess, L), PER)
    n_body = len(cuts) + 1
    assert sp.psi[1:1 + n_body] == pytest.approx(PSI_CUBE, rel=1e-12)
    assert np.isnan(sp.psi[0]) and sp.percolating[0]                    # the matrix touches its own image
    assert int(sp.first.sum()) == 2                                    # the cube once, the matrix once


def test_k3_fragmentation_changes_nothing_in_the_section():
    ref = _stats(*_body_stub([])[0:1], np.full(3, 100.0))["sphericity"]
    assert ref["mean"] == pytest.approx(PSI_CUBE, rel=1e-12) and ref["n_percolating"] == 1
    for cuts, axis in (([35.0], 0), ([25.0, 45.0], 0), ([40.0], 2)):
        tess = _body_stub(cuts, axis)[0]
        st = _stats(tess, tess._L)["sphericity"]
        assert list(st) == list(ref)
        for key in ("mean", "min", "max"):
            assert st[key] == pytest.approx(ref[key], rel=1e-12)
        assert np.isnan(st["std"]) and np.isnan(ref["std"])               # one finite domain
        assert st["n_percolating"] == ref["n_percolating"] == 1


def test_k3_the_baseline_value_of_a_fragment_depends_on_the_cut():
    """What the decision removes: the piece-level surface counts the cut faces."""
    tess, *_ = _body_stub([35.0])
    piece = sphericity(grain_volumes(tess, tess._L), grain_surface_areas_flat(tess))
    assert not np.allclose(piece[1:3], PSI_CUBE, rtol=1e-3)


def test_k3_a_domain_across_the_periodic_wall_is_compact_and_has_the_psi_of_the_body():
    """Body x in [90, 110] cut at the box face: slab 1 is stored at x in [0, 10] (one box vector away).  The contact
    carries the shift k = (1, 0, 0) and the spanning tree places the slab at +1 box vector: winding 0, one body."""
    stub = _Stub()
    lo, hi = (90.0, 30.0, 40.0), (100.0, 50.0, 60.0)
    lo_b, hi_b = (0.0, 30.0, 40.0), (10.0, 50.0, 60.0)
    stub.add_body([(lo, hi, np.zeros(3)), (lo_b, hi_b, np.array([-1.0, 0, 0]))], axis=0)
    tess, eng, res = stub.build()
    label, off = eng.crystal_domains()
    assert label[1] == label[2] and off[2].tolist() == [1, 0, 0]
    dom = tess.crystal_domains()
    assert not dom.percolating[1] and not dom.percolating[2]
    sp = _sphericity_pass(tess, grain_volumes(tess, tess._L), PER)
    body_v, body_a = 20.0 * 20.0 * 20.0, 6 * 20.0 * 20.0
    assert sp.psi[1] == sp.psi[2] == pytest.approx(_psi_of(body_v, body_a), rel=1e-12)
    assert sp.psi[1] == pytest.approx(PSI_CUBE, rel=1e-12)


def test_k3_a_column_through_the_box_is_percolating_however_it_is_cut():
    """The column [40, 60]^2 x [0, 100] cut at z = 50 touches itself through the periodic z wall: its two
    pieces have no self contact, so the piece-level rule found 'compact' fragments with finite Psi."""
    for cuts in ([50.0], [30.0, 70.0]):
        stub = _Stub()
        edges = [0.0, *cuts, 100.0]
        slabs = [((40.0, 40.0, z0), (60.0, 60.0, z1), np.zeros(3)) for z0, z1 in zip(edges[:-1], edges[1:], strict=True)]
        stub.add_body(slabs, axis=2, spans_box=True)
        tess, eng, _ = stub.build()
        assert not percolating_grains_flat(tess)[1:].any()                # the piece-level rule: nobody percolates
        sp = _sphericity_pass(tess, grain_volumes(tess, tess._L), PER)
        assert np.isnan(sp.psi).all()
        assert sp.percolating.all()
        st = _stats(tess, tess._L)["sphericity"]
        assert st["n_percolating"] == 2                                   # the column and the matrix
        assert np.isnan(st["mean"])


def test_k3_the_winding_not_the_contact_graph_decides():
    """Three pieces in a ring: all three contacts at shift 0 close with winding 0 (compact), one contact at shift
    k = (1, 0, 0) closes with winding (1, 0, 0) (percolating).  Same labels, same graph."""
    for k_third, perc in ((0, False), (1, True)):
        eng = TwinEngine.__new__(TwinEngine)
        eng.L = np.full(3, 50.0)
        eng.pieces = {0: None, 1: None, 2: None}
        eng.contacts = {
            0: NS(a=0, b=1, s=np.zeros(3), area=1.0),
            1: NS(a=1, b=2, s=np.zeros(3), area=1.0),
            2: NS(a=2, b=0, s=np.array([50.0 * k_third, 0.0, 0.0]), area=1.0),
        }
        eng.perfect_contacts = lambda: {0, 1, 2}
        table = eng.domain_table({0: 0, 1: 1, 2: 2})
        assert table.label.tolist() == [0, 0, 0]
        assert table.percolating.tolist() == [perc] * 3


def test_k3_a_piece_touching_its_own_image_alone_is_percolating_as_before():
    eng = TwinEngine.__new__(TwinEngine)
    eng.L = np.full(3, 50.0)
    eng.pieces = {0: None, 1: None}
    eng.contacts = {0: NS(a=0, b=0, s=np.array([0.0, 50.0, 0.0]), area=2.0),
                    1: NS(a=0, b=1, s=np.zeros(3), area=2.0)}
    eng.perfect_contacts = lambda: {0}
    table = eng.domain_table({0: 0, 1: 1})
    assert table.label.tolist() == [0, 1] and table.percolating.tolist() == [True, False]


def test_k3_a_contact_without_area_is_no_contact():
    eng = TwinEngine.__new__(TwinEngine)
    eng.L = np.full(3, 50.0)
    eng.pieces = {0: None}
    eng.contacts = {0: NS(a=0, b=0, s=np.array([50.0, 0.0, 0.0]), area=0.0)}
    eng.perfect_contacts = lambda: {0}
    assert eng.domain_table({0: 0}).percolating.tolist() == [False]


def test_k3_domain_labels_use_the_final_piece_ids():
    """The engine keeps its own ids; the table is indexed by the FINAL ids (``old_to_new``) and the label is the
    lowest FINAL id of the domain."""
    eng = TwinEngine.__new__(TwinEngine)
    eng.L = np.full(3, 50.0)
    eng.pieces = {0: None, 1: None, 2: None}
    eng.contacts = {0: NS(a=0, b=2, s=np.zeros(3), area=1.0)}
    eng.perfect_contacts = lambda: {0}
    o2n = {0: 2, 1: 0, 2: 1}                       # old 0 -> new 2, old 1 -> new 0, old 2 -> new 1
    table = eng.domain_table(o2n)
    assert table.label.tolist() == [0, 1, 1]       # new 1 (old 2) and new 2 (old 0) are one domain


# ---------------------------------------------------------------------------------------------------------
# 4. the section counts each domain once, per phase likewise
# ---------------------------------------------------------------------------------------------------------
def test_k3_section_with_two_bodies_counts_each_domain_once():
    stub = _Stub()
    _slab_body(stub, (10.0, 10.0, 10.0), (30.0, 30.0, 30.0), [20.0], axis=0)            # 20 A cube, 2 pieces
    _slab_body(stub, (50.0, 50.0, 50.0), (90.0, 70.0, 80.0), [60.0, 75.0], axis=0)      # 40 x 20 x 30, 3 pieces
    tess, *_ = stub.build()
    st = _stats(tess, tess._L)["sphericity"]
    p1 = _psi_of(20.0 ** 3, 6 * 20.0 ** 2)
    p2 = _psi_of(40.0 * 20.0 * 30.0, 2 * (40 * 20 + 40 * 30 + 20 * 30))
    assert st["n_percolating"] == 1                                      # the matrix
    assert st["mean"] == pytest.approx((p1 + p2) / 2.0, rel=1e-12)
    assert st["min"] == pytest.approx(min(p1, p2), rel=1e-12)
    assert st["max"] == pytest.approx(max(p1, p2), rel=1e-12)
    assert st["std"] == pytest.approx(abs(p1 - p2) / math.sqrt(2.0), rel=1e-12)


def test_k3_per_phase_sections_count_each_domain_once():
    stub = _Stub()
    _slab_body(stub, (10.0, 10.0, 10.0), (30.0, 30.0, 30.0), [20.0], axis=0)                 # phase a, 2 pieces
    column = [((40.0, 40.0, z0), (60.0, 60.0, z1), np.zeros(3)) for z0, z1 in ((0.0, 50.0), (50.0, 100.0))]
    stub.add_body(column, axis=2, spans_box=True)                                              # phase b, wraps
    tess, *_ = stub.build()
    phase_of = np.array([1, 0, 0, 1, 1])                                    # matrix, cube x2, column x2
    st = _stats(tess, tess._L, phase_of=phase_of, phase_names=["a", "b"])
    assert "n_percolating" not in st["sphericity:a"]
    assert st["sphericity:a"]["mean"] == pytest.approx(PSI_CUBE, rel=1e-12)
    assert st["sphericity:b"]["n_percolating"] == 2                         # matrix + column, not 3 pieces
    assert np.isnan(st["sphericity:b"]["mean"])
    assert st["sphericity"]["n_percolating"] == 2


# ---------------------------------------------------------------------------------------------------------
# 5. byte identity without multi-piece domains
# ---------------------------------------------------------------------------------------------------------
def test_k3_without_perfect_contacts_the_values_are_the_piece_level_ones_bit_for_bit():
    from tests.twins_common import make_flat, params

    from grainsmith.tessellation.twins.builder import build_exact

    tess, q, L, rng = make_flat(5, 70.0, 3, False)
    res = build_exact(tess, q, params(f3_target=0.3), rng)
    assert not res.engine.perfect_contacts()
    t = res.tess
    vol = grain_volumes(t, L)
    sp = _sphericity_pass(t, vol, PER)
    legacy = sphericity(vol, grain_surface_areas_flat(t))
    np.testing.assert_array_equal(sp.psi, np.where(percolating_grains_flat(t), np.nan, legacy))
    assert sp.first.all()
    st = _stats(t, L)["sphericity"]
    ok = ~percolating_grains_flat(t)
    assert st["mean"] == float(np.mean(legacy[ok]))
    assert st["min"] == float(np.min(legacy[ok])) and st["max"] == float(np.max(legacy[ok]))
    n_perc = int(np.count_nonzero(~ok))
    assert list(st) == ["estimator", "mean", "std", "min", "max"] + (["n_percolating"] if n_perc else [])
    assert st.get("n_percolating", 0) == n_perc


def test_k3_a_non_twin_tessellation_never_asks_for_domains():
    from grainsmith.tessellation.flat import FlatTessellation

    L = np.array([60.0, 70.0, 80.0])
    tess = FlatTessellation(np.random.default_rng(2).random((9, 3)) * L, L, PER)
    assert not hasattr(tess, "crystal_domains")
    vol = grain_volumes(tess, L)
    sp = _sphericity_pass(tess, vol, PER)
    np.testing.assert_array_equal(
        sp.psi, np.where(percolating_grains_flat(tess), np.nan, sphericity(vol, grain_surface_areas_flat(tess))))


# ---------------------------------------------------------------------------------------------------------
# 6. the sampled engine: does it have identity_perfect contacts?  yes -> the voxel path sees the domain
# ---------------------------------------------------------------------------------------------------------
skimage = pytest.importorskip("skimage")


@pytest.fixture(scope="module")
def sampled():
    """Two additively weighted TRDs in a 14 a box, TRD 0 box-aligned (identity), TRD 1 random: the identity
    contacts of TRD 0 across the periodic walls are perfect (the box is commensurate with its lattice), and its
    twin cuts leave 12 pieces in 7 crystal domains: one of 4 pieces that wraps and one of 3 pieces that does not.
    Random orientations never give a perfect contact (a box vector is no vector of a rotated lattice): the H+
    examples have none."""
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
    vg = res.tess.voxel_grid()
    return res, L, vg


def test_k3_the_sampled_engine_does_produce_identity_perfect_contacts_and_domains(sampled):
    res, _, _ = sampled
    labels = {str(x) for x in res.contacts["label"]}
    assert "identity_perfect" in labels
    assert len(res.engine.perfect_contacts()) == int(np.sum(res.contacts["label"] == "identity_perfect")) > 0
    groups = _members(res)
    assert len(groups) < res.n_pieces and max(len(m) for m in groups.values()) > 1


def _voxel_pair_faces(lab, i, j, h_vec):
    """Area (A^2) of the voxel faces between labels i and j (independent count)."""
    area = 0.0
    for ax in range(3):
        nb = np.roll(lab, -1, axis=ax)
        cnt = np.count_nonzero(((lab == i) & (nb == j)) | ((lab == j) & (nb == i)))
        area += cnt * float(np.prod(h_vec)) / float(h_vec[ax])
    return area


def test_k3_voxel_path_psi_is_the_psi_of_the_domain(sampled):
    """Per domain: V = sum of the voxel volumes of the members, A = sum of their voxel surfaces minus twice the
    voxel faces between members (counted independently with ``np.roll``)."""
    res, _, vg = sampled
    vol = vg.volumes()
    sp = _sphericity_pass(res.tess, vol, PER, vg)
    assert sp.estimator == "voxel"
    piece_area = grain_surface_areas_voxel(vg, PER)
    lab = vg.labels
    n_compact = n_wrapping = 0
    for members in _members(res).values():
        if len(members) == 1:
            continue
        v = float(np.sum(vol[members]))
        a = float(np.sum(piece_area[members]))
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                a -= 2.0 * _voxel_pair_faces(lab, members[x], members[y], vg.h_vec)
        first = members[0]
        assert all(sp.percolating[m] == sp.percolating[first] for m in members)
        if sp.percolating[first]:
            n_wrapping += 1
            assert np.isnan(sp.psi[members]).all()
        else:
            n_compact += 1
            assert sp.psi[members] == pytest.approx(_psi_of(v, a), rel=1e-12)
            assert sp.psi[first] <= 1.0
    assert n_compact >= 1 and n_wrapping >= 1


def test_k3_voxel_and_engine_winding_agree_on_the_domains(sampled):
    res, _, vg = sampled
    dom = res.tess.crystal_domains()
    sp = _sphericity_pass(res.tess, vg.volumes(), PER, vg)
    for members in _members(res).values():
        assert sp.percolating[members[0]] == bool(dom.percolating[members[0]]), members


def test_k3_voxel_section_counts_each_domain_once(sampled):
    res, _, vg = sampled
    vol = vg.volumes()
    sp = _sphericity_pass(res.tess, vol, PER, vg)
    st = _stats(res.tess, vg.L, volumes=vol, voxel_grid=vg)["sphericity"]
    groups = _members(res)
    assert int(sp.first.sum()) == len(groups)
    n_perc = sum(bool(sp.percolating[m[0]]) for m in groups.values())
    assert st.get("n_percolating", 0) == n_perc
    psi = np.array([sp.psi[m[0]] for m in groups.values()])
    psi = psi[np.isfinite(psi)]
    if len(psi):
        assert st["mean"] == pytest.approx(float(np.mean(psi)), rel=1e-12)


def test_k3_singleton_domains_of_a_voxel_run_keep_the_piece_values_bit_for_bit(sampled):
    res, _, vg = sampled
    vol = vg.volumes()
    sp = _sphericity_pass(res.tess, vol, PER, vg)
    piece = sphericity(vol, grain_surface_areas_voxel(vg, PER))
    perc = percolating_grains_voxel(vg, PER)
    single = [m[0] for m in _members(res).values() if len(m) == 1]
    assert single
    np.testing.assert_array_equal(sp.psi[single], np.where(perc[single], np.nan, piece[single]))


def test_k3_domain_grid_relabels_in_the_dtype_of_the_grid():
    lab = np.zeros((4, 4, 4), dtype=np.uint8)
    lab[:, :, 2:] = 1
    lab[0, 0, 0] = 2
    vg = NS(labels=lab, h_vec=np.ones(3), n_grains=3)
    out = _domain_grid(vg, np.array([0, 0, 2]))
    assert out.labels.dtype == np.uint8 and out.n_grains == 3
    assert set(np.unique(out.labels).tolist()) == {0, 2}
    assert out.labels[0, 0, 0] == 2 and out.labels[1, 1, 3] == 0
    np.testing.assert_array_equal(out.h_vec, vg.h_vec)
