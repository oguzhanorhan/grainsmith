"""Identity contacts out of the boundary statistics (N-2), exact edge matching in the triple-line
length (B8), narrow label dtypes in the bounding-box scan (hardening).

N-2.  In the coherent-twin engine the pieces of ONE crystal are joined by contacts of identity class
``identity_perfect`` (same orientation, lattice-continuous: a periodic box face cut of a commensurate
crystal, or a cut that a twin family leaves inside a matrix band).  Such a contact is no grain
boundary, yet it became a ``boundaries.csv`` row (misorientation 0, ``boundary_type``
``identity_perfect``) and entered every consumer: on
``examples/twins/cu_commensurate_single_crystal_twins.yaml`` 5 of 11 rows, 3175.6 of 6842.4 A^2,
S_V +86.6 %, ``csl,area_fraction_non_csl`` 0.464 and ``gb_character,area_fraction_undefined`` 0.464
for a structure that is 100 % coherent Sigma3.  Decision: a contact that is not a boundary is not a
row.  Per piece pair only the area of its non-perfect contacts counts; a pair is dropped iff nothing
else is left.  ``identity_inherited`` / ``identity_new_misfit`` contacts (same orientation, but a
translation defect) stay.  Every consumer agrees because the twin tessellation exposes boundary faces
through ``cells`` / ``adjacency()`` (``margin`` and the surface of a piece keep every face).

B8.  ``triple_line_length_flat`` matched edge end points on rounded grid keys: copies of one vertex
that straddle a bucket boundary got different keys and the edge was counted several times
(periodic L = 100 box, 2 x 2 x 2 cube seeds shifted by (k + 1/2) tol: 2050-2700 A instead of 1200 A).
"""
from __future__ import annotations

import csv
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from grainsmith.analysis import analyze_boundaries, analyze_grains
from grainsmith.analysis.grains import grain_volumes
from grainsmith.analysis.statistics import (
    _label_bounding_boxes,
    compute_statistics,
    grain_face_counts_flat,
    grain_surface_areas_flat,
    percolating_grains_flat,
    percolating_grains_voxel,
    triple_line_length_flat,
)
from grainsmith.config.resolve import resolve_config
from grainsmith.constants import EULER_TOL
from grainsmith.crystal.cell import cell_matrix
from grainsmith.crystal.pointgroup import proper_rotation_quaternions
from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops
from grainsmith.io.twins_report import boundaries_extra, write_twins_contacts_csv
from grainsmith.pipeline import run
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.twins import commensurate as comm
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.tessellation import TwinFlatTessellation
from tests.twins_commensurate_common import A_CU, raw

PARAMS = TwinParams(a=A_CU, f3_target=None)
PER = [True] * 3
PERFECT = "identity_perfect"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _cubic():
    A = cell_matrix(A_CU, A_CU, A_CU, 90.0, 90.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(221))
    return A, proper_rotation_quaternions(A, rots)


def _build_sc(families, cells):
    fams = [NS(grain=0, variant=v, period_layers=p, thickness_layers=h, offset_layers=o)
            for v, p, h, o in families]
    cfg = NS(kind="single_crystal", cells=list(cells), random_families=None, lateral_cells=None,
             layers=None, families=fams or None)
    plan = comm.make_plan(cfg, A_CU, PARAMS.s_min)
    return comm.build_commensurate(plan, cfg, PARAMS, np.random.default_rng(0))


def _random_trd(seed, n=5, box=45.0):
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.twins.builder import build_exact

    L = np.full(3, box)
    pts = np.random.default_rng(seed).random((n, 3)) * L
    q = np.array([matrix_to_quat(r)
                  for r in Rotation.random(n, rng=np.random.default_rng(seed)).as_matrix()])
    tess = FlatTessellation(pts, L, PER)
    p = TwinParams(a=A_CU, f3_target=0.65, mode="bsp", max_generation=3)
    return build_exact(tess, q, p, np.random.default_rng(seed))


def _analysis(res, csl=True):
    """(boundary reports, grain reports, statistics) of a twin result, the way the pipeline calls them."""
    A, sym = _cubic()
    L = np.asarray(res.tess._L, dtype=np.float64)
    reps = analyze_boundaries(res.tess, res.quats, sym, A, L, PER, csl=csl)
    vol = grain_volumes(res.tess, L)
    grains = analyze_grains(res.tess, res.quats, A, L, volumes=vol)
    stats = compute_statistics(res.tess, vol, grains, reps, L, PER, csl=csl)
    return reps, grains, stats


def _pair_areas(res, perfect_label=False):
    """{(i, j): area} of the piece pairs i < j from the CONTACT TABLE (independent of the tessellation),
    counting only the contacts that are (``perfect_label`` False) or are (True) identity_perfect."""
    ct = res.contacts
    out: dict[tuple[int, int], float] = {}
    for a, b, area, lab in zip(ct["a"], ct["b"], ct["area"], ct["label"], strict=True):
        if a == b or (str(lab) == PERFECT) != perfect_label:
            continue
        key = (int(min(a, b)), int(max(a, b)))
        out[key] = out.get(key, 0.0) + float(area)
    return out


@pytest.fixture(scope="module")
def sc():
    """9 x 9 x 9 cells, one periodic {111} family (period 9, lamella 3): examples/twins/
    cu_commensurate_single_crystal_twins.yaml."""
    res = _build_sc([("111", 9, 3, 0)], (9, 9, 9))
    return res, *_analysis(res)


@pytest.fixture(scope="module")
def sc_crossing():
    res = _build_sc([("111", 12, 6, 0), ("-111", 12, 6, 0)], (12, 12, 12))
    return res, *_analysis(res)


# ---------------------------------------------------------------------------
# N-2: boundaries.csv rows
# ---------------------------------------------------------------------------
def test_n2_precondition_the_structure_has_perfect_contacts_and_coherent_ones_only_otherwise(sc):
    res, _, _, _ = sc
    labs = {str(x) for x in res.contacts["label"]}
    assert labs == {PERFECT, "coherent_twin"}
    assert len(res.engine.perfect_contacts()) == int(np.sum(res.contacts["label"] == PERFECT)) > 0


def test_n2_a_perfect_contact_is_not_a_boundary_row(sc):
    res, reps, _, _ = sc
    kept = _pair_areas(res)
    assert {(r.grain_i, r.grain_j) for r in reps} == set(kept)
    assert PERFECT not in set(boundaries_extra(res, reps)["boundary_type"])
    assert all(r.misorientation_deg > 1.0 for r in reps)                 # no 0 deg row
    assert len(reps) == 6                                                # 11 rows - 5 perfect pairs


def test_n2_the_row_area_is_the_non_perfect_contact_area_of_the_pair(sc_crossing):
    res, reps, _, _ = sc_crossing
    kept = _pair_areas(res)
    assert {(r.grain_i, r.grain_j) for r in reps} == set(kept)
    for r in reps:
        assert r.area_A2 == pytest.approx(kept[(r.grain_i, r.grain_j)], rel=1e-9)
    assert PERFECT not in set(boundaries_extra(res, reps)["boundary_type"])


def test_n2_inherited_and_new_misfit_contacts_stay_boundary_rows():
    res = _random_trd(41)                       # one identity_inherited contact next to perfect ones
    reps, _, _ = _analysis(res, csl=False)
    labs = [str(x) for x in res.contacts["label"]]
    assert "identity_inherited" in labs and PERFECT in labs
    extra = boundaries_extra(res, reps)
    assert "identity_inherited" in extra["boundary_type"] and PERFECT not in extra["boundary_type"]
    row = reps[extra["boundary_type"].index("identity_inherited")]
    assert row.misorientation_deg == pytest.approx(0.0, abs=1e-9) and row.area_A2 > 0.0
    # every pair that has a non-perfect contact is a row, no other; the perfect-only pairs are gone
    assert {(r.grain_i, r.grain_j) for r in reps} == set(_pair_areas(res))
    assert set(_pair_areas(res, True)) - set(_pair_areas(res))


def test_n2_a_pair_with_perfect_and_other_contacts_counts_only_the_other_area(sc, monkeypatch):
    """The decision is per contact: of a pair joined by several contacts only the perfect ones are
    dropped, the pair stays while one other contact is left and goes with the last."""
    res, _, _, _ = sc
    ct = res.contacts
    by_pair: dict[tuple[int, int], list[int]] = {}
    for k, (a, b) in enumerate(zip(ct["a"], ct["b"], strict=True)):
        by_pair.setdefault((int(min(a, b)), int(max(a, b))), []).append(k)
    pair, ks = next((p, v) for p, v in by_pair.items() if len(v) >= 3)
    cids = sorted(res.engine.contacts)                    # table row k <-> contact id cids[k]
    keep = ks[0]
    monkeypatch.setattr(res.engine, "perfect_contacts",
                        lambda: {cids[k] for k in range(len(cids)) if k != keep})
    tess = TwinFlatTessellation(res.tess.parent, res, res.engine)
    assert tess.adjacency() == [pair]
    geo_area = sum(f.area for f in tess.cells[pair[0]].faces if f.neighbor_id == pair[1])
    assert geo_area == pytest.approx(float(ct["area"][keep]), rel=1e-12)
    monkeypatch.setattr(res.engine, "perfect_contacts", lambda: set(cids))
    assert TwinFlatTessellation(res.tess.parent, res, res.engine).adjacency() == []


# ---------------------------------------------------------------------------
# N-2: every consumer agrees
# ---------------------------------------------------------------------------
def test_n2_statistics_follow_the_boundary_rows(sc):
    res, reps, grains, stats = sc
    kept = _pair_areas(res)
    V = float(np.prod(res.tess._L))
    a_gb = sum(kept.values())
    assert stats["boundaries"]["n_boundaries"] == len(kept) == len(reps)
    assert stats["boundaries"]["gb_area_total_A2"] == pytest.approx(a_gb, rel=1e-12)
    assert stats["boundaries"]["S_V_per_A"] == pytest.approx(a_gb / V, rel=1e-12)
    assert stats["mdf"]["n_boundaries"] == len(kept)
    # the structure is 100 % coherent Sigma3 (a 60 deg twist about <111>, character defined)
    assert stats["csl"]["area_fraction_sigma3"] == pytest.approx(1.0, abs=1e-12)
    assert stats["csl"]["area_fraction_non_csl"] == pytest.approx(0.0, abs=1e-12)
    assert stats["gb_character"]["area_fraction_undefined"] == 0.0
    assert stats["mdf"]["lagb_area_fraction"] == 0.0


def test_n2_adjacency_is_the_set_of_boundary_face_pairs(sc, sc_crossing):
    """The contract of every flat tessellation (adjacency = the pairs that share a positive-area face of
    ``cells``) holds for the twin pieces, with perfect contacts no face."""
    for res, _, _, _ in (sc, sc_crossing):
        tess = res.tess
        pairs = {(min(c.grain_id, f.neighbor_id), max(c.grain_id, f.neighbor_id))
                 for c in tess.cells for f in c.faces
                 if f.neighbor_id >= 0 and f.neighbor_id != c.grain_id and f.area > 0.0}
        assert set(tess.adjacency()) == pairs == set(_pair_areas(res))


def test_n2_topology_and_neighbour_counts_follow_the_boundary_rows(sc):
    res, reps, grains, stats = sc
    expect_nb = np.zeros(res.n_pieces, dtype=int)
    for i, j in _pair_areas(res):
        expect_nb[i] += 1
        expect_nb[j] += 1
    assert [g.n_neighbors for g in grains] == expect_nb.tolist()
    assert sum(g.n_neighbors for g in grains) == 2 * len(reps)
    faces = grain_face_counts_flat(res.tess)
    n_contacts = sum(1 for k in range(len(res.contacts["a"]))
                     if str(res.contacts["label"][k]) != PERFECT)
    assert int(faces.sum()) == 2 * n_contacts
    # the topology section counts crystal domains, each once (every member carries the F of its domain)
    assert stats["topology"]["faces_per_grain_max"] == int(res.tess.domain_face_counts().max())


def test_n2_twin_extra_columns_stay_aligned_with_the_rows(sc_crossing):
    res, reps, _, _ = sc_crossing
    extra = boundaries_extra(res, reps)
    assert {len(v) for v in extra.values()} == {len(reps)}
    kept = _pair_areas(res)
    for r, coh, coh_area in zip(reps, extra["coherent"], extra["coherent_area_A2"], strict=True):
        assert coh_area <= kept[(r.grain_i, r.grain_j)] * (1 + 1e-12)
        assert coh == (coh_area >= kept[(r.grain_i, r.grain_j)] * (1 - 1e-12))


def test_n2_single_crystal_family_rows_are_all_coherent(sc):
    res, reps, _, _ = sc
    extra = boundaries_extra(res, reps)
    assert set(extra["boundary_type"]) == {"coherent_twin"}
    assert all(extra["coherent"])
    assert extra["coherent_area_A2"] == pytest.approx([r.area_A2 for r in reps], rel=1e-12)


def test_n2_the_contact_table_and_the_twin_report_keep_listing_every_contact(sc, tmp_path):
    res, reps, _, _ = sc
    n = len(res.contacts["area"])
    write_twins_contacts_csv(res, tmp_path / "c.csv")
    with open(tmp_path / "c.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == n == 21
    assert sum(r["boundary_type"] == PERFECT for r in rows) == 15
    assert res.report["share_identity_perfect"] > 0.4
    assert res.report["identity_contacts"]["perfect"] == 15


def test_n2_the_pieces_keep_every_face_for_margin_surface_and_self_contact(sc):
    res, _, _, _ = sc
    tess, ct = res.tess, res.contacts
    n_face = np.bincount(ct["a"], minlength=res.n_pieces) + np.bincount(ct["b"], minlength=res.n_pieces)
    assert [len(c.faces) for c in tess.piece_cells] == n_face.tolist()
    assert sum(len(c.faces) for c in tess.cells) < sum(len(c.faces) for c in tess.piece_cells)
    # margin reads the complete polytope: a point inside a piece sees the planes of its perfect cuts
    for i in range(res.n_pieces):
        x = tess._centroid[i][None, :]
        ref = min(float((f.vertices[0] - x[0]) @ f.unit_normal) for f in tess.piece_cells[i].faces)
        assert tess.margin(x, i)[0] == pytest.approx(ref, rel=1e-12, abs=1e-12)
    # the surface of a piece is its whole polytope surface (the sphericity uses the domain surface, K-3)
    surf = np.bincount(ct["a"], weights=ct["area"], minlength=res.n_pieces) \
        + np.bincount(ct["b"], weights=ct["area"], minlength=res.n_pieces)
    assert grain_surface_areas_flat(tess) == pytest.approx(surf, rel=1e-12)


def test_n2_a_piece_that_touches_its_own_image_keeps_percolating_and_has_no_boundary():
    res = _build_sc([], (6, 7, 8))                                   # one piece, three perfect self contacts
    assert res.n_pieces == 1
    assert percolating_grains_flat(res.tess).tolist() == [True]
    assert res.tess.adjacency() == [] and res.tess.cells[0].faces == []
    assert len(res.tess.piece_cells[0].faces) == 6
    reps, _, stats = _analysis(res)
    assert reps == [] and stats["boundaries"]["n_boundaries"] == 0
    assert stats["sphericity"]["n_percolating"] == 1


def test_n2_without_perfect_contacts_the_cells_are_the_piece_cells():
    from tests.twins_common import make_flat, params

    from grainsmith.tessellation.twins.builder import build_exact

    tess, q, L, rng = make_flat(4, 70.0, 3, False)
    res = build_exact(tess, q, params(f3_target=0.3), rng)
    assert not res.engine.perfect_contacts()
    assert res.tess.cells is res.tess.piece_cells


# ---------------------------------------------------------------------------
# N-2: end to end (the example of the finding)
# ---------------------------------------------------------------------------
def _rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_n2_end_to_end_single_crystal_twin_family(tmp_path):
    comm_cfg = dict(kind="single_crystal", cells=[9, 9, 9],
                    families=[dict(grain=0, variant="111", period_layers=9, thickness_layers=3,
                                   offset_layers=0)])
    res = run(resolve_config(raw(tmp_path, comm_cfg)))
    out = res.outdir
    brows = _rows(out / "boundaries.csv")
    assert len(brows) == 6 and {r["boundary_type"] for r in brows} == {"coherent_twin"}
    assert sum(float(r["area_A2"]) for r in brows) == pytest.approx(3666.8, abs=0.05)
    st = {(r["section"], r["key"]): r["value"] for r in _rows(out / "statistics.csv")}
    assert int(st[("boundaries", "n_boundaries")]) == 6
    assert float(st[("boundaries", "gb_area_total_A2")]) == pytest.approx(3666.8, abs=0.05)
    assert float(st[("csl", "area_fraction_non_csl")]) == pytest.approx(0.0, abs=1e-12)
    assert float(st[("gb_character", "area_fraction_undefined")]) == 0.0
    assert int(st[("mdf", "n_boundaries")]) == 6
    # mdf.csv: no area at the 0 deg bin (it held the identity rows), all of it in the 60 deg bin
    mdf = _rows(out / "mdf.csv")
    assert float(mdf[0]["area_weighted_density"]) == 0.0 and float(mdf[0]["number_density"]) == 0.0
    # grains.csv, microstructure.json, summary.csv agree with the rows
    grains = _rows(out / "grains.csv")
    assert sum(int(g["n_neighbors"]) for g in grains) == 2 * len(brows)
    ms = json.loads((out / "microstructure.json").read_text())
    assert len(ms["boundaries"]) == len(brows)
    summary = {(r["section"], r["key"]): r["value"] for r in _rows(out / "summary.csv")}
    assert int(summary[("boundaries", "number")]) == len(brows)
    # the twin tables list every contact, perfect ones included
    contacts = _rows(out / "twins_contacts.csv")
    assert sum(r["boundary_type"] == PERFECT for r in contacts) == 15


# ---------------------------------------------------------------------------
# B8: edge end points on a bucket boundary
# ---------------------------------------------------------------------------
def _cube_seeds(o, per_axis=(2, 2, 2), cell=50.0):
    return (np.array(list(np.ndindex(*per_axis))) * cell + cell / 2 + np.asarray(o)) % (
        np.asarray(per_axis) * cell)


@pytest.mark.parametrize("k", range(1000, 1020))
def test_b8_a_vertex_on_a_quantisation_boundary_is_one_vertex(k):
    L = np.full(3, 100.0)
    tol = EULER_TOL * float(L.max())
    tess = FlatTessellation(_cube_seeds((k + 0.5) * tol), L, PER)
    assert triple_line_length_flat(tess, L, PER) == pytest.approx(12 * 100.0, rel=1e-9)


@pytest.mark.parametrize("k", [1000, 1003, 1007, 1011, 1019])
def test_b8_the_slab_box_has_the_same_lines_whatever_the_sub_tolerance_shift(k):
    """[T, T, F]: the same quantisation boundaries on the free axis."""
    L = np.full(3, 100.0)
    tol = EULER_TOL * float(L.max())
    seeds = _cube_seeds((k + 0.5) * tol)
    seeds[:, 2] = np.where(seeds[:, 2] < 50.0, 25.0, 75.0) + (k + 0.5) * tol
    tess = FlatTessellation(seeds, L, [True, True, False])
    # 4 vertical lines (100 A) + 2 lines along x + 2 along y at z = 50 (100 A each)
    assert triple_line_length_flat(tess, L, [True, True, False]) == pytest.approx(800.0, rel=1e-9)


def _legacy_triple_line_length_flat(tess, box_lengths, periodic):
    """Verbatim the rounded-key matcher this module used before B8 (the oracle of the bit-identity test)."""
    L = np.asarray(box_lengths, dtype=np.float64)
    tol = EULER_TOL * float(np.max(L))
    n_quant = [max(1, int(round(L[ax] / tol))) for ax in range(3)]

    def key(v):
        out = []
        for ax in range(3):
            if periodic[ax]:
                q = int(round((v[ax] % L[ax]) / tol)) % n_quant[ax]
            else:
                q = int(round(v[ax] / tol))
            out.append(q)
        return (out[0], out[1], out[2])

    per_axis = np.array(periodic, dtype=bool)

    def same_midpoint(m1, m2):
        d = m2 - m1
        d = np.where(per_axis, d - np.round(d / L) * L, d)
        return bool(np.max(np.abs(d)) <= tol)

    edges: dict = {}
    for cell in tess.cells:
        gid = cell.grain_id
        for face in cell.faces:
            if face.neighbor_id < 0:
                continue
            verts = face.vertices
            m = len(verts)
            for k in range(m):
                v_a = verts[k]
                v_b = verts[(k + 1) % m]
                length = float(np.linalg.norm(v_b - v_a))
                if length < tol:
                    continue
                ka, kb = key(v_a), key(v_b)
                ekey = (ka, kb) if ka <= kb else (kb, ka)
                mid = 0.5 * (v_a + v_b)
                group = edges.setdefault(ekey, [])
                for rec in group:
                    if same_midpoint(rec[0], mid):
                        break
                else:
                    rec = [mid, length, set()]
                    group.append(rec)
                rec[2].add(gid)
                rec[2].add(int(face.neighbor_id))
    return float(sum(length for group in edges.values()
                     for _, length, grains in group if len(grains) >= 3))


@pytest.mark.parametrize("n,seed,periodic", [
    (8, 1, PER), (14, 2, PER), (27, 3, PER), (50, 4, PER), (90, 5, PER),
    (20, 6, [True, True, False]), (60, 7, [True, False, False]), (30, 8, [False, False, False]),
    (45, 9, [True, True, False]),
])
def test_b8_generic_tessellations_give_the_bit_identical_length(n, seed, periodic):
    rng = np.random.default_rng(seed)
    L = np.array([60.0, 70.0, 80.0])
    tess = FlatTessellation(rng.random((n, 3)) * L, L, periodic)
    new = triple_line_length_flat(tess, L, periodic)
    assert new > 0.0 and new == _legacy_triple_line_length_flat(tess, L, periodic)


def test_b8_distinct_vertices_on_opposite_sides_of_the_torus_stay_distinct():
    """Two different edges that join the same two wrapped nodes ([0, L/2] and [L/2, L = 0]) are still two
    lines: the end point clustering must not merge vertices that are L/2 apart."""
    L = np.full(3, 40.0)
    tess = FlatTessellation(_cube_seeds(0.0, cell=20.0), L, PER)
    assert triple_line_length_flat(tess, L, PER) == pytest.approx(12 * 40.0, rel=1e-9)


# ---------------------------------------------------------------------------
# hardening: narrow label dtypes
# ---------------------------------------------------------------------------
def test_label_bounding_boxes_of_a_uint8_grid_with_label_255():
    lab = np.zeros((4, 5, 6), dtype=np.uint8)
    lab[1:3, 1:4, 2:5] = 255
    lab[0, 0, 0] = 7
    lo, hi = _label_bounding_boxes(lab, 256)
    assert lo[255].tolist() == [1, 1, 2] and hi[255].tolist() == [3, 4, 5]
    assert lo[7].tolist() == [0, 0, 0] and hi[7].tolist() == [1, 1, 1]
    assert lo[200].tolist() == [0, 0, 0] and hi[200].tolist() == [0, 0, 0]       # absent label


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16, np.int32, np.int64])
def test_label_bounding_boxes_do_not_depend_on_the_dtype(dtype):
    top = int(min(np.iinfo(dtype).max, 255))
    lab = np.zeros((3, 4, 5), dtype=dtype)
    lab[0:2, 1:3, 3:5] = top
    lo, hi = _label_bounding_boxes(lab, top + 1)
    assert lo[top].tolist() == [0, 1, 3] and hi[top].tolist() == [2, 3, 5]


def test_percolating_grain_with_label_255_in_a_uint8_grid():
    lab = np.zeros((6, 6, 6), dtype=np.uint8)
    lab[:, 2:4, 2:4] = 255                               # a column through the whole periodic z axis
    lab[2:4, 4:6, 4:6] = 3                               # a compact grain
    vg = NS(labels=lab, n_grains=256)
    perc = percolating_grains_voxel(vg, PER)
    assert bool(perc[255]) and not bool(perc[3])
    assert int(np.count_nonzero(perc[1:255])) == 0
