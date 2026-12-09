"""WP-6 (review 3): commensurate twins -- YY-3, YY-4, Y-5, Y-6, YO-7, YO-8, O-9.

Every test here was written RED against HEAD ``ef08da5`` first (the finding reproduced), then the
smallest fix was applied.  The geometry is built through the builder API (no CLI) so the module
stays fast.  Contracts that the older suites pin (``test_twins_commensurate_*``) are untouched.
"""
from __future__ import annotations

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from grainsmith.errors import ConfigError
from grainsmith.tessellation.twins import commensurate as comm
from grainsmith.tessellation.twins import diagnostics
from grainsmith.tessellation.twins.commensurate import families as fam
from grainsmith.tessellation.twins.commensurate import plan as cplan
from grainsmith.tessellation.twins.commensurate.slabs import slab_envelopes
from grainsmith.tessellation.twins.engine import TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from tests.twins_commensurate_common import A_CU

PARAMS = TwinParams(a=A_CU, f3_target=None)
V111, VM111 = "111", "-111"


def _sc_cfg(cells, families=None, random_families=None):
    return NS(kind="single_crystal", cells=list(cells), random_families=random_families,
              lateral_cells=None, layers=None,
              families=None if families is None else [NS(**f) for f in families])


def build_sc(families, cells=(12, 12, 12), params=PARAMS, seed=0):
    cfg = _sc_cfg(cells, families)
    plan = comm.make_plan(cfg, A_CU, params.s_min)
    return comm.build_commensurate(plan, cfg, params, np.random.default_rng(seed))


def fam_spec(variant, offset, P=12, h=6, grain=0):
    return dict(grain=grain, variant=variant, period_layers=P, thickness_layers=h, offset_layers=offset)


def film_engine(layers, cells=(6, 4), params=PARAMS):
    """Engine of a film stack handed to the engine directly (negative controls bypass the G1 rules: the plan is
    made with s_min = 1 and only supplies the box and the slab; the engine judges the stack by ``params``)."""
    cfg = NS(kind="film", lateral_cells=list(cells), layers=list(layers), n_domains=None,
             total_layers=None, cells=None, families=None, random_families=None)
    plan = comm.make_plan(cfg, A_CU, 1)
    eng = TwinEngine(slab_envelopes(plan.slabs, plan.L), np.array([s.R for s in plan.slabs]), plan.L, params)
    chain = fam.ChainFamily(np.array([0.0, 0.0, 1.0]), plan.film["anchor"],
                            [int(v) for v in np.cumsum(layers)[:-1]], eng.fcc.d111, total=int(sum(layers)))
    fam.apply_family(eng, [0], chain, 0)
    fam.reflag(eng)
    return eng


# ======================================================================================
# YY-3  apply_family leaves a piece lying wholly inside a new twin band in the matrix lattice
# ======================================================================================
@pytest.mark.parametrize("k", range(12))
def test_yy3_every_offset_of_a_crossing_second_family_builds(k):
    res = build_sc([fam_spec(V111, 0), fam_spec(VM111, k)])
    rep = res.report
    assert rep["n_families"] == 2 and rep["n_registry_failures"] == 0
    assert rep["identity_contacts"]["new_misfit"] == 0 and rep["identity_contacts"]["inherited"] == 0
    assert fam.audit(res.engine)["ok"]


def test_yy3_the_twelve_offsets_are_one_structure_translated_by_a_lattice_vector():
    """a/2[1-10] lies in the (111) mirror plane (it leaves the 111 family invariant) and shifts the -111 family
    by exactly one layer, so offsets K and K+1 are the same periodic structure: every extensive geometric
    invariant must agree across K = 0..11."""
    inv = []
    for k in range(12):
        e = build_sc([fam_spec(V111, 0), fam_spec(VM111, k)]).engine
        reg = sum(p.vol for p in e.pieces.values() if p.gen == 1)
        inv.append((e.A_tot, e.A_coh, e.A_s9, reg))
    inv = np.array(inv)
    assert np.allclose(inv, inv[0], rtol=1e-9, atol=1e-6), inv


def test_yy3_a_piece_inside_the_new_band_takes_the_bands_lattice():
    e = build_sc([fam_spec(V111, 0), fam_spec(VM111, 6)]).engine
    n = np.array([-1.0, 1.0, 1.0]) / math.sqrt(3.0)
    fm = fam.PeriodicFamily(n, 0.0, 6, 6, 12, e.fcc.d111)
    for p in e.pieces.values():
        lo, hi = p.extent(n)
        in_band, _ = fm._is_T(0.5 * (lo + hi))
        if len(fm.cuts(lo, hi)) == 0 and in_band and p.role == "near":
            pytest.fail(f"piece {p.pid} (vol {p.vol:.2f}) lies in a -111 twin band but kept the matrix lattice")


# ======================================================================================
# YY-4  TwinFlatTessellation.margin wraps around the piece centroid
# ======================================================================================
def _head_margin(tess, X, i):
    """Verbatim HEAD (ef08da5) ``TwinFlatTessellation.margin``."""
    from grainsmith.tessellation.flat import WALL_NEIGHBOR_ID
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    center = tess._centroid[i]
    dx = X - center
    for ax in range(3):
        if tess._periodic[ax]:
            dx[:, ax] -= np.round(dx[:, ax] / tess._L[ax]) * tess._L[ax]
    Xl = center + dx
    margins = np.full(len(X), np.inf, dtype=np.float64)
    for face in tess._cells[i].faces:
        if face.neighbor_id == WALL_NEIGHBOR_ID:
            continue
        margins = np.minimum(margins, (face.vertices[0] - Xl) @ face.unit_normal)
    return margins


@pytest.fixture(scope="module")
def one_family():
    res = build_sc([fam_spec(V111, 0)])
    rng = np.random.default_rng(1)
    X = rng.random((30000, 3)) * np.asarray(res.engine.L)
    return res, X


def test_yy4_owned_points_have_the_exact_plane_margin_of_their_polytope(one_family):
    res, X = one_family
    t = res.tess
    n2o = {v: k for k, v in res.old_to_new.items()}
    for i in range(t.n_grains):
        Xi = X[t.owns(X, i)]
        if not len(Xi):
            continue
        m = t.margin(Xi, i)
        assert (m > 0).all(), f"piece {i}: {(m <= 0).sum()} owned points with margin <= 0 (min {m.min():.3f})"
        # independent: the piece is {x : n_f . x <= b_f}
        P = res.engine.pieces[n2o[i]]
        ref = np.min([f.b - Xi @ f.n for f in P.faces], axis=0)
        assert np.allclose(m, ref, atol=1e-9), (i, np.abs(m - ref).max())


def test_yy4_margin_sign_is_ownership_for_every_piece(one_family):
    res, X = one_family
    t = res.tess
    for i in range(t.n_grains):
        own = t.owns(X, i)
        m = t.margin(X, i)
        assert ((m > 0) == own).all(), f"piece {i}: sign of margin disagrees with owns for {((m > 0) != own).sum()} points"
        assert (m[~own] <= 0).all()


def test_yy4_margin_is_invariant_under_box_translations_of_an_owned_point(one_family):
    res, X = one_family
    t = res.tess
    L = np.asarray(res.engine.L)
    for i in range(t.n_grains):
        Xi = X[t.owns(X, i)][:400]
        if not len(Xi):
            continue
        m0 = t.margin(Xi, i)
        for s in ((1, 0, 0), (0, -1, 0), (0, 0, 1), (-1, 1, -1)):
            assert np.allclose(t.margin(Xi + np.array(s) * L, i), m0, atol=1e-9)


def test_yy4_points_the_old_wrap_already_got_right_are_bit_identical(one_family):
    res, X = one_family
    t = res.tess
    n_checked = 0
    for i in range(t.n_grains):
        m_head = _head_margin(t, X, i)
        good = m_head > 0
        if not good.any():
            continue
        assert np.array_equal(t.margin(X[good], i), m_head[good])
        n_checked += int(good.sum())
    assert n_checked > 1000


def test_yy4_outside_points_get_the_margin_of_the_nearest_image_never_a_worse_one(one_family):
    """Outside every image the margin is the least negative image distance: continuous across the piece
    boundary (the old first guess could be ~ -L for a point a hair outside the polytope), so it can only
    be >= the old value, and it stays <= 0."""
    res, X = one_family
    t = res.tess
    for i in range(t.n_grains):
        m, m_head, own = t.margin(X, i), _head_margin(t, X, i), t.owns(X, i)
        assert (m >= m_head).all()
        assert (m[~own] <= 0).all()
    # a point a hair outside / inside a face of a long slanted piece: no jump
    i = 3
    n2o = {v: k for k, v in res.old_to_new.items()}
    P = res.engine.pieces[n2o[i]]
    f = max(P.faces, key=lambda g: len(g.poly))
    c = f.poly.mean(axis=0)
    eps = 1e-6
    m_in, m_out = t.margin((c - eps * f.n)[None], i)[0], t.margin((c + eps * f.n)[None], i)[0]
    assert m_in == pytest.approx(eps, abs=1e-9) and m_out == pytest.approx(-eps, abs=1e-9)


# ======================================================================================
# Y-5  m_min > s_min escapes G1 (plan level)
# ======================================================================================
def test_y5_film_layers_check_refuses_domains_thinner_than_m_min():
    cplan.film_layers_check([3, 6, 3, 6], 3)                       # fine with m_min = s_min
    cplan.film_layers_check([3, 6, 3, 6], 3, 3)
    with pytest.raises(ConfigError, match=r"m_min"):
        cplan.film_layers_check([3, 6, 3, 6], 3, 4)
    cplan.film_layers_check([6, 6, 6], 3, 6)                       # exactly m_min is allowed


def test_y5_make_plan_passes_m_min_to_the_film_rules():
    cfg = NS(kind="film", lateral_cells=[6, 4], layers=[3, 6, 3, 6], n_domains=None, total_layers=None,
             cells=None, families=None, random_families=None)
    comm.make_plan(cfg, A_CU, 3)                                   # signature of old callers still works
    with pytest.raises(ConfigError, match=r"m_min"):
        comm.make_plan(cfg, A_CU, 3, 4)


def test_y5_random_film_stack_respects_m_min():
    lay = cplan.draw_layers(np.random.default_rng(7), 5, 90, 5.0, 0.4, 3, m_min=5)
    assert min(lay) >= 5 and sum(lay) == 90 and cplan.stacking_periodic(lay)
    # m_min <= s_min changes nothing (bit-identical stream)
    assert (cplan.draw_layers(np.random.default_rng(7), 5, 60, 8.0, 0.4, 3, m_min=3)
            == cplan.draw_layers(np.random.default_rng(7), 5, 60, 8.0, 0.4, 3))


def test_y5_thickness_admissible_uses_the_larger_of_s_min_and_m_min():
    assert fam.thickness_admissible(3, 9, 3, 3) and fam.thickness_admissible(6, 9, 3, 3)
    assert not fam.thickness_admissible(3, 9, 3, 4)               # lamella 3 < m_min 4
    assert not fam.thickness_admissible(6, 9, 3, 4)               # matrix 9 - 6 = 3 < m_min 4
    assert fam.thickness_admissible(6, 12, 3, 6) and not fam.thickness_admissible(6, 12, 3, 7)
    assert fam.thickness_admissible(9, 0, 3, 5)                    # P = 0 (single lamella): no matrix slab
    # the options the config error message lists are exactly the admissible ones
    for P in (9, 12, 15):
        for m in (3, 4, 6):
            assert fam.thickness_options(P, 3, m) == [h for h in range(1, P + 1)
                                                      if h % 3 == 0 and fam.thickness_admissible(h, P, 3, m)]


def test_y5_builder_refuses_a_family_that_will_fail_g29_at_creation():
    """Not a late QAGateError at G29 after the whole tessellation: a ConfigError naming m_min."""
    p4 = TwinParams(a=A_CU, f3_target=None, m_min=4)
    with pytest.raises(ConfigError, match=r"m_min"):
        build_sc([fam_spec(V111, 0, P=9, h=3)], cells=(9, 9, 9), params=p4)
    layers = [3, 6, 3, 6]
    cfg = NS(kind="film", lateral_cells=[6, 4], layers=layers, n_domains=None, total_layers=None,
             cells=None, families=None, random_families=None)
    plan = comm.make_plan(cfg, A_CU, 3)                            # (old-style plan: no m_min at plan time)
    with pytest.raises(ConfigError, match=r"m_min"):
        comm.build_commensurate(plan, cfg, p4, np.random.default_rng(0))


# config/resolve.py (owned by WP-7) must pass the m_min to the plan and use the same thickness rule as the
# builder; remove this marker when the patch is in (strict: an unexpected pass tells you so):
#   resolve.py ~L1187   plan = cplan.make_plan(cm, a, tw.s_min, tw.m_min)
#   resolve.py ~L1223   if not fam.thickness_admissible(f.thickness_layers, f.period_layers, tw.s_min, tw.m_min):
#                           lo_name = "s_min" if tw.m_min <= tw.s_min else "m_min"
#                           ... "leave a slab thinner than {lo_name} = {max(tw.s_min, tw.m_min)} layers" ...
@pytest.mark.xfail(strict=True, reason="Y-5 needs the config/resolve.py patch (pass tw.m_min to make_plan; "
                   "Rule 40a via fam.thickness_admissible), see the comment above")
def test_y5_resolve_rejects_m_min_above_s_min_at_g1(tmp_path):
    from grainsmith.config.resolve import resolve_config
    from tests.twins_commensurate_common import raw

    for comm_cfg in (dict(kind="film", lateral_cells=[6, 4], layers=[3, 6, 3, 6]),
                     dict(kind="single_crystal", cells=[9, 9, 9],
                          families=[dict(grain=0, variant="111", period_layers=9, thickness_layers=3,
                                         offset_layers=0)])):
        with pytest.raises(ConfigError, match=r"m_min"):
            resolve_config(raw(tmp_path, comm_cfg, twins={"m_min": 4}))


# ======================================================================================
# Y-6  ghost triple / quadruple lines
# ======================================================================================
JUNC = ("junction_n_lines", "junction_J0", "junction_J1", "junction_J2", "junction_J3",
        "junction_strict_testable", "junction_brandon_testable")


def test_y6_parallel_lamellae_have_no_triple_lines():
    rep = build_sc([fam_spec(V111, 0)]).report
    for k in JUNC:
        assert rep[k] == 0, (k, rep[k])
    assert rep["junction_types_strict"] == {}


def test_y6_plain_crystals_and_a_plain_bicrystal_have_no_triple_lines():
    for fams in (None, []):
        assert build_sc(fams, cells=(6, 7, 8)).report["junction_n_lines"] == 0
    cfg = NS(kind="film", lateral_cells=[6, 4], layers=[6, 6], n_domains=None, total_layers=None,
             cells=None, families=None, random_families=None)
    rep = comm.build_commensurate(comm.make_plan(cfg, A_CU, 3), cfg, PARAMS, np.random.default_rng(0)).report
    assert rep["junction_n_lines"] == 0
    cfgb = NS(kind="bicrystal", sigma=13, boundary_plane=None, lateral_multiples=[2, 5], tilt_axis=None,
              grain_periods=None, grain_thickness_A=None, grain2_translation=[0.25, 0.0, 0.5],
              translation_steps=4, families=None, random_families=None, cells=None, layers=None,
              lateral_cells=None)
    plan = comm.make_plan(cfgb, A_CU, 3)
    rep = comm.build_commensurate(plan, cfgb, PARAMS, np.random.default_rng(0)).report
    assert rep["junction_n_lines"] == 0, "two parallel grain boundaries meet in no line"


def test_y6_two_crossing_families_give_the_eight_closed_lines_of_the_geometry():
    """Independent geometry of the 111 + -111 (P = 12, h = 6) 12-cell box.  The twin planes of the 111 family
    are the sheets x + y + z = const, those of the -111 family -x + y + z = const.  Two sheets of each family
    meet the other family's sheets in 2 x 2 x 2 = 8 closed lines along [0 1 -1], each wrapping the torus once
    (length 12 a sqrt(2)); at each of them the three boundaries are X|T1 (Sigma3), X|T2 (Sigma3) and
    T1|T2 (Sigma9), i.e. the strict type 3-3-9 with Sigma3 x Sigma3 -> Sigma9 satisfied."""
    loop = A_CU * 12 * math.sqrt(2.0)
    for k in (0, 3, 7):                          # offsets are one structure translated by a lattice vector
        res = build_sc([fam_spec(V111, 0), fam_spec(VM111, k)])
        rep = res.report
        tl = diagnostics.triple_lines(res.engine)
        assert rep["junction_n_lines"] == 8 and len(tl["length"]) == 8
        assert np.allclose(tl["length"], loop, atol=1e-6)
        assert (rep["junction_J0"], rep["junction_J1"], rep["junction_J2"], rep["junction_J3"]) == (0, 0, 0, 8)
        assert rep["junction_types_strict"] == {"3-3-9": 8}
        assert rep["junction_strict_testable"] == 8 and rep["junction_strict_violating"] == 0
        assert rep["junction_brandon_testable"] == 8 and rep["junction_brandon_violating"] == 0


def test_y6_junction_counts_are_integers_and_sum_up():
    rep = build_sc([fam_spec(V111, 0), fam_spec(VM111, 0)]).report
    for k in ("junction_n_lines", "junction_J0", "junction_J1", "junction_J2", "junction_J3",
              "junction_strict_testable", "junction_brandon_testable"):
        assert rep[k] == round(rep[k]), (k, rep[k])
    assert rep["junction_J0"] + rep["junction_J1"] + rep["junction_J2"] + rep["junction_J3"] == rep["junction_n_lines"]


def test_y6_tessellation_carries_the_physical_triple_line_length_for_the_statistics():
    """analysis/statistics.py counts the cell-face edges of the PIECES: ghost lines at the box faces (237.5 A
    for one family) and lines cut differently by the pieces (a domain-labelled count would give 204.5 A for
    the 490.8 A of two families).  The tessellation hands the physical length over; statistics.py uses it
    when it is not None."""
    assert build_sc([fam_spec(V111, 0)]).tess.triple_line_length_A == 0.0
    loop = A_CU * 12 * math.sqrt(2.0)
    t2 = build_sc([fam_spec(V111, 0), fam_spec(VM111, 0)]).tess
    assert t2.triple_line_length_A == pytest.approx(8 * loop, rel=1e-9)
    from grainsmith.analysis.statistics import triple_line_length_flat
    assert triple_line_length_flat(build_sc([fam_spec(V111, 0)]).tess, np.array([12 * A_CU] * 3),
                                   [True] * 3) > 0.0       # the piece-level count that the patch replaces


def test_y6_line_merging_on_the_torus_counts_views_once_and_closes_loops():
    L = np.array([10.0, 10.0, 10.0])
    seg = (np.array([1.0, 2.0, 3.0]), np.array([4.0, 2.0, 3.0]))
    # the same segment seen three times, once in the next box image
    ln = diagnostics._merge_segments_torus([seg, seg, (seg[0] + [10.0, 0, 0], seg[1] + [10.0, 0, 0])], L)
    assert ln == pytest.approx([3.0])
    # two segments that continue each other through the periodic face are one line of the summed length
    a = (np.array([6.0, 5.0, 5.0]), np.array([10.0, 5.0, 5.0]))
    b = (np.array([0.0, 5.0, 5.0]), np.array([2.0, 5.0, 5.0]))
    assert diagnostics._merge_segments_torus([a, b], L) == pytest.approx([6.0])
    # a closed line (segments covering the whole period) is counted once with the period length
    c = (np.array([0.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0]))
    d2 = (np.array([5.0, 5.0, 5.0]), np.array([10.0, 5.0, 5.0]))
    assert diagnostics._merge_segments_torus([c, d2], L) == pytest.approx([10.0])
    # collinear but apart: two lines
    e = (np.array([0.0, 1.0, 1.0]), np.array([2.0, 1.0, 1.0]))
    f = (np.array([5.0, 1.0, 1.0]), np.array([7.0, 1.0, 1.0]))
    assert sorted(diagnostics._merge_segments_torus([e, f], L)) == pytest.approx([2.0, 2.0])


# ======================================================================================
# YO-7  continuity through identity_perfect contacts is not tracked by the audits
# ======================================================================================
def test_yo7_odd_film_stack_closing_into_a_two_layer_matrix_domain_is_flagged():
    """[1, 5, 1]: sum(odd) - sum(even) = -3 = 0 (mod 3): periodic.  The two 1-layer matrix domains are one
    crystal through the periodic boundary: a matrix slab of 2 layers between two twin planes = an
    extrinsic stacking fault.  Per-piece audits never see it."""
    eng = film_engine([1, 5, 1])
    a = fam.audit(eng)
    assert not a["ok"] and a["bad"].get("stack_below_smin", 0) >= 1, a
    d = diagnostics.audit(eng)
    assert d["n_separation_below_smin"] >= 1 and d["min_mirror_separation"] == 2


@pytest.mark.parametrize("layers", [[6, 6, 6], [4, 5, 4], [3, 9, 3], [9, 6, 9, 6]])
def test_yo7_valid_film_stacks_are_not_flagged(layers):
    eng = film_engine(layers)
    a = fam.audit(eng)
    assert a["ok"], a
    d = diagnostics.audit(eng)
    assert d["n_separation_below_smin"] == 0 and d["min_mirror_separation"] >= 3


def test_yo7_odd_film_merged_matrix_domain_is_measured_across_the_boundary():
    """[4, 5, 4]: the matrix is 4 + 4 = 8 layers thick through the wrap; the twin is 5."""
    d = diagnostics.audit(film_engine([4, 5, 4]))
    assert d["n_lamella_separations"] == 2
    assert d["min_mirror_separation"] == 5
    assert d["min_coherent_slab_layers"] == pytest.approx(5.0, abs=1e-6)


def test_yo7_corner_fragments_do_not_trigger_a_below_m_min_diagnostic():
    """A twin plane cut by the box faces leaves corner fragments only 0.5 layer thick; they are pieces of
    6-layer-thick periodic domains."""
    res = build_sc([fam_spec(V111, 0)])
    d = res.report
    assert d["min_coherent_slab_layers"] == pytest.approx(6.0, abs=1e-6)
    assert d["coherent_area_share_below_mmin_layers"] == 0.0
    assert d["n_lamella_separations"] == 2 and d["min_mirror_separation"] == 6   # X band and T band
    p4 = build_sc([fam_spec(V111, 0, P=9, h=3)], cells=(9, 9, 9)).report
    assert p4["min_coherent_slab_layers"] == pytest.approx(3.0, abs=1e-6)       # 3-layer lamella
    assert p4["coherent_area_share_below_mmin_layers"] == 0.0


def test_yo7_crystal_domains_join_pieces_through_perfect_contacts_only():
    e = build_sc([fam_spec(V111, 0)]).engine
    label, off = e.crystal_domains()
    mat = {p for p, P in e.pieces.items() if P.gen == 0}
    twin = {p for p, P in e.pieces.items() if P.gen == 1}
    assert len({label[p] for p in mat}) == 1 and len({label[p] for p in twin}) == 1
    assert label[next(iter(mat))] != label[next(iter(twin))]
    # a bicrystal keeps its two grains separate
    cfgb = NS(kind="bicrystal", sigma=5, boundary_plane=None, lateral_multiples=[3, 5], tilt_axis=None,
              grain_periods=None, grain_thickness_A=None, grain2_translation=[0.25, 0.0, 0.5],
              translation_steps=4, families=None, random_families=None, cells=None, layers=None,
              lateral_cells=None)
    eb = comm.build_commensurate(comm.make_plan(cfgb, A_CU, 3), cfgb, PARAMS, np.random.default_rng(0)).engine
    lb, _ = eb.crystal_domains()
    assert len(set(lb.values())) == 2


# ======================================================================================
# YO-8  h = 2 (mod 3): a family that is not what it claims to be
# ======================================================================================
@pytest.mark.parametrize("h", [4, 5, 7, 8])
def test_yo8_not_reachable_from_a_config_rule_40a_refuses_it_at_g1(tmp_path, h):
    from grainsmith.config.resolve import resolve_config
    from tests.twins_commensurate_common import raw

    comm_cfg = dict(kind="single_crystal", cells=[12, 12, 12],
                    families=[dict(grain=0, variant="111", period_layers=12, thickness_layers=h,
                                   offset_layers=0)])
    with pytest.raises(ConfigError, match="multiple of 3"):
        resolve_config(raw(tmp_path, comm_cfg))


@pytest.mark.parametrize("h", [4, 5, 7, 8])
def test_yo8_direct_api_refuses_thickness_that_is_not_a_multiple_of_3(h):
    """API-only: h = 5 / 8 used to build a lamella of true mirror separation h + 1 while the report
    carried h (lamella_mirror_sep = [5, 5, 5] next to min_mirror_separation = 6)."""
    with pytest.raises(ConfigError, match="mod-3"):
        build_sc([fam_spec(V111, 0, h=h)])


@pytest.mark.parametrize("h", [3, 6, 9])
def test_yo8_reported_separation_equals_the_measured_one_for_valid_thickness(h):
    rep = build_sc([fam_spec(V111, 0, h=h)]).report
    assert set(rep["lamella_mirror_sep"]) == {h}
    assert rep["min_mirror_separation"] == min(h, 12 - h)


# ======================================================================================
# O-9  build_rejected counts every violated rule of one trial
# ======================================================================================
def test_o9_build_rejected_is_one_per_rejected_trial():
    trials = 40
    rf = NS(n_families=4, generation=2, trials=trials, variants=["111", "-111", "1-11", "11-1"])
    cfg = _sc_cfg((9, 9, 9), random_families=rf)
    plan = comm.make_plan(cfg, A_CU, 3)
    res = comm.build_commensurate(plan, cfg, PARAMS, np.random.default_rng(10))
    rep = res.report
    counts = rep["build_reject_counts"]
    assert rep["build_accepted"] + rep["build_rejected"] <= trials
    assert rep["build_rejected"] == sum(counts.values())
    # the per-reason detail survives: a trial that violates two rules is filed under both names
    assert any("+" in k for k in counts), counts        # seed 10 does have trials that break several rules
    assert all(k for k in counts) and all(v >= 1 for v in counts.values())


# ======================================================================================
# R-6 (repair round for WP-6): B7 (YO-7 domain separations), B8 (Y-6 junction lines),
# B9 (random film feasibility at G1) and S4 (triple_lines schema / tess.triple_line_length_A).
# Every test below was written RED against the tree before the repair.
# ======================================================================================
from grainsmith.tessellation.twins import crystallography as xtal  # noqa: E402
from grainsmith.tessellation.twins.engine import Contact  # noqa: E402

D111 = A_CU / math.sqrt(3.0)
PZ = np.array([0.0, 0.0, 1.0])


# ---- B7(a): domain_separations pairs two faces only when they overlap in projection --------------------
def _face(x0, x1, z, y0=0.0, y1=10.0):
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=float)


def _stub_domain_engine(faces, box=200.0):
    """Engine reduced to what ``domain_separations`` reads: ONE crystal domain (pieces 0, 1, 4 -- one crystal,
    stepped) bounded by coherent planes.  ``faces`` = [(piece, n, polygon, delta)]; every face is the contact
    of a domain piece (``a``) with a private outside piece (``b``), the outward normal ``n`` pointing from a to b.
    The pairing logic is the object under test, so no lattice is built."""
    eng = TwinEngine.__new__(TwinEngine)
    eng.P, eng.fcc, eng.L = PARAMS, xtal.Fcc(A_CU), np.full(3, float(box))
    inside = sorted({f[0] for f in faces})
    label = dict.fromkeys(inside, inside[0])
    eng.contacts, eng.pc = {}, {}
    for i, (pid, n, poly, delta) in enumerate(faces):
        out = 100 + i
        c = Contact(a=pid, b=out, s=np.zeros(3), poly=poly, n=np.asarray(n, float), kind="split")
        c.coh, c.delta, c.cid = True, delta, i
        eng.contacts[i] = c
        eng.pc.setdefault(pid, set()).add(i)
        eng.pc.setdefault(out, set()).add(i)
        label[out] = out
    eng.pieces = {pid: object() for pid in label}
    off = {pid: np.zeros(3, dtype=np.int64) for pid in label}
    eng.crystal_domains = lambda: (label, off)
    return eng


def test_b7a_faces_that_do_not_overlap_in_projection_are_not_a_lamella():
    """A stepped (non-convex) domain: the top plane of piece 0 and the bottom plane of piece 1 are one layer
    apart along the normal, but the faces lie side by side (0.000 A^2 common projected area).  There is no
    slab between them, so no separation s = 2 may be reported (it crashed the hard gate G29)."""
    z = 20.0
    eng = _stub_domain_engine([(0, PZ, _face(0, 10, z), +1),
                               (1, -PZ, _face(20, 30, z - D111), +1)])
    assert eng.domain_separations() == []


def test_b7a_faces_that_touch_only_along_an_edge_are_not_a_lamella():
    z = 20.0
    eng = _stub_domain_engine([(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(10, 20, z - D111), +1)])
    assert eng.domain_separations() == []


def test_b7a_faces_that_overlap_are_paired_with_the_measured_separation():
    z = 20.0
    eng = _stub_domain_engine([(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(5, 15, z - D111), +1)])
    assert eng.domain_separations() == [2]                # gap 1 layer + 0.5 (1 + 1)


def test_b7a_the_partner_is_the_nearest_face_that_overlaps_not_the_nearest_plane():
    z = 20.0
    eng = _stub_domain_engine([(0, PZ, _face(0, 10, z), +1),
                               (1, -PZ, _face(20, 30, z - D111), +1),      # nearest plane, side by side
                               (4, -PZ, _face(0, 10, z - 7 * D111), +1)])  # farther plane, overlapping
    assert eng.domain_separations() == [8]


def test_b7a_a_partner_that_overlaps_only_through_a_box_translation_is_found():
    """The placed pieces of a domain sit in a spanning-tree frame: the face of the opposite plane may overlap
    only after a box vector (here x + L) is added."""
    z = 20.0
    eng = _stub_domain_engine([(0, PZ, _face(0, 10, z), +1), (1, -PZ, _face(200, 210, z - 5 * D111), +1)])
    assert eng.domain_separations() == [6]


# ---- B7(b): the construction gate sees merged domains --------------------------------------------------
def _film_for_splits(final_stack, params, cells=(6, 4)):
    """Untwinned engine in the box of the film ``final_stack`` (the plan only supplies box and slab; the splits are
    proposed by the test)."""
    cfg = NS(kind="film", lateral_cells=list(cells), layers=list(final_stack), n_domains=None, total_layers=None,
             cells=None, families=None, random_families=None)
    plan = comm.make_plan(cfg, A_CU, 1)
    return TwinEngine(slab_envelopes(plan.slabs, plan.L), np.array([s.R for s in plan.slabs]), plan.L, params)


def test_b7b_stack_gate_rejects_a_split_that_merges_two_pieces_into_a_two_layer_domain():
    """Film of 7 layers cut into 1 | 5 | 1 by one lamella: the two 1-layer matrix pieces are one crystal through
    the periodic boundary (identity_perfect contact) = a 2-layer matrix slab between two twin planes, an
    extrinsic stacking fault.  The per-piece test of the gate saw one coherent plane per matrix piece; the
    plan passed construction and failed G29.  (m_min = 1 so that the 1-layer pieces reach the stack gate.)"""
    P = TwinParams(a=A_CU, f3_target=None, mode="lamella", m_min=1, s_min=3)
    eng = _film_for_splits([1, 5, 1], P)
    plan, why = eng.plan_split(eng.pieces[0], 0, 1, [1, 6], (0, 0))
    assert plan is None and why == "stack", (why, None if plan is None else "plan accepted")
    # negative control: with s_min = 2 the same plan is legal, and the finished model measures s = 2
    eng2 = _film_for_splits([1, 5, 1], TwinParams(a=A_CU, f3_target=None, mode="lamella", m_min=1, s_min=2))
    plan2, why2 = eng2.plan_split(eng2.pieces[0], 0, 1, [1, 6], (0, 0))
    assert plan2 is not None, why2
    eng2.commit(plan2)
    assert sorted(eng2.domain_separations()) == [2, 5]


def test_b7b_a_legal_merged_domain_is_still_accepted():
    """9 layers cut into 3 | 3 | 3: matrix 3 + 3 = 6 through the boundary, lamella 3 (mod-3: 3 - 3 + 3 = 3)."""
    P = TwinParams(a=A_CU, f3_target=None, mode="lamella", m_min=3, s_min=3)
    eng = _film_for_splits([3, 3, 3], P)
    plan, why = eng.plan_split(eng.pieces[0], 0, 1, [3, 6], (0, 0))
    assert plan is not None, why
    eng.commit(plan)
    assert sorted(eng.domain_separations()) == [3, 6]


def _random_trd(seed, n=5, box=45.0):
    """Random-TRD polytope tessellation of ``n`` grains, bsp mode, f3 target 0.65, three generations."""
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.flat import FlatTessellation
    from grainsmith.tessellation.twins.builder import build_exact

    L = np.full(3, box)
    pts = np.random.default_rng(seed).random((n, 3)) * L
    q = np.array([matrix_to_quat(r) for r in Rotation.random(n, rng=np.random.default_rng(seed)).as_matrix()])
    tess = FlatTessellation(pts, L, [True] * 3)
    p = TwinParams(a=A_CU, f3_target=0.65, mode="bsp", max_generation=3)
    return build_exact(tess, q, p, np.random.default_rng(seed))


@pytest.fixture(scope="module", params=[0, 35, 41])
def crasher(request):
    """Seeds whose random-TRD bsp build used to fail the hard gate G29 (fake lamella separations s = 0 / 1 / 2
    between faces with 0.000 A^2 common projection); every one of them has perfect contacts."""
    return _random_trd(request.param)


def test_b7_random_trd_bsp_with_perfect_contacts_passes_g29(crasher):
    rep, eng = crasher.report, crasher.engine
    assert len(eng.perfect_contacts()) > 0
    assert rep["n_separation_below_smin"] == 0, rep["min_mirror_separation"]
    assert rep["min_mirror_separation"] >= 3
    assert rep["n_registry_failures"] == 0 and rep["n_new_misfit_contacts"] == 0


# ---- B8: junction lines ------------------------------------------------------------------------------
def _crossing_bicrystal(off1):
    """Sigma5 (310)[001] bicrystal, 6 x 6 CSL periods, a {111} lamella family in each grain (period 6, lamella 3;
    grain 1 shifted by ``off1`` layers), grain-2 translation 0.  At off1 = 1 the twin planes of the two grains
    meet the boundary in the SAME lines: four crystal domains (two per grain) meet along one line."""
    fams = [NS(grain=g, variant="111", period_layers=6, thickness_layers=3, offset_layers=o)
            for g, o in ((0, 0), (1, off1))]
    cfg = NS(kind="bicrystal", sigma=5, boundary_plane=None, lateral_multiples=[6, 6], tilt_axis=None,
             grain_periods=None, grain_thickness_A=None, grain2_translation=[0.0, 0.0, 0.0], translation_steps=4,
             families=fams, random_families=None, cells=None, layers=None, lateral_cells=None)
    return comm.build_commensurate(comm.make_plan(cfg, A_CU, 3), cfg, PARAMS, np.random.default_rng(0))


@pytest.fixture(scope="module")
def xcross():
    return _crossing_bicrystal(1)


def test_b8a_separate_triple_lines_stay_eight_lines_of_324_626_A():
    """Guard (the audit's off1 = 0 control): twin lines and boundary lines do not coincide, 8 genuine triple lines."""
    res = _crossing_bicrystal(0)
    tl = diagnostics.triple_lines(res.engine)
    assert len(tl["length"]) == 8 and res.report["junction_n_lines"] == 8
    assert float(np.sum(tl["length"])) == pytest.approx(324.626, abs=1e-3)
    assert (res.report["junction_J2"], res.report["junction_J3"]) == (4, 4)
    assert "junction_n_multi" not in res.report


def test_b8a_a_quadruple_crossing_is_one_physical_line_not_four(xcross):
    tl = diagnostics.triple_lines(xcross.engine)
    assert len(tl["length"]) == 4, len(tl["length"])
    assert float(np.sum(tl["length"])) == pytest.approx(162.313, abs=1e-3)
    assert np.allclose(tl["length"], 324.626 / 8, atol=1e-3)
    assert xcross.tess.triple_line_length_A == pytest.approx(162.313, abs=1e-3)
    assert xcross.report["junction_n_lines"] == 4


def test_b8a_the_incident_domains_are_the_true_set_and_only_adjacent_pairs_exist(xcross):
    tl = diagnostics.triple_lines(xcross.engine)
    assert list(tl["degree"]) == [4] * 4
    for doms, adj in zip(tl["domains"], tl["adjacent"], strict=True):
        assert len(doms) == 4 and len(adj) == 4          # a 4-cycle, not the 6 pairs of 4 grains
        deg = {d: sum(d in p for p in adj) for d in doms}
        assert set(deg.values()) == {2}, adj              # every domain touches exactly two others at the line
    assert tl["ids"].shape == (4, 3)


def test_b8a_junction_statistics_do_not_invent_triple_junctions_from_a_quadruple_line(xcross):
    rep = xcross.report
    assert rep["junction_n_multi"] == 4
    assert (rep["junction_J0"], rep["junction_J1"], rep["junction_J2"], rep["junction_J3"]) == (0, 0, 0, 0)
    assert rep["junction_strict_testable"] == 0 and rep["junction_brandon_testable"] == 0
    assert rep["junction_types_strict"] == {}
    assert (rep["junction_J0"] + rep["junction_J1"] + rep["junction_J2"] + rep["junction_J3"]
            + rep["junction_n_multi"] == rep["junction_n_lines"])


# ---- B8(b): a closed line is measured on the loop, not on its covering line --------------------------------
def _sg(a, b, y=5.0, z=5.0):
    return (np.array([a, y, z], dtype=float), np.array([b, y, z], dtype=float))


@pytest.mark.parametrize("segs, expected", [
    ([(0, 7), (3, 12)], [10.0]),            # overlap that wraps the period: the loop is 10 A, not 12
    ([(0, 10), (8, 18)], [10.0]),
    ([(0, 7), (3, 9)], [9.0]),              # overlap inside one period: the union (open line)
    ([(0, 4), (3, 6)], [6.0]),
    ([(0, 25)], [10.0]),                    # a segment longer than the period lies on itself
])
def test_b8b_merged_length_never_exceeds_the_loop_period(segs, expected):
    L = np.array([10.0, 10.0, 10.0])
    assert diagnostics._merge_segments_torus([_sg(a, b) for a, b in segs], L) == pytest.approx(expected)


def test_b8b_oblique_loop_period_follows_the_box_vector_it_closes_on():
    L = np.array([10.0, 10.0, 10.0])
    u = np.array([0.0, 1.0, -1.0]) / math.sqrt(2.0)
    P = 10.0 * math.sqrt(2.0)
    o = np.array([5.0, 2.0, 8.0])
    segs = [(o, o + 0.7 * P * u), (o + 0.3 * P * u, o + 1.2 * P * u)]
    assert diagnostics._merge_segments_torus(segs, L) == pytest.approx([P])
    # a line that never closes (irrational slope) keeps the union length
    v = np.array([1.0, math.sqrt(2.0) - 1.0, 0.0])
    v /= np.linalg.norm(v)
    assert diagnostics._merge_segments_torus([(o, o + 4.0 * v), (o + 3.0 * v, o + 12.0 * v)], L) == pytest.approx([12.0])


def test_b8b_a_loop_of_two_overlapping_views_is_counted_once_in_the_line_statistics():
    L = np.array([10.0, 10.0, 10.0])
    a, b = _sg(0, 7), _sg(3, 12)
    assert diagnostics._merge_segments_torus([a, b], L) == pytest.approx([10.0])
    assert diagnostics._merge_segments_torus([b, a], L) == pytest.approx([10.0])        # order independent


def test_b8a_views_with_different_grain_triples_merge_only_where_they_overlap():
    """Four grains meeting at a line: the views carry different triples and overlap exactly -> one line.  Two
    lines that merely touch end to end (a vertex where a grain ends) stay two lines; views of the same triple
    merge when they touch."""
    L = np.array([100.0, 100.0, 100.0])
    t1, t2 = (1, 2, 3), (1, 2, 4)
    comps = diagnostics._torus_components([_sg(0, 5), _sg(0, 5)], L, tags=[t1, t2])
    assert [round(c[1], 6) for c in comps] == [5.0] and sorted(comps[0][0]) == [0, 1]
    comps = diagnostics._torus_components([_sg(0, 5), _sg(5, 10)], L, tags=[t1, t2])
    assert sorted(round(c[1], 6) for c in comps) == [5.0, 5.0]
    comps = diagnostics._torus_components([_sg(0, 5), _sg(5, 10)], L, tags=[t1, t1])
    assert [round(c[1], 6) for c in comps] == [10.0]
    comps = diagnostics._torus_components([_sg(0, 5), _sg(3, 8)], L, tags=[t1, (1, 4, 5)])    # share one grain only
    assert sorted(round(c[1], 6) for c in comps) == [5.0, 5.0]


# ---- S4: one schema in both branches; the random-TRD tessellation carries the physical length ----------
def _rtrd_plain():
    """A small random-TRD build without perfect contacts (the piece-level path of triple_lines)."""
    from tests.twins_common import make_flat, params
    from grainsmith.tessellation.twins.builder import build_exact

    tess, q, L, rng = make_flat(4, 70.0, 3, False)
    res = build_exact(tess, q, params(f3_target=0.3), rng)
    assert not res.engine.perfect_contacts()
    return res


def test_s4_triple_lines_has_the_same_keys_in_both_branches(crasher):
    plain = _rtrd_plain()
    t_plain = diagnostics.triple_lines(plain.engine)
    t_dom = diagnostics.triple_lines(crasher.engine)               # perfect contacts: the domain branch
    assert set(t_plain) == set(t_dom)
    for tl in (t_plain, t_dom):
        assert len(tl["length"]) == len(tl["ids"])
    # piece-level lines are seen from three grains: the per-row physical length is the view length over three
    assert np.sum(t_plain["length"]) == pytest.approx(np.sum(t_plain["length_view"]) / 3.0)
    assert np.sum(t_plain["length"]) > 0.0


def test_s4_random_trd_with_perfect_contacts_hands_the_domain_line_length_to_the_tessellation(crasher):
    """Pieces cut by a box face are one crystal: the cell-face edges of the pieces see ghost lines, so the
    tessellation carries the physical length (None where the piece-level cell faces are exact)."""
    tl = diagnostics.triple_lines(crasher.engine)
    assert crasher.tess.triple_line_length_A == pytest.approx(float(np.sum(tl["length"])), rel=1e-12)
    assert crasher.tess.triple_line_length_A > 0.0
    assert _rtrd_plain().tess.triple_line_length_A is None


# ---- B9: an impossible random film stack is refused at G1 -------------------------------------------
def _random_film_cfg(n_domains, total):
    return NS(kind="film", lateral_cells=[6, 4], layers=None, n_domains=n_domains, total_layers=total,
              cells=None, families=None, random_families=None)


@pytest.mark.parametrize("n, total, s_min, m_min, what", [
    (4, 16, 3, 5, r"20"),                  # 4 domains of >= max(s_min, m_min) = 5 layers need 20 > 16
    (6, 17, 3, 3, r"18"),
    (1, 7, 3, 3, r"multiple of 3"),        # a single domain is periodic only if its thickness is a multiple of 3
    (2, 7, 3, 3, r"mod-3"),                # 3 + 4: |3 - 4| = 1; no pair of domains >= 3 closes the stack
])
def test_b9_make_plan_refuses_an_impossible_random_film_stack(n, total, s_min, m_min, what):
    with pytest.raises(ConfigError, match=what):
        comm.make_plan(_random_film_cfg(n, total), A_CU, s_min, m_min)


def test_b9_feasibility_is_exactly_what_a_stack_of_n_domains_can_satisfy():
    """The plan-time rule agrees with an exhaustive search over all compositions (every domain >= max(s_min,
    m_min), alternating sum a multiple of 3)."""
    import itertools

    def brute(n, total, floor):
        for comp in itertools.product(range(floor, total + 1), repeat=n - 1):
            last = total - sum(comp)
            if last >= floor and cplan.stacking_periodic(list(comp) + [last]):
                return True
        return False

    for floor in (3, 4, 5):
        for n in (2, 3, 4):
            for total in range(n * floor - 2, n * floor + 6):
                assert cplan.random_film_feasible(n, total, floor, floor)[0] == brute(n, total, floor), (n, total, floor)
    for total in range(1, 16):                                      # n = 1: the stack is the single domain
        ok = cplan.random_film_feasible(1, total, 3, 3)[0]
        assert ok == (total >= 3 and total % 3 == 0)


def test_b9_feasible_random_stacks_are_not_refused_and_draw_without_exhausting_the_budget():
    for n, total, s_min, m_min in ((4, 40, 3, 3), (3, 36, 3, 6), (2, 9, 3, 3), (4, 22, 3, 5), (1, 9, 3, 3)):
        plan = comm.make_plan(_random_film_cfg(n, total), A_CU, s_min, m_min)
        assert plan.film["random"] == dict(n_domains=n, total_layers=total)
        lay = cplan.draw_layers(np.random.default_rng(0), n, total, 6.0, 0.5, s_min, m_min=m_min)
        assert sum(lay) == total and min(lay) >= max(s_min, m_min)


# The first case (m_min = 5, four domains in 16 layers) is refused at G1 only once config/resolve.py
# passes twins.m_min to the plan (owned by WP-7); remove this marker then (strict: an unexpected pass
# tells you so).  The plan-side check itself is exercised directly by the tests above.
@pytest.mark.xfail(strict=True, reason="needs config/resolve.py to pass twins.m_min to make_plan "
                   "(the m_min = 5 stack passes G1 without it)")
def test_b9_g1_refuses_an_impossible_random_film_stack(tmp_path):
    from grainsmith.config.resolve import resolve_config
    from tests.twins_commensurate_common import raw

    law = {"median_layers": 5, "sigma": 0.4}
    for n, total, tw in ((4, 16, {"m_min": 5, "thickness": law}), (1, 7, {"thickness": law})):
        comm_cfg = dict(kind="film", lateral_cells=[6, 4], n_domains=n, total_layers=total)
        with pytest.raises(ConfigError, match=r"total_layers"):
            resolve_config(raw(tmp_path, comm_cfg, twins=tw))
    comm_cfg = dict(kind="film", lateral_cells=[6, 4], n_domains=4, total_layers=40)    # feasible: accepted
    resolve_config(raw(tmp_path, comm_cfg, twins={"thickness": law}))


# ---- R-6 deferred cosmetics (package R-7): the J0..J3 report line and the thickness_options docstring -----------
def test_r7_junction_line_of_the_twins_report_mentions_lines_where_four_grains_meet(xcross):
    """``junction_stats`` bins only triple lines and reports the others as ``junction_n_multi`` (only when > 0); the
    J0..J3 line says so, otherwise the four bins add up to 0 of 4 lines without explanation."""
    from grainsmith.io import twins_report

    cfg = NS(wedge_rule=NS(enabled=True))
    text = "\n".join(twins_report._thin_and_junction_lines(xcross.report, cfg))
    assert ("4 lines: J0 = 0, J1 = 0, J2 = 0, J3 = 0 (+ 4 line(s) where >= 4 grains meet, not binned) "
            "(Brandon-special boundaries per line, Sigma <= 29); CSL product rule: strict 0 of 0 testable "
            "lines violate, Brandon 0 of 0.") in text


def test_r7_junction_line_is_byte_identical_when_every_line_is_a_triple_line():
    from grainsmith.io import twins_report

    res = _crossing_bicrystal(0)
    assert "junction_n_multi" not in res.report
    lines = twins_report._thin_and_junction_lines(res.report, NS(wedge_rule=NS(enabled=True)))
    assert lines[-2] == ("8 lines: J0 = 0, J1 = 0, J2 = 4, J3 = 4 (Brandon-special boundaries per line, "
                         "Sigma <= 29); CSL product rule: strict 0 of 4 testable lines violate, Brandon 0 of 4.")
    assert "grains meet" not in "\n".join(lines)


def test_r7_thickness_options_docstring_states_the_floor_the_code_uses():
    doc = fam.thickness_options.__doc__
    assert "max(s_min, m_min)" in doc
    # the code matches the docstring: the floor is max(s_min, m_min), not s_min alone
    assert fam.thickness_options(9, 3, 3) == [3, 6]
    assert fam.thickness_options(12, 3, 5) == [6]
    assert fam.thickness_options(0, 3, 5, unbounded=12) == [6, 9, 12]
