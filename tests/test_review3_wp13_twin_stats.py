"""Twin statistics, audits and reports: what the numbers of a twinned build mean and that they are computed so.

Decisions pinned here (every test of a changed value was RED on the previous code first):

1. Self-join statistics of the sampled (voxel) twin path.  ``selfjoin_eps0_inplane_aw`` is the area-weighted mean
   of the in-plane part ``sqrt(e^2 - e_n^2)`` of every own-image sample (the exact path takes the same mean over its
   faces), not ``sqrt(<e>^2 - <e_n>^2)`` of the two means (a Jensen bias).  ``selfjoin_n_faces`` counts the
   own-image CONTACTS (distinct TRD / periodic shift groups, one physical face each), not the TRDs that carry one.
2. Audit robustness of the sampled engine: the audit that re-measures the build (G27-G30) and the build itself must
   agree on what a coherent plane is; the plane quadrature, the sample-pair table and the Crofton calibration fail
   with a message instead of a wrong number, a huge allocation or a division by zero.
3. Twin statistics: the deleted-atom prediction scales with the lattice parameter; the lamella-thickness lists
   report every lamella of the final structure (first-generation lamellae that were split again included).
4. Junction statistics count identity contacts (Sigma 1) in J0..J3 whenever they enter the testable lines.
5. Polytope hygiene: every face polygon winds counter-clockwise about its outward normal; a plane that coincides
   with a face of a piece cuts nothing.
6. The sampled-path adjacency is the set of pieces that meet through at least one real boundary.

Fixtures: the sampled build of ``test_review3_wp3e_domain_units.py`` (two additively weighted TRDs in a 14 a box),
small exact-polytope runs and the commensurate builders.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grainsmith.orientation.quaternion import matrix_to_quat, quat_to_matrix
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.params import CroftonParams, TwinParams
from tests.twins_commensurate_common import A_CU

PER = [True, True, True]


# ---------------------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------------------
def _sampled_parts(n=2, seed=0, box=14 * A_CU, f3=0.3, n_lines=4000, a=A_CU, **kw):
    """(result, parent, quats, params, L) of a sampled twin build on additively weighted TRDs; TRD 0 is box-aligned."""
    pytest.importorskip("skimage")
    from grainsmith.tessellation.twins.sampled import build_sampled
    from grainsmith.tessellation.weighted import WeightedTessellation

    L = np.full(3, float(box))
    seeds = np.random.default_rng(seed).random((n, 3)) * L
    parent = WeightedTessellation(seeds, L, PER, sigma_w=1.0, rng=np.random.default_rng(seed),
                                  connectivity_check=False)
    R = Rotation.random(n, rng=np.random.default_rng(seed)).as_matrix()
    R[0] = np.eye(3)
    q = np.array([matrix_to_quat(r) for r in R])
    params = TwinParams(a=a, f3_target=f3, crofton=CroftonParams(n_lines=n_lines), **kw)
    res = build_sampled(parent, q, params, np.random.default_rng(seed + 5), L)
    return res, parent, q, params, L


@pytest.fixture(scope="module")
def sampled():
    return _sampled_parts()


# ---------------------------------------------------------------------------------------------------------
# 2. self-join statistics of the sampled path
# ---------------------------------------------------------------------------------------------------------
def _own_image_samples(parent, q, params, L):
    from grainsmith.tessellation.twins.sampled import env_surface

    sp = params.sample
    env = env_surface(parent, parent.seeds, L, sp.h_mesh, sp.max_edge)
    m = env["a"] == env["b"]
    R = np.array([quat_to_matrix(x) for x in q])
    eps = np.array([xtal.misfit_vector_lab(R[a], s, params.a) for a, s in zip(env["a"][m], env["s"][m], strict=True)])
    return env, m, eps


def test_inplane_misfit_is_the_area_weighted_mean_of_the_per_sample_inplane_part(sampled):
    res, parent, q, params, L = sampled
    env, m, eps = _own_image_samples(parent, q, params, L)
    e = np.linalg.norm(eps, axis=1)
    en = np.abs(np.einsum("ij,ij->i", eps, env["nrm"][m]))
    et = np.sqrt(np.maximum(e ** 2 - en ** 2, 0.0))
    w = env["w"][m]
    assert res.report["selfjoin_eps0_inplane_aw"] == pytest.approx(float((w * et).sum() / w.sum()), rel=1e-12)
    # the other two means were already the area-weighted means of the samples
    assert res.report["selfjoin_eps0_aw"] == pytest.approx(float((w * e).sum() / w.sum()), rel=1e-12)
    assert res.report["selfjoin_eps0_normal_aw"] == pytest.approx(float((w * en).sum() / w.sum()), rel=1e-12)
    # the mean of the in-plane parts never exceeds the root of the difference of the squared means
    assert res.report["selfjoin_eps0_inplane_aw"] <= np.sqrt(
        max(res.report["selfjoin_eps0_aw"] ** 2 - res.report["selfjoin_eps0_normal_aw"] ** 2, 0.0)) + 1e-12


def test_selfjoin_faces_are_the_own_image_contacts_not_the_trds(sampled):
    res, parent, q, params, L = sampled
    env, m, _eps = _own_image_samples(parent, q, params, L)
    groups = {(int(a), tuple(np.round(s * 1000).astype(np.int64).tolist()))
              for a, s in zip(env["a"][m], env["s"][m], strict=True)}
    rep = res.report
    assert len(groups) > rep["selfjoin_n_trd"]                       # the fixture has TRDs with several faces
    assert rep["selfjoin_n_faces"] == len(groups)


# ---------------------------------------------------------------------------------------------------------
# 3. audit robustness of the sampled engine
# ---------------------------------------------------------------------------------------------------------
def test_sampled_split_below_the_layer_minimum_is_refused(sampled):
    """A plan whose thinnest piece is below ``m_min`` layers never leaves ``plan_split`` (the proposal law
    pre-filters the layer range, but the engine must not rely on every caller doing so)."""
    from grainsmith.tessellation.twins.engine import m_range

    res, _parent, _q, params, _L = sampled
    eng = res.engine
    seen_thickness = 0
    for X in list(eng.pieces.values()):
        for k in range(4):
            for sign in (-1, 1):
                n = sign * (X.R @ xtal.VARIANTS[k])
                n = n / np.linalg.norm(n)
                lo, hi = m_range(eng.fcc, X, n, params.m_min)
                for m in (lo - 1, hi + 1):
                    plan, why = eng.plan_split(X, k, sign, [m], (0,))
                    seen_thickness += (why == "thickness")
                    if plan is not None:
                        assert plan.info["min_extent_layers"] >= params.m_min - 1e-6, (X.pid, k, sign, m)
    assert seen_thickness > 0


def test_pair_table_memory_does_not_grow_with_the_square_of_the_orientations(sampled):
    """The orientation-pair flags are cached per pair that occurs, not in a dense table over all orientation ids."""
    import tracemalloc

    res, _parent, _q, _params, _L = sampled
    eng = res.engine
    rng = np.random.default_rng(0)
    for R in Rotation.random(3000, rng=rng).as_matrix():
        eng.get_oid(R)
    ids = rng.integers(0, len(eng.Rs), size=(2, 500))
    tracemalloc.start()
    try:
        s3, s9, idn = eng.pair_tab(ids[0], ids[1])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert s3.shape == s9.shape == idn.shape == (500,)
    assert peak < 20e6                        # a dense table over 3000+ orientation ids needs > 150 MB
    # the answer is the classifier's, pair by pair, whatever the cache holds
    ref = xtal.pair_flags(np.array([eng.Rs[i] for i in ids[0]]), np.array([eng.Rs[i] for i in ids[1]]))
    assert np.array_equal(s3, ref[0]) and np.array_equal(s9, ref[1]) and np.array_equal(idn, ref[2])
    again = eng.pair_tab(ids[0], ids[1])                                    # served from the cache
    assert np.array_equal(again[0], s3) and np.array_equal(again[1], s9) and np.array_equal(again[2], idn)


def test_single_trd_box_has_no_area_to_calibrate_and_says_so():
    from grainsmith.errors import GrainsmithError

    with pytest.raises(GrainsmithError, match="TRD-TRD area|no area between TRDs|own periodic image"):
        _sampled_parts(n=1)


# ---------------------------------------------------------------------------------------------------------
# 4. twin statistics
# ---------------------------------------------------------------------------------------------------------
def test_deleted_atom_table_is_a_density_per_area_and_scales_with_the_lattice_parameter():
    """Dhat(r) counts deleted atoms per A^2 of a rigid-translation interface at a given r = |eps| / d_nn.  A uniform
    scaling of the whole structure by s maps the interface onto one of lattice parameter s a (same r, same cutoff in
    units of d_nn), the area onto s^2 A and the atom count onto itself, so Dhat falls as 1 / s^2."""
    from grainsmith.tessellation.twins import diagnostics

    r = np.array([0.1, 0.3, 0.5, 0.7])
    base = diagnostics.dhat(r)
    assert np.array_equal(diagnostics.dhat(r, A_CU), base)                       # the table is the Cu table
    for a in (3.52, 4.05, 2 * A_CU):
        assert diagnostics.dhat(r, a) == pytest.approx(base * (A_CU / a) ** 2, rel=1e-14)


def _exact_selfjoin_fraction(scale):
    from grainsmith.tessellation.twins import diagnostics
    from grainsmith.tessellation.twins.adapters import envelopes_from_cells
    from grainsmith.tessellation.twins.engine import TwinEngine
    from tests.twins_common import make_flat

    tess, q, L, _rng = make_flat(2, 45.0 * scale, 0)
    envs = envelopes_from_cells(tess)
    eng = TwinEngine(envs, np.array([quat_to_matrix(x) for x in q]), L,
                     TwinParams(a=A_CU * scale, f3_target=None))
    return diagnostics.selfjoin_fields(eng, np.array([e.volume for e in envs]))


def test_predicted_deleted_atom_fraction_is_invariant_under_uniform_scaling():
    ref = _exact_selfjoin_fraction(1.0)
    assert ref["selfjoin_n_faces"] > 0 and ref["selfjoin_f_del_pred"] > 0
    big = _exact_selfjoin_fraction(1.3)
    assert big["selfjoin_n_faces"] == ref["selfjoin_n_faces"]
    assert big["selfjoin_eps0_aw_dnn"] == pytest.approx(ref["selfjoin_eps0_aw_dnn"], rel=1e-9)
    assert big["selfjoin_f_del_pred"] == pytest.approx(ref["selfjoin_f_del_pred"], rel=1e-9)


def test_sampled_deleted_atom_prediction_uses_the_lattice_parameter_of_the_run():
    from grainsmith.tessellation.twins import diagnostics

    a = 4.05
    res, parent, q, params, L = _sampled_parts(box=14 * a, a=a)
    env, m, eps = _own_image_samples(parent, q, params, L)
    e = np.linalg.norm(eps, axis=1)
    w = env["w"][m] * res.report["crofton_kappa"]
    d_nn = a / np.sqrt(2.0)
    expect = float((w * diagnostics.dhat(e / d_nn)).sum() * (A_CU / a) ** 2 / (float(np.prod(L)) * 4.0 / a ** 3))
    assert res.report["selfjoin_f_del_pred"] == pytest.approx(expect, rel=1e-9)


def _lamella_cuts(res):
    return sorted((r["trd"], r["children"][1], int(r["thick_layers"]), int(r["mirror_sep"]))
                  for r in res.splits if r.get("thick_layers") is not None)


def test_lamella_lists_report_every_lamella_that_was_cut_including_those_cut_again():
    """With ``max_generation >= 2`` a lamella can be divided by a later cut.  The reported thicknesses are those of
    every cut the build made: a list of the surviving pieces alone under-counts the lamellae that large pieces
    carry (the proposal is volume-weighted, so they are cut again more often)."""
    from grainsmith.tessellation.twins.builder import build_exact
    from tests.twins_common import make_flat, params

    tess, q, L, rng = make_flat(6, 90.0, 4, True)
    res = build_exact(tess, q, params(f3_target=0.45, max_generation=3, thickness_median=6.0,
                                      thickness_sigma=0.0), rng)
    cuts = _lamella_cuts(res)
    survivors = int((res.lamella_layers >= 0).sum())
    assert survivors < len(cuts)                               # the fixture does divide a lamella again
    assert res.report["lamella_layers"] == [c[2] for c in cuts]
    assert res.report["lamella_mirror_sep"] == [c[3] for c in cuts]
    assert set(res.report["lamella_layers"]) == {6}            # thickness law with sigma = 0
    # the per-piece columns still describe the pieces that exist
    assert int((res.lamella_layers >= 0).sum()) == survivors


def test_sampled_lamella_lists_are_the_cuts_of_the_build(sampled):
    res = sampled[0]
    cuts = _lamella_cuts(res)
    assert cuts
    assert res.report["lamella_layers"] == [c[2] for c in cuts]
    assert res.report["lamella_mirror_sep"] == [c[3] for c in cuts]


# ---------------------------------------------------------------------------------------------------------
# 5. junction statistics
# ---------------------------------------------------------------------------------------------------------
def test_junction_lines_with_a_same_orientation_boundary_are_not_product_rule_testable():
    """A boundary of two pieces of ONE orientation (identity, Sigma 1) is no CSL-special boundary (J0..J3 do not
    count it) and a line that carries one joins only two distinct orientations, so the product rule
    Sigma_a Sigma_b = m^2 Sigma_c holds there trivially.  Such lines are not tested: the testable lines are exactly
    the lines of three special boundaries, J3."""
    from grainsmith.tessellation.twins.builder import build_exact
    from tests.twins_common import make_flat, params

    tess, q, L, rng = make_flat(3, 45.0, 1)
    res = build_exact(tess, q, params(f3_target=0.5, max_generation=3), rng)
    rep = res.report
    eng = res.engine
    from grainsmith.tessellation.twins import diagnostics
    tl = diagnostics.triple_lines(eng)
    cls = xtal.classifier()
    ids = tl["ids"][tl["degree"] <= 3]
    ident = 0
    for P, n1, n2 in ids:
        for x, y in ((P, n1), (P, n2), (n1, n2)):
            ident += int(cls.classify(eng.pieces[x].R[None], eng.pieces[y].R[None], exact=False)[0][0] == -2)
    assert ident > 0                                                  # the fixture has lines with an identity pair
    assert not any(k.startswith("1-") for k in rep["junction_types_strict"])
    assert rep["junction_brandon_testable"] == pytest.approx(rep["junction_J3"])
    assert rep["junction_strict_testable"] == pytest.approx(sum(rep["junction_types_strict"].values()))


# ---------------------------------------------------------------------------------------------------------
# 6. polytope hygiene
# ---------------------------------------------------------------------------------------------------------
def _winding(P):
    """Newell vector of a polygon: along the normal it winds counter-clockwise about."""
    Q = np.roll(P, -1, axis=0)
    return np.cross(P, Q).sum(axis=0)


def _cube_faces(lo=0.0, hi=10.0):
    from grainsmith.tessellation.twins.polytope import Face

    def quad(*p):
        return np.array(p, dtype=float)
    return [
        Face(np.array([-1.0, 0, 0]), -lo, quad([lo, lo, lo], [lo, lo, hi], [lo, hi, hi], [lo, hi, lo])),
        Face(np.array([1.0, 0, 0]), hi, quad([hi, lo, lo], [hi, hi, lo], [hi, hi, hi], [hi, lo, hi])),
        Face(np.array([0, -1.0, 0]), -lo, quad([lo, lo, lo], [hi, lo, lo], [hi, lo, hi], [lo, lo, hi])),
        Face(np.array([0, 1.0, 0]), hi, quad([lo, hi, lo], [lo, hi, hi], [hi, hi, hi], [hi, hi, lo])),
        Face(np.array([0, 0, -1.0]), -lo, quad([lo, lo, lo], [lo, hi, lo], [hi, hi, lo], [hi, lo, lo])),
        Face(np.array([0, 0, 1.0]), hi, quad([lo, lo, hi], [hi, lo, hi], [hi, hi, hi], [lo, hi, hi])),
    ]


def test_every_face_of_a_clipped_polytope_winds_counter_clockwise_about_its_outward_normal():
    from grainsmith.tessellation.twins.polytope import clip_piece

    faces = _cube_faces()
    assert all(_winding(f.poly) @ f.n > 0 for f in faces)                 # the input is consistent
    n = np.array([1.0, 2.0, 3.0])
    n /= np.linalg.norm(n)
    nf, pf, cut = clip_piece(faces, n, float(n @ np.array([5.0, 5.0, 5.0])))
    for part in (nf, pf):
        for f in part:
            assert _winding(f.poly) @ f.n > 0
    # the contact polygon winds about the normal that points from the near piece into the far one
    assert _winding(cut) @ n > 0
    # deeper in the tree the property persists
    n2 = np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0)
    nf2, pf2, _cut2 = clip_piece(pf, n2, float(n2 @ np.array([5.0, 6.0, 6.0])))
    assert all(_winding(f.poly) @ f.n > 0 for f in nf2 + pf2)


def test_slab_faces_wind_counter_clockwise_about_their_outward_normals():
    from grainsmith.tessellation.twins.commensurate.slabs import slab_faces

    for f in slab_faces(3.0, 17.0, 11.0, 13.0, 0, 1, 0, 0):
        assert _winding(f.poly) @ f.n > 0, f.n


def test_real_twin_build_has_counter_clockwise_faces_and_contacts():
    from grainsmith.tessellation.twins.builder import build_exact
    from tests.twins_common import make_flat, params

    tess, q, L, rng = make_flat(4, 60.0, 2, True)
    res = build_exact(tess, q, params(f3_target=0.5, max_generation=3), rng)
    eng = res.engine
    assert len(eng.pieces) > 8
    for p in eng.pieces.values():
        for f in p.faces:
            assert _winding(f.poly) @ f.n > 0
    for c in eng.contacts.values():
        assert _winding(c.poly) @ c.n > 0


def test_a_plane_through_a_face_of_a_polytope_cuts_nothing():
    from grainsmith.tessellation.twins.polytope import clip_piece

    faces = _cube_faces()
    for n, q in ((np.array([1.0, 0, 0]), 0.0), (np.array([1.0, 0, 0]), 10.0),
                 (np.array([0, -1.0, 0]), 0.0), (np.array([0, 0, 1.0]), 10.0)):
        assert clip_piece(faces, n, q) is None, (n, q)
    # a plane through the middle still cuts, with both parts closed polytopes
    nf, pf, _cut = clip_piece(faces, np.array([1.0, 0, 0]), 5.0)
    assert len(nf) == 6 and len(pf) == 6


def test_commensurate_build_has_counter_clockwise_faces_and_contacts():
    from tests.test_review3_wp6_commensurate import build_sc, fam_spec
    from tests.test_review3_r9_twin_junctions import V111, VM111

    res = build_sc([fam_spec(V111, 0, P=6, h=3), fam_spec(VM111, 0, P=6, h=3)], cells=(6, 6, 6))
    eng = res.engine
    for p in eng.pieces.values():
        for f in p.faces:
            assert _winding(f.poly) @ f.n > 0
    for c in eng.contacts.values():
        assert _winding(c.poly) @ c.n > 0


# ---------------------------------------------------------------------------------------------------------
# 7. terms of the commensurate construction
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seq", [(0, 1), (2, 0), (0, 1, 2), (3, 1, 0, 2)])
def test_mirror_sequence_matrix_follows_the_engine_order_of_twin_operations(seq):
    """A domain of generation g is reached by g twin operations, each about a variant of the CRYSTAL FRAME of the
    domain it cuts (``R_child = R rot180(v_k)``), so the orientation relative to the parent is the product of the
    operations in the order they are applied.  The mirror of the lattice code differs from the 180-degree rotation
    by the inversion, a symmetry of the lattice: a sign (-1)^g."""
    from grainsmith.tessellation.twins.commensurate import lattice as lat

    Q = np.array(lat.seq_matrix(seq), dtype=float)
    ref = np.eye(3)
    for k in seq:
        ref = ref @ xtal.rot180(xtal.VARIANTS[k])
    assert np.allclose(Q, (-1.0) ** len(seq) * ref, atol=1e-12)


def test_set_of_domain_lattices_does_not_depend_on_the_order_of_the_product():
    """``inverse_maps`` takes every sequence, and the reverse of a sequence is a sequence: the SET of matrices is the
    same whichever side the next mirror is multiplied on, so the lateral periods of a bicrystal do not move."""
    from grainsmith.tessellation.twins.commensurate import lattice as lat

    for G in (1, 2, 3):
        fwd = {tuple(lat.seq_matrix(s).ravel().tolist()) for s in lat.sequences(G)}
        rev = {tuple(lat.seq_matrix(tuple(reversed(s))).ravel().tolist()) for s in lat.sequences(G)}
        assert fwd == rev


def test_tilt_angle_is_the_misorientation_and_not_always_the_disorientation():
    from grainsmith.tessellation.twins.commensurate import bicrystal as bx

    cls = xtal.classifier()
    for (h, k), dis in (((3, 1), 36.8699), ((2, 1), 36.8699), ((5, 2), 43.6028), ((4, 3), 16.2602)):
        s = bx.tilt_spec(h, k)
        R1, R2 = bx.rotations(s)
        d = float(cls.dis_deg(cls.misorientation(R1[None], R2[None]))[0])
        assert d == pytest.approx(dis, abs=1e-3)
        assert s.theta_deg == pytest.approx(np.degrees(2.0 * np.arctan2(k, h)), abs=1e-9)
    assert bx.tilt_spec(2, 1).theta_deg == pytest.approx(53.1301, abs=1e-3)       # 2 atan2(1, 2): not the disorientation


def test_film_stack_that_closes_on_the_other_mirror_parity_has_alternating_sum_two_mod_three(monkeypatch):
    """sum(odd) - sum(even) = 2 (mod 3): the periodic boundary closes with the separations of the outer domains
    shifted by one layer; = 1 (mod 3): it leaves the outer domains without a coherent plane at the wrap."""
    from types import SimpleNamespace as NS

    from grainsmith.errors import TessellationError
    from grainsmith.tessellation.twins import commensurate as comm
    from grainsmith.tessellation.twins.commensurate import plan as cplan

    monkeypatch.setattr(cplan, "film_layers_check", lambda *a, **k: None)
    params = TwinParams(a=A_CU, f3_target=None)

    def measured(layers):
        cfg = NS(kind="film", lateral_cells=[6, 4], layers=layers, n_domains=None, total_layers=None,
                 random_families=None, families=None, cells=None)
        plan = comm.make_plan(cfg, A_CU, params.s_min)
        with pytest.raises(TessellationError) as ei:
            comm.build_commensurate(plan, cfg, params, np.random.default_rng(0))
        return str(ei.value)
    two = [6, 6, 6, 7]
    assert cplan.alternating_sum(two) % 3 == 2 and "[5, 6, 6, 8]" in measured(two)
    one = [6, 6, 6, 8]
    assert cplan.alternating_sum(one) % 3 == 1 and "[6, 6] (bottom to top)" in measured(one)


# ---------------------------------------------------------------------------------------------------------
# 4. reports of a commensurate run
# ---------------------------------------------------------------------------------------------------------
def _run_commensurate(tmp_path, comm, **kw):
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    from tests.twins_commensurate_common import raw

    return run(resolve_config(raw(tmp_path, comm, **kw)))


def _report_md(res) -> str:
    from pathlib import Path

    return (Path(res.outdir) / "twins_report.md").read_text(encoding="utf-8")


SC_FAMILIES = [dict(grain=0, variant="111", period_layers=6, thickness_layers=3, offset_layers=0),
               dict(grain=0, variant="-111", period_layers=6, thickness_layers=3, offset_layers=0)]


def test_report_does_not_claim_that_a_piece_below_one_atom_of_volume_holds_no_atom(tmp_path):
    """A piece of volume below a^3/4 can hold an atom (a lattice site inside a tiny corner fragment): the report
    states the volume criterion and what follows from it, not an atom count it does not have."""
    res = _run_commensurate(tmp_path, dict(kind="single_crystal", cells=[6, 6, 6], families=SC_FAMILIES))
    rep = res.twins.report
    eng = res.twins.engine
    counts = np.bincount(np.asarray(res.atoms.grain), minlength=res.twins.n_pieces)
    small = [old for old, p in eng.pieces.items() if p.vol < A_CU ** 3 / 4.0]
    assert len(small) == rep["n_pieces_volume_below_one_atom"] >= 2
    assert any(counts[res.twins.old_to_new[old]] > 0 for old in small)        # such a piece does hold an atom
    md = _report_md(res)
    assert "hold no atom" not in md
    assert f"{len(small)} with a volume below one atom" in md and "may hold none or one" in md


def test_explicit_translation_is_reported_as_not_scanned(tmp_path):
    comm = dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5], grain2_translation=[0.25, 0.0, 0.5])
    md = _report_md(_run_commensurate(tmp_path, comm))
    line = next(s for s in md.splitlines() if s.startswith("* grain-2 translation"))
    assert "(explicit)" in line and "not scanned" in line
    assert "pairs" not in line and "scan cutoff" not in line


def test_scanned_translation_reports_the_optimum_and_its_cutoff(tmp_path):
    md = _report_md(_run_commensurate(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5])))
    line = next(s for s in md.splitlines() if s.startswith("* grain-2 translation"))
    assert "(scan 8^3)" in line and "overlap pairs at the optimum (scan cutoff 2.1728 A): " in line
    assert not line.rstrip().endswith("-1")


def test_report_of_a_run_without_the_resolved_plan_still_writes(tmp_path):
    from grainsmith.io.twins_report import write_twins_report_md

    res = _run_commensurate(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5]))
    cfg = res.config.twins.model_copy(deep=True)
    cfg.commensurate.resolved = None
    out = tmp_path / "no_plan.md"
    write_twins_report_md(res.twins, cfg, out)
    text = out.read_text(encoding="utf-8")
    assert "Sigma5" not in text or "not recorded" in text
    assert "## Boundary network" in text


def test_bicrystal_report_says_that_a_boundary_outside_the_sigma3_family_is_counted_as_random(tmp_path):
    res = _run_commensurate(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5]))
    md = _report_md(res)
    assert res.twins.report["share_random"] > 0
    assert "Sigma3^n family" in md and "Sigma5" in md and "counted under `random`" in md


def test_translation_scan_follows_the_overlap_cutoff_it_is_given():
    from types import SimpleNamespace as NS

    from grainsmith.tessellation.twins import commensurate as comm
    from grainsmith.tessellation.twins.commensurate import bicrystal as bx

    cfg = NS(kind="bicrystal", sigma=5, boundary_plane=None, lateral_multiples=[3, 5], tilt_axis=None,
             grain_periods=None, grain_thickness_A=None, grain2_translation="scan", translation_steps=6,
             families=None, random_families=None, cells=None, layers=None, lateral_cells=None)
    params = TwinParams(a=A_CU, f3_target=None)
    plan = comm.make_plan(cfg, A_CU, params.s_min)
    d_nn = A_CU / np.sqrt(2.0)
    seen = {}
    for f in (0.7, 0.85):
        res = comm.build_commensurate(plan, cfg, params, np.random.default_rng(0), overlap_cutoff_A=f * d_nn)
        seen[f] = res.report
        assert res.report["translation_scan_cutoff_A"] == pytest.approx(f * d_nn, rel=1e-14)
        s1, s2 = plan.slabs
        from grainsmith.constants import OWNS_TIE_TOL
        t, uvw, n_pairs, _n = bx.scan_translation(
            s1.R, s2.R, A_CU, s1.x1 - s1.x0, s2.x1 - s2.x0, float(plan.L[1]), float(plan.L[2]), f * d_nn,
            OWNS_TIE_TOL * float(np.max(plan.L)), xtal.BASIS_FCC, steps=6)
        assert res.report["translation_uvw"] == list(uvw) and res.report["translation_scan_overlap_pairs"] == n_pairs
    assert seen[0.7]["translation_uvw"] != seen[0.85]["translation_uvw"]          # the optimum depends on the cutoff


def test_audit_failure_message_separates_areas_from_the_domain_count(monkeypatch):
    from types import SimpleNamespace as NS

    from grainsmith.errors import TessellationError
    from grainsmith.tessellation.twins import commensurate as comm
    from grainsmith.tessellation.twins.commensurate import families as fam

    monkeypatch.setattr(fam, "audit", lambda eng: dict(
        ok=False, bad={"S3_incoherent": 12.34567, "stack_below_smin": 2.0}, coherent_area=0.0))
    cfg = NS(kind="single_crystal", cells=[6, 6, 6], families=None, random_families=None, n_domains=None,
             total_layers=None, layers=None, lateral_cells=None)
    params = TwinParams(a=A_CU, f3_target=None)
    plan = comm.make_plan(cfg, A_CU, params.s_min)
    with pytest.raises(TessellationError) as ei:
        comm.build_commensurate(plan, cfg, params, np.random.default_rng(0))
    msg = str(ei.value)
    assert "violating area (A^2) by type {'S3_incoherent': 12.346}" in msg
    assert "'stack_below_smin'" not in msg
    assert "2 crystal domain(s) with a mirror-layer separation below s_min" in msg


def test_pipeline_scans_the_translation_with_the_configured_overlap_cutoff(tmp_path):
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    from tests.twins_commensurate_common import raw

    r = raw(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5]))
    r["boundaries"]["overlap_removal"]["cutoff"] = "0.7*d_nn"
    res = run(resolve_config(r))
    assert res.twins.report["translation_scan_cutoff_A"] == pytest.approx(0.7 * A_CU / np.sqrt(2.0), rel=1e-12)


# ---------------------------------------------------------------------------------------------------------
# sampled piece volumes (kept by author decision, strict expected failure) and the lamella layer pair
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="kept by author decision (2026-12-18): sampled piece volumes are quadrature "
                                       "sums about a reference point; they steer only the proposal weights and "
                                       "min_piece_volume (docs/physics.md, twins)")
def test_piece_volumes_of_a_trd_add_up_to_the_envelope_after_several_generations():
    res, _parent, _q, _params, _L = _sampled_parts(n=4, seed=0, box=90.0, f3=0.5, max_generation=3)
    eng = res.engine
    assert max(p.gen for p in eng.pieces.values()) >= 2
    for t, env in enumerate(eng.envs):
        total = sum(p.vol for p in eng.pieces.values() if p.trd == t)
        assert total == pytest.approx(env.volume, rel=1e-9), (t, total, env.volume)


def test_lamella_layer_pair_is_uniform_over_the_admissible_pairs_without_a_thickness_law():
    from collections import Counter

    from grainsmith.tessellation.twins.engine import interval_draws

    rng = np.random.default_rng(0)
    lo, hi, m_min, n = 0, 20, 3, 60000
    thick = Counter(m[1] - m[0] for m in (interval_draws(rng, lo, hi, None, m_min) for _ in range(n)))
    pairs = [(a, b) for a in range(lo, hi + 1) for b in range(a + m_min, hi + 1)]
    uniform = Counter(b - a for a, b in pairs)
    for t in (3, 4, 10, 17):
        assert thick[t] / n == pytest.approx(uniform[t] / len(pairs), abs=0.01)


def test_admissible_pair_index_is_a_bijection_onto_the_admissible_pairs():
    from grainsmith.tessellation.twins.engine import _admissible_pair, interval_draws

    for lo in (0, 5):
        for n in range(0, 15):
            for m_min in range(1, 5):
                hi = lo + n
                pairs = {(a, b) for a in range(lo, hi + 1) for b in range(a + m_min, hi + 1)}
                k = n - m_min + 1
                size = k * (k + 1) // 2 if n >= m_min else 0
                assert size == len(pairs), (lo, n, m_min)
                images = [_admissible_pair(r, lo, hi, m_min) for r in range(size)]
                assert len(set(images)) == size, (lo, n, m_min)
                assert set(images) == pairs, (lo, n, m_min)
                m = interval_draws(np.random.default_rng(1), lo, hi, None, m_min)
                if n < m_min:
                    assert m is None, (lo, n, m_min)
                else:
                    assert m is not None and tuple(m) in pairs, (lo, n, m_min)
                    assert all(type(v) is int for v in m)


def test_lamella_draw_with_a_thickness_law_is_unchanged():
    from grainsmith.tessellation.twins.engine import interval_draws

    for seed, (lo, hi, t) in enumerate([(0, 20, 3), (2, 30, 7), (-4, 12, 5), (0, 5, 5), (3, 9, 10), (0, 40, 12)]):
        new, old = np.random.default_rng(seed), np.random.default_rng(seed)
        got = interval_draws(new, lo, hi, t, 3)
        if hi - lo < t:
            expected = None
        else:
            m1 = int(old.integers(lo, hi - t + 1))
            expected = [m1, m1 + t]
        assert got == expected, (lo, hi, t)
        assert new.bit_generator.state == old.bit_generator.state, (lo, hi, t)


# ---------------------------------------------------------------------------------------------------------
# 6. adjacency of the sampled path
# ---------------------------------------------------------------------------------------------------------
def _contact_pairs(res):
    ct = res.contacts
    every, real = set(), set()
    for a, b, lab in zip(ct["a"], ct["b"], ct["label"], strict=True):
        if int(a) == int(b):
            continue
        key = (int(min(a, b)), int(max(a, b)))
        every.add(key)
        if str(lab) != "identity_perfect":
            real.add(key)
    return every, real


def test_sampled_adjacency_is_the_set_of_pairs_with_a_real_boundary_contact(sampled):
    res = sampled[0]
    every, real = _contact_pairs(res)
    assert every - real                                         # the fixture has pairs that meet only through perfect contacts
    assert set(res.tess.adjacency()) == real
    assert res.tess.boundary_adjacency() == res.tess.adjacency()
    assert res.tess.adjacency() == sorted(res.tess.adjacency())


def test_sampled_boundaries_csv_has_no_row_for_a_pair_that_meets_only_through_perfect_contacts(sampled, tmp_path):
    """Pieces of one crystal whose lattices continue each other share no grain boundary: no boundaries.csv row (a
    0-degree row would add area to S_V and a 0-degree bin to the misorientation distribution)."""
    import csv

    from grainsmith.analysis import analyze_boundaries
    from grainsmith.crystal.cell import cell_matrix
    from grainsmith.crystal.pointgroup import proper_rotation_quaternions
    from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops
    from grainsmith.io.reports import write_boundaries_csv
    from grainsmith.io.twins_report import boundaries_extra

    res, _parent, _q, _params, L = sampled
    A = cell_matrix(A_CU, A_CU, A_CU, 90.0, 90.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(221))
    sym = proper_rotation_quaternions(A, rots)
    reps = analyze_boundaries(res.tess, res.quats, sym, A, L, PER, csl=True)
    path = tmp_path / "boundaries.csv"
    write_boundaries_csv(reps, path, extra=boundaries_extra(res, reps))
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    every, real = _contact_pairs(res)
    pairs = {(int(r["grain_i"]), int(r["grain_j"])) for r in rows}
    assert pairs
    assert pairs <= real
    assert pairs.isdisjoint(every - real)
    assert "identity_perfect" not in {r["boundary_type"] for r in rows}
