"""Exact polytope engine: closure, targets, gates, determinism, controls."""
from __future__ import annotations

import numpy as np
import pytest

from grainsmith.orientation.quaternion import quat_to_matrix
from grainsmith.tessellation.twins import wedge
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.adapters import envelopes_from_cells
from grainsmith.tessellation.twins.builder import build_exact
from grainsmith.tessellation.twins.engine import TwinEngine, m_range
from grainsmith.tessellation.twins.params import Budget, WedgeRule
from tests.twins_common import make_flat, params


def build(seed=0, n=8, box=110.0, power=True, **kw):
    tess, q, L, rng = make_flat(n, box, seed, power)
    return build_exact(tess, q, params(**kw), rng)


def raw_engine(seed=0, n=6, box=140.0, power=True, **kw):
    tess, q, L, rng = make_flat(n, box, seed, power)
    R = np.array([quat_to_matrix(x) for x in q])
    return TwinEngine(envelopes_from_cells(tess), R, L, params(**kw)), rng


@pytest.mark.parametrize("power", [False, True])
def test_closure_and_independent_audit(power):
    res = build(seed=1, power=power, f3_target=0.35)
    a = res.report
    assert a["max_trd_volume_closure_rel"] < 1e-12
    assert a["box_volume_closure_rel"] < 1e-12
    assert a["max_piece_area_closure_rel"] < 1e-12          # contact areas == ConvexHull surface area
    assert a["total_area_bookkeeping_err_rel"] < 1e-12
    assert a["n_registry_failures"] == 0
    assert a["n_new_misfit_contacts"] == 0
    assert min(p.vol for p in res.engine.pieces.values()) >= 300.0 - 1e-9     # V_min


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_control_target_reached_within_tolerance(seed):
    res = build(seed=seed, f3_target=0.30)
    assert res.report["build_stop_reason"] == "tolerance"
    assert abs(res.report["f3_coherent"] - 0.30) <= 2e-3
    ct = res.contacts          # f3 is the COHERENT {111} Sigma3 fraction, re-measured from the table
    f3 = ct["area"][ct["label"] == "coherent_twin"].sum() / ct["area"].sum()
    assert f3 == pytest.approx(res.report["f3_coherent"], abs=1e-12)


def test_capacity_exceeds_control_and_reports_stop_reason():
    ctrl = build(seed=2, f3_target=0.30)
    cap = build(seed=2, f3_target=None, budget=Budget(max_candidates=1500))
    assert cap.report["f3_target"] == "capacity"
    assert cap.report["build_stop_reason"] in ("streak", "creep", "max_candidates", "no_piece")
    assert cap.report["capacity_f3_max_est"] > 0.0
    assert cap.report["f3_coherent"] > ctrl.report["f3_coherent"] + 0.05
    assert cap.report["n_registry_failures"] == 0 and cap.report["n_separation_below_smin"] == 0


def test_thickness_gates_m_min_and_s_min_hold_after_a_capacity_build():
    a = build(seed=3, f3_target=None, budget=Budget(max_candidates=1200)).report
    assert a["min_mirror_separation"] >= 3                  # s_min (final geometry)
    assert a["n_separation_below_smin"] == 0
    assert a["creation_min_extent_layers"] >= 3 - 1e-6      # m_min as enforced: at creation
    assert a["n_creation_below_mmin"] == 0
    # final extent along an OLDER plane normal may be smaller (oblique cut = wedge tip): diagnostic
    assert 0.0 <= a["coherent_area_share_below_mmin_layers"] <= 1.0


def test_s2_parity_is_a_stack_rejection_unless_s_min_is_lowered():
    """n = 3 cut-plane layers with parities (1, 0): s = 2, an extrinsic stacking fault."""
    outcome = {}
    for s_min in (1, 3):
        eng, _ = raw_engine(seed=4, s_min=s_min) if s_min >= 3 else raw_engine(seed=4, s_min=1)
        X = max(eng.pieces.values(), key=lambda p: p.vol)
        reasons = set()
        for k in range(4):
            for sign in (1, -1):
                n = sign * (X.R @ xtal.VARIANTS[k])
                lo, hi = m_range(eng.fcc, X, n, 3)
                if hi - lo < 3:
                    continue
                plan, why = eng.plan_split(X, k, sign, [lo, lo + 3], (1, 0))
                reasons.add("ok" if plan is not None else why)
        outcome[s_min] = reasons
    assert "ok" in outcome[1]                                # prototype behaviour (no s rule)
    assert "ok" not in outcome[3] and "stack" in outcome[3]


def test_identity_gate_reject_freezes_self_touching_trds_lattice_inherit_does_not():
    kw = dict(seed=0, n=2, box=100.0, power=False, f3_target=None, budget=Budget(max_candidates=600))
    rej = build(identity_gate="reject", **kw)
    inh = build(identity_gate="lattice_inherit", **kw)
    assert rej.report["selfjoin_n_trd"] == 2                 # both TRDs touch their own image
    assert inh.report["f3_coherent"] > rej.report["f3_coherent"] + 0.1
    for r in (rej, inh):                                     # neither creates a NEW misfit contact
        assert r.report["n_new_misfit_contacts"] == 0
        assert r.report["n_registry_failures"] == 0
        assert r.report["n_separation_below_smin"] == 0


def test_same_seed_is_bit_identical_and_other_seed_differs():
    a = build(seed=5, f3_target=0.3)
    b = build(seed=5, f3_target=0.3)
    c = build(seed=6, f3_target=0.3)
    assert a.report["geometry_sha256_16"] == b.report["geometry_sha256_16"]
    assert np.array_equal(a.quats, b.quats) and np.array_equal(a.origin, b.origin)
    for k in ("area", "n", "shift"):
        assert np.array_equal(a.contacts[k], b.contacts[k])
    assert a.report["geometry_sha256_16"] != c.report["geometry_sha256_16"]


def test_p_multi_controls_sigma9():
    p0 = build(seed=7, f3_target=0.3, p_multi=0.0)
    assert p0.engine.A_s9 == 0.0                             # all planes of a TRD parallel: no Sigma9
    f9 = [build(seed=s, f3_target=0.3, p_multi=1.0).report["f9_strict"] for s in (7, 8, 9)]
    assert max(f9) > 0.01


def test_twinned_fraction_and_thickness_law():
    res = build(seed=8, n=10, box=130.0, f3_target=0.25, twinned_fraction=0.5,
                thickness_median=6.0, thickness_sigma=0.0)
    r = res.report
    n_split_trd = len({int(t) for t, c in zip(*np.unique(res.trd_of, return_counts=True), strict=True) if c > 1})
    assert r["build_n_twinned_target"] == 5
    assert n_split_trd == 5 - r["build_n_forced_fail"]
    assert set(res.lamella_layers[res.lamella_layers >= 0].tolist()) == {6}     # sigma = 0: every lamella is 6 layers
    assert (res.mirror_sep[res.mirror_sep >= 0] >= 3).all()


def test_two_target_acceptance_moves_f9_towards_target():
    res = build(seed=9, f3_target=0.3, f9_target=0.05, p_multi=1.0)
    assert res.report["f9_strict"] > 0.01
    assert abs(res.report["f3_coherent"] - 0.3) < 0.05


def test_wedge_rule_limits_sliver_area_and_default_is_off():
    base = build(seed=10, n=8, box=130.0, f3_target=0.3)
    assert not base.engine.P.wedge.enabled
    r1 = build(seed=10, n=8, box=130.0, f3_target=0.3, wedge=WedgeRule(enabled=True))
    tt = wedge.thin_tip_report(r1.engine)
    assert tt["max_side_sliver_A2"] <= tt["a_tol"] + 1e-6    # R1 acceptance quantity
    # thin-tip share is a diagnostic in BOTH runs
    assert 0.0 <= base.report["thin_thin_tip_share"] <= 1.0


def test_triple_lines_euler_and_product_rule():
    res = build(seed=11, f3_target=0.35, p_multi=1.0)
    a = res.report
    assert a["junction_n_lines"] > 0
    assert a["junction_strict_violating"] == 0              # strict CSL product rule
    assert a["junction_J0"] + a["junction_J1"] + a["junction_J2"] + a["junction_J3"] == pytest.approx(a["junction_n_lines"])


def test_reject_arm_reproduces_prototype_sequence_signature():
    """Accepted splits always strictly decrease the distance to the target (acceptance rule)."""
    res = build(seed=12, f3_target=0.3)
    f = [s["f3_after"] for s in res.engine.splits]
    assert f[-1] == pytest.approx(res.report["f3_coherent"])
    d = np.abs(np.array(f) - 0.3)
    assert (np.diff(d) < 1e-12).all()


def test_budget_instead_of_wall_clock():
    res = build(seed=13, f3_target=None, budget=__import__("grainsmith.tessellation.twins.params", fromlist=["Budget"]).Budget(max_candidates=30))
    assert res.report["build_stop_reason"] == "max_candidates" and res.report["build_n_candidates"] == 30
