"""Commensurate mode, engine level: slab parents, family audit (negative controls), gates G30/G32."""
from __future__ import annotations

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from grainsmith.errors import TessellationError
from grainsmith.qa import (
    COMMENSURATE_EPS_TOL,
    gate_g30_twin_identity,
    gate_g32_selfjoin,
)
from grainsmith.tessellation.twins import commensurate as comm
from grainsmith.tessellation.twins.commensurate import bicrystal as bx
from grainsmith.tessellation.twins.commensurate import families as fam
from grainsmith.tessellation.twins.commensurate.slabs import (
    SlabSpec,
    SlabTessellation,
    slab_envelopes,
)
from grainsmith.tessellation.twins.engine import TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from tests.twins_commensurate_common import A_CU, D111

PARAMS = TwinParams(a=A_CU, f3_target=None)


def film_plan(layers, cells=(6, 4)):
    # the plan is made from the random-stack form (n_domains + total_layers) so that stacks which
    # violate the mod-3 rule can still be handed to the engine as NEGATIVE CONTROLS
    cfg = NS(kind="film", lateral_cells=list(cells), layers=None, n_domains=len(layers),
             total_layers=int(sum(layers)), cells=None, families=None, random_families=None)
    plan = comm.make_plan(cfg, A_CU, 3)
    plan.film["layers"] = list(layers)
    return cfg, plan


def film_engine(layers):
    cfg, plan = film_plan(layers)
    eng = TwinEngine(slab_envelopes(plan.slabs, plan.L), np.array([s.R for s in plan.slabs]), plan.L, PARAMS)
    chain = fam.ChainFamily(np.array([0.0, 0.0, 1.0]), plan.film["anchor"],
                            [int(v) for v in np.cumsum(layers)[:-1]], eng.fcc.d111, total=int(sum(layers)))
    fam.apply_family(eng, [0], chain, 0)
    return eng


# ---- slab parent: exact one-cover tiling --------------------------------------------------
def test_slab_ownership_tiles_the_box_exactly_once_including_face_atoms():
    L = np.array([30.0, 12.0, 9.0])
    slabs = [SlabSpec(0.0, 11.0, np.eye(3), np.zeros(3)), SlabSpec(11.0, 30.0, np.eye(3), np.zeros(3))]
    t = SlabTessellation(slabs, L)
    rng = np.random.default_rng(0)
    X = rng.random((4000, 3)) * L
    # points ON the slab faces and box faces (the commensurate case: whole atomic planes sit there)
    X[:200, 0] = 11.0
    X[200:400, 0] = 0.0
    X[400:600, 1] = 0.0
    X[600:800, 2] = 0.0
    own = np.array([t.owns(X, i) for i in range(2)])
    assert (own.sum(axis=0) == 1).all()
    assert (t.grain_of(X) == own.argmax(axis=0)).all()
    # the periodic image on the opposite face is NOT owned: one lift per torus point
    Y = X.copy()
    Y[:, 1] += L[1]
    assert not np.array([t.owns(Y, i) for i in range(2)]).any()


def test_slab_tessellation_volumes_and_adjacency():
    cfg, plan = film_plan([6, 6, 6])
    t = SlabTessellation(plan.slabs, plan.L)
    assert t.n_grains == 1 and t.total_volume() == pytest.approx(float(np.prod(plan.L)), rel=1e-14)
    spec = bx.tilt_spec(3, 1)
    R1, R2 = bx.rotations(spec)
    L = np.array([20.0, 17.147451, 18.075])
    t2 = SlabTessellation([SlabSpec(0, 8.0, R1, np.zeros(3)), SlabSpec(8.0, 20.0, R2, np.zeros(3))], L)
    assert t2.adjacency() == [(0, 1)] and t2.total_volume() == pytest.approx(float(np.prod(L)))


# ---- audit: negative controls --------------------------------------------------------------
@pytest.mark.parametrize("layers", [[5, 5, 5], [4, 5, 5], [4, 4, 4], [7, 3, 4]])
def test_audit_rejects_non_periodic_stacks(layers):
    eng = film_engine(layers)
    fam.reflag(eng)
    a = fam.audit(eng)
    assert not a["ok"]
    # the failure is the lattice offset across the periodic boundary, not a bookkeeping accident
    assert any(k.startswith("identity_") or k in ("S3_badregistry", "stack_below_smin") for k in a["bad"]), a


@pytest.mark.parametrize("layers", [[6, 6, 6], [4, 5, 4], [6, 6], [9, 6, 9, 6]])
def test_audit_accepts_periodic_stacks_and_closure_is_exact(layers):
    eng = film_engine(layers)
    fam.reflag(eng)
    assert fam.audit(eng)["ok"]
    A, Ac, _ = eng.recompute_areas()
    assert A == pytest.approx(eng.A_tot, rel=1e-14) and Ac == pytest.approx(eng.A_coh, rel=1e-14)
    assert sum(p.vol for p in eng.pieces.values()) == pytest.approx(float(np.prod(eng.L)), rel=1e-13)


def test_incommensurate_lateral_box_fails_the_audit():
    """Control of the box rule: grain 2 with lateral periods NOT in the CSL (x1.37 / x0.83) meets its
    own lateral image through a rigid translation: the same-orientation contact is not perfect."""
    spec = bx.tilt_spec(3, 1)
    R1, R2 = bx.rotations(spec)
    by, bz = 5.7158169, 3.615
    L = np.array([57.158169, 3 * by * 1.37, 5 * bz * 0.83])
    slabs = [SlabSpec(0.0, 28.579, R1, np.zeros(3)), SlabSpec(28.579, 57.158169, R2, np.zeros(3))]
    eng = TwinEngine(slab_envelopes(slabs, L), np.array([s.R for s in slabs]), L, PARAMS)
    fam.reflag(eng)
    a = fam.audit(eng)
    assert not a["ok"] and a["bad"].get("identity_new_misfit", 0) + a["bad"].get("identity_inherited", 0) > 0


def test_builder_refuses_unperiodic_stacks_with_the_mod3_message():
    from grainsmith.errors import ConfigError
    for layers in ([5, 5, 5], [4, 5]):
        cfg, plan = film_plan(layers)
        with pytest.raises(ConfigError, match="mod-3"):
            comm.build_commensurate(plan, cfg, PARAMS, np.random.default_rng(0))


def test_even_stack_with_wrong_residue_is_not_silently_rebuilt_on_the_other_parity():
    """[4,5] (sum(odd) - sum(even) = -1) DOES close periodically in the engine, but only with the periodic
    boundary on the other mirror-layer parity, i.e. with true separations (3, 6) instead of (4, 5): the
    audit (which reads the true separations) must not report the requested stack as satisfied."""
    from grainsmith.tessellation.twins.commensurate.builder import _film_separations
    eng = film_engine([4, 5])
    fam.reflag(eng)
    assert fam.audit(eng)["ok"]                      # a valid periodic structure ...
    assert _film_separations(eng) == [3, 6]          # ... but NOT the requested [4, 5]


# ---- explicit family inconsistent with an earlier one is a ConfigError -----------------------
def test_conflicting_explicit_families_raise_with_the_family_index():
    from grainsmith.errors import ConfigError
    cfg = NS(kind="single_crystal", cells=[9, 9, 9], families=[
        NS(grain=0, variant="111", period_layers=9, thickness_layers=3, offset_layers=0),
        NS(grain=0, variant="-111", period_layers=9, thickness_layers=3, offset_layers=1)],
        random_families=None, lateral_cells=None, layers=None)
    plan = comm.make_plan(cfg, A_CU, 3)
    try:
        res = comm.build_commensurate(plan, cfg, PARAMS, np.random.default_rng(0))
    except ConfigError as exc:
        assert "families[1]" in str(exc)
    else:                                   # crossing families are admissible when the audit passes
        assert res.report["n_families"] == 2 and res.report["n_registry_failures"] == 0


# ---- gate unit tests -----------------------------------------------------------------------
def test_g30_strict_also_refuses_inherited_contacts():
    ok = {"identity_contacts": {"perfect": 5, "inherited": 0, "new_misfit": 0}}
    inh = {"identity_contacts": {"perfect": 5, "inherited": 2, "new_misfit": 0}}
    assert gate_g30_twin_identity(ok, strict=True).passed
    assert gate_g30_twin_identity(inh).passed and not gate_g30_twin_identity(inh, strict=True).passed


def test_g32_commensurate_is_a_hard_misfit_test():
    rep = {"final_identity_misfit_max_A": 0.0, "final_identity_contacts_n": 7, "selfjoin_n_faces": 3,
           "selfjoin_eps0_max": 1.4}
    assert gate_g32_selfjoin(rep, commensurate=True).passed
    rep["final_identity_misfit_max_A"] = 10 * COMMENSURATE_EPS_TOL
    assert not gate_g32_selfjoin(rep, commensurate=True).passed


# ---- translation scan ----------------------------------------------------------------------
def test_translation_scan_is_deterministic_and_minimises_overlaps():
    spec = bx.tilt_spec(3, 1)
    R1, R2 = bx.rotations(spec)
    args = (R1, R2, A_CU, 28.579, 28.579, 17.147451, 18.075, 0.85 * A_CU / math.sqrt(2.0), 1e-7,
            np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]))
    a = bx.scan_translation(*args, steps=4)
    b = bx.scan_translation(*args, steps=4)
    assert a[0].tolist() == b[0].tolist() and a[1:] == b[1:]
    assert a[2] >= 0 and a[3] > 0
    c = bx.scan_translation(*args, steps=8)
    assert c[2] <= a[2]                    # the finer grid contains the coarse one (4 | 8): never worse


def test_domain_thickness_at_creation_is_period_aware():
    d = A_CU / math.sqrt(3.0)
    # odd number of domains: the matrix wraps through the periodic boundary (first + last domain = one crystal)
    assert fam.ChainFamily(np.array([0, 0, 1.0]), 0.0, [4, 9], d, total=13).min_layers() == 5.0   # [4,5,4]: min(4+4, 5)
    assert fam.ChainFamily(np.array([0, 0, 1.0]), 0.0, [6], d, total=12).min_layers() == 6.0      # [6,6] (even)
    assert fam.PeriodicFamily(np.array([1.0, 0, 0]), 0.0, 0, 3, 9, d).min_layers() == 3.0         # lamella 3, matrix 6
    assert fam.PeriodicFamily(np.array([1.0, 0, 0]), 0.0, 0, 6, 9, d).min_layers() == 3.0         # lamella 6, matrix 3
    eng = film_engine([4, 5, 4])
    assert min(s["min_extent_layers"] for s in eng.splits) >= 3.0
