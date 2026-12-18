"""Build a commensurate model on the exact twin engine.

Pipeline of :func:`build_commensurate`

1. slabs (TRDs) from the :class:`~.plan.CommensuratePlan`; bicrystal: deterministic scan of the
   rigid translation of grain 2 (fewest overlapping atom pairs);
2. :class:`~grainsmith.tessellation.twins.engine.TwinEngine` on the slab envelopes (the periodic
   partner matching of the engine builds the box-face and grain-boundary contacts);
3. twin planes: the film stack (a :class:`~.families.ChainFamily`), explicit periodic families,
   or seeded random families (stream ``twins``);
4. contact audit (:func:`~.families.audit`) and the gate re-measurements of
   :mod:`~grainsmith.tessellation.twins.diagnostics`; any violation is an error, never a warning
   (a commensurate model that is not perfect is a bug, not a result).

Every random draw comes from the ``twins`` stream (random layers, random families); the
translation scan is a deterministic grid.  Same seed -> bit-identical model.
"""
from __future__ import annotations

import math

import numpy as np

from grainsmith.constants import OVERLAP_DEFAULT_FACTOR, OWNS_TIE_TOL
from grainsmith.errors import ConfigError, TessellationError
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins import diagnostics, wedge
from grainsmith.tessellation.twins.commensurate import bicrystal as bx
from grainsmith.tessellation.twins.commensurate import families as fam
from grainsmith.tessellation.twins.commensurate import plan as cplan
from grainsmith.tessellation.twins.commensurate.slabs import (
    SlabSpec,
    SlabTessellation,
    slab_envelopes,
)
from grainsmith.tessellation.twins.engine import TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.result import TwinResult, finalize
from grainsmith.tessellation.twins.tessellation import TwinFlatTessellation

SELFJOIN_EPS_TOL = 1.0e-6
"""A (A): the self-join misfit of a commensurate model must vanish; 1e-6 A is ~6 orders above
the round-off of the exact rational construction (~1e-13 A measured) and far below any
physical displacement."""


def _slabs_with_translation(plan: cplan.CommensuratePlan,
                            overlap_cutoff_A: float | None = None) -> tuple[list[SlabSpec], dict]:
    """Final slabs; for a bicrystal fix the rigid translation of grain 2.  The scan counts the atom pairs closer
    than ``overlap_cutoff_A`` (default ``OVERLAP_DEFAULT_FACTOR`` d_nn): the cutoff the overlap removal will use."""
    if plan.kind != "bicrystal":
        return list(plan.slabs), {}
    a = plan.a
    s1, s2 = plan.slabs
    d_nn = a / math.sqrt(2.0)
    cutoff = float(OVERLAP_DEFAULT_FACTOR * d_nn if overlap_cutoff_A is None else overlap_cutoff_A)
    tol = OWNS_TIE_TOL * float(np.max(plan.L))
    basis = xtal.BASIS_FCC
    if isinstance(plan.translation, str):
        t, uvw, n_pairs, n_at = bx.scan_translation(
            s1.R, s2.R, a, s1.x1 - s1.x0, s2.x1 - s2.x0, float(plan.L[1]), float(plan.L[2]),
            cutoff, tol, basis, steps=plan.translation_steps)
        mode = f"scan {plan.translation_steps}^3"
    else:
        uvw = tuple(float(v) for v in plan.translation)
        t = s2.R @ (a * np.array(uvw))
        mode, n_pairs, n_at = "explicit", -1, -1
    slabs = [s1, SlabSpec(s2.x0, s2.x1, s2.R, np.asarray(t, dtype=np.float64))]
    return slabs, dict(translation_mode=mode, translation_uvw=list(uvw), translation_lab_A=[float(x) for x in t],
                       translation_scan_overlap_pairs=int(n_pairs), translation_scan_n_atoms=int(n_at),
                       translation_scan_cutoff_A=cutoff)


def _class_of_grain(eng: TwinEngine, grain: int, vecs) -> list[int]:
    """Matrix (generation 0) lattice class of ``grain``; one class by construction."""
    cls = fam.classes_of(eng, 1, vecs, trds={grain})
    if len(cls) != 1:
        raise TessellationError(
            f"commensurate: the matrix lattice of grain {grain} splits into {len(cls)} lattice "
            "classes; an explicit family needs exactly one (internal inconsistency).")
    return cls[0]


def _film_separations(eng: TwinEngine) -> list[int]:
    """Mirror-layer separations of the film pieces that are bounded by two coherent planes,
    ordered bottom to top (z of the piece centre)."""
    out = []
    for pid, p in eng.pieces.items():
        seps = eng.piece_separations(eng._plane_records(pid, None, set(), []))
        if seps:
            out.append((float(p.verts[:, 2].mean()), int(seps[0])))
    return [s for _, s in sorted(out)]


def build_commensurate(plan: cplan.CommensuratePlan, cm_cfg, params: TwinParams,
                       rng: np.random.Generator, overlap_cutoff_A: float | None = None) -> TwinResult:
    """Build the commensurate model of ``plan`` (see module docstring).  ``overlap_cutoff_A`` is the cutoff of the
    overlap removal (Angstrom); the bicrystal translation scan counts the pairs closer than it (default
    0.85 d_nn)."""
    L = np.asarray(plan.L, dtype=np.float64)
    slabs, trans_info = _slabs_with_translation(plan, overlap_cutoff_A)
    parent = SlabTessellation(slabs, L)
    quats0 = plan.quats()
    R_parent = np.array([s.R for s in slabs])
    envs = slab_envelopes(slabs, L)
    eng = TwinEngine(envs, R_parent, L, params)
    d = eng.fcc.d111
    trd_vols = np.array([e.volume for e in envs])
    report: dict = {}
    report.update(diagnostics.selfjoin_fields(eng, trd_vols))
    # the OK/INFO/WARN/SEVERE level grades a random-TRD artefact; here the parent's eps0 is informational
    # (G32 gates the misfit of the finished model), so the level is not meaningful
    report["selfjoin_level"] = "n/a (commensurate)"
    n_pieces0 = len(eng.pieces)
    families: list[dict] = []
    stop = "commensurate: explicit construction (no stochastic target)"
    rej: dict = {}

    # ---- twin planes -------------------------------------------------------------------
    if plan.kind == "film":
        assert plan.film is not None, "plan_film always populates plan.film"
        layers = plan.film["layers"]
        if layers is None:
            rd = plan.film["random"]
            assert params.thickness_median is not None, (
                "random film stack requires twins.thickness (resolve Rule 36c)")
            layers = cplan.draw_layers(rng, rd["n_domains"], rd["total_layers"],
                                       params.thickness_median, params.thickness_sigma, params.s_min,
                                       m_min=params.m_min)
        cplan.film_layers_check(list(layers), params.s_min, params.m_min)
        planes = [int(v) for v in np.cumsum(layers)[:-1]]
        chain = fam.ChainFamily(np.array([0.0, 0.0, 1.0]), float(plan.film["anchor"]), planes, d,
                                total=int(plan.film["n_layers"]))
        fam.apply_family(eng, [0], chain, 0)
        fam.reflag(eng)
        seps = _film_separations(eng)
        expected = [int(t) for t in (layers if len(layers) % 2 == 0 else layers[1:-1])]
        if seps != expected:
            raise TessellationError(
                f"commensurate film: the measured mirror-layer separations {seps} (bottom to top) "
                f"differ from the requested stack {expected} (the periodic boundary closed on the "
                "other mirror-layer parity); this stack is not periodic as specified (mod-3 "
                "stacking rule).")
        families.append(dict(family=0, kind="film_stack", layers=[int(t) for t in layers]))
        report["film_layers"] = [int(t) for t in layers]
        report["film_alternating_sum"] = cplan.alternating_sum(list(layers))
        report["film_alternating_sum_mod3"] = cplan.alternating_sum(list(layers)) % 3
    elif cm_cfg.families:
        for i, f in enumerate(cm_cfg.families):
            where = (f"twins.commensurate.families[{i}] (variant {f.variant}, grain {f.grain}, period "
                     f"{f.period_layers}, thickness {f.thickness_layers}, offset {f.offset_layers})")
            # defence for callers that bypass the G1 rules (Rule 40a) -- the config path never gets here
            if f.thickness_layers % 3 != 0:
                raise ConfigError(
                    f"{where}: thickness_layers is not a multiple of 3 (mod-3 rule, Rule 40a). The two "
                    "domains on the sides of the lamella differ by 2 s d111 along the plane normal, a "
                    "lattice vector only if 3 | s; any other thickness is rebuilt on the other mirror-layer "
                    "parity and is NOT the lamella that was requested.")
            if not fam.thickness_admissible(f.thickness_layers, f.period_layers, params.s_min, params.m_min):
                raise ConfigError(
                    f"{where}: the lamella ({f.thickness_layers} layers) or the matrix slab "
                    f"({f.period_layers - f.thickness_layers if f.period_layers else 'none'} layers) is thinner "
                    f"than max(s_min, m_min) = {max(params.s_min, params.m_min)} layers (twins.m_min = "
                    f"{params.m_min}: the minimum domain thickness checked by gate G29; Rule 40a).")
            slab = slabs[f.grain]
            k = fam.VARIANT_NAMES.index(f.variant)
            n = slab.R @ xtal.VARIANTS[k]
            n = n / np.linalg.norm(n)
            cls = _class_of_grain(eng, f.grain, plan.vecs)
            fm = fam.PeriodicFamily(n, float(n @ slab.c), f.offset_layers, f.thickness_layers,
                                    f.period_layers, d)
            fam.apply_family(eng, cls, fm, i)
            a_ = fam.audit(eng)
            if not a_["ok"]:
                raise ConfigError(
                    f"twins.commensurate.families[{i}] (variant {f.variant}, grain {f.grain}, period "
                    f"{f.period_layers}, thickness {f.thickness_layers}, offset {f.offset_layers}) fails the "
                    f"contact audit together with the earlier families: {fam.describe_violations(a_['bad'])} "
                    "(Rule 40a). Change the offset or the thickness, or drop the family.")
            families.append(dict(family=i, trd=f.grain, variant=f.variant, period_layers=f.period_layers,
                                 thickness_layers=f.thickness_layers, offset_layers=f.offset_layers))
    elif cm_cfg.random_families is not None:
        rf = cm_cfg.random_families
        acc, rej = fam.grow_random_families(
            eng, plan.vecs, rf.generation, rng, [fam.VARIANT_NAMES.index(v) for v in rf.variants],
            rf.n_families, rf.trials, params.s_min, params.m_min)
        families.extend(acc)
        stop = (f"commensurate: {len(acc)} of {rf.n_families} seeded random families accepted "
                f"(<= {rf.trials} proposals)")
        if len(acc) < rf.n_families:
            stop += " -- fewer than requested (see reject counts in the report)"

    fam.reflag(eng)
    a_fin = fam.audit(eng)
    if not a_fin["ok"]:
        raise TessellationError(
            f"commensurate: the finished model fails the contact audit; {fam.describe_violations(a_fin['bad'])}.")

    # ---- finalise ------------------------------------------------------------------------
    res = finalize(eng, quats0)
    new_to_old = {v: k for k, v in res.old_to_new.items()}
    for i in range(res.n_pieces):
        p = eng.pieces[new_to_old[i]]
        if p.role == "twin":
            lam = getattr(p, "lam_layers", None)
            if lam is not None:
                res.lamella_layers[i] = int(lam)
                res.mirror_sep[i] = int(lam)
    report.update({f"build_{k}": v for k, v in dict(stop_reason=stop, accepted=len(families),
                                                    rejected=sum(rej.values())).items()})
    report["build_reject_counts"] = {str(k): int(v) for k, v in rej.items()}
    report["build_eligible_trds"] = len(envs)
    report.update(engine="polytope", mode="commensurate", kind=plan.kind, n_trd=len(envs),
                  n_pieces=res.n_pieces, n_pieces_untwinned=n_pieces0,
                  n_trd_twinned=int(len(set(res.trd_of[res.generation > 0].tolist())
                                        | set(res.trd_of[res.depth > 0].tolist()))),
                  geometry_sha256_16=eng.geometry_hash(),
                  f3_coherent=eng.f3, f9_strict=eng.f9,
                  f3_target="n/a (commensurate)", f9_target=None, tolerance=float("nan"),
                  a_A=params.a, d111_A=d,
                  box_Lx_A=float(L[0]), box_Ly_A=float(L[1]), box_Lz_A=float(L[2]),
                  n_atoms_ideal=float(4.0 * float(np.prod(L)) / params.a ** 3))
    vol1 = params.a ** 3 / 4.0                      # volume per atom
    report["n_pieces_volume_below_one_atom"] = int(sum(1 for p in eng.pieces.values() if p.vol < vol1))
    report.update(trans_info)
    report["n_families"] = len(families)
    report["families"] = ["; ".join(f"{k}={v}" for k, v in f.items()) for f in families]
    # G32 (commensurate): misfit of every same-orientation contact of the FINISHED model.  The untwinned
    # parent need not be commensurate (a twinned film whose z period is not a multiple of 3 layers is
    # periodic only THROUGH its twin planes: parent eps0 != 0, final misfit 0); what must vanish is the
    # misfit that remains across periodic faces after the twin operations.
    eps_fin = []
    for c in eng.contacts.values():
        pa, pb = eng.pieces[c.a], eng.pieces[c.b]
        if xtal.pair_flags(pa.R[None], pb.R[None])[2][0]:
            eps_fin.append(float(np.linalg.norm(
                xtal.misfit_vector_lab(pa.R, pb.c + c.s - pa.c, params.a))))
    report["final_identity_contacts_n"] = len(eps_fin)
    report["final_identity_misfit_max_A"] = max(eps_fin) if eps_fin else 0.0
    report.update(diagnostics.composition(res))
    report.update(diagnostics.audit(eng))
    tt = wedge.thin_tip_report(eng)
    report.update({f"thin_{k}": v for k, v in tt.items()})
    tl = diagnostics.triple_lines(eng)
    js = diagnostics.junction_stats(eng, tl)
    report.update({f"junction_{k}": v for k, v in js.items() if k != "types_strict"})
    report["junction_types_strict"] = js.get("types_strict", {})
    report["lamella_layers"] = [int(x) for x in res.lamella_layers[res.lamella_layers >= 0]]
    report["lamella_mirror_sep"] = [int(x) for x in res.mirror_sep[res.mirror_sep >= 0]]
    res.report = report
    res.tess = TwinFlatTessellation(parent, res, eng)
    res.tess.triple_line_length_A = float(np.sum(tl["length"]))
    res.commensurate_plan = plan
    return res
