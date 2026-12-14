"""End-to-end build of the twin microstructure on a polytope tessellation."""
from __future__ import annotations

import numpy as np

from grainsmith.orientation.quaternion import quat_to_matrix
from grainsmith.tessellation.twins import control, diagnostics, wedge
from grainsmith.tessellation.twins.adapters import envelopes_from_cells
from grainsmith.tessellation.twins.engine import TwinEngine
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.result import TwinResult, finalize, lamella_cut_lists
from grainsmith.tessellation.twins.tessellation import TwinFlatTessellation


def build_exact(parent, quats: np.ndarray, params: TwinParams,
                rng: np.random.Generator) -> TwinResult:
    """Cut every grain of the polytope tessellation ``parent`` into coherent twin lamellae.

    Parameters
    ----------
    parent : FlatTessellation | PowerTessellation
        TRD envelopes (convex polytopes, fully periodic box).
    quats : (N, 4) scalar-first parent orientations (one per TRD).
    params : TwinParams
    rng : the ``twins`` stream (``rng.RNGBundle.twins``).
    """
    L = np.asarray(parent._L, dtype=np.float64)
    R_parent = np.array([quat_to_matrix(q) for q in quats])
    envs = envelopes_from_cells(parent)
    eng = TwinEngine(envs, R_parent, L, params)
    trd_vols = np.array([e.volume for e in envs])
    report: dict = {}
    report.update(diagnostics.selfjoin_fields(eng, trd_vols))
    V = float(np.prod(L))
    S_V = eng.A_env0 / V
    report.update(diagnostics.capacity_check(S_V, params))
    n_pieces0 = len(eng.pieces)
    bld = control.build(eng, rng)
    report.update({f"build_{k}": v for k, v in bld.items() if k not in ("eligible_trds",)})
    report["build_eligible_trds"] = bld["eligible_trds"]
    res = finalize(eng, quats)
    report.update(engine="polytope", n_trd=len(envs), n_pieces=res.n_pieces,
                  n_pieces_untwinned=n_pieces0,
                  n_trd_twinned=int(len(set(res.trd_of[res.generation > 0].tolist())
                                        | set(res.trd_of[res.depth > 0].tolist()))),
                  geometry_sha256_16=eng.geometry_hash(),
                  f3_coherent=eng.f3, f9_strict=eng.f9,
                  f3_target=params.f3_target if params.f3_target is not None else "capacity",
                  f9_target=params.f9_target, tolerance=params.tolerance,
                  S_V_trd_per_A=S_V, a_A=params.a, d111_A=eng.fcc.d111)
    report.update(diagnostics.composition(res))
    report.update(diagnostics.audit(eng))
    tt = wedge.thin_tip_report(eng)
    report.update({f"thin_{k}": v for k, v in tt.items()})
    tl = diagnostics.triple_lines(eng)
    js = diagnostics.junction_stats(eng, tl)
    report.update({f"junction_{k}": v for k, v in js.items() if k != "types_strict"})
    report["junction_types_strict"] = js.get("types_strict", {})
    report["lamella_layers"], report["lamella_mirror_sep"] = lamella_cut_lists(res.splits)
    res.report = report
    res.tess = TwinFlatTessellation(parent, res, eng)
    # The statistics read this physical length of the junction lines instead of counting the cell-face edges of
    # the pieces: pieces joined by perfect contacts see ghost lines at the periodic box faces, and a twin plane
    # cuts the line shared by two neighbouring TRDs at different points in each, so the edges of their faces do
    # not conform and an edge-matching count drops the unmatched parts.
    res.tess.triple_line_length_A = float(np.sum(tl["length"]))
    return res
