"""Finalised twin microstructure: piece table, contact table, orientation quaternions.

``finalize`` turns a built :class:`~grainsmith.tessellation.twins.engine.TwinEngine` into the
record the pipeline consumes.  Piece ids are re-numbered ``0..M-1`` sorted by
``(parent TRD id, creation order)`` -- deterministic, and the parent TRD id of every piece is
kept as ``parent_envelope_id`` in grains.csv.  An untouched TRD keeps its exact quaternion;
a twinned piece's quaternion is derived from its rotation matrix (``R_twin = R Rot180(v)``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from grainsmith.orientation.quaternion import matrix_to_quat
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins import ids as twin_ids
from grainsmith.tessellation.twins.engine import TwinEngine

VARIANT_HKL = ("111", "-111", "1-11", "11-1")
"""Plane family labels of ``crystallography.VARIANTS`` (sign of the normal is irrelevant)."""

TYPE_LABELS = ("coherent_twin", "incoherent_S3", "S9", "S27a", "S27b", "own_image",
               "random", "identity_perfect", "identity_inherited", "identity_new_misfit")


@dataclass
class TwinResult:
    """Everything downstream stages need (all arrays indexed by FINAL piece id)."""

    n_trd: int
    trd_of: np.ndarray                 # (M,) parent_envelope_id
    quats: np.ndarray                  # (M,4) scalar-first
    R: np.ndarray                      # (M,3,3)
    origin: np.ndarray                 # (M,3) lattice origin c (atom = c + R lattice)
    generation: np.ndarray             # (M,)
    depth: np.ndarray                  # (M,) number of BSP cuts on the path
    role: list[str]                    # root | near | twin | far
    variant: list[str]                 # creating {111} plane family ('' for roots)
    plane_normal: np.ndarray           # (M,3) lab normal of the creating plane (0 for roots)
    lamella_layers: np.ndarray         # (M,) cut-plane layers of the lamella (twin role), -1 else
    mirror_sep: np.ndarray             # (M,) mirror-layer separation s of the lamella, -1 else
    volume: np.ndarray                 # (M,)
    contacts: dict                     # contact table (see contact_table)
    splits: list[dict]                 # split log (final ids in 'children_final')
    report: dict = field(default_factory=dict)
    tess: object = None                # TwinFlatTessellation / sampled equivalent
    engine: object = None              # kept for diagnostics (not serialised)
    old_to_new: dict = field(default_factory=dict)
    twin_index: np.ndarray | None = None  # (M,) k: 0 = parent orientation, 1.. = twin pieces
    parent_dis_deg: np.ndarray | None = None  # (M,) disorientation from the parent (deg)
    commensurate_plan: Any = None      # CommensuratePlan (set by build_commensurate)

    @property
    def n_pieces(self) -> int:
        return len(self.trd_of)

    @property
    def parent_number(self) -> np.ndarray:
        """(M,) 1-based parent grain number P = parent_envelope_id + 1."""
        return self.trd_of + 1

    @property
    def molecule_id(self) -> np.ndarray:
        """(M,) one-integer twin code ``P * TWIN_ID_BASE + k`` (LAMMPS molecule id of a twin run)."""
        assert self.twin_index is not None, "twin_index is populated by finalize()"
        return twin_ids.encode(self.parent_number, self.twin_index)

    @property
    def grain_twin(self) -> list[str]:
        """(M,) label strings ``"P_k"``."""
        assert self.twin_index is not None, "twin_index is populated by finalize()"
        return twin_ids.labels(self.parent_number, self.twin_index)


def contact_table(eng: TwinEngine, old_to_new: dict) -> dict:
    """Per-contact arrays with final piece ids and one label per contact."""
    cs = [eng.contacts[cid] for cid in sorted(eng.contacts)]
    m = len(cs)
    a = np.array([old_to_new[c.a] for c in cs], dtype=np.int64)
    b = np.array([old_to_new[c.b] for c in cs], dtype=np.int64)
    area = np.array([c.area for c in cs])
    n = np.array([c.n for c in cs]).reshape(m, 3)
    shift = np.array([c.s for c in cs]).reshape(m, 3)
    kind = np.array([c.kind for c in cs], dtype="U8")
    s3 = np.array([c.s3 for c in cs], dtype=bool)
    s9 = np.array([c.s9 for c in cs], dtype=bool)
    coh = np.array([c.coh for c in cs], dtype=bool)
    Ra = np.array([eng.pieces[c.a].R for c in cs]).reshape(m, 3, 3)
    Rb = np.array([eng.pieces[c.b].R for c in cs]).reshape(m, 3, 3)
    trd_a = np.array([eng.pieces[c.a].trd for c in cs], dtype=np.int64)
    trd_b = np.array([eng.pieces[c.b].trd for c in cs], dtype=np.int64)
    # strict Sigma3^n class from the exact CSL rotations (per unique pair)
    cls = xtal.classifier()
    keys: dict = {}
    idx = np.array([keys.setdefault((int(x), int(y)), len(keys)) for x, y in zip(a, b, strict=True)],
                   dtype=np.int64) if m else np.zeros(0, dtype=np.int64)
    code = np.full(m, -1, dtype=np.int64)
    dis = np.zeros(m)
    if m:
        pr = list(keys)
        sel = [int(np.nonzero(idx == i)[0][0]) for i in range(len(pr))]
        c_u, d_u = cls.classify(Ra[sel], Rb[sel], keys=xtal.FAMILY, exact=True)
        code, dis = c_u[idx], d_u[idx]
    ident_class = np.full(m, "", dtype="U12")
    plane_dev_a = xtal.plane_dev_from_111_deg(Ra, n) if m else np.zeros(0)
    plane_dev_b = xtal.plane_dev_from_111_deg(Rb, n) if m else np.zeros(0)
    label = np.empty(m, dtype="U20")
    for i, c in enumerate(cs):
        pa, pb = eng.pieces[c.a], eng.pieces[c.b]
        if code[i] == -2:                                   # identity (disorientation < 1e-6 deg)
            ident_class[i] = eng.identity_class(pa, pb, c)
            label[i] = "identity_" + ident_class[i]
        elif c.coh:
            label[i] = "coherent_twin"
        elif c.s3:
            label[i] = "incoherent_S3"
        elif c.s9:
            label[i] = "S9"
        elif code[i] >= 0:
            label[i] = "S" + xtal.KEYS[int(code[i])]
        elif pa.trd == pb.trd and c.kind == "env":
            label[i] = "own_image"
        else:
            label[i] = "random"
    return dict(a=a, b=b, shift=shift, area=area, n=n, kind=kind, s3=s3, s9=s9, coh=coh,
                strict_code=code, disorientation_deg=dis, label=label,
                identity_class=ident_class, trd_a=trd_a, trd_b=trd_b,
                plane_dev_a=plane_dev_a, plane_dev_b=plane_dev_b,
                delta=np.array([c.delta for c in cs], dtype=np.int64))


def lamella_cut_lists(splits: list[dict]) -> tuple[list[int], list[int]]:
    """(thickness in cut-plane layers, mirror-layer separation) of EVERY lamella the build cut, ordered by TRD
    and creation.  A lamella that a later cut divided again counts too: the proposal is volume-weighted, so the
    large lamellae are divided more often and a list of the surviving pieces alone would over-represent the
    thin ones."""
    rows = sorted((int(r["trd"]), int(r["children"][1]), int(r["thick_layers"]), int(r["mirror_sep"]))
                  for r in splits if r.get("thick_layers") is not None)
    return [r[2] for r in rows], [r[3] for r in rows]


def finalize(eng: TwinEngine, quats_parent: np.ndarray, report: dict | None = None) -> TwinResult:
    order = sorted(eng.pieces, key=lambda pid: (eng.pieces[pid].trd, pid))
    old_to_new = {old: i for i, old in enumerate(order)}
    pcs = [eng.pieces[o] for o in order]
    M = len(pcs)
    quats = np.empty((M, 4))
    for i, p in enumerate(pcs):
        if np.array_equal(p.R, eng.R_parent[p.trd]):
            quats[i] = quats_parent[p.trd]
        else:
            q = matrix_to_quat(p.R)
            quats[i] = q
    lam = np.full(M, -1, dtype=np.int64)
    sep = np.full(M, -1, dtype=np.int64)
    splits = []
    for rec in eng.splits:
        r = dict(rec)
        r["children_final"] = [old_to_new.get(c, -1) for c in rec["children"]]
        splits.append(r)
        if rec.get("thick_layers") is not None:
            t = old_to_new.get(rec["children"][1], -1)
            if t >= 0:
                lam[t] = rec["thick_layers"]
                sep[t] = rec["mirror_sep"]
    variant = [VARIANT_HKL[p.kc] if p.kc >= 0 else "" for p in pcs]
    nrm = np.array([p.n_split if p.n_split is not None else np.zeros(3) for p in pcs])
    res = TwinResult(
        n_trd=len(eng.envs), trd_of=np.array([p.trd for p in pcs], dtype=np.int64),
        quats=quats, R=np.array([p.R for p in pcs]), origin=np.array([p.c for p in pcs]),
        generation=np.array([p.gen for p in pcs], dtype=np.int64),
        depth=np.array([p.depth for p in pcs], dtype=np.int64),
        role=[p.role for p in pcs], variant=variant, plane_normal=nrm,
        lamella_layers=lam, mirror_sep=sep, volume=np.array([p.vol for p in pcs]),
        contacts=contact_table(eng, old_to_new), splits=splits,
        report=dict(report or {}), engine=eng, old_to_new=old_to_new)
    # per-atom twin identification: k = 0 iff the piece lattice equals the parent TRD's
    trd = res.trd_of
    res.parent_dis_deg = twin_ids.parent_disorientation_deg(res.R, np.asarray(eng.R_parent)[trd])
    res.twin_index = twin_ids.assign_twin_index(trd, res.parent_dis_deg)
    twin_ids.check_capacity(trd, res.twin_index)
    return res
