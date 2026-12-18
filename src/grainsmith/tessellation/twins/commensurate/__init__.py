"""Commensurate mode of the coherent-twin generator (``twins.mode: commensurate``).

A random-orientation crystal never fits a periodic box (its lattice is not periodic with the
box: the *self-join* defect).  The commensurate mode removes the defect by definition: the box
vectors are exact vectors of the crystal lattice (N = 1) or of the coincidence-site lattice of
the two grains (N = 2), so the misfit is exactly zero.  See ``docs/physics.md`` (commensurate
subsection) for the derivation and ``docs/config_reference.md`` for the keys.

Public entry points
-------------------
* :func:`make_plan` -- discrete parameters -> box, grains, orientations (deterministic);
* :func:`build_commensurate` -- plan -> :class:`TwinResult` (exact engine, seeded).
"""
from __future__ import annotations

from grainsmith.tessellation.twins.commensurate.builder import build_commensurate
from grainsmith.tessellation.twins.commensurate.plan import CommensuratePlan, make_plan
from grainsmith.tessellation.twins.params import TwinParams


def params_from_config(cfg, a: float) -> TwinParams:
    """``TwinParams`` of a commensurate run (only the fields the mode uses are read)."""
    th = cfg.thickness
    return TwinParams(
        a=float(a), mode="lamella", f3_target=None,
        thickness_median=None if th is None else float(th.median_layers),
        thickness_sigma=0.5 if th is None else float(th.sigma),
        m_min=cfg.m_min, s_min=cfg.s_min, min_piece_volume=cfg.min_piece_volume_A3,
        identity_gate=cfg.identity_gate)


__all__ = ["CommensuratePlan", "build_commensurate", "make_plan", "params_from_config"]
