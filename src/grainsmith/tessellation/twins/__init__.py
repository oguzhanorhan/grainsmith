"""Coherent-twin (H+) generator: twin-related domains with {111} Sigma3 lamellae.

Public entry points
-------------------
* :func:`params_from_config` -- ``config.schema.TwinsConfig`` -> :class:`TwinParams`
* :class:`TwinEngine` / :func:`build` -- exact convex-polytope engine and its control layer
* :func:`finalize` -- build record (:class:`TwinResult`) consumed by the pipeline
"""
from __future__ import annotations

from grainsmith.tessellation.twins.params import (
    Budget,
    CroftonParams,
    SampleParams,
    TwinParams,
    WedgeRule,
)


def params_from_config(cfg, a: float) -> TwinParams:
    """Convert a validated ``TwinsConfig`` and the lattice parameter ``a`` (A)."""
    th = cfg.thickness
    return TwinParams(
        a=float(a), mode=cfg.mode,
        f3_target=None if isinstance(cfg.f3_target, str) else float(cfg.f3_target),
        f9_target=cfg.f9_target, tolerance=cfg.tolerance,
        max_generation=cfg.max_generation, p_multi=cfg.p_multi,
        twinned_fraction=cfg.twinned_fraction,
        thickness_median=None if th is None else float(th.median_layers),
        thickness_sigma=0.5 if th is None else float(th.sigma),
        m_min=cfg.m_min, s_min=cfg.s_min, min_piece_volume=cfg.min_piece_volume_A3,
        identity_gate=cfg.identity_gate, capacity_eta=float(cfg.capacity_eta),
        wedge=WedgeRule(enabled=cfg.wedge_rule.enabled, delta=cfg.wedge_rule.delta_A,
                        delta_int=cfg.wedge_rule.delta_int_A,
                        lam_layers=cfg.wedge_rule.lam_layers,
                        sliver_atoms=cfg.wedge_rule.sliver_atoms),
        budget=Budget(**cfg.budget.model_dump()),
        crofton=CroftonParams(n_lines=cfg.crofton.n_lines, step=cfg.crofton.step_A,
                              length_factor=cfg.crofton.length_factor),
        sample=SampleParams(h_plane=cfg.sample.h_plane_A, h_mesh=cfg.sample.h_mesh_A,
                            max_edge=cfg.sample.max_edge_A, min_area=cfg.sample.min_area_A2),
    )


__all__ = ["params_from_config", "TwinParams", "Budget", "CroftonParams", "SampleParams",
           "WedgeRule"]
