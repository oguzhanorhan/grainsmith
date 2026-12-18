"""Run parameters of the coherent-twin construction (plain dataclasses, no pydantic).

The ``twins:`` config block (``config.schema.TwinsConfig``) is validated by pydantic and
converted to :class:`TwinParams` by ``TwinsConfig.to_params``; the engine itself only
sees this immutable record, so it can be driven from tests and benchmarks without a
full config.  Every default below is surfaced, with its rationale, in
``docs/config_reference.md`` and is overridable from YAML (no silent assumptions).
"""
from __future__ import annotations

from dataclasses import dataclass, field

CAPACITY_TARGET: float = 1.0
"""Internal numeric target of ``f3_target: capacity``: a value no model can reach, so
the acceptance rule 'f3 strictly closer to the target' reduces to 'f3 increases' and the
build stops on its reject-streak / budget rules (reported as the capacity)."""

ETA_CAPACITY: float = 0.515
"""Default of ``twins.capacity_eta``: capacity-law constant eta in
``f3_max ~ 1/(1 + x/eta)``, x = S_V * lambda_min.
Source: least-squares fit to the capacity builds of the PRODUCTION code (CPC-revision H+
validation campaign, benchmarks/hplus_smoke/hplus_sizelaw_eta_fits.csv, polytope engine,
flat + power, 10 TRDs): pooled 120/180/360 A eta = 0.515 (n = 23).  eta depends on the box
size and family: 360 A only 0.469 (n = 11), 120/180 A only 0.535 (n = 12); the earlier
prototype value 0.41 underestimates the production capacity.  Override per run with
``twins.capacity_eta``.  Used ONLY for the capacity pre-check WARNING and the report;
never changes a model."""


@dataclass(frozen=True)
class WedgeRule:
    """Optional local chord rule R1 (default OFF).

    delta     : exemption band (A) next to the terminating TRD-TRD envelope surface
                (random-HAGB core half-width; relaxed 180-A Cu models give a median
                'other' fraction crossing at 3.1-3.2 A).
    delta_int : exemption band (A) next to an internal terminating twin plane
                (None -> d111).
    lam_layers: minimum local chord in {111} layers (None -> m_min).
    sliver_atoms: tolerated sliver area per contact side in units of one {111}-layer
                atom (sqrt(3)/2 d_nn^2).
    """

    enabled: bool = False
    delta: float = 3.2
    delta_int: float | None = None
    lam_layers: int | None = None
    sliver_atoms: float = 1.0


@dataclass(frozen=True)
class Budget:
    """Iteration budgets (NO wall-clock caps: a clock changes the result with machine
    load, which would break the same-seed -> bit-identical-model contract)."""

    max_candidates: int = 200_000
    reject_streak_base: int = 400
    reject_streak_per_piece: float = 10.0
    creep_window: int = 200
    creep_min_gain: float = 0.005
    forced_tries: int = 400


@dataclass(frozen=True)
class CroftonParams:
    """Crofton (S_V = 2 P_L) line design for non-polytope envelopes."""

    n_lines: int = 16000
    step: float = 0.5
    length_factor: float = 2.0     # line length = length_factor * max(L)


@dataclass(frozen=True)
class SampleParams:
    """Sample-based (non-convex envelope) engine."""

    h_plane: float = 2.0           # twin-plane sampling spacing (A)
    h_mesh: float = 2.0            # marching-cubes spacing of the envelope surface (A)
    max_edge: float = 4.0          # surface-sample edge length (A)
    min_area: float = 10.0         # A^2: NO effect on gate decisions (B3: every contact is gated); config compat


@dataclass(frozen=True)
class TwinParams:
    a: float                                   # lattice parameter (A)
    mode: str = "lamella"                      # 'lamella' (two planes) | 'bsp' (one plane)
    f3_target: float | None = 0.4              # coherent Sigma3 area fraction; None = capacity
    f9_target: float | None = None             # optional second target (strict Sigma9)
    tolerance: float = 2.0e-3
    max_generation: int = 2
    p_multi: float = 0.5
    twinned_fraction: float = 1.0
    thickness_median: float | None = None      # layers; None -> layer pair uniform over the admissible pairs
    thickness_sigma: float = 0.5
    m_min: int = 3
    s_min: int = 3
    min_piece_volume: float = 300.0            # A^3
    identity_gate: str = "lattice_inherit"     # | 'reject'
    capacity_eta: float = ETA_CAPACITY          # capacity-law eta (pre-check warning only)
    wedge: WedgeRule = field(default_factory=WedgeRule)
    budget: Budget = field(default_factory=Budget)
    crofton: CroftonParams = field(default_factory=CroftonParams)
    sample: SampleParams = field(default_factory=SampleParams)

    @property
    def target(self) -> float:
        return CAPACITY_TARGET if self.f3_target is None else float(self.f3_target)
