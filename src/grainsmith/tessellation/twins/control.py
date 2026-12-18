"""Control layer of the coherent-twin construction: proposal law, targets, stop rules.

Random sequential construction.  Candidate splits are proposed from the ``twins`` RNG
stream and committed only if they bring the controlled quantity strictly closer to its
target (single target: |f3 - t3|; two targets: Euclidean distance in the (f3, f9) plane).
f3 is the COHERENT {111} Sigma3 area fraction -- NOT the strict-Sigma3 fraction, which
also counts twin-related faces of a TRD with its own periodic image that are not {111}.

Proposal law (all draws from ``rng``; the number of draws per candidate does not depend
on the branch taken, so a stream position is a function of the candidate index only)
  * piece X: volume-weighted among pieces with generation < G (and, with a twinned-TRD
    fraction phi < 1, belonging to the eligible TRDs);
  * variant (``p_multi``): an untouched root draws a uniform {111} variant; a piece
    created by a twin operation on variant k_c draws a DIFFERENT variant with probability
    p_multi (non-parallel plane -> Sigma9-producing crossing) and the SAME variant
    (parallel plane: Sigma3 stacking / re-twinning) otherwise;
  * layers: bsp -> one admissible layer index; lamella -> thickness t = max(m_min,
    round(median * exp(sigma Z))) layers (log-normal; Z ~ N(0,1)) or, without a thickness
    law, a pair (m1, m2) uniform over the admissible pairs with m2 - m1 >= m_min;
  * mirror parities (u1, u2): random order, first admissible one wins; parities with
    mirror separation s < s_min are never tried.
No wall-clock cap exists anywhere: stops are tolerance, reject streak, creep, candidate
budget (see ``params.Budget``).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.engine import (
    REASONS,
    TwinEngine,
    interval_draws,
    m_range,
    mirror_separation,
)
from grainsmith.tessellation.twins.polytope import Piece


def draw_variant(X: Piece, p_multi: float, rng: np.random.Generator) -> int:
    """Variant policy (see module docstring); always consumes three draws."""
    u = rng.random()
    j = int(rng.integers(3))
    k0 = int(rng.integers(4))
    if X.kc < 0:
        return k0
    if u < p_multi:
        return [v for v in range(4) if v != X.kc][j]
    return X.kc


def thickness_draw(median: float, sigma: float, m_min: int,
                   rng: np.random.Generator) -> int:
    """Target lamella thickness (cut-plane layers): max(m_min, round(median e^{sigma Z}))."""
    return max(m_min, int(round(median * math.exp(sigma * rng.standard_normal()))))


def propose(eng: TwinEngine, rng: np.random.Generator, elig: set | None,
            only_trd: int | None = None):
    """Draw one candidate -> (plan | None, reason)."""
    P = eng.P
    cand = [p for p in eng.pieces.values()
            if p.gen < P.max_generation and (elig is None or p.trd in elig)
            and (only_trd is None or p.trd == only_trd)]
    if not cand:
        return None, "no_piece"
    w = np.array([p.vol for p in cand])
    X = cand[int(rng.choice(len(cand), p=w / w.sum()))]
    k = draw_variant(X, P.p_multi, rng)
    sign = int(rng.choice([-1, 1]))
    n = sign * (X.R @ xtal.VARIANTS[k])
    lo, hi = m_range(eng.fcc, X, n, P.m_min)
    m: list[int] | None
    if P.mode == "bsp":
        if lo > hi:
            return None, "thickness"
        m = [int(rng.integers(lo, hi + 1))]
    else:
        t = (thickness_draw(P.thickness_median, P.thickness_sigma, P.m_min, rng)
             if P.thickness_median is not None else None)
        m = interval_draws(rng, lo, hi, t, P.m_min)
        if m is None:
            return None, "thickness"
    opts = list(itertools.product((0, 1), repeat=len(m)))
    perm = rng.permutation(len(opts))
    reason = "registry"
    for jj in perm:
        u = opts[int(jj)]
        if len(m) == 2 and mirror_separation(m, u) < P.s_min:
            reason = "stack"
            continue
        plan, reason = eng.plan_split(X, k, sign, m, u)
        if plan is not None:
            return plan, ""
        if reason not in ("identity", "registry", "stack"):
            break
    return None, reason


def build(eng: TwinEngine, rng: np.random.Generator) -> dict:
    """Run the construction; returns the build report (all counts are iteration counts).

    With the optional wedge rule R1 on (``twins.wedge_rule.enabled``) EVERY plan has to pass
    ``eng.wedge_ok`` before it is committed -- the forced lamella of a ``twinned_fraction < 1``
    run as much as the target-driven splits."""
    P, B = eng.P, eng.P.budget
    t3, t9, tol = P.target, P.f9_target, P.tolerance
    N = len(eng.envs)
    rej = dict.fromkeys(REASONS, 0)
    streak = dict.fromkeys(REASONS, 0)

    def dist(f3: float, f9: float) -> float:
        return math.hypot(f3 - t3, f9 - t9) if t9 is not None else abs(f3 - t3)

    def reached() -> bool:
        if P.f3_target is None:
            return False
        return abs(eng.f3 - t3) <= tol and (t9 is None or abs(eng.f9 - t9) <= tol)

    # twinned-TRD fraction phi: eligible TRDs and one forced lamella each
    elig: set | None = None
    order: list[int] = []
    n_tw = N
    if P.twinned_fraction < 1.0:
        n_tw = max(1, int(round(P.twinned_fraction * N)))
        order = [int(x) for x in rng.permutation(N)]
        elig = set(order[:n_tw])
    n_acc = n_cand = n_forced = n_forced_fail = 0
    f3_after_forced = float("nan")
    if elig is not None:
        for trd in order[:n_tw]:
            ok = False
            for _ in range(B.forced_tries):
                plan, _why = propose(eng, rng, elig, only_trd=trd)
                n_cand += 1
                if plan is not None:
                    # the forced lamella obeys the same wedge rule R1 as every other split
                    # (a rejected plan is a failed try; it draws nothing, so the plans that
                    # pass keep their stream positions)
                    if P.wedge.enabled and not eng.wedge_ok(plan):
                        rej["sliver"] += 1
                        continue
                    eng.commit(plan)
                    n_acc += 1
                    n_forced += 1
                    ok = True
                    break
            if not ok:
                n_forced_fail += 1
        f3_after_forced = eng.f3
    reason = ""
    n_main = 0
    dhist: list[float] = []
    while True:
        if reached():
            reason = "tolerance"
            break
        lim = max(B.reject_streak_base, int(B.reject_streak_per_piece * len(eng.pieces)))
        if sum(streak.values()) >= lim:
            reason = "streak"
            break
        if n_cand >= B.max_candidates:
            reason = "max_candidates"
            break
        plan, why = propose(eng, rng, elig)
        n_cand += 1
        if plan is None:
            rej[why] += 1
            streak[why] += 1
            if why == "no_piece":
                reason = "no_piece"
                break
            continue
        f3n, f9n = eng.new_f3_f9(plan)
        d_new, d_old = dist(f3n, f9n), dist(eng.f3, eng.f9)
        if d_new < d_old - 1e-12:
            if P.wedge.enabled and not eng.wedge_ok(plan):
                rej["sliver"] += 1
                streak["sliver"] += 1
                continue
            eng.commit(plan)
            n_acc += 1
            n_main += 1
            streak = dict.fromkeys(REASONS, 0)
            dhist.append(d_new)
            if (n_main > B.creep_window
                    and dhist[-1 - B.creep_window] - d_new < B.creep_min_gain):
                reason = "creep"
                break
        else:
            rej["not_closer"] += 1
            streak["not_closer"] += 1
    return dict(stop_reason=reason, n_splits=n_acc, n_candidates=n_cand, rejects=rej,
                streak=streak, n_forced=n_forced, n_forced_fail=n_forced_fail,
                f3_after_forced=f3_after_forced, n_twinned_target=n_tw,
                eligible_trds=sorted(elig) if elig is not None else None)
