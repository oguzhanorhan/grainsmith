"""Annealing-schedule tests: ``cooling: auto`` spans the step budget, a numeric
``cooling`` is the bit-compatible legacy fixed ratio, and contradictory
combinations are rejected.

Why these exist: with the legacy (t0 = 0.05, cooling = 0.995) the temperature
is ~1.5e-8 after ~3000 steps, so most of a 20000-step budget ran at T ≈ 0
and ``annealing_steps`` did not act as a budget.
"""
from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from grainsmith.config.resolve import (
    _config_yaml,
    config_sha256,
    dump_resolved,
    load_config,
    resolve_config,
)
from grainsmith.constants import MDF_T_END_DEFAULT
from grainsmith.errors import ConfigError
from grainsmith.orientation.mdf import (
    anneal_assignment,
    build_bins_and_target,
    resolve_cooling,
)
from grainsmith.orientation.samplers import random_uniform
from tests.test_odf_mdf import _e2e_config, _MdfCfg, _ring_pairs, _rng, _sym_cubic


def _problem():
    sym = _sym_cubic()
    n = 60
    quats = random_uniform(n, _rng(23))
    pairs = _ring_pairs(n, k=3)
    areas = np.ones(len(pairs))
    edges, target, ref = build_bins_and_target(
        _MdfCfg(type="csl_enriched", sigma3_fraction=0.5), sym, 30)
    return quats, pairs, areas, edges, target, ref, sym


# ---------------------------------------------------------------------------
# resolve_cooling: the schedule itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [2, 10, 20000, 200000])
def test_auto_schedule_spans_the_budget(n):
    t0, t_end = 0.05, 1e-4
    ratio, t_final = resolve_cooling(n, t0, "auto", t_end)
    assert t_final == t_end
    # T_0 = t0 exactly, T_(n-1) = t_end to rounding, strictly decreasing.
    assert t0 * ratio ** (n - 1) == pytest.approx(t_end, rel=1e-9)
    assert 0.0 < ratio < 1.0


def test_auto_default_t_end_is_the_constant():
    ratio, t_final = resolve_cooling(20000, 0.05)
    assert t_final == MDF_T_END_DEFAULT
    assert ratio == (MDF_T_END_DEFAULT / 0.05) ** (1.0 / 19999)


def test_auto_ratio_depends_on_budget_legacy_does_not():
    r_small, _ = resolve_cooling(1000, 0.05, "auto", 1e-4)
    r_large, _ = resolve_cooling(100000, 0.05, "auto", 1e-4)
    assert r_large > r_small                      # slower cooling for a bigger budget
    assert resolve_cooling(1000, 0.05, 0.995)[0] == 0.995
    assert resolve_cooling(100000, 0.05, 0.995)[0] == 0.995


def test_auto_single_step_has_no_cooling_interval():
    assert resolve_cooling(1, 0.05, "auto", 1e-4) == (1.0, 0.05)
    assert resolve_cooling(0, 0.05, "auto", 1e-4) == (1.0, 0.05)


@pytest.mark.parametrize("kwargs", [
    dict(cooling="auto", t_end=0.1),        # t_end > t0
    dict(cooling="auto", t_end=0.0),
    dict(cooling="auto", t_end=-1e-3),
    dict(cooling=0.995, t_end=1e-4),        # contradiction
    dict(cooling="geometric"),
    dict(cooling=0.0),
    dict(cooling=1.5),
    dict(cooling=float("nan")),
])
def test_resolve_cooling_rejects_bad_input(kwargs):
    with pytest.raises(ConfigError):
        resolve_cooling(1000, 0.05, **kwargs)


# ---------------------------------------------------------------------------
# the annealer
# ---------------------------------------------------------------------------


def test_legacy_ratio_reproduces_main_branch_results_exactly():
    """Numeric ``cooling`` must be bit-identical to the pre-'auto' annealer.

    Reference values were produced by the annealer at main@23dc588
    (T_k = t0 * cooling**k) on exactly this problem and RNG seed.
    """
    quats, pairs, areas, edges, target, ref, sym = _problem()
    r = anneal_assignment(quats, pairs, areas, edges, target, ref, sym,
                          n_steps=3000, t0=0.05, cooling=0.995, rng=_rng(2))
    assert r.chi2_initial == 0.3636444001798096
    assert r.chi2_final == 0.09703987050271753
    assert r.n_accepted == 391
    assert r.permutation[:8].tolist() == [39, 49, 46, 19, 43, 20, 55, 22]
    assert (r.cooling_ratio, r.t_final) == (0.995, 0.05 * 0.995 ** 2999)

    r2 = anneal_assignment(quats, pairs, areas, edges, target, ref, sym,
                           n_steps=3000, t0=0.05, cooling=0.999, rng=_rng(2))
    assert r2.chi2_final == 0.14738349275645307
    assert r2.n_accepted == 1603


def test_auto_schedule_is_deterministic_and_budget_sensitive():
    quats, pairs, areas, edges, target, ref, sym = _problem()

    def run(n, seed=2):
        return anneal_assignment(quats, pairs, areas, edges, target, ref, sym,
                                 n_steps=n, t0=0.05, cooling="auto",
                                 rng=_rng(seed))

    a, b = run(3000), run(3000)
    assert a.chi2_final == b.chi2_final
    np.testing.assert_array_equal(a.permutation, b.permutation)
    assert a.t_final == MDF_T_END_DEFAULT
    assert a.chi2_final <= a.chi2_initial
    # Unlike the legacy ratio, a different budget is a different walk: the
    # accepted-swap count tracks the temperature actually visited.
    big = run(30000)
    assert big.n_accepted != a.n_accepted
    assert big.cooling_ratio > a.cooling_ratio


def test_auto_schedule_keeps_a_nonzero_temperature_throughout():
    """The failure being fixed: with the legacy 0.995 the temperature at
    step 3000 is ~1e-8; with 'auto' it is still >> t_end at mid-budget."""
    n, t0 = 20000, 0.05
    legacy = t0 * resolve_cooling(n, t0, 0.995)[0] ** 3000
    auto = t0 * resolve_cooling(n, t0, "auto")[0] ** 3000
    assert legacy < 2e-8
    assert auto > 1e-2


def test_annealer_rejects_contradictory_schedule_before_early_return():
    quats, pairs, areas, edges, target, ref, sym = _problem()
    with pytest.raises(ConfigError, match="contradicts"):
        anneal_assignment(quats, pairs, areas, edges, target, ref, sym,
                          n_steps=10, t0=0.05, cooling=0.995, rng=_rng(),
                          t_end=1e-4)
    # also when there is no adjacency to anneal (early-return path)
    with pytest.raises(ConfigError):
        anneal_assignment(quats, [], np.zeros(0), edges, target, ref, sym,
                          n_steps=10, t0=0.05, cooling="auto", rng=_rng(),
                          t_end=1.0)


# ---------------------------------------------------------------------------
# config layer
# ---------------------------------------------------------------------------


def _mdf(tmp_path, **mdf_extra):
    cfg = _e2e_config(tmp_path / "o")
    raw = cfg.model_dump(mode="json")
    raw["orientation"]["mdf_target"].update(mdf_extra)
    return raw


def test_config_default_is_auto_with_resolved_t_end(tmp_path):
    cfg = _e2e_config(tmp_path / "o")
    m = cfg.orientation.mdf_target
    assert m.cooling == "auto"
    assert m.t_end == MDF_T_END_DEFAULT       # echoed, so the resolved file is explicit


def test_config_legacy_ratio_keeps_t_end_null(tmp_path):
    raw = _mdf(tmp_path, cooling=0.995, t_end=None)
    m = resolve_config(raw).orientation.mdf_target
    assert m.cooling == 0.995 and m.t_end is None


@pytest.mark.parametrize("extra, match", [
    (dict(cooling=0.995, t_end=1e-4), "contradicts"),
    (dict(cooling="auto", t_end=0.5), "must be <= t0"),
    (dict(cooling="auto", t0=1e-5), "must be <= t0"),     # default t_end > tiny t0
    (dict(cooling=1.0, t_end=None), "open interval"),
    (dict(cooling=0.0, t_end=None), "open interval"),
    (dict(cooling="fast", t_end=None), "cooling"),
    (dict(cooling="auto", t_end=0.0), "t_end"),
])
def test_config_rejects_bad_schedules(tmp_path, extra, match):
    with pytest.raises(ConfigError, match=match):
        resolve_config(_mdf(tmp_path, **extra))


@pytest.mark.parametrize("extra", [
    dict(cooling="auto", t_end=2e-3),
    dict(cooling=0.9995, t_end=None),
])
def test_resolved_config_round_trips_with_stable_hash(tmp_path, extra):
    """resolved_config.yaml is reloadable (verify recomputes its sha) in
    both modes: the filled-in t_end of 'auto' must not look like a
    contradiction, and a legacy file must stay t_end: null."""
    cfg = resolve_config(_mdf(tmp_path, **extra))
    path = tmp_path / "resolved_config.yaml"
    dump_resolved(cfg, path, timestamp_iso="2026-01-01T00:00:00Z", seed=4242)
    again = load_config(path)
    assert _config_yaml(again) == _config_yaml(cfg)
    assert config_sha256(again) == config_sha256(cfg)


def test_omitted_t_end_and_explicit_default_hash_identically(tmp_path):
    a = resolve_config(_mdf(tmp_path, cooling="auto", t_end=None))
    b = resolve_config(_mdf(tmp_path, cooling="auto", t_end=MDF_T_END_DEFAULT))
    assert config_sha256(a) == config_sha256(b)


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------


def _summary(outdir):
    with open(outdir / "summary.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    return {(r[0], r[1]): r[2] for r in rows if len(r) >= 3}


def test_e2e_summary_echoes_schedule(tmp_path):
    from grainsmith.pipeline import run

    run(_e2e_config(tmp_path / "auto"))
    s = _summary(tmp_path / "auto")
    assert s[("mdf", "cooling")] == "auto"
    assert float(s[("mdf", "t_final")]) == MDF_T_END_DEFAULT
    ratio = float(s[("mdf", "cooling_ratio")])
    assert ratio == pytest.approx((MDF_T_END_DEFAULT / 0.05) ** (1 / 3999))

    run(_legacy_cfg(tmp_path / "legacy"))
    s = _summary(tmp_path / "legacy")
    assert float(s[("mdf", "cooling")]) == 0.995
    assert float(s[("mdf", "cooling_ratio")]) == 0.995
    assert float(s[("mdf", "t_final")]) == pytest.approx(
        0.05 * 0.995 ** 3999, abs=1e-300)
    assert math.isfinite(float(s[("mdf", "chi2_final_annealer")]))


def _legacy_cfg(outdir):
    raw = _e2e_config(outdir).model_dump(mode="json")
    raw["orientation"]["mdf_target"].update(cooling=0.995, t_end=None)
    return resolve_config(raw)
