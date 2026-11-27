"""twins: config block, resolve Rules 31-35, RNG stream, no-twins invariants."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

from grainsmith.config.resolve import _config_yaml, config_sha256, resolve_config
from grainsmith.errors import ConfigError
from grainsmith.rng import STAGE_NAMES, make_rng

BASE = {
    "meta": {"title": "t", "verbose": 0},
    "seed": {"mode": "fixed", "value": 1},
    "box": {"lengths": [120.0, 120.0, 120.0], "periodic": [True] * 3, "vacuum": 0.0},
    "grains": {"number": 10},
    "crystal": {"space_group": {"number": 225}, "lattice": {"a": 3.615},
                "wyckoff_sites": [{"element": "Cu", "coords": [0, 0, 0], "letter": "a"}]},
    "orientation": {"scheme": "random_uniform"},
    "boundaries": {"geometry": "flat"},
    "output": {"directory": "./unused"},
}


def cfg(**twins):
    raw = copy.deepcopy(BASE)
    raw["twins"] = {"f3_target": 0.3, **twins}
    return raw


def test_rng_twins_is_appended_and_first_seven_streams_are_unchanged():
    assert STAGE_NAMES[-1] == "twins" and STAGE_NAMES[:7] == (
        "seeding", "orientation", "fields", "occupancy", "sizes", "mdf", "doping")
    b = make_rng(12345)
    # first draws of the seven original streams, recorded from v1.1.1 (7 streams, spawn(7))
    ss = np.random.SeedSequence(12345).spawn(7)
    for name, child in zip(STAGE_NAMES[:7], ss, strict=True):
        ref = np.random.Generator(np.random.PCG64(child)).random(3)
        assert np.array_equal(getattr(b, name).random(3), ref), name
    assert b.twins is not None and not np.array_equal(b.twins.random(3), b.seeding.random(3))


def test_no_twins_block_is_absent_from_resolved_config_and_hash_is_unchanged():
    c = resolve_config(copy.deepcopy(BASE))
    assert c.twins is None and "twins" not in _config_yaml(c)
    assert "twins" not in c.model_dump(mode="json")
    # adding the block changes the config identity
    c2 = resolve_config(cfg())
    assert "twins:" in _config_yaml(c2) and config_sha256(c) != config_sha256(c2)


def test_defaults_are_explicit_and_overridable():
    c = resolve_config(cfg())
    t = c.twins
    assert (t.mode, t.m_min, t.s_min, t.identity_gate, t.max_generation) == ("lamella", 3, 3, "lattice_inherit", 2)
    assert (t.tolerance, t.p_multi, t.twinned_fraction, t.min_piece_volume_A3) == (2e-3, 0.5, 1.0, 300.0)
    assert (t.wedge_rule.enabled, t.wedge_rule.delta_A) == (False, 3.2)
    assert (t.crofton.n_lines, t.crofton.step_A, t.budget.max_candidates) == (16000, 0.5, 200000)
    assert t.thickness is None
    c2 = resolve_config(cfg(identity_gate="reject", p_multi=0.2, thickness={"median_layers": 5}))
    assert c2.twins.identity_gate == "reject" and c2.twins.thickness.sigma == 0.5
    assert resolve_config(cfg(f3_target="capacity")).twins.f3_target == "capacity"
    for bad in (dict(m_min=2), dict(s_min=2), dict(f3_target=1.2), dict(f3_target="x"), dict(bogus=1),
                dict(max_generation=0), dict(tolerance=0.0)):
        with pytest.raises(ConfigError):
            resolve_config(cfg(**bad))


def test_rule31_fcc_monatomic_centrosymmetric_only():
    raw = cfg()
    raw["crystal"]["space_group"]["number"] = 229
    with pytest.raises(ConfigError, match="Rule 31"):
        resolve_config(raw)
    raw = cfg()
    raw["crystal"]["wyckoff_sites"].append({"element": "Ni", "coords": [0.5, 0.5, 0.5], "letter": "b"})
    with pytest.raises(ConfigError, match="Rule 31"):
        resolve_config(raw)
    raw = cfg()
    del raw["crystal"]
    raw["phases"] = [
        {"name": "a", "fraction": 0.5, "crystal": copy.deepcopy(BASE["crystal"])},
        {"name": "b", "fraction": 0.5, "crystal": copy.deepcopy(BASE["crystal"])}]
    with pytest.raises(ConfigError, match="phases"):
        resolve_config(raw)


@pytest.mark.parametrize("patch,msg", [
    (lambda r: r["box"].update(periodic=[True, True, False]), "Rule 32b"),
    (lambda r: r["grains"].update(number=1), "Rule 32d|grains.number"),
    (lambda r: r["twins"].update(wedge_rule={"enabled": True}) or r["boundaries"].update(
        geometry="curved", curved={"method": "additive_weights", "weight_sigma": 4.0}), "Rule 32f"),
])
def test_rule32_box_and_geometry(patch, msg):
    raw = cfg()
    patch(raw)
    with pytest.raises(ConfigError, match=msg):
        resolve_config(raw)


def test_rule33_incompatible_combinations():
    raw = cfg()
    raw["orientation"] = {"scheme": "random_uniform", "mdf_target": {"type": "sigma3_angle_enriched",
                                                                       "sigma3_fraction": 0.3}}
    with pytest.raises(ConfigError, match="Rule 33a|mdf_target"):
        resolve_config(raw)
    raw = cfg()
    raw["doping"] = {"dopants": [{"element": "Mg", "mode": "substitutional", "host": "Cu",
                                  "concentration": 0.01,
                                  "gb_segregation": {"enabled": True, "shell_width": 4.0, "enrichment": 5.0}}]}
    with pytest.raises(ConfigError, match="Rule 33b"):
        resolve_config(raw)


def test_rule34_lamella_must_fit_inside_a_grain(caplog):
    raw = cfg()
    raw["box"]["lengths"] = [30.0] * 3
    with pytest.raises(ConfigError, match="Rule 34a"):
        resolve_config(raw)
    raw = cfg(thickness={"median_layers": 60})
    with caplog.at_level("WARNING"):
        resolve_config(raw)
    assert any("Rule 34b" in r.message for r in caplog.records)


def test_rule35_target_feasibility(caplog):
    with pytest.raises(ConfigError, match="Rule 35a"):
        resolve_config(cfg(f9_target=0.05, p_multi=0.0))
    with pytest.raises(ConfigError, match="Rule 35a"):
        resolve_config(cfg(f9_target=0.05, max_generation=1))
    with pytest.raises(ConfigError, match="Rule 35b"):
        resolve_config(cfg(f9_target=0.5, f3_target=0.7))
    with caplog.at_level("WARNING"):
        resolve_config(cfg(f3_target=0.95))
    assert any("Rule 35c" in r.message for r in caplog.records)      # capacity pre-check: warning, not error
    resolve_config(cfg(f3_target=0.95))


def test_example_config_resolves():
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "examples" / "twins" / "cu_hplus_twins.yaml"
    c = resolve_config(yaml.safe_load(p.read_text(encoding="utf-8")))
    assert c.twins is not None and c.twins.f3_target == 0.30
