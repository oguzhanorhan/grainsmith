"""Commensurate mode: config block, resolve Rules 36-40, derived geometry, idempotent reload."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import yaml

from grainsmith.config.resolve import _config_yaml, resolve_config
from grainsmith.errors import ConfigError
from tests.twins_commensurate_common import A_CU, raw

FILM = dict(kind="film", lateral_cells=[6, 4], layers=[6, 6, 6])
SC = dict(kind="single_crystal", cells=[9, 9, 9])
BI = dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5])


def load(tmp_path, comm, **kw):
    return resolve_config(raw(tmp_path, comm, **kw))


def err(tmp_path, comm, match, **kw):
    with pytest.raises(ConfigError, match=match):
        load(tmp_path, comm, **kw)


# ---- derived geometry ------------------------------------------------------------------
def test_film_box_is_derived_and_recorded(tmp_path):
    c = load(tmp_path, FILM)
    L = c.box.lengths
    d111 = A_CU / np.sqrt(3.0)
    assert L == pytest.approx([6 * A_CU / np.sqrt(2), 4 * A_CU * np.sqrt(6) / 2, 18 * d111], rel=1e-14)
    assert c.grains.number == 1
    info = c.twins.commensurate.resolved
    assert info["a_A"] == A_CU and info["n_layers"] == 18 and "z||[111]" in info["axes"]
    R = np.array(info["grains"][0]["R_crystal_to_lab"])
    assert np.allclose(R @ R.T, np.eye(3)) and np.allclose(R[2], np.ones(3) / np.sqrt(3))
    assert "units" in info and "orientation_convention" in info


def test_single_crystal_box_is_cells_times_a(tmp_path):
    c = load(tmp_path, SC)
    assert c.box.lengths == [9 * A_CU] * 3 and c.grains.number == 1


def test_bicrystal_box_from_csl_periods(tmp_path):
    c = load(tmp_path, BI)
    info = c.twins.commensurate.resolved
    assert c.grains.number == 2 and info["sigma"] == 5 and info["boundary_plane"] == [3, 1, 0]
    assert c.box.lengths[1] == pytest.approx(3 * 5.7158, abs=5e-4)           # 3 CSL periods along y
    assert c.box.lengths[2] == pytest.approx(5 * A_CU)                       # 5 along z
    assert info["grain_periods"] == [5, 5] and c.box.lengths[0] == pytest.approx(10 * 5.7158, abs=1e-3)


def test_resolved_config_reload_is_idempotent(tmp_path):
    c1 = load(tmp_path, FILM)
    again = yaml.safe_load(_config_yaml(c1))
    c2 = resolve_config(again)
    assert c2.box.lengths == c1.box.lengths and c2.twins.commensurate.resolved == c1.twins.commensurate.resolved


def test_h_plus_twins_block_serialises_without_commensurate_key():
    base = {"meta": {"title": "t", "verbose": 0}, "seed": {"mode": "fixed", "value": 1},
            "box": {"lengths": [120.0] * 3, "periodic": [True] * 3, "vacuum": 0.0},
            "grains": {"number": 10},
            "crystal": {"space_group": {"number": 225}, "lattice": {"a": A_CU},
                        "wyckoff_sites": [{"element": "Cu", "coords": [0, 0, 0], "letter": "a"}]},
            "orientation": {"scheme": "random_uniform"}, "boundaries": {"geometry": "flat"},
            "twins": {"f3_target": 0.3}, "output": {"directory": "./u"}}
    dumped = yaml.safe_load(_config_yaml(resolve_config(copy.deepcopy(base))))
    assert "commensurate" not in dumped["twins"] and dumped["twins"]["mode"] == "lamella"


def test_f3_target_still_required_outside_commensurate_mode(tmp_path):
    r = raw(tmp_path, FILM)
    r["twins"] = {"mode": "lamella"}
    r["box"]["lengths"] = [100.0] * 3
    r["grains"] = {"number": 4}
    with pytest.raises(ConfigError, match="f3_target is required"):
        resolve_config(r)


# ---- Rule 36 ---------------------------------------------------------------------------
def test_rule36a_block_and_mode_must_agree(tmp_path):
    r = raw(tmp_path, FILM)
    del r["twins"]["commensurate"]
    with pytest.raises(ConfigError, match="Rule 36a"):
        resolve_config(r)
    r = raw(tmp_path, FILM)
    r["twins"]["mode"] = "lamella"
    r["twins"]["f3_target"] = 0.3
    r["box"]["lengths"] = [100.0] * 3
    r["grains"] = {"number": 4}
    with pytest.raises(ConfigError, match="Rule 36a"):
        resolve_config(r)


@pytest.mark.parametrize("comm,key", [
    (dict(kind="film", lateral_cells=[6, 4], layers=[6, 6], cells=[3, 3, 3]), "cells"),
    (dict(kind="single_crystal", cells=[9, 9, 9], layers=[6, 6]), "layers"),
    (dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5], cells=[3, 3, 3]), "cells"),
    (dict(kind="film", lateral_cells=[6, 4], layers=[6, 6], sigma=5), "sigma"),
])
def test_rule36b_keys_of_other_kinds_are_refused(tmp_path, comm, key):
    err(tmp_path, comm, f"Rule 36b.*'{key}'")


def test_rule36b_missing_required_keys(tmp_path):
    err(tmp_path, dict(kind="film", layers=[6, 6]), "lateral_cells")
    err(tmp_path, dict(kind="single_crystal"), "Rule 36b")
    err(tmp_path, dict(kind="bicrystal", lateral_multiples=[3, 5]), "Rule 36b")
    err(tmp_path, dict(kind="film", lateral_cells=[6, 4]), "Rule 36b")


@pytest.mark.parametrize("twins", [
    {"f3_target": 0.3}, {"f9_target": 0.1}, {"p_multi": 0.9}, {"max_generation": 3},
    {"tolerance": 0.01}, {"twinned_fraction": 0.5}, {"wedge_rule": {"enabled": True}},
    {"budget": {"max_candidates": 10}}, {"thickness": {"median_layers": 6}},
])
def test_rule36c_stochastic_controls_have_no_meaning(tmp_path, twins):
    err(tmp_path, FILM, "Rule 36c", twins=twins)


def test_rule36e_identity_gate_must_be_lattice_inherit(tmp_path):
    err(tmp_path, FILM, "Rule 36e", twins={"identity_gate": "reject"})


def test_rule36d_derived_blocks_cannot_be_set(tmp_path):
    r = raw(tmp_path, FILM)
    r["orientation"] = {"scheme": "fixed", "fixed": {"euler_bunge_deg": [0.0, 0.0, 0.0]}}
    with pytest.raises(ConfigError, match="Rule 36d"):
        resolve_config(r)
    r = raw(tmp_path, FILM)
    r["grains"]["lloyd_iterations"] = 2
    with pytest.raises(ConfigError, match="Rule 36d"):
        resolve_config(r)
    r = raw(tmp_path, FILM)
    r["boundaries"] = {"geometry": "curved", "curved": {"method": "warp"}}
    with pytest.raises(ConfigError, match="Rule 36d"):
        resolve_config(r)
    r = raw(tmp_path, FILM)
    r["box"]["vacuum"] = 5.0
    r["box"]["periodic"] = [True, True, False]
    with pytest.raises(ConfigError, match="Rule 32b"):
        resolve_config(r)


def test_twins_combinations_still_refused(tmp_path):
    r = raw(tmp_path, FILM)
    r["orientation"] = {"scheme": "random_uniform", "mdf_target": {"type": "haar_random"}}
    with pytest.raises(ConfigError):
        resolve_config(r)


# ---- Rule 37 ---------------------------------------------------------------------------
def test_rule37a_user_box_must_equal_the_derived_box(tmp_path):
    r = raw(tmp_path, FILM)
    r["box"]["lengths"] = [20.0, 20.0, 20.0]
    with pytest.raises(ConfigError, match="Rule 37a"):
        resolve_config(r)
    r = raw(tmp_path, FILM)
    r["grains"]["number"] = 3
    with pytest.raises(ConfigError, match="Rule 37a"):
        resolve_config(r)


def test_rule37b_box_must_be_at_least_three_nn_distances(tmp_path):
    err(tmp_path, dict(kind="single_crystal", cells=[2, 9, 9]), "Rule 37b")
    err(tmp_path, dict(kind="film", lateral_cells=[1, 4], layers=[6, 6, 6]), "Rule 37b")


# ---- Rule 38: the mod-3 stacking rule --------------------------------------------------
@pytest.mark.parametrize("layers", [[5, 5, 5], [4, 5, 5], [7, 3, 4], [6, 5], [9, 6, 9, 5]])
def test_rule38b_mod3_violation_is_a_clear_config_error(tmp_path, layers):
    err(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=layers), "Rule 38b")


def test_rule38a_thin_domain(tmp_path):
    err(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=[6, 2, 6]), "Rule 38a")


def test_random_film_needs_thickness_law_and_counts(tmp_path):
    err(tmp_path, dict(kind="film", lateral_cells=[6, 4]), "Rule 36b")
    err(tmp_path, dict(kind="film", lateral_cells=[6, 4], n_domains=4, total_layers=40),
        "Rule 36c.*thickness")
    c = load(tmp_path, dict(kind="film", lateral_cells=[6, 4], n_domains=4, total_layers=40),
             twins={"thickness": {"median_layers": 8, "sigma": 0.4}})
    assert c.box.lengths[2] == pytest.approx(40 * A_CU / np.sqrt(3.0))


# ---- Rule 39: bicrystal ----------------------------------------------------------------
def test_rule39a_plane_sigma_axis(tmp_path):
    err(tmp_path, dict(kind="bicrystal", sigma=7, lateral_multiples=[3, 5]), "Rule 39a")
    err(tmp_path, dict(kind="bicrystal", boundary_plane=[3, 1, 0], sigma=13, lateral_multiples=[3, 5]),
        "is Sigma5.*Rule 39a")
    err(tmp_path, dict(kind="bicrystal", boundary_plane=[1, 3, 0], lateral_multiples=[3, 5]), "Rule 39a")
    err(tmp_path, dict(kind="bicrystal", boundary_plane=[3, 1, 1], lateral_multiples=[3, 5]), "Rule 39a")
    err(tmp_path, dict(kind="bicrystal", sigma=5, tilt_axis=[1, 1, 0], lateral_multiples=[3, 5]),
        "tilt_axis.*Rule 39a")
    c = load(tmp_path, dict(kind="bicrystal", boundary_plane=[3, 2, 0], lateral_multiples=[3, 5]))
    assert c.twins.commensurate.resolved["sigma"] == 13


def test_rule39c_grain_width_options_are_exclusive(tmp_path):
    err(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5], grain_periods=[4, 4],
                       grain_thickness_A=[20.0, 20.0]), "Rule 39c")
    c = load(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5], grain_periods=[4, 6]))
    assert c.twins.commensurate.resolved["grain_widths_A"] == pytest.approx([4 * 5.7158, 6 * 5.7158], abs=1e-3)


# ---- Rule 40: families -----------------------------------------------------------------
def fam(**kw):
    return dict(grain=0, variant="111", period_layers=9, thickness_layers=3, offset_layers=0) | kw


def test_rule40a_admissible_family_resolves(tmp_path):
    load(tmp_path, dict(SC, families=[fam()]))


@pytest.mark.parametrize("kw,match", [
    (dict(thickness_layers=4), "Rule 40a.*multiple of 3"),
    (dict(period_layers=7), "Rule 40a.*admissible periods = \\[9\\]"),
    (dict(period_layers=6), "Rule 40a.*admissible periods"),
    (dict(thickness_layers=9), "Rule 40a.*thinner than s_min"),
    (dict(offset_layers=9), "Rule 40a.*offset"),
    (dict(grain=1), "grain = 1.*Rule 40a"),
])
def test_rule40a_infeasible_families_are_refused(tmp_path, kw, match):
    err(tmp_path, dict(SC, families=[fam(**kw)]), match)


def test_rule40b_families_exclusive_and_not_for_film(tmp_path):
    err(tmp_path, dict(SC, families=[fam()], random_families=dict(n_families=2)), "Rule 40b")
    err(tmp_path, dict(FILM, families=[fam()]), "Rule 36b|Rule 40b")


def test_rule40a_plane_images_must_fall_on_layers(tmp_path):
    # a 10-cell cube: the (111) images repeat every 10 layers (period 10 has no multiple-of-3 option
    # with room for two slabs of >= 3 layers -> thickness 3 / period 10 is admissible; period 5 is not)
    load(tmp_path, dict(kind="single_crystal", cells=[10, 10, 10],
                        families=[fam(period_layers=10, thickness_layers=3)]))
    err(tmp_path, dict(kind="single_crystal", cells=[10, 10, 10],
                       families=[fam(period_layers=5, thickness_layers=3)]), "Rule 40a")
