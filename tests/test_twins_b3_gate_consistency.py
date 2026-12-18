"""B3: the sample-engine build-time gates and the final audit judge the SAME contacts.

``plan_split`` used to gate only sample groups with area >= ``sample.min_area_A2`` (10 A^2) while
``audit_samples`` (the source of the hard gates G28/G30) re-measures at threshold 0, so a sliver
contact (one 4 A^2 plane sample or a few envelope samples; < 1 atom of a {111} plane, but atom-level
mis-registered) was never refused during the build and aborted the finished run.  The build now
gates every group of any area; ``min_area_A2`` is a documented no-op.
"""
from __future__ import annotations

import copy
import logging
from unittest import mock

import pytest

pytest.importorskip("skimage")

from grainsmith import pipeline as P  # noqa: E402
from grainsmith.config.resolve import resolve_config  # noqa: E402
from grainsmith.qa import gate_g30_twin_identity  # noqa: E402

A_CU = 3.615
BASE = {
    "meta": {"title": "b3 gate consistency", "verbose": 0},
    "seed": {"mode": "fixed", "value": 0},
    "box": {"lengths": [150.0] * 3, "periodic": [True] * 3, "vacuum": 0.0},
    "grains": {"number": 10, "min_seed_distance": "auto", "lloyd_iterations": 0},
    "crystal": {"space_group": {"number": 225}, "lattice": {"a": A_CU},
                "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0], "letter": "a"}]},
    "orientation": {"scheme": "random_uniform"},
    "boundaries": {"geometry": "flat",
                   "overlap_removal": {"enabled": True, "cutoff": "0.85*d_nn",
                                       "policy": "delete_shallower"}},
    "analysis": {"gb_character": True, "csl": True},
    "output": {"directory": "./unused"},
    "twins": {"mode": "lamella", "f3_target": 0.2, "tolerance": 0.002, "max_generation": 2,
              "p_multi": 0.5, "twinned_fraction": 1.0, "thickness": {"median_layers": 6, "sigma": 0.5},
              "m_min": 3, "s_min": 3, "identity_gate": "lattice_inherit"},
}


class _Stop(Exception):
    """Raised in place of the atom fill: the twin stage and its gates are all that is tested."""


def _warp_150(seed=2):
    """Smoke-campaign S1 'warp' family (draft values): the G30 reproducer at seed 2."""
    raw = copy.deepcopy(BASE)
    raw["seed"]["value"] = seed
    raw["grains"]["size_distribution"] = {"type": "lognormal", "sigma_log": 0.35}
    raw["boundaries"].update(geometry="curved", curved={"method": "warp", "base": "power",
                                                        "amplitude": 3.0, "correlation_length": 70.0})
    return raw


def _additive_90(seed, min_area=None):
    raw = copy.deepcopy(BASE)
    raw["seed"]["value"] = seed
    raw["box"]["lengths"] = [90.0] * 3
    raw["grains"]["number"] = 8
    raw["boundaries"].update(geometry="curved", curved={"method": "additive_weights",
                                                        "weight_sigma": 3.0})
    raw["twins"]["f3_target"] = 0.5
    if min_area is not None:
        raw["twins"]["sample"] = {"min_area_A2": min_area}
    return raw


def _twin_stage(raw, tmp_path):
    """Run the pipeline up to (and including) the twin stage + its hard gates; return the report."""
    raw = copy.deepcopy(raw)
    raw["output"]["directory"] = str(tmp_path / "out")
    box = {}
    orig = P._stage_twins

    def spy(*a, **k):
        box["res"] = orig(*a, **k)
        return box["res"]
    with mock.patch.object(P, "_stage_twins", spy), \
            mock.patch.object(P, "_stage_fill", side_effect=_Stop):
        with pytest.raises(_Stop):                # reached the fill => G29/G30 (hard) passed
            P.run(resolve_config(raw), jobs=1)
    return box["res"].report


def test_envelope_selfimage_sliver_is_refused_at_build_time(tmp_path):
    """150 A warp, seed 2: a twin lamella touched its own periodic image over 4.84 A^2 (< a_min).
    The audit counted it as a new-misfit same-orientation contact and G30 aborted the run."""
    rep = _twin_stage(_warp_150(2), tmp_path)
    assert rep["engine"] == "sampled"
    assert rep["n_new_misfit_contacts"] == 0 and rep["n_registry_failures"] == 0
    assert gate_g30_twin_identity(rep).passed
    assert abs(rep["f3_coherent"] - 0.2) <= rep["tolerance"]


@pytest.mark.parametrize("seed", [1, 2])
def test_build_gating_is_independent_of_min_area(tmp_path, seed):
    """With the gate floor pushed far above every contact (1e9 A^2) the build must still refuse
    every contact the threshold-0 audit would fail: no registry failure, no new misfit, and the
    very same geometry as with the default floor (the key has no effect on a gate decision)."""
    rep_default = _twin_stage(_additive_90(seed), tmp_path / "d")
    rep_huge = _twin_stage(_additive_90(seed, min_area=1e9), tmp_path / "h")
    for rep in (rep_default, rep_huge):
        assert rep["n_registry_failures"] == 0 and rep["n_new_misfit_contacts"] == 0
    assert rep_huge["geometry_sha256_16"] == rep_default["geometry_sha256_16"]
    assert rep_huge["f3_coherent"] == rep_default["f3_coherent"]


def test_min_area_a2_warns_when_set_to_a_non_default_value(caplog):
    """The key is a documented no-op; a non-default explicit value is reported once at resolve
    time, the default (also written by resolved_config.yaml) and an unset key stay silent."""
    def n_warnings(min_area):
        raw = copy.deepcopy(BASE)
        if min_area is not None:
            raw["twins"]["sample"] = {"min_area_A2": min_area}
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            cfg = resolve_config(raw)
        assert cfg.twins.sample.min_area_A2 == (10.0 if min_area is None else min_area)
        return [r for r in caplog.records if "min_area_A2" in r.getMessage()]
    assert len(n_warnings(25.0)) == 1
    assert "no effect on gate decisions" in n_warnings(25.0)[0].getMessage()
    assert n_warnings(10.0) == [] and n_warnings(None) == []
