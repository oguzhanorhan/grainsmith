"""METHODS.md wording of the boundary-curvature estimators (A1, text follow-up).

The curvature paragraph of METHODS.md follows ``CurvatureResult.estimator``:

* ``frozen_pair_c2``: the smooth level set of the two bounding seeds' distance functions
  (Goldman 2005) and the analysis-only C² cubic B-spline of the grid fields (Unser 1999);
* ``margin``: the margin-difference level set, plus one clause on its C⁰ ridges, no Unser citation;
* ``exact`` (flat polygons) or no result: one sample per exact face polygon with ``H = K = 0``, no
  differentiation, so no curvature citation, no voxel-resolution clause and no ``h ≤ l_min/8`` rule.

The ``h ≤ l_min/8`` rule is written only for a ``self_affine`` boundary spectrum.

``curvature,g5_repaired_samples > 0`` adds one sentence with the count.  The G21 sentence states what
the face-interior Gauss-Bonnet integral is (``gate G21``, ``Gauss-Bonnet`` and the measured value stay).
"""
from __future__ import annotations

import copy

import numpy as np

from grainsmith.analysis.curvature import CurvatureResult
from grainsmith.config.resolve import resolve_config
from grainsmith.constants import METHODS_BIBLIOGRAPHY
from grainsmith.io.common import Provenance
from grainsmith.io.methods import build_methods_md
from grainsmith.pipeline import _stage_crystal, run
from grainsmith.tessellation.flat import FlatTessellation

SEED = 20260611

_PROV = Provenance(version="1.1.1", timestamp_iso="2026-01-01T00:00:00Z", seed=SEED,
                   config_sha256="a" * 64, provenance_sha256="b" * 64)

_CU = {
    "space_group": {"number": 225},
    "lattice": {"a": 3.615},
    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}],
}

_FROZEN = "smooth level set formed, at each sample point, by the distance functions of the two seeds"
_UNSER = "(Unser 1999)"
_MARGIN = "implicit level set of the margin difference"
_RIDGES = "keeps C⁰ ridges of the margin difference where the nearest competing seed changes"
_FLAT = "one sample per face polygon (its centroid, weighted by the face area) with H = K = 0 exactly"
_VOXEL = "1/(2h)"
_RULE = "h ≤ l_min/8"
_G5 = "connectivity repair (gate G5) is"


def _raw(outdir=None, **over):
    raw = {
        "meta": {"title": "methods-curvature", "verbose": 0},
        "seed": {"mode": "fixed", "value": SEED},
        "box": {"lengths": [40.0, 40.0, 40.0], "periodic": [True, True, True]},
        "grains": {"number": 4},
        "crystal": copy.deepcopy(_CU),
        "analysis": {"gb_curvature": True, "statistics": False},
    }
    if outdir is not None:
        raw["output"] = {"directory": str(outdir), "lammps": {"atom_style": "molecular"}}
    for key, sub in over.items():
        if isinstance(sub, dict) and isinstance(raw.get(key), dict):
            raw[key].update(sub)
        else:
            raw[key] = sub
    return raw


def _methods(curvature):
    """METHODS.md text of a flat 4-grain gb_curvature config with a hand-set curvature result."""
    cfg = resolve_config(_raw())
    box = np.asarray(cfg.box.lengths, dtype=np.float64)
    seeds = np.random.default_rng(1).uniform(0.0, 1.0, (4, 3)) * box
    tess = FlatTessellation(seeds, box, cfg.box.periodic)
    return build_methods_md(config=cfg, provenance=_PROV, crystals=[_stage_crystal(cfg)],
                            phase_names=None, tess=tess, msd=5.0, cutoff=None, n_deleted=0,
                            curvature=curvature)


def _result(estimator, g5=0):
    return CurvatureResult(pairs={}, n_raw=0, n_dropped=0, estimator=estimator,
                           g5_repaired_samples=g5)


# ---------------------------------------------------------------------------
# bibliography entry
# ---------------------------------------------------------------------------

def test_unser1999_is_in_the_methods_bibliography():
    entry = METHODS_BIBLIOGRAPHY["unser1999"]
    assert entry.author_year == "Unser 1999"
    assert entry.reference.startswith("M. Unser, Splines: a perfect fit for signal and image processing")
    assert "IEEE Signal Process. Mag. 16 (1999) 22" in entry.reference


# ---------------------------------------------------------------------------
# frozen_pair_c2: a warp run end to end
# ---------------------------------------------------------------------------

def test_warp_run_methods_names_the_frozen_pair_level_set_and_cites_unser(tmp_path):
    raw = _raw(tmp_path / "out",
               boundaries={"geometry": "curved",
                           "curved": {"method": "warp", "amplitude": 0.6, "correlation_length": 10.0}})
    run(resolve_config(raw))
    summary = (tmp_path / "out" / "summary.csv").read_text(encoding="utf-8")
    assert "curvature,estimator,frozen_pair_c2" in summary
    text = (tmp_path / "out" / "METHODS.md").read_text(encoding="utf-8")
    assert _FROZEN in text
    assert _UNSER in text and "Unser 1999" in text
    assert "(Goldman 2005)" in text
    assert _MARGIN not in text and _FLAT not in text
    assert _G5 not in text                           # warp has no G5 repair: no count sentence
    # the G21 sentence keeps its anchors and states the new meaning
    assert "gate G21" in text and "Gauss-Bonnet" in text
    assert "does not apply to the retained samples" in text
    assert "strongly curved or rough boundaries" in text
    assert _VOXEL in text
    assert _RULE not in text                         # warp spectrum is gaussian: no self_affine rule
    assert "GateResult(" not in text
    assert "None" not in text.split("gate G21")[1][:60]


def test_self_affine_run_methods_states_the_resolution_rule(tmp_path):
    raw = _raw(tmp_path / "out",
               boundaries={"geometry": "curved",
                           "curved": {"method": "perturbed_distance", "amplitude": 1.0,
                                      "spectrum": "self_affine", "hurst": 0.9,
                                      "l_min": 5.0, "l_max": 13.0}})
    run(resolve_config(raw))
    summary = (tmp_path / "out" / "summary.csv").read_text(encoding="utf-8")
    assert "curvature,estimator,frozen_pair_c2" in summary
    text = (tmp_path / "out" / "METHODS.md").read_text(encoding="utf-8")
    assert _FROZEN in text and _UNSER in text
    assert "(for self-affine boundaries the voxel spacing should satisfy h ≤ l_min/8)" in text


# ---------------------------------------------------------------------------
# margin fallback
# ---------------------------------------------------------------------------

def test_margin_estimator_keeps_the_margin_wording_and_does_not_cite_unser():
    text = _methods(_result("margin"))
    assert _MARGIN in text and "(Goldman 2005)" in text
    assert _RIDGES in text
    assert "Unser" not in text
    assert _FROZEN not in text and _FLAT not in text
    assert _VOXEL in text and _RULE not in text
    assert "gate G21" in text and "Gauss-Bonnet" in text
    # byte-identical across re-runs of the same inputs
    assert _methods(_result("margin")) == text


# ---------------------------------------------------------------------------
# G5 sentence
# ---------------------------------------------------------------------------

def test_g5_sentence_appears_exactly_when_repaired_samples_are_counted():
    for estimator in ("frozen_pair_c2", "margin"):
        none = _methods(_result(estimator, g5=0))
        some = _methods(_result(estimator, g5=17))
        assert _G5 not in none
        assert f"{_G5} 17; they are evaluated with the same level set." in some
        # nothing else differs: dropping the sentence restores the text
        assert some.replace("The number of retained samples in voxels reassigned by the "
                            "connectivity repair (gate G5) is 17; they are evaluated with the "
                            "same level set.  ", "") == none
    assert _G5 not in _methods(_result("exact", g5=0))
    assert _G5 not in _methods(None)


# ---------------------------------------------------------------------------
# flat / no result
# ---------------------------------------------------------------------------

_NOT_IN_EXACT = ("margin difference", "central differences", "Goldman 2005", "Unser 1999", _VOXEL, _RULE,
                 _FROZEN, _RIDGES, "level set")


def _assert_exact_wording(text):
    assert _FLAT in text
    assert "H = K = 0" in text and "face polygon" in text
    for needle in _NOT_IN_EXACT:
        assert needle not in text, needle
    assert "Unser" not in text
    # what stays: the G16 clause and the G21 sentence with its anchors
    assert "gate G16 (dropped fraction" in text
    assert "gate G21" in text and "Gauss-Bonnet" in text
    assert "boundaries.csv" in text and "gb_curvature.csv" in text


def test_exact_wording_is_the_face_polygon_text_for_exact_and_for_no_result():
    exact = _methods(_result("exact"))
    _assert_exact_wording(exact)
    assert _methods(None) == exact
    assert _methods(_result("exact")) == exact       # byte-identical across re-runs of the same inputs


def test_flat_run_methods_says_h_k_zero_exactly(tmp_path):
    run(resolve_config(_raw(tmp_path / "out")))
    summary = (tmp_path / "out" / "summary.csv").read_text(encoding="utf-8")
    assert "curvature,estimator,exact" in summary
    text = (tmp_path / "out" / "METHODS.md").read_text(encoding="utf-8")
    _assert_exact_wording(text)
    assert "None" not in text.split("gate G21")[1][:60]
