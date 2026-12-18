"""WP-7 of the review-3 fix plan: G1 rules, METHODS.md text, voxel_import analysis grid.

One section per finding (the plan's labels):

* O1       ``geometry: curved`` without a ``curved:`` block used to bypass Rules 7-9 (and crash METHODS)
* YY-11    ``warp`` over an ``additive_weights`` base escaped Rule 9; ``size_distribution`` over an
           ``additive_weights`` / ``anisotropic`` warp base silently discarded the base and
           ``summary.csv`` still named it
* YY-10    ``voxel_import`` + integer ``analysis.voxel_grid`` split the analysis grid between consumers
* YY-12(d) G28 with overlap removal disabled printed "0 atoms deleted" instead of "not evaluated"
* YY-2     METHODS/docs called the warp field "divergence-free" (three independent scalar GRFs); the
           free-surface taper is stated and its length recorded in ``warp_field_stats.dat``
* Y-10     contradictory METHODS text of amorphous runs
* O10      ``component_weight_basis`` text
* YO-15(c) METHODS omissions (multi-phase CIF, Gaussian ``perturbed_distance`` spectrum, ``lamella`` twin
           operation, ``periodic: [F, F, F]``)
* P1-13    annealing schedule, RNG sentence, abbreviation expansions, schema/bibliography text
"""
from __future__ import annotations

import copy
import csv
import re
from pathlib import Path

import numpy as np
import pytest

from grainsmith import pipeline as P
from grainsmith.config.resolve import resolve_config
from grainsmith.config.schema import CurvedBoundaryConfig
from grainsmith.errors import ConfigError
from grainsmith.io.common import Provenance
from grainsmith.io.methods import build_methods_md
from grainsmith.pipeline import run
from grainsmith.tessellation.flat import FlatTessellation

REPO = Path(__file__).resolve().parents[1]
GLASS = REPO / "tests" / "data" / "glass_Cu_P1_A3_640atoms.cif"
TINI = REPO / "examples" / "assets" / "TiNi.cif"

CU = {
    "space_group": {"number": 225},
    "lattice": {"a": 3.615},
    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}],
}


def _raw(box=40.0, n=3, seed=4, **over):
    raw = {
        "meta": {"verbose": 0},
        "seed": {"mode": "fixed", "value": seed},
        "box": {"lengths": [box] * 3, "periodic": [True, True, True]},
        "grains": {"number": n},
        "crystal": copy.deepcopy(CU),
        "analysis": {"statistics": False},
    }
    for key, sub in over.items():
        if isinstance(sub, dict) and isinstance(raw.get(key), dict):
            raw[key].update(sub)
        else:
            raw[key] = sub
    return raw


def _csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _summary(path):
    return {(r["section"], r["key"]): r["value"] for r in _csv(path)}


# ---------------------------------------------------------------------------
# METHODS helper: build_methods_md on a resolved config without running the pipeline
# ---------------------------------------------------------------------------

_PROV = Provenance(version="0.0-test", timestamp_iso="2026-01-01T00:00:00Z", seed=4,
                   config_sha256="0" * 64, provenance_sha256="1" * 64)


def _methods(raw, *, mdf_res=None, sdot_res=None, cutoff=None, n_deleted=0, tess=None):
    cfg = resolve_config(raw)
    if cfg.phases is not None:
        crystals = [P._build_crystal(p.crystal, cfg.output.lammps.masses, label=f"phases[{p.name}].crystal")
                    for p in cfg.phases]
        phase_names = [p.name for p in cfg.phases]
    else:
        crystals = [P._stage_crystal(cfg)]
        phase_names = None
    if tess is None:
        L = np.asarray(cfg.box.lengths, dtype=np.float64)
        rng = np.random.default_rng(1)
        tess = FlatTessellation(rng.uniform(0.0, 1.0, (3, 3)) * L, L, cfg.box.periodic)
    return build_methods_md(config=cfg, provenance=_PROV, crystals=crystals, phase_names=phase_names,
                            tess=tess, msd=5.0, cutoff=cutoff, n_deleted=n_deleted, sdot_res=sdot_res,
                            mdf_res=mdf_res, gates=None)


# ===========================================================================
# O1: geometry 'curved' without a 'curved' block
# ===========================================================================

def test_o1_curved_without_block_is_checked_by_rule_7():
    # 15 grains in 50 A: min_seed_distance/4 = 3.15 A < the default warp amplitude 4.0 A.  The run used
    # to fail late (warp G6) after `validate` had printed OK.
    with pytest.raises(ConfigError, match="min_seed_distance/4"):
        resolve_config(_raw(box=50.0, n=15, boundaries={"geometry": "curved"}))


def test_o1_curved_without_block_resolves_the_parameters_the_run_uses():
    from grainsmith import constants

    cfg = resolve_config(_raw(boundaries={"geometry": "curved"}))
    assert cfg.boundaries.curved is not None
    assert cfg.boundaries.curved == CurvedBoundaryConfig(
        correlation_length=constants.WARP_DEFAULT_CORRELATION_LENGTH_A,
    )
    assert cfg.boundaries.curved.correlation_length == constants.WARP_DEFAULT_CORRELATION_LENGTH_A
    assert cfg.boundaries.curved.method == "warp"
    # and the pipeline's own fallback is the same object-equal block
    assert P._curved_cfg(cfg) == cfg.boundaries.curved


def test_o1_flat_geometry_still_has_no_curved_block():
    assert resolve_config(_raw()).boundaries.curved is None


def test_o1_explicit_block_is_untouched():
    cfg = resolve_config(_raw(boundaries={"geometry": "curved",
                                          "curved": {"method": "warp", "amplitude": 1.0,
                                                     "correlation_length": 15.0}}))
    assert cfg.boundaries.curved.amplitude == 1.0


def test_o1_methods_of_a_curved_run_without_block(tmp_path):
    """seed 4 / 40 A / 3 grains passes G6 with the default block; METHODS.md used to die on
    ``assert curved is not None``."""
    raw = _raw(boundaries={"geometry": "curved"}, output={"directory": str(tmp_path / "out")})
    res = run(resolve_config(raw))
    text = (Path(res.outdir) / "METHODS.md").read_text(encoding="utf-8")
    assert "domain warp" in text
    assert f"{CurvedBoundaryConfig().amplitude:g} Å per component" in text


# ===========================================================================
# YY-11: warp base additive_weights / anisotropic
# ===========================================================================

def _warp(base, **extra):
    curved = {"method": "warp", "base": base, "amplitude": 1.0, "correlation_length": 15.0}
    curved.update(extra)
    return {"geometry": "curved", "curved": curved}


def test_yy11a_rule_9_binds_a_warp_over_an_additive_weights_base():
    # min_seed_distance/6 = 2.84 A for 6 grains in 50 A; weight_sigma 50 A used to pass G1 and die at
    # the WeightedTessellation construction.
    with pytest.raises(ConfigError, match="weight_sigma"):
        resolve_config(_raw(box=50.0, n=6, boundaries=_warp("additive_weights", weight_sigma=50.0)))


def test_yy11a_rule_9_is_unchanged_for_the_additive_weights_method():
    with pytest.raises(ConfigError, match="weight_sigma"):
        resolve_config(_raw(box=50.0, n=6, boundaries={
            "geometry": "curved", "curved": {"method": "additive_weights", "weight_sigma": 50.0}}))


def test_yy11a_small_weight_sigma_still_passes_on_both_paths():
    resolve_config(_raw(box=50.0, n=6, boundaries=_warp("additive_weights", weight_sigma=1.0)))
    resolve_config(_raw(box=50.0, n=6, boundaries={
        "geometry": "curved", "curved": {"method": "additive_weights", "weight_sigma": 1.0}}))
    # the warp base weight is irrelevant for the other bases (not Rule 9's business)
    resolve_config(_raw(box=50.0, n=6, boundaries=_warp("flat", weight_sigma=50.0)))


@pytest.mark.parametrize("base", ["anisotropic", "additive_weights"])
def test_yy11b_size_distribution_rejects_a_warp_base_it_would_discard(base):
    raw = _raw(box=50.0, n=6, boundaries=_warp(base),
               grains={"number": 6, "size_distribution": {"type": "lognormal", "sigma_log": 0.3}})
    with pytest.raises(ConfigError, match="size_distribution"):
        resolve_config(raw)


@pytest.mark.parametrize("base", ["flat", "power"])
def test_yy11b_size_distribution_accepts_flat_and_power_bases(base):
    raw = _raw(box=50.0, n=6, boundaries=_warp(base),
               grains={"number": 6, "size_distribution": {"type": "lognormal", "sigma_log": 0.3}})
    resolve_config(raw)


@pytest.mark.parametrize("base,sd,expected", [
    ("flat", True, "power"),            # size_distribution replaces the flat base by the power diagram
    ("power", True, "power"),
    ("flat", False, "flat"),
    ("additive_weights", False, "additive_weights"),
])
def test_yy11b_summary_names_the_base_actually_used(tmp_path, base, sd, expected):
    extra = {"weight_sigma": 1.0} if base == "additive_weights" else {}
    grains = {"number": 6}
    if sd:
        grains["size_distribution"] = {"type": "lognormal", "sigma_log": 0.3}
    raw = _raw(box=40.0, n=6, seed=5, grains=grains, boundaries=_warp(base, **extra),
               output={"directory": str(tmp_path / "out")})
    res = run(resolve_config(raw))
    rows = _summary(Path(res.outdir) / "summary.csv")
    assert rows[("tessellation", "base")] == expected


# ===========================================================================
# YY-10: voxel_import + integer analysis.voxel_grid
# ===========================================================================

def _stripes(period=20, width=7, n=20):
    """Diagonal stripes on an n^3 grid: boundaries that do not lie on the axes of a resampled grid."""
    i, j, _ = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    return ((i + 2 * j) % period < width).astype(np.int32)


def _import_cfg(tmp_path, out, voxel_grid):
    path = tmp_path / "field.npy"
    np.save(path, _stripes())
    raw = _raw(box=40.0, n=2, boundaries={"geometry": "voxel_import", "voxel_import": {"file": str(path)}},
               analysis={"statistics": False, "voxel_grid": voxel_grid},
               output={"directory": str(out)})
    raw["grains"] = {}
    return resolve_config(raw)


def test_yy10_an_integer_voxel_grid_does_not_resample_an_imported_field(tmp_path):
    from grainsmith.analysis.grains import get_voxel_grid
    from grainsmith.tessellation.voxel_import import VoxelTessellation

    cfg = _import_cfg(tmp_path, tmp_path / "o", 32)
    tess = VoxelTessellation(_stripes(), np.asarray(cfg.box.lengths, dtype=np.float64), cfg.box.periodic)
    vg = P._analysis_voxel_grid(cfg, tess)
    assert tuple(vg.shape) == tuple(tess.voxel_grid.shape) == (20, 20, 20)   # HEAD: (32, 32, 32) vs (20, 20, 20)
    assert vg is tess.voxel_grid                                   # the imported grid IS the geometry
    # the consumers that never went through _analysis_voxel_grid see the same object
    assert get_voxel_grid(tess, np.asarray(cfg.box.lengths)) is vg
    # and the 'auto' setting is unchanged
    cfg_auto = _import_cfg(tmp_path, tmp_path / "o2", "auto")
    assert P._analysis_voxel_grid(cfg_auto, tess) is vg


def test_yy10_outputs_do_not_depend_on_analysis_voxel_grid_for_an_import(tmp_path):
    """grains.csv (volumes), boundaries.csv and statistics were measured on two different grids."""
    outs = {}
    for vg in ("auto", 32):
        cfg = _import_cfg(tmp_path, tmp_path / f"out_{vg}", vg)
        cfg.analysis.statistics = True
        res = run(cfg)
        outs[vg] = Path(res.outdir)
    for name in ("grains.csv", "boundaries.csv", "statistics.csv"):
        assert _csv(outs["auto"] / name) == _csv(outs[32] / name), name


def test_yy10_resolve_warns_that_an_integer_voxel_grid_is_ignored_for_an_import(tmp_path, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="grainsmith.config.resolve"):
        _import_cfg(tmp_path, tmp_path / "o", 32)
    assert any("analysis.voxel_grid=32 is ignored for voxel_import" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="grainsmith.config.resolve"):
        _import_cfg(tmp_path, tmp_path / "o2", "auto")
    assert not any("voxel_grid" in r.getMessage() for r in caplog.records)


# ===========================================================================
# YY-12(d): G28 without the overlap ledger
# ===========================================================================

def test_yy12d_g28_says_not_evaluated_when_overlap_removal_is_disabled(tmp_path):
    from tests.test_twins_pipeline import raw_config

    raw = raw_config(tmp_path, "flat", box=60.0, n=4)
    raw["boundaries"]["overlap_removal"] = {"enabled": False}
    res = run(resolve_config(raw))
    g28 = {r.gate: r for r in res.gates.results()}["G28"]
    assert g28.passed
    assert "atomistic check not evaluated" in g28.message
    assert "0 atoms deleted" not in g28.message
    # with overlap removal enabled the count is reported as before
    raw2 = raw_config(tmp_path / "on", "flat", box=60.0, n=4)
    res2 = run(resolve_config(raw2))
    g28_on = {r.gate: r for r in res2.gates.results()}["G28"]
    assert "atoms deleted at listed coherent contacts" in g28_on.message


# ===========================================================================
# YY-2: the warp field is not divergence-free; free-surface taper
# ===========================================================================

def _warp_raw(periodic=(True, True, True), **curved):
    c = {"method": "warp", "amplitude": 1.0, "correlation_length": 15.0}
    c.update(curved)
    raw = _raw(box=50.0, n=6, boundaries={"geometry": "curved", "curved": c})
    raw["box"]["periodic"] = list(periodic)
    return raw


def test_yy2_methods_does_not_claim_a_divergence_free_warp():
    text = _methods(_warp_raw())
    assert "divergence-free" not in text
    assert "three components are independent periodic Gaussian random fields" in text
    assert "not volume-preserving" in text
    assert "max‖∇u‖ = n/a < 0.5, gate G6" in text            # the G6 sentence (pinned by tests) is kept
    assert "tapered" not in text                              # fully periodic box: no taper sentence


def test_yy2_methods_states_the_free_surface_taper_only_with_a_free_axis():
    text = _methods(_warp_raw(periodic=(True, True, False)))
    assert "On the free axis z the wall-normal component of u is tapered to zero at the free walls" in text
    assert "D = max(ℓ, 2·max‖u‖)" in text
    text2 = _methods(_warp_raw(periodic=(False, True, False)))
    assert "On the free axes x, z" in text2


def test_yy2_docs_do_not_claim_a_divergence_free_warp():
    for name in ("geometry.md", "physics.md", "manual.md", "faq.md"):
        text = (REPO / "docs" / name).read_text(encoding="utf-8")
        assert "divergence-free" not in text, name
    geom = (REPO / "docs" / "geometry.md").read_text(encoding="utf-8")
    assert "tapered to zero at the free walls" in geom
    assert "independent" in geom.split("## 3. Curved")[1].split("**Parameters**")[0]


def test_yy2_warp_field_stats_records_the_taper_length_for_a_free_axis(tmp_path):
    raw = _warp_raw(periodic=(True, True, False), amplitude=0.8)
    raw["meta"]["verbose"] = 3                                     # warp_field_stats.dat is a verbose>=3 dump
    raw["box"]["lengths"] = [40.0, 40.0, 40.0]
    raw["grains"] = {"number": 4}
    raw["seed"]["value"] = 3
    raw["output"] = {"directory": str(tmp_path / "out")}
    res = run(resolve_config(raw))
    body = (Path(res.outdir) / "diagnostics" / "warp_field_stats.dat").read_text(encoding="utf-8").splitlines()[1:]
    names = [ln.split()[0] for ln in body]
    assert names == ["max_grad_u", "rms_u_x", "rms_u_y", "rms_u_z", "max_norm_u", "wall_taper_length"]
    vals = {ln.split()[0]: float(ln.split()[1]) for ln in body}
    # the dump's taper length is the one the tessellation applied: D = max(l, 2 max|u|)
    assert vals["wall_taper_length"] == pytest.approx(res.tess._taper_len, rel=1e-6)
    assert vals["wall_taper_length"] == pytest.approx(max(15.0, 2.0 * vals["max_norm_u"]), rel=1e-6)


# ===========================================================================
# Y-10: amorphous METHODS text
# ===========================================================================

def _glass_raw(random_rotation=True, phases=False):
    crystal = {"cif": {"file": str(GLASS)}, "phase_kind": "amorphous"}
    if not random_rotation:
        crystal["amorphous"] = {"random_rotation": False}
    raw = _raw(box=40.0, n=3)
    raw.pop("crystal")
    if phases:
        raw["phases"] = [{"name": "cu", "fraction": 0.7, "crystal": copy.deepcopy(CU)},
                         {"name": "glass", "fraction": 0.3, "crystal": crystal}]
    else:
        raw["crystal"] = crystal
    raw["analysis"] = {"statistics": False, "csl": False, "gb_character": False}
    return raw


@pytest.fixture(scope="module")
def glass_text():
    pytest.importorskip("ase")
    return _methods(_glass_raw())


def test_y10_glass_cell_is_not_described_as_a_crystal(glass_text):
    first = glass_text.split("\n\n")
    crystal_para = [p for p in first if "glass cell" in p or "amorphous cell" in p][0]
    assert "Wyckoff" not in crystal_para
    assert "symmetry-inequivalent" not in crystal_para
    assert "not as a crystal" in glass_text                    # the template statement stays
    assert "gate G2" in crystal_para                           # the spglib check of the cell is still reported


def test_y10_rotation_is_stated_only_when_it_is_applied():
    pytest.importorskip("ase")
    rotated = _methods(_glass_raw(random_rotation=True))
    fixed = _methods(_glass_raw(random_rotation=False))
    assert "translated and rotated" in rotated and "not rotated" not in rotated
    assert "randomly translated (not rotated)" in fixed
    assert "(and rotated)" not in fixed and "translated and rotated" not in fixed


def test_y10_fill_sentence_follows_the_phase_kinds():
    pytest.importorskip("ase")
    pure_glass = _methods(_glass_raw(), cutoff=2.1)
    assert "direct lattice enumeration" not in pure_glass
    assert "periodic images of the glass cell" in pure_glass
    mixed = _methods(_glass_raw(phases=True), cutoff=2.1)
    assert "Each crystalline grain was filled by direct lattice enumeration" in mixed
    assert "amorphous grain" in mixed.split("Each crystalline grain was filled")[1].split("\n\n")[0]
    crystal = _methods(_raw())
    assert "Each grain was filled by direct lattice enumeration of its compact home cell" in crystal


# ===========================================================================
# O10: component_weight_basis
# ===========================================================================

def _odf_raw(basis=None):
    o = {"scheme": "odf_components", "components": [
        {"euler_bunge_deg": [0.0, 0.0, 0.0], "weight": 1.0},
        {"euler_bunge_deg": [45.0, 10.0, 0.0], "weight": 1.0}]}
    if basis is not None:
        o["component_weight_basis"] = basis
    return _raw(orientation=o)


def test_o10_default_basis_is_volume_and_is_described_as_such():
    text = _methods(_odf_raw())
    assert "weighted texture components (" in text                # prefix pinned by test_debug_io
    assert "volume-balanced" in text and "volume fraction" in text
    assert "categorical draw" not in text


def test_o10_count_basis_is_a_categorical_draw():
    text = _methods(_odf_raw("count"))
    assert "weighted texture components (" in text
    assert "categorical draw ∝ weight" in text and "grain-count fraction" in text
    assert "volume-balanced" not in text


# ===========================================================================
# YO-15(c): METHODS omissions
# ===========================================================================

def test_yo15_free_box_wording():
    allfree = _raw()
    allfree["box"]["periodic"] = [False, False, False]
    allfree["box"]["vacuum"] = 5.0
    text = _methods(allfree)
    assert "fully periodic" not in text and "slab" not in text
    assert "A non-periodic simulation cell (free along x, y, z; 5 Å vacuum)" in text
    slab = _raw()
    slab["box"]["periodic"] = [True, True, False]
    slab["box"]["vacuum"] = 5.0
    assert "periodic along x, y and free along z" in _methods(slab)
    assert "A fully periodic simulation cell of 40 × 40 × 40 Å³" in _methods(_raw())


def test_yo15_multiphase_cif_sources_are_named():
    raw = _raw(box=50.0, n=4)
    raw.pop("crystal")
    raw["phases"] = [{"name": "a", "fraction": 0.5, "crystal": {"cif": {"file": str(TINI)}}},
                     {"name": "b", "fraction": 0.5, "crystal": copy.deepcopy(CU)}]
    raw["analysis"] = {"statistics": False, "csl": False}
    text = _methods(raw)
    assert "TiNi.cif" in text and "symprec = 0.0001" in text
    assert "Ti2Ni.cif" not in text
    # a phase given site by site is not described as read from a file
    assert text.count(".cif") == 1


def test_yo15_perturbed_distance_gaussian_spectrum_is_described():
    from types import SimpleNamespace

    raw = _raw(box=50.0, n=4, boundaries={"geometry": "curved", "curved": {
        "method": "perturbed_distance", "amplitude": 1.0, "correlation_length": 12.0, "spectrum": "gaussian"}})
    tess = SimpleNamespace(n_grains=4, reassigned_fraction=0.0)       # METHODS reads only these two
    text = _methods(raw, tess=tess)
    assert "single-scale Gaussian spectrum" in text and "correlation length ℓ = 12 Å" in text
    assert "self-affine" not in text


def test_yo15_lamella_twin_operation_is_described():
    raw = _raw(box=80.0, n=6)
    raw["twins"] = {"mode": "lamella", "f3_target": 0.3, "thickness": {"median_layers": 6, "sigma": 0.5}}
    text = _methods_twins(raw, "lamella")
    assert "mode 'lamella': each operation places two parallel planes" in text
    text_bsp = _methods_twins(raw, "bsp")
    assert "mode 'bsp': each operation places one plane" in text_bsp


def _methods_twins(raw, mode):
    from types import SimpleNamespace

    raw = copy.deepcopy(raw)
    raw["twins"]["mode"] = mode
    cfg = resolve_config(raw)
    r = {"mode": "polytope", "engine": "polytope", "a_A": 3.615, "d111_A": 3.615 / np.sqrt(3.0),
         "f3_target": 0.3, "f3_coherent": 0.3, "strict_f9": 0.0, "n_pieces": 10, "n_trd": 6,
         "n_registry_failures": 0, "n_coherent_contacts": 12, "min_mirror_separation": 3,
         "selfjoin_level": "OK", "identity_contacts": {"perfect": 0, "inherited": 0, "new_misfit": 0}}
    twin_res = SimpleNamespace(report=r)
    crystals = [P._stage_crystal(cfg)]
    L = np.asarray(cfg.box.lengths, dtype=np.float64)
    tess = FlatTessellation(np.random.default_rng(1).uniform(0.0, 1.0, (6, 3)) * L, L, cfg.box.periodic)
    return build_methods_md(config=cfg, provenance=_PROV, crystals=crystals, phase_names=None, tess=tess,
                            msd=5.0, cutoff=None, n_deleted=0, twin_res=twin_res)


# ===========================================================================
# P1-13: annealing schedule, RNG, abbreviations, bibliography text
# ===========================================================================

def _mdf_result(cooling_ratio, t_final, n_steps=20000):
    from grainsmith.orientation.mdf import MDFResult

    return MDFResult(permutation=np.arange(3), bin_edges=np.arange(4.0), target_masses=np.ones(3) / 3,
                     reference_masses=np.ones(3) / 3, chi2_initial=1.0, chi2_final=0.5, n_steps=n_steps,
                     n_accepted=100, cooling_ratio=cooling_ratio, t_final=t_final)


def test_p1_13_annealing_schedule_auto():
    raw = _raw(orientation={"scheme": "random_uniform",
                            "mdf_target": {"type": "haar_random", "t0": 0.05}})
    text = _methods(raw, mdf_res=_mdf_result(0.99953, 1.0e-4))
    assert "Metropolis acceptance" in text
    assert "T_0 = 0.05" in text and "T_end = 0.0001" in text
    assert "cooling: auto" in text


def test_p1_13_annealing_schedule_fixed_ratio():
    raw = _raw(orientation={"scheme": "random_uniform",
                            "mdf_target": {"type": "haar_random", "t0": 0.05, "cooling": 0.995}})
    text = _methods(raw, mdf_res=_mdf_result(0.995, 0.05 * 0.995 ** 19999))
    assert "T_0 = 0.05" in text and "fixed ratio r = 0.995" in text
    assert "cooling: auto" not in text


def test_p1_13_rng_sentence_names_the_generator_and_the_streams():
    last = _methods(_raw()).strip().split("\n\n")[-1]               # the reproducibility paragraph
    assert "named child streams (one numpy PCG64 generator per stage" in last
    assert "spawned from a single SeedSequence" in last


def test_p1_13_abbreviations_are_expanded_where_they_are_introduced():
    pytest.importorskip("ase")
    cif = _raw(box=50.0, n=4)
    cif.pop("crystal")
    cif["crystal"] = {"cif": {"file": str(TINI)}}
    cif["analysis"] = {"statistics": True, "csl": False}
    text = _methods(cif)
    assert "Crystallographic Information File (CIF)" in text
    assert "Atomic Simulation Environment (ASE)" in text
    assert "low-angle grain boundaries, LAGB" in text
    csl = _methods(_raw(analysis={"statistics": False, "csl": True}))
    assert "coincidence-site-lattice (CSL) table" in csl and "Brandon criterion" in csl
    assert "Basic Linear Algebra Subprograms (BLAS)" in _methods(_raw())


def test_p1_13_methods_snippet_description_matches_the_author_year_citations():
    from grainsmith.config.schema import OutputConfig

    desc = OutputConfig.model_fields["methods_snippet"].description
    assert "numbered" not in desc and "author-year" in desc
    for name in ("config_reference.md", "outputs.md"):
        assert "numbered literature citations" not in (REPO / "docs" / name).read_text(encoding="utf-8"), name


# ===========================================================================
# Docs / schema follow-ups of the finished packages (text pins)
# ===========================================================================

def test_fiber_spread_description_is_the_spherical_gaussian_sigma():
    from grainsmith.config.schema import OrientationFiberConfig

    desc = OrientationFiberConfig.model_fields["spread_deg"].description
    assert "sphere" in desc and "exp(−θ²/(2σ²))" in desc
    assert "solid angle" in desc


def test_physics_md_states_the_fiber_law_and_the_lattice_metric():
    text = (REPO / "docs" / "physics.md").read_text(encoding="utf-8")
    assert "exp(−θ²/(2σ²))" in text and "per unit solid angle" in text
    assert re.search(r"lattice metric", text)
    assert "not exhaustive" in text


def test_gates_md_matches_the_finished_gate_fixes():
    text = (REPO / "docs" / "gates.md").read_text(encoding="utf-8")
    g27 = text.split("## G27")[1].split("## G28")[0]
    assert "total contact-area bookkeeping" in g27 and "non-finite" in g27
    g28 = text.split("## G28")[1].split("## G29")[0]
    assert "every pair that has a coherent contact" in g28
    assert "not evaluated" in g28
    assert "non-finite measurement" in text
    g35 = text.split("## G35")[1]
    assert "free box wall" in g35
    g26 = text.split("## G26")[1].split("## G27")[0]
    assert "no crystalline phase" in g26


def test_geometry_md_states_the_aniso_exactness_and_the_rules_for_the_default_block():
    text = (REPO / "docs" / "geometry.md").read_text(encoding="utf-8")
    assert "beyond the 27" in text
    assert "no `curved:` block" in text


# ===========================================================================
# R-7 / K9 (round 3, package R-7): resolve-side messages and the file-content digest
# ===========================================================================

def _comm_raw(tmp_path, comm, twins=None):
    from tests.twins_commensurate_common import raw as comm_raw

    return comm_raw(tmp_path, comm, twins=twins)


_FAM = dict(grain=0, variant="111", period_layers=9, thickness_layers=3, offset_layers=0)


# ---- B9 (a): Rule 40a names the real period floor max(s_min, m_min) ---------------------------------------

def test_b9a_rule_40a_period_message_names_m_min_when_it_is_the_floor(tmp_path):
    """single_crystal 9 x 9 x 9: the image period is P = 9, h = 3.  With m_min = 5 > s_min = 3 no period has room
    for two slabs of 5 layers; the message used to say ``s_min = 3``, a floor under which 9 is perfectly fine."""
    with pytest.raises(ConfigError) as ei:
        resolve_config(_comm_raw(tmp_path, dict(kind="single_crystal", cells=[9, 9, 9], families=[_FAM]),
                                 twins={"m_min": 5}))
    msg = str(ei.value)
    assert "(Rule 40a)" in msg and "admissible periods = []" in msg
    assert "two slabs of >= m_min = 5 layers" in msg
    assert "s_min = 3 layers: admissible" not in msg


def test_b9a_rule_40a_period_message_names_s_min_when_m_min_does_not_exceed_it(tmp_path):
    """The twin slab is a multiple of 3, so the shortest period is 3 ceil(floor / 3) + floor: 6 for a floor of 3,
    10 for 4, 11 for 5.  A 9-layer image period therefore holds a lamella only for a floor of 3 (4 + 5 layers
    would fit two slabs of 4, but no multiple of 3 >= 4 leaves 4 matrix layers in 9)."""
    for twins, floor, pmin in (({}, 3, 6), ({"m_min": 3}, 3, 6), ({"s_min": 4, "m_min": 4}, 4, 10),
                               ({"s_min": 5, "m_min": 3}, 5, 11)):
        with pytest.raises(ConfigError) as ei:
            resolve_config(_comm_raw(tmp_path, dict(kind="single_crystal", cells=[9, 9, 9],
                                                    families=[dict(_FAM, period_layers=7)]), twins=twins))
        msg = str(ei.value)
        assert msg.endswith(
            "The plane images repeat every 9 layer(s) in this box, so the family period must divide 9 and "
            f"leave room for two slabs of >= s_min = {floor} layers, the twin slab a multiple of 3 "
            f"(so period >= {pmin}): admissible periods = {[9] if floor <= 3 else []}."), (twins, msg)


# ---- B9 (b): an impossible random film stack is refused at G1 (Rule 38), not after 100 000 draws -------------
# (characterisation: the audit's repro is already closed by resolve's ``cplan.make_plan``, which calls
# ``plan.random_film_feasible``; no random film is shipped in examples/, so there is no example to re-check)

@pytest.mark.parametrize("n, total, twins, numbers", [
    (4, 16, {"m_min": 5}, ("n_domains = 4", "total_layers = 16", "max(s_min, m_min) = 5", "total_layers >= 20")),
    (1, 7, {}, ("n_domains = 1", "total_layers = 7", "multiple of 3")),
    (2, 7, {}, ("n_domains = 2", "total_layers = 7", "mod-3")),
])
def test_b9b_g1_refuses_an_impossible_random_film_stack_naming_rule_38(tmp_path, n, total, twins, numbers):
    law = {"median_layers": 5, "sigma": 0.4}
    comm = dict(kind="film", lateral_cells=[6, 4], n_domains=n, total_layers=total)
    with pytest.raises(ConfigError) as ei:
        resolve_config(_comm_raw(tmp_path, comm, twins={"thickness": law, **twins}))
    msg = str(ei.value)
    assert re.search(r"Rules? 38", msg), msg
    for frag in numbers:
        assert frag in msg, (frag, msg)


# ===========================================================================
# YO-15(d): missing orientation blocks (Rule 3) and a box.resolved_h that contradicts the box (Rule 28)
# ===========================================================================

@pytest.mark.parametrize("scheme, block", [("fixed", "fixed"), ("fiber", "fiber"), ("from_list", "from_list")])
def test_yo15d_a_scheme_without_its_parameter_block_is_refused_at_g1(scheme, block):
    """The run used to die in ``pipeline._stage_orientation`` AFTER the tessellation, with ``validate`` having
    printed OK.  Rule 3 now names the scheme and the block at G1."""
    with pytest.raises(ConfigError, match=rf"orientation\.{block}' block is missing \(Rule 3\)") as ei:
        resolve_config(_raw(orientation={"scheme": scheme}))
    assert scheme in str(ei.value)


def test_yo15d_schemes_with_their_block_still_resolve():
    resolve_config(_raw(orientation={"scheme": "fixed", "fixed": {"euler_bunge_deg": [0.0, 0.0, 0.0]}}))
    resolve_config(_raw(orientation={"scheme": "fiber", "fiber": {"crystal_axis": [1, 1, 1]}}))
    resolve_config(_raw(n=2, orientation={"scheme": "from_list", "from_list": [
        {"quaternion": [1.0, 0.0, 0.0, 0.0]}, {"euler_bunge_deg": [10.0, 20.0, 30.0]}]}))


def test_yo15d_from_list_length_stays_a_generation_time_check():
    """Documented contract (schema: 'checked at generation time'; test_amorphous_mode relies on Rule 30b winning over
    an empty list): Rule 3 refuses a MISSING block only, not a list whose length differs from grains.number."""
    resolve_config(_raw(n=3, orientation={"scheme": "from_list", "from_list": [{"quaternion": [1.0, 0.0, 0.0, 0.0]}]}))


def _cells_raw(cells=(2, 3, 4)):
    raw = _raw(n=1)
    raw["box"] = {"cells": list(cells), "periodic": [True, True, True]}
    raw["orientation"] = {"scheme": "fixed", "fixed": {"euler_bunge_deg": [0.0, 0.0, 0.0]}}
    raw["crystal"] = {"space_group": {"number": 221}, "lattice": {"a": 3.0},
                      "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]}
    return raw


def test_yo15d_a_resolved_h_that_contradicts_box_lengths_is_refused():
    bad = _raw(box=40.0)
    bad["box"]["resolved_h"] = [[30.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]]
    with pytest.raises(ConfigError, match=r"box\.resolved_h \(Rule 28\).*box\.lengths"):
        resolve_config(bad)
    shape = _raw(box=40.0)
    shape["box"]["resolved_h"] = [[40.0, 0.0], [0.0, 40.0]]
    with pytest.raises(ConfigError, match=r"box\.resolved_h \(Rule 28\)"):
        resolve_config(shape)


def test_yo15d_a_consistent_resolved_h_with_box_lengths_passes_and_is_kept():
    ok = _raw(box=40.0)
    ok["box"]["resolved_h"] = [[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]]
    cfg = resolve_config(ok)
    assert cfg.box.resolved_h == ok["box"]["resolved_h"]


def test_yo15d_a_resolved_h_that_contradicts_box_cells_is_refused():
    cfg = resolve_config(_cells_raw())
    H = np.asarray(cfg.box.resolved_h)
    assert H.shape == (3, 3) and abs(H[0, 0] - 6.0) < 1e-12 and abs(H[2, 2] - 12.0) < 1e-12
    for mutate in (lambda h: h * np.diag([1.0, 1.0, 1.001]),                    # a drifted c vector
                   lambda h: h + np.array([[0, 0.5, 0], [0, 0, 0], [0, 0, 0]])):  # an invented tilt
        raw = _cells_raw()
        raw["box"]["resolved_h"] = mutate(H).tolist()
        with pytest.raises(ConfigError, match=r"box\.resolved_h \(Rule 28\)"):
            resolve_config(raw)
    raw = _cells_raw()
    raw["box"]["resolved_h"] = H[:2].tolist()
    with pytest.raises(ConfigError, match=r"box\.resolved_h \(Rule 28\).*3 x 3"):
        resolve_config(raw)


def test_yo15d_the_resolved_h_of_a_cells_box_survives_the_yaml_round_trip():
    import yaml

    from grainsmith.config.resolve import _config_yaml, config_sha256

    cfg = resolve_config(_cells_raw())
    again = resolve_config(yaml.safe_load(_config_yaml(cfg)))
    assert again.box.resolved_h == cfg.box.resolved_h
    assert config_sha256(again) == config_sha256(cfg)


def test_yo15d_last_bit_noise_in_resolved_h_is_not_a_conflict():
    """The tolerance (rtol 1e-9, atol 1e-9 A, the Rule 37a value) absorbs libm last-bit differences between the
    machine that wrote an archived resolved_config.yaml and the one that re-loads it; a drift of 1e-6 is a conflict."""
    cfg = resolve_config(_cells_raw())
    H = np.asarray(cfg.box.resolved_h)
    noisy = _cells_raw()
    noisy["box"]["resolved_h"] = (H * (1.0 + 4e-16) + 3e-16).tolist()
    assert resolve_config(noisy).box.resolved_h == cfg.box.resolved_h      # the freshly derived value wins
    off = _cells_raw()
    off["box"]["resolved_h"] = (H * (1.0 + 1e-6)).tolist()
    with pytest.raises(ConfigError, match=r"box\.resolved_h \(Rule 28\)"):
        resolve_config(off)


@pytest.mark.parametrize("example", [
    "cif/tini_cif_triclinic_single.yaml",            # box.cells, monoclinic, tilt xz != 0
    "cif/tini3_cif_hexagonal_single.yaml",           # box.cells, hexagonal
    "twins/cu_commensurate_film.yaml",               # derived box.lengths (Rule 37a)
    "twins/cu_commensurate_single_crystal_twins.yaml",
    "twins/cu_commensurate_bicrystal_s5_twins.yaml",
    "basics/b2_nial_flat.yaml",                      # plain orthogonal box
])
def test_yo15d_every_shipped_resolved_config_reloads(example):
    """A resolved_config.yaml (every derived field present) re-loads to the identical config."""
    import yaml

    from grainsmith.config.resolve import _config_yaml, config_sha256, load_config

    path = REPO / "examples" / example
    cfg = load_config(path)
    again = resolve_config(yaml.safe_load(_config_yaml(cfg)), base_dir=path.parent)
    assert config_sha256(again) == config_sha256(cfg)
    assert again.box.resolved_h == cfg.box.resolved_h and again.box.lengths == cfg.box.lengths


# ===========================================================================
# Docs sentence of package R-5/K7: the Miller rationalisation is exhaustive for a non-cubic metric
# ===========================================================================

def test_physics_md_states_the_exhaustive_non_cubic_miller_search():
    from grainsmith.orientation import descriptors as D

    # the numbers the sentence quotes are the code's
    assert D.EXHAUSTIVE_MAX_INDEX == 12 and D.MILLER_TIE_DEG == 1e-8
    assert D._primitive_axes(12).shape == (6337, 3)
    for name in ("physics.md", "html/physics.html"):
        text = (REPO / "docs" / name).read_text(encoding="utf-8")
        flat = re.sub(r"<[^>]+>", "", text).replace("&gt;", ">").replace("\n", " ")
        flat = re.sub(r"\s+", " ", flat.replace("`", "").replace("**", ""))
        assert "the search is exhaustive over every primitive integer triple in [-N, N]" in flat, name
        assert "6337 candidates for N = 12" in flat, name
        assert "smallest Cartesian angle" in flat and "1e-8" in flat, name
        assert "for N > 12 the floor/ceil corners of v·d plus the rounded candidate are scanned (not exhaustive)" in flat, name
        assert "A cubic cell keeps the index-space round scan" in flat, name
        assert "so it is not exhaustive: a better rational triple may exist" not in flat, name
        assert "angular deviation is always reported" in flat, name


# ===========================================================================
# K-9: SHA-256 of the input files (CIF, voxel label field) is part of the resolved config
# ===========================================================================
#
# resolved_config.yaml -> config_sha256 -> provenance_sha256 used to identify an input file by its PATH only:
# two different CIFs (or label fields) under one name gave the same digests.  ``crystal.cif.sha256`` /
# ``boundaries.voxel_import.sha256`` are derived fields (streamed digest of the file bytes) that land in the
# resolved config; a given value is compared with the disk.  ``config_sha256()`` itself is unchanged.

import hashlib  # noqa: E402

import yaml  # noqa: E402

from grainsmith.config.resolve import _config_yaml, config_sha256, dump_resolved  # noqa: E402

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cif_copy(tmp_path, src=TINI, name="a.cif", suffix=""):
    dst = tmp_path / name
    dst.write_bytes(Path(src).read_bytes() + suffix.encode())
    return dst


def _cif_raw(path, box=30.0, n=2, **over):
    raw = _raw(box=box, n=n, **over)
    raw["crystal"] = {"cif": {"file": str(path)}}
    raw["analysis"] = {"statistics": False, "csl": False}
    return raw


def _reload(cfg, base_dir=None):
    """The re-load path of a shipped resolved_config.yaml: dump the canonical YAML, parse it, resolve again."""
    return resolve_config(yaml.safe_load(_config_yaml(cfg)), base_dir=base_dir)


def test_k9_i_a_cif_run_carries_the_sha256_of_the_file_bytes(tmp_path):
    pytest.importorskip("ase")
    cif = _cif_copy(tmp_path)
    cfg = resolve_config(_cif_raw(cif))
    assert _HEX64.match(cfg.crystal.cif.sha256)
    assert cfg.crystal.cif.sha256 == hashlib.sha256(cif.read_bytes()).hexdigest()
    # it is in the text that config_sha256 hashes and that dump_resolved writes
    assert yaml.safe_load(_config_yaml(cfg))["crystal"]["cif"]["sha256"] == cfg.crystal.cif.sha256
    dump_resolved(cfg, tmp_path / "resolved_config.yaml", seed=4)
    assert f"sha256: {cfg.crystal.cif.sha256}" in (tmp_path / "resolved_config.yaml").read_text(encoding="utf-8")


def test_k9_i_a_voxel_import_carries_the_sha256_of_the_file_bytes(tmp_path):
    cfg = _import_cfg(tmp_path, tmp_path / "o", "auto")
    vi = cfg.boundaries.voxel_import
    assert _HEX64.match(vi.sha256) and vi.sha256 == _sha(vi.file)
    assert yaml.safe_load(_config_yaml(cfg))["boundaries"]["voxel_import"]["sha256"] == vi.sha256


def test_k9_ii_a_resolved_config_reloads_to_the_identical_digest(tmp_path):
    pytest.importorskip("ase")
    cfg = resolve_config(_cif_raw(_cif_copy(tmp_path)))
    again = _reload(cfg)
    assert config_sha256(again) == config_sha256(cfg) and _config_yaml(again) == _config_yaml(cfg)
    # ... and through the file dump_resolved writes (header lines are YAML comments)
    path = tmp_path / "resolved_config.yaml"
    dump_resolved(cfg, path, seed=4)
    from_file = resolve_config(yaml.safe_load(path.read_text(encoding="utf-8")))
    assert config_sha256(from_file) == config_sha256(cfg)
    vox = _import_cfg(tmp_path, tmp_path / "o", "auto")
    assert config_sha256(_reload(vox)) == config_sha256(vox)


def test_k9_ii_the_digest_given_in_upper_case_is_normalised_and_gives_the_same_config(tmp_path):
    pytest.importorskip("ase")
    cif = _cif_copy(tmp_path)
    ref = resolve_config(_cif_raw(cif))
    raw = _cif_raw(cif)
    raw["crystal"]["cif"]["sha256"] = _sha(cif).upper()
    up = resolve_config(raw)
    assert up.crystal.cif.sha256 == _sha(cif) and config_sha256(up) == config_sha256(ref)


@pytest.mark.parametrize("bad", ["abc", "g" * 64, "0" * 63, "0" * 65, " " + "0" * 63, ""])
def test_k9_a_malformed_sha256_is_a_schema_error(tmp_path, bad):
    pytest.importorskip("ase")
    raw = _cif_raw(_cif_copy(tmp_path))
    raw["crystal"]["cif"]["sha256"] = bad
    with pytest.raises(ConfigError, match=r"sha256"):
        resolve_config(raw)


def test_k9_iii_a_changed_cif_is_refused_when_the_old_resolved_config_is_reloaded(tmp_path):
    pytest.importorskip("ase")
    cif = _cif_copy(tmp_path)
    cfg = resolve_config(_cif_raw(cif))
    old = _config_yaml(cfg)
    data = bytearray(cif.read_bytes())
    data[-3] = ord("#") if data[-3] != ord("#") else ord("!")          # one byte (in the trailing text)
    cif.write_bytes(bytes(data))
    with pytest.raises(ConfigError) as ei:
        resolve_config(yaml.safe_load(old))
    msg = str(ei.value)
    assert "crystal.cif.sha256" in msg and str(cif) in msg
    assert cfg.crystal.cif.sha256 in msg and _sha(cif) in msg          # both digests


def test_k9_iii_a_changed_label_field_is_refused_when_the_old_resolved_config_is_reloaded(tmp_path):
    cfg = _import_cfg(tmp_path, tmp_path / "o", "auto")
    old = _config_yaml(cfg)
    labels = np.load(cfg.boundaries.voxel_import.file)
    labels[0, 0, 0] = 1 - labels[0, 0, 0]                                 # one voxel
    np.save(cfg.boundaries.voxel_import.file, labels)
    with pytest.raises(ConfigError) as ei:
        resolve_config(yaml.safe_load(old))
    msg = str(ei.value)
    assert "boundaries.voxel_import.sha256" in msg and cfg.boundaries.voxel_import.file in msg
    assert cfg.boundaries.voxel_import.sha256 in msg and _sha(cfg.boundaries.voxel_import.file) in msg


def test_k9_a_locked_digest_in_a_hand_written_config_is_checked(tmp_path):
    """The same field locks an input: a config that states the digest of the file it was written against."""
    pytest.importorskip("ase")
    cif = _cif_copy(tmp_path)
    raw = _cif_raw(cif)
    raw["crystal"]["cif"]["sha256"] = "0" * 64
    with pytest.raises(ConfigError, match=r"crystal\.cif\.sha256"):
        resolve_config(raw)
    raw["crystal"]["cif"]["sha256"] = _sha(cif)
    resolve_config(raw)


def test_k9_iv_two_different_cifs_at_the_same_path_give_different_config_digests(tmp_path):
    """The provenance gap: a trailing comment line changes the bytes, not the crystal."""
    pytest.importorskip("ase")
    cif = _cif_copy(tmp_path)
    a = resolve_config(_cif_raw(cif))
    cif.write_bytes(cif.read_bytes() + b"\n# an edited copy of the same structure\n")
    b = resolve_config(_cif_raw(cif))
    assert a.crystal.space_group == b.crystal.space_group and a.crystal.lattice == b.crystal.lattice
    assert config_sha256(a) != config_sha256(b)
    assert a.crystal.cif.sha256 != b.crystal.cif.sha256


def test_k9_iv_two_different_label_fields_at_the_same_path_give_different_config_digests(tmp_path):
    a = _import_cfg(tmp_path, tmp_path / "o", "auto")
    labels = np.load(a.boundaries.voxel_import.file)
    labels[5, 5, 5] = 1 - labels[5, 5, 5]
    np.save(a.boundaries.voxel_import.file, labels)
    raw = _raw(box=40.0, n=2, boundaries={"geometry": "voxel_import",
                                          "voxel_import": {"file": a.boundaries.voxel_import.file}},
               analysis={"statistics": False}, output={"directory": str(tmp_path / "o")})
    raw["grains"] = {}
    assert config_sha256(resolve_config(raw)) != config_sha256(a)


def test_k9_digest_is_streamed_in_blocks_and_never_reads_the_whole_file(tmp_path, monkeypatch):
    """A multi-GB DREAM.3D file must not be read into memory: every read() asks for at most 1 MiB."""
    pytest.importorskip("ase")
    cif = _cif_copy(tmp_path, suffix="\n" + "# padding line to make the file larger than one block\n" * 60000)
    assert cif.stat().st_size > (1 << 20)
    import builtins

    sizes: list[int] = []
    real_open = builtins.open

    class _Spy:
        def __init__(self, fh):
            self._fh = fh

        def read(self, n=-1):
            sizes.append(n)
            return self._fh.read(n)

        def __getattr__(self, name):
            return getattr(self._fh, name)

        def __enter__(self):
            self._fh.__enter__()
            return self

        def __exit__(self, *a):
            return self._fh.__exit__(*a)

    def spy_open(file, mode="r", *a, **k):
        fh = real_open(file, mode, *a, **k)
        return _Spy(fh) if str(file) == str(cif) and "b" in mode else fh

    from grainsmith.config import resolve as R

    monkeypatch.setattr(builtins, "open", spy_open)
    assert R._sha256_file(cif, "crystal.cif.sha256") == _sha(cif)       # the helper resolve calls for both inputs
    assert len(sizes) >= 4 and all(0 < n <= (1 << 20) for n in sizes), sizes
    sizes.clear()
    owner = resolve_config(_cif_raw(cif)).crystal.cif                  # and resolve itself goes through it
    assert owner.sha256 == _sha(cif)
    assert (1 << 20) in sizes                                          # (the CIF parser's own whole-file read is not ours)


def test_k9_v_verify_passes_offline_after_the_cif_has_moved_away(tmp_path):
    pytest.importorskip("ase")
    from grainsmith.verify import verify_outdir

    cif = _cif_copy(tmp_path)
    raw = _cif_raw(cif, box=30.0, n=2)
    raw["output"] = {"directory": str(tmp_path / "out")}
    res = run(resolve_config(raw))
    cif.rename(tmp_path / "moved_away.cif")
    assert not cif.exists()
    report = verify_outdir(res.outdir)
    assert report.exit_code == 0 and report.n_fail == 0
    assert all(c.status in ("OK", "SKIP") for c in report.checks), [(c.name, c.status) for c in report.checks]
    # the digest of the input is in the shipped resolved config, MANIFEST.txt does not list the input file
    shipped = (Path(res.outdir) / "resolved_config.yaml").read_text(encoding="utf-8")
    assert f"sha256: {_sha(tmp_path / 'moved_away.cif')}" in shipped
    assert "a.cif" not in (Path(res.outdir) / "MANIFEST.txt").read_text(encoding="utf-8")


def test_k9_vi_verify_passes_offline_after_the_label_field_has_moved_away(tmp_path):
    from grainsmith.verify import verify_outdir

    cfg = _import_cfg(tmp_path, tmp_path / "out", "auto")
    res = run(cfg)
    src = Path(cfg.boundaries.voxel_import.file)
    digest = _sha(src)
    src.rename(tmp_path / "moved_away.npy")
    report = verify_outdir(res.outdir)
    assert report.exit_code == 0 and report.n_fail == 0
    assert f"sha256: {digest}" in (Path(res.outdir) / "resolved_config.yaml").read_text(encoding="utf-8")
    assert "field.npy" not in (Path(res.outdir) / "MANIFEST.txt").read_text(encoding="utf-8")


def test_k9_vii_every_phase_gets_the_digest_of_its_own_cif(tmp_path):
    pytest.importorskip("ase")
    a = _cif_copy(tmp_path, TINI, "alpha.cif")
    b = _cif_copy(tmp_path, REPO / "examples" / "assets" / "Ti2Ni.cif", "beta.cif")
    raw = _raw(box=60.0, n=4)
    raw.pop("crystal")
    raw["phases"] = [{"name": "alpha", "fraction": 0.5, "crystal": {"cif": {"file": str(a)}}},
                     {"name": "beta", "fraction": 0.5, "crystal": {"cif": {"file": str(b)}}}]
    raw["analysis"] = {"statistics": False, "csl": False}
    cfg = resolve_config(raw)
    assert cfg.phases[0].crystal.cif.sha256 == _sha(a) and cfg.phases[1].crystal.cif.sha256 == _sha(b)
    assert cfg.phases[0].crystal.cif.sha256 != cfg.phases[1].crystal.cif.sha256
    assert config_sha256(_reload(cfg)) == config_sha256(cfg)
    # a changed phase file is named by its phase
    b.write_bytes(b.read_bytes() + b"\n# changed\n")
    with pytest.raises(ConfigError, match=r"phases\[beta\]\.crystal\.cif\.sha256"):
        _reload(cfg)


def test_k9_viii_configs_without_a_cif_or_an_import_keep_their_digest_and_yaml_bytes(tmp_path):
    from grainsmith.config.resolve import load_config

    # structural: no sha256 key appears for a manual crystal, and the cif / voxel_import blocks stay null
    text = _config_yaml(resolve_config(_raw()))
    assert "sha256" not in text and "cif: null" in text and "voxel_import: null" in text
    # pinned: config_sha256 of the golden config and of shipped examples, taken before K-9 on this tree
    pinned = {
        "tests/data/golden/golden_config.yaml": "a698d3cc7edd1a6ba9d20065e4f27bd56c354475917c786a35aa48611d2f402e",
        "examples/basics/b2_nial_flat.yaml": "26fefef154263f6754f9a346610b2301ca45e919052a105e0dc70960fbd42b7c",
        "examples/advanced/adv_al_equiaxed.yaml": "ad01611f2bd7cd723db57d51726c7a6ebf4a688e5060d82700d241ecd954dfc6",
        "examples/doping/al_mg_gb_substitutional.yaml": "0f73c54b0ee50b30a2e4e0124b88cd15422a8933f701f9347f9df04f1fb532f2",
        "examples/alloys_multiphase/ti_alpha_beta.yaml": "77324e0db8886ae33635f6c11ef84a5348fd9368ce1261459d75c17ebd2bdcdd",
    }
    for rel, digest in pinned.items():
        cfg = load_config(REPO / rel)
        assert config_sha256(cfg) == digest, rel
        assert "sha256:" not in _config_yaml(cfg), rel


def test_k9_viii_config_sha256_still_hashes_exactly_the_yaml_text():
    """The docstring contract grainsmith verify (C4/C5) relies on: nothing but ``_config_yaml`` is hashed."""
    cfg = resolve_config(_raw())
    assert config_sha256(cfg) == hashlib.sha256(_config_yaml(cfg).encode("utf-8")).hexdigest()


def test_k9_a_voxel_block_that_is_ignored_is_not_hashed(tmp_path):
    """geometry flat + a stray voxel_import block (Rule 17 warns and ignores it): the file need not exist."""
    cfg = resolve_config(_raw(boundaries={"geometry": "flat",
                                          "voxel_import": {"file": str(tmp_path / "does_not_exist.npy")}}))
    assert cfg.boundaries.voxel_import.sha256 is None


# ===========================================================================
# S5: docs follow-ups (gates.md summary of Rules 38a / 40a, schema text of analysis.voxel_grid)
# ===========================================================================

def test_s5_gates_md_summary_of_rules_38a_and_40a_names_m_min():
    text = (REPO / "docs" / "gates.md").read_text(encoding="utf-8")
    g1 = text.split("## G1")[1].split("## G2")[0]
    flat = re.sub(r"\s+", " ", g1)
    assert "38a every separation integer ≥ max(`s_min`, `m_min`)" in flat
    assert "40a period divides the image period, thickness a multiple of 3, both slabs ≥ max(`s_min`, `m_min`)" in flat
    # the html mirror is regenerated from it
    html = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", (REPO / "docs" / "html" / "gates.html").read_text(encoding="utf-8")))
    assert "38a every separation integer ≥ max(s_min, m_min)" in html


def test_s5_voxel_grid_description_says_it_is_ignored_for_voxel_import():
    from grainsmith.config.schema import AnalysisConfig

    desc = AnalysisConfig.model_fields["voxel_grid"].description
    assert "ignored" in desc.lower() and "voxel_import" in desc
    ref = (REPO / "docs" / "config_reference.md").read_text(encoding="utf-8")
    assert desc.replace("|", "\\|") in ref


# ---- S5: every abbreviation of METHODS.md is expanded at its FIRST occurrence, in every mode -------------------

# abbreviation -> (regex of the words that must stand directly before "(ABBR)" at its first occurrence)
_EXPANSIONS = {
    "CSL": r"coincidence-site[ -]lattice$",
    "FCC": r"face-centred cubic$",
    "RMS": r"root-mean-square$",
    "MD": r"molecular dynamics$",
    "GB": r"[Gg]rain[ -]boundary$",
    "CIF": r"Crystallographic Information File$",
    "ASE": r"Atomic Simulation Environment$",
    "LAGB": r"low-angle grain boundaries,?$",
    "BLAS": r"Basic Linear Algebra Subprograms$",
    "RSA": r"random sequential addition$",
    "ODF": r"orientation distribution function$",
    "TRD": r"twin-related domain$",
}
_ABBR_TOKEN = r"(?<![A-Za-z0-9_./<-])({})(?![A-Za-z0-9_])"


def _first_use_problems(text: str) -> list[str]:
    """Abbreviations whose first occurrence is not the '(ABBR)' of its expansion, and an undefined ℓ."""
    problems = []
    for abbr, words in _EXPANSIONS.items():
        m = re.search(_ABBR_TOKEN.format(abbr), text)
        if m is None:
            continue
        before = text[:m.start()]
        # "expansion (ABBR)" or, by apposition, "expansion, ABBR < 15°" (LAGB)
        defined = ((before.endswith("(") and re.search(words, before[:-1].rstrip()))
                   or (before.endswith(", ") and re.search(words, before[:-2].rstrip())))
        if not defined:
            problems.append(f"{abbr} first used unexpanded: ...{text[max(0, m.start() - 50):m.end() + 20]!r}")
    m = re.search("ℓ", text)
    if m is not None and not text[:m.start()].endswith("correlation length ") and not text[m.end():].startswith(" ="):
        problems.append(f"ℓ used before it is defined: ...{text[max(0, m.start() - 50):m.end() + 30]!r}")
    return problems


def _p1_atom_list(n=70):
    """An n-atom P1 cell given as a manual atom list (a glass given site by site, no CIF file)."""
    rng = np.random.default_rng(3)
    sites = [{"element": "Cu", "coords": [float(x) for x in rng.uniform(0.0, 1.0, 3)]} for _ in range(n)]
    return {"space_group": {"number": 1}, "lattice": {"a": 12.0, "b": 12.0, "c": 12.0, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
            "wyckoff_sites": sites, "phase_kind": "amorphous", "amorphous": {"d_ref": 2.4}}


def _manual_multiphase_raw():
    raw = _raw(box=50.0, n=4)
    raw.pop("crystal")
    raw["phases"] = [{"name": "cu", "fraction": 0.7, "crystal": copy.deepcopy(CU)},
                     {"name": "glass", "fraction": 0.3, "crystal": _p1_atom_list()}]
    raw["analysis"] = {"statistics": False, "csl": False}
    return raw


def _cif_multiphase_raw():
    raw = _manual_multiphase_raw()
    raw["phases"][0] = {"name": "tini", "fraction": 0.7, "crystal": {"cif": {"file": str(TINI)}}}
    return raw


def _perturbed_raw(spectrum, **extra):
    c = {"method": "perturbed_distance", "spectrum": spectrum, "amplitude": 1.0}
    c.update(extra)
    return _raw(box=50.0, n=6, boundaries={"geometry": "curved", "curved": c})


def _methods_pd(raw):
    """_methods with the two attributes a perturbed_distance tessellation exposes to the text."""
    from types import SimpleNamespace

    return _methods(raw, tess=SimpleNamespace(n_grains=6, reassigned_fraction=0.0))


_DOPED = {"dopants": [{"element": "Mg", "mode": "substitutional", "host": "Cu", "concentration": 0.02,
                       "gb_segregation": {"enabled": True, "shell_width": 4.0, "enrichment": 5.0}}]}

_METHODS_MODES = {
    "crystal polycrystal": lambda: _methods(_raw(analysis={"statistics": True, "csl": True})),
    "csl false + MDF": lambda: _methods(_raw(orientation={"scheme": "random_uniform", "mdf_target": {
        "type": "haar_random", "t0": 0.05}}, analysis={"statistics": True, "csl": False}),
        mdf_res=_mdf_result(0.99953, 1.0e-4)),
    "csl true + MDF": lambda: _methods(_raw(orientation={"scheme": "random_uniform", "mdf_target": {
        "type": "haar_random", "t0": 0.05}}, analysis={"statistics": False, "csl": True}),
        mdf_res=_mdf_result(0.99953, 1.0e-4)),
    "all amorphous": lambda: _methods(_glass_raw()),
    "mixed crystal + amorphous": lambda: _methods(_glass_raw(phases=True)),
    "manual multiphase, atom-list glass, no CIF": lambda: _methods(_manual_multiphase_raw()),
    "multiphase, CIF phase + atom-list glass": lambda: _methods(_cif_multiphase_raw()),
    "CIF polycrystal": lambda: _methods(_cif_raw(TINI, box=50.0, n=4)),
    "warp, fully periodic": lambda: _methods(_warp_raw()),
    "warp, free axis": lambda: _methods(_warp_raw(periodic=(True, True, False))),
    "perturbed_distance gaussian": lambda: _methods_pd(_perturbed_raw("gaussian", correlation_length=15.0)),
    "perturbed_distance self_affine": lambda: _methods_pd(_perturbed_raw(
        "self_affine", hurst=0.8, l_min=8.0, l_max=20.0)),
    "doping with GB segregation": lambda: _methods(_raw(doping=_DOPED)),
}


@pytest.mark.parametrize("mode", list(_METHODS_MODES))
def test_s5_every_abbreviation_is_expanded_at_its_first_use(mode):
    if "amorphous" in mode or "glass" in mode or "CIF" in mode:
        pytest.importorskip("ase")
    text = _METHODS_MODES[mode]()
    assert _first_use_problems(text) == []


def test_s5_the_modes_that_use_the_abbreviations_are_actually_covered():
    """Guard against a vacuous test: each abbreviation of the audit appears in at least one mode's text."""
    pytest.importorskip("ase")
    texts = [make() for make in _METHODS_MODES.values()]
    for abbr in ("CSL", "RMS", "MD", "GB", "CIF"):
        assert any(re.search(_ABBR_TOKEN.format(abbr), t) for t in texts), abbr
    assert any("ℓ" in t for t in texts)


def test_s5_the_first_use_checker_catches_the_audit_defects():
    """The checker itself: each of these texts reproduces one defect the audit named."""
    assert _first_use_problems("no orientation, misorientation or CSL is defined; the coincidence-site lattice (CSL)")
    assert _first_use_problems("a band of RMS amplitude 1 Å (root-mean-square (RMS) later)")
    assert _first_use_problems("exact vectors of the FCC lattice")
    assert _first_use_problems("at MD-typical grain sizes")
    assert _first_use_problems("GB segregation uses a model")
    assert _first_use_problems("the others were read as given (CIF file or atom list)")
    assert _first_use_problems("tapered over D = max(ℓ, 2·max‖u‖) at the free walls")
    assert not _first_use_problems("the coincidence-site lattice (CSL) and CSL again; correlation length ℓ = 15 Å")


def test_s5_the_phase_text_without_a_cif_does_not_mention_cif():
    text = _methods(_manual_multiphase_raw())
    assert "CIF" not in text
    assert "were read as given (atom list)" in text


def test_s5_twin_texts_expand_fcc_at_its_first_use(tmp_path):
    """H+ twins (METHODS fed a twin report) and a real commensurate run: FCC is introduced in the twin text."""
    from tests.twins_commensurate_common import raw as comm_raw

    hplus = _raw(box=80.0, n=6)
    hplus["twins"] = {"mode": "lamella", "f3_target": 0.3, "thickness": {"median_layers": 6, "sigma": 0.5}}
    text = _methods_twins(hplus, "lamella")
    assert "its own face-centred cubic (FCC) lattice" in text and "centrosymmetric FCC lattice" in text
    assert _first_use_problems(text) == []
    film = comm_raw(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=[6, 6, 6]))
    text = (Path(run(resolve_config(film)).outdir) / "METHODS.md").read_text(encoding="utf-8")
    assert "exact vectors of the face-centred cubic (FCC) lattice" in text and _first_use_problems(text) == []
