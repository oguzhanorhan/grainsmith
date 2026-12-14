"""WP-12: schema / CLI / IO hardening.

Every test here reproduces one finding of the third review round against the code as it stood and pins
the repair; the "pin" tests (named ``*_unchanged`` / ``*_byte_identical``) fix the behaviour that must NOT
move.  Sections follow the work-package items:

A  schema and rule gaps (non-finite floats, positive bounds, quaternion norm, masses, Rule 31 occupancy,
   Rule 36c, species labels, bool cell counts)
B  the CLI summary line and the voxel G3 tolerance
C  gate G10 read-back blind spots
D  input-file digest re-verified at read time (CIF, voxel label field)
E  odf_mtex atomic write and the file name in its comment
F  ``validate`` output for amorphous templates and the ``info`` help text
G  verify: ordering of the "... and N more" line; dashed manifest lines
H  rng docstring versus the amorphous rotation draw
I  --max-rss / --site / gnuplot single crystal
K  QA gates fail closed
L  SOURCE_DATE_EPOCH upper bound
M  G8 message with a negative weighted deletion count
N  internal labels in user-visible text
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from grainsmith.config.resolve import resolve_config
from grainsmith.errors import ConfigError

REPO = Path(__file__).resolve().parent.parent
TINI = REPO / "examples" / "assets" / "TiNi.cif"

CU = {
    "space_group": {"number": 225},
    "lattice": {"a": 3.615},
    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}],
}


def _raw(box=16.0, n=3, seed=4, **over):
    raw = {
        "meta": {"verbose": 0},
        "seed": {"mode": "fixed", "value": seed},
        "box": {"lengths": [box] * 3, "periodic": [True, True, True]},
        "grains": {"number": n},
        "crystal": copy.deepcopy(CU),
        "orientation": {"scheme": "random_uniform"},
        "analysis": {"statistics": False},
    }
    for key, sub in over.items():
        if isinstance(sub, dict) and isinstance(raw.get(key), dict):
            raw[key].update(sub)
        else:
            raw[key] = sub
    return raw


def _twin_raw(**over):
    """A valid stochastic-twins config (lamella mode, 120 A box, 10 grains)."""
    raw = _raw(box=120.0, n=10, **over)
    raw["twins"] = {"f3_target": 0.3}
    return raw


INF = float("inf")
NAN = float("nan")


# ===========================================================================
# A. schema and rule gaps
# ===========================================================================

def _set(raw, path, value):
    cur = raw
    for k in path[:-1]:
        cur = cur[k]
    cur[path[-1]] = value
    return raw


# (label, path into the raw config, value).  Every one of these resolved (G1 passed) before the repair; the
# resolved YAML then carried ``null`` for the infinite ones, which cannot be re-loaded.
_NONFINITE = [
    ("runtime.memory_limit_gb", ("runtime", "memory_limit_gb"), INF),
    ("box.vacuum", ("box", "vacuum"), INF),
    ("lattice.a", ("crystal", "lattice", "a"), INF),
    ("grains.min_seed_distance", ("grains", "min_seed_distance"), INF),
    ("grains.min_seed_distance nan", ("grains", "min_seed_distance"), NAN),
    ("output.lammps.masses", ("output", "lammps", "masses"), {"Cu": INF}),
    ("output.lammps.masses nan", ("output", "lammps", "masses"), {"Cu": NAN}),
    ("overlap cutoff", ("boundaries", "overlap_removal", "cutoff"), INF),
    ("overlap cutoff nan", ("boundaries", "overlap_removal", "cutoff"), NAN),
    ("wyckoff coords", ("crystal", "wyckoff_sites", 0, "coords"), [0.0, NAN, 0.0]),
    ("occupancy", ("crystal", "wyckoff_sites", 0, "element"), {"Cu": NAN, "Ni": NAN}),
    ("fixed quaternion nan", ("orientation",), {"scheme": "fixed", "fixed": {"quaternion": [1.0, NAN, 0.0, 0.0]}}),
    ("fixed axis_angle inf", ("orientation",),
     {"scheme": "fixed", "fixed": {"axis_angle": {"axis": [0, 0, 1], "angle_deg": INF}}}),
]


@pytest.mark.parametrize("label,path,value", _NONFINITE, ids=[c[0] for c in _NONFINITE])
def test_a_nonfinite_float_is_a_g1_error(label, path, value):
    raw = _raw()
    if path[0] == "runtime":
        raw["runtime"] = {}
    elif path == ("box", "vacuum"):
        raw["box"]["periodic"] = [True, True, False]      # so that a finite vacuum is itself legal
    elif path[:2] == ("output", "lammps"):
        raw["output"] = {"lammps": {}}
    elif path[:2] == ("boundaries", "overlap_removal"):
        raw["boundaries"] = {"overlap_removal": {}}
    _set(raw, path, value)
    with pytest.raises(ConfigError):
        resolve_config(raw)


def test_a_every_schema_model_forbids_nonfinite_floats():
    """Structural pin: no model of the schema accepts inf / nan in any float field (the legitimate infinite value does
    not exist anywhere in the schema; a new model must opt in explicitly)."""
    import grainsmith.config.schema as S
    from pydantic import BaseModel

    models = [m for m in vars(S).values()
              if isinstance(m, type) and issubclass(m, BaseModel) and m.__module__ == S.__name__]
    assert len(models) > 40
    loose = [m.__name__ for m in models if m.model_config.get("allow_inf_nan", True)]
    assert not loose, f"models that still accept inf/nan: {loose}"


def test_a_an_infinite_value_can_no_longer_reach_resolved_config_yaml_as_null():
    """The old failure mode: ``.inf`` resolved, serialised to ``null``, and the resolved file then failed to reload."""
    raw = _raw(runtime={"memory_limit_gb": INF})
    with pytest.raises(ConfigError, match="memory_limit_gb"):
        resolve_config(raw)


@pytest.mark.parametrize("bad", [0.0, -3.0])
def test_a_min_seed_distance_must_be_positive(bad):
    with pytest.raises(ConfigError, match="min_seed_distance"):
        resolve_config(_raw(grains={"number": 3, "min_seed_distance": bad}))


def test_a_min_seed_distance_auto_and_positive_numbers_unchanged():
    assert resolve_config(_raw(grains={"number": 3, "min_seed_distance": "auto"})).grains.min_seed_distance == "auto"
    assert resolve_config(_raw(grains={"number": 3, "min_seed_distance": 2.5})).grains.min_seed_distance == 2.5


@pytest.mark.parametrize("bad", [0, -4])
def test_a_voxel_grid_must_be_at_least_one(bad):
    with pytest.raises(ConfigError, match="voxel_grid"):
        resolve_config(_raw(analysis={"statistics": False, "voxel_grid": bad}))


def test_a_voxel_grid_auto_and_positive_integers_unchanged():
    assert resolve_config(_raw(analysis={"voxel_grid": "auto"})).analysis.voxel_grid == "auto"
    assert resolve_config(_raw(analysis={"voxel_grid": 1})).analysis.voxel_grid == 1
    assert resolve_config(_raw(analysis={"voxel_grid": 48})).analysis.voxel_grid == 48


@pytest.mark.parametrize("q", [[0.0, 0.0, 0.0, 0.0], [1e-15, 0.0, 0.0, 0.0]])
def test_a_a_zero_norm_fixed_quaternion_is_a_g1_error(q):
    raw = _raw(orientation={"scheme": "fixed", "fixed": {"quaternion": q}})
    with pytest.raises(ConfigError, match="quaternion"):
        resolve_config(raw)


def test_a_a_nonzero_fixed_quaternion_is_unchanged():
    for q in ([1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5], [1e-8, 0.0, 0.0, 0.0]):
        cfg = resolve_config(_raw(orientation={"scheme": "fixed", "fixed": {"quaternion": q}}))
        assert cfg.orientation.fixed.quaternion == q


@pytest.mark.parametrize("m", [0.0, -1.0])
def test_a_lammps_masses_must_be_positive(m):
    with pytest.raises(ConfigError, match="masses"):
        resolve_config(_raw(output={"lammps": {"masses": {"Cu": m}}}))


def test_a_positive_lammps_masses_unchanged():
    cfg = resolve_config(_raw(output={"lammps": {"masses": {"Cu": 63.5}}}))
    assert cfg.output.lammps.masses == {"Cu": 63.5}


def test_a_a_zero_mass_override_cannot_split_density_from_the_data_file():
    """YO-14: ``masses: {Cu: 0.0}`` used ``ATOMIC_MASSES`` for the density (pipeline ``or`` fallback) but wrote
    ``0.0`` to LAMMPS.  The writer now refuses a non-positive mass on its own as well."""
    from grainsmith.io.lammps import _resolve_masses

    with pytest.raises(ConfigError, match="mass"):
        _resolve_masses({"Cu": 1}, {"Cu": 0.0})
    with pytest.raises(ConfigError, match="mass"):
        _resolve_masses({"Cu": 1}, {"Cu": float("nan")})
    assert _resolve_masses({"Cu": 1}, {"Cu": 12.5}) == {"Cu": 12.5}


def test_a_rule31_refuses_a_mixed_occupancy_site_for_twins():
    raw = _twin_raw()
    raw["crystal"]["wyckoff_sites"][0]["element"] = {"Cu": 0.5, "Ni": 0.5}
    with pytest.raises(ConfigError, match="Rule 31"):
        resolve_config(raw)


def test_a_rule31_pure_element_and_single_key_occupancy_unchanged():
    resolve_config(_twin_raw())
    raw = _twin_raw()
    raw["crystal"]["wyckoff_sites"][0]["element"] = {"Cu": 1.0}
    resolve_config(raw)


def test_a_rule36c_refuses_capacity_eta_in_commensurate_mode():
    raw = _raw(n=1)
    raw["grains"] = {"number": 1}
    raw["box"] = {"periodic": [True, True, True]}
    raw["twins"] = {"mode": "commensurate",
                    "commensurate": {"kind": "single_crystal", "cells": [9, 9, 9],
                                     "families": [{"grain": 0, "variant": "111", "period_layers": 9,
                                                   "thickness_layers": 3, "offset_layers": 0}]},
                    "capacity_eta": 0.4}
    with pytest.raises(ConfigError, match="capacity_eta"):
        resolve_config(raw)
    # the default value is not "given": the same block without the key resolves
    del raw["twins"]["capacity_eta"]
    resolve_config(raw)


def test_a_species_label_longer_than_two_characters_is_refused_at_g1():
    """fill.py / doping.py keep species in a ``U2`` array: a three-character label would be cut to two."""
    raw = _raw()
    raw["crystal"]["wyckoff_sites"][0]["element"] = "Fe1"
    raw["output"] = {"lammps": {"masses": {"Fe1": 55.0}}}
    with pytest.raises(ConfigError, match="Fe1"):
        resolve_config(raw)
    raw = _raw()
    raw["crystal"]["wyckoff_sites"][0]["element"] = {"Cu": 0.5, "Nix": 0.5}
    with pytest.raises(ConfigError, match="Nix"):
        resolve_config(raw)


def test_a_two_character_labels_unchanged():
    for el in ("Cu", "C", "Ni"):
        raw = _raw()
        raw["crystal"]["wyckoff_sites"][0]["element"] = el
        raw["output"] = {"lammps": {"masses": {el: 12.0}}}
        resolve_config(raw)


def test_a_a_boolean_cell_count_is_refused():
    """``box.cells: [true, 2, 2]`` was silently read as [1, 2, 2]: the bool guard sat in an ``after`` validator,
    where the value is already an int."""
    raw = _raw()
    raw["grains"] = {"number": 1}
    raw["box"] = {"cells": [True, 2, 2]}
    raw["orientation"] = {"scheme": "fixed", "fixed": {"euler_bunge_deg": [0, 0, 0]}}
    with pytest.raises(ConfigError, match="box.cells"):
        resolve_config(raw)


# ===========================================================================
# N. internal labels in user-visible text
# ===========================================================================

_LABEL_RE = r"\(K-\d+\)|\bK-\d+\b|\bWP-?\d+|\(B\d+ fix\)|\(P\d\+\)|\breferee\b|\bR-\d+\b"


def test_n_no_process_label_in_any_schema_description():
    import re

    import grainsmith.config.schema as S
    from pydantic import BaseModel

    hits = []
    for name, m in vars(S).items():
        if isinstance(m, type) and issubclass(m, BaseModel) and m.__module__ == S.__name__:
            for fname, f in m.model_fields.items():
                for hit in re.findall(_LABEL_RE, f.description or ""):
                    hits.append((name, fname, hit))
    assert not hits, hits


def test_n_derived_sha256_descriptions_keep_their_meaning():
    from grainsmith.config.schema import CifConfig, VoxelImportConfig

    for m in (CifConfig, VoxelImportConfig):
        d = m.model_fields["sha256"].description
        assert d.startswith("DERIVED"), d
        assert "SHA-256 (64 hexadecimal characters) of the exact bytes of 'file'" in d
        assert "compared with the file on disk" in d


def test_n_the_min_area_warning_carries_no_internal_label(caplog):
    import logging
    import re

    raw = _twin_raw()
    raw["twins"]["sample"] = {"min_area_A2": 7.5}
    with caplog.at_level(logging.WARNING, logger="grainsmith.config.resolve"):
        resolve_config(raw)
    msgs = [r.getMessage() for r in caplog.records if "min_area_A2" in r.getMessage()]
    assert msgs, "the non-default min_area_A2 warning is no longer emitted"
    assert not re.search(_LABEL_RE, msgs[0]), msgs[0]
    assert "has no effect on gate decisions" in msgs[0]


def test_n_cli_help_carries_no_internal_label():
    import re

    from grainsmith.cli import _build_parser

    parser = _build_parser()
    texts = [parser.format_help()]
    for action in parser._subparsers._group_actions:          # noqa: SLF001 -- walking argparse's own tree
        for sub in action.choices.values():
            texts.append(sub.format_help())
    for t in texts:
        assert not re.search(_LABEL_RE, t), t


# ===========================================================================
# B. CLI summary line (warn gates) and the voxel G3 tolerance
# ===========================================================================

def _fake_run_with_gates(tmp_path, gate_results):
    import types

    from grainsmith.qa import QAGates

    gates = QAGates()
    for r in gate_results:
        gates.record(r)
    return types.SimpleNamespace(
        gates=gates, atoms=[0, 1, 2], tess=types.SimpleNamespace(n_grains=2), boundary_reports=[0],
        outdir=str(tmp_path), timings={"total": 1.0}, peak_rss_bytes=None)


def _write_cfg(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(_raw(box=12.0, n=2, output={"directory": str(tmp_path / "o")})),
                   encoding="utf-8")
    return str(cfg)


def _run_summary(tmp_path, monkeypatch, capsys, results):
    import grainsmith.pipeline as pipeline
    from grainsmith.cli import _cmd_generate

    monkeypatch.setattr(pipeline, "run", lambda *a, **k: _fake_run_with_gates(tmp_path, results))
    rc = _cmd_generate(argparse.Namespace(config=_write_cfg(tmp_path), jobs=1, max_rss=None))
    return rc, capsys.readouterr().out


def test_b_a_warn_gate_is_listed_in_the_generate_summary(tmp_path, monkeypatch, capsys):
    """YO-13: every warn-only gate returns ``passed=True`` with 'WARN: ...' in its message, so the summary read
    'OK: N/N QA gates passed' with nothing to show that a gate warned.  The status word stays pinned by
    tests/test_cli.py::test_generate_happy; the warning is listed."""
    from grainsmith.qa import GateResult, gate_g9_composition

    g9 = gate_g9_composition({"Cu": 80, "Ni": 20}, {"Cu": 0.5, "Ni": 0.5})
    assert g9.passed and g9.message.startswith("WARN")            # the contract this test relies on
    results = [GateResult("G1", True, 0, "ok"), g9, GateResult("G7", True, 0, "0 atom pair(s)")]
    rc, out = _run_summary(tmp_path, monkeypatch, capsys, results)
    assert rc == 0                                                 # a warning never fails the run
    assert "3/3 QA gates passed [warnings: G9]; outputs in " in out, out


def test_b_a_failed_and_warned_gates_are_both_listed(tmp_path, monkeypatch, capsys):
    from grainsmith.qa import GateResult, gate_g9_composition

    g9 = gate_g9_composition({"Cu": 80, "Ni": 20}, {"Cu": 0.5, "Ni": 0.5})
    results = [GateResult("G1", True, 0, "ok"), GateResult("G16", False, 0, "recorded failure"), g9]
    rc, out = _run_summary(tmp_path, monkeypatch, capsys, results)
    assert rc == 0 and out.startswith("WARN:")
    assert "2/3 QA gates passed [WARN gates: G16] [warnings: G9]; outputs in " in out, out


def test_b_a_warned_run_keeps_the_ok_status_word_and_lists_the_warning(tmp_path, monkeypatch, capsys):
    """A warn-only gate that warned does not change the status word: a warning never fails or downgrades a run
    (tests/test_cli.py::test_generate_happy pins 'OK:' for a fixture whose G8 warns), and the summary names the
    gate that warned."""
    from grainsmith.qa import GateResult, gate_g9_composition

    g9 = gate_g9_composition({"Cu": 80, "Ni": 20}, {"Cu": 0.5, "Ni": 0.5})
    _, out = _run_summary(tmp_path, monkeypatch, capsys,
                          [GateResult("G1", True, 0, "ok"), g9])
    assert out.startswith("OK:"), out
    assert "2/2 QA gates passed [warnings: G9]; outputs in " in out, out


def test_b_a_run_without_warnings_still_prints_ok_unchanged(tmp_path, monkeypatch, capsys):
    import grainsmith.pipeline as pipeline
    from grainsmith.cli import _cmd_generate
    from grainsmith.qa import GateResult, gate_g9_composition

    g9 = gate_g9_composition({"Cu": 50, "Ni": 50}, {"Cu": 0.5, "Ni": 0.5})
    assert g9.passed and not g9.message.startswith("WARN")
    results = [GateResult("G1", True, 0, "ok"), g9]
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: _fake_run_with_gates(tmp_path, results))
    rc = _cmd_generate(argparse.Namespace(config=_write_cfg(tmp_path), jobs=1, max_rss=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("OK: 3 atoms, 2 grains, 1 boundaries; 2/2 QA gates passed; outputs in ")
    assert "WARN" not in out


def test_b_a_message_that_merely_mentions_warn_is_not_a_warning(tmp_path, monkeypatch, capsys):
    """Only a message that STARTS with WARN is a warning (G22's 'measured ... -> WARN' text is informational)."""
    import grainsmith.pipeline as pipeline
    from grainsmith.cli import _cmd_generate
    from grainsmith.qa import GateResult

    results = [GateResult("G22", True, 0.1, "ok: the drift would WARN above 0.5")]
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: _fake_run_with_gates(tmp_path, results))
    _cmd_generate(argparse.Namespace(config=_write_cfg(tmp_path), jobs=1, max_rss=None))
    assert capsys.readouterr().out.startswith("OK:")


def test_b_g3_voxel_gate_refuses_a_missing_five_percent():
    """YO-13: the voxel volume sum is exact to rounding (every voxel has exactly one label), but the tolerance was
    one surface voxel layer = 18.75 % of the box at 32^3 -- a grid missing 5 % of its voxels passed."""
    from grainsmith.qa import gate_g3_voxel

    L = np.array([20.0, 20.0, 20.0])
    h = L / 32.0
    box = float(np.prod(L))
    assert 2.0 * float(h.max()) * (L[0] * L[1] + L[1] * L[2] + L[0] * L[2]) / box == pytest.approx(0.1875)
    short = gate_g3_voxel(np.array([0.95 * box]), L, h)
    assert not short.passed
    assert short.measured == pytest.approx(0.05)
    # the sum of the voxels is the box volume to rounding: unchanged pass, with the same measured value
    exact = gate_g3_voxel(np.array([box / 2, box / 2]), L, h)
    assert exact.passed and exact.measured < 1e-12
    wobble = gate_g3_voxel(np.array([box / 3, box / 3, box / 3 * (1 + 1e-14)]), L, h)
    assert wobble.passed


def test_b_g3_voxel_gate_message_states_the_tolerance_in_force():
    from grainsmith.constants import VOL_REL_TOL
    from grainsmith.qa import gate_g3_voxel

    L = np.array([20.0, 20.0, 20.0])
    r = gate_g3_voxel(np.array([8000.0]), L, L / 32.0)
    assert "voxel volume sum 8000 vs box 8000" in r.message
    assert f"{VOL_REL_TOL:g} of the box volume" in r.message
    assert "voxel layer" not in r.message


@pytest.mark.parametrize("geometry", ["curved"])
def test_b_g3_voxel_gate_still_passes_on_a_real_curved_run(tmp_path, geometry):
    from grainsmith.pipeline import run

    raw = _raw(box=24.0, n=3, output={"directory": str(tmp_path / "o"), "methods_snippet": False},
               boundaries={"geometry": "curved",
                           "curved": {"method": "warp", "amplitude": 0.4, "correlation_length": 8.0,
                                      "aspect_ratio_range": [1.0, 1.0]}})
    res = run(resolve_config(raw))
    g3 = [g for g in res.gates.results() if g.gate == "G3"]
    assert g3 and g3[0].passed and g3[0].measured < 1e-12


# ===========================================================================
# C. gate G10 read-back blind spots (YO-14)
# ===========================================================================

from grainsmith.atoms.fill import AtomBlock  # noqa: E402
from grainsmith.io.common import Provenance  # noqa: E402
from grainsmith.io.lammps import gate_g10_lammps, parse_lammps_header, write_lammps  # noqa: E402

_PROV = Provenance(version="test", timestamp_iso="2026-01-01T00:00:00Z", seed=1,
                   config_sha256="abcdef012345" + "0" * 52, provenance_sha256="fedcba987654" + "0" * 52)
_L = np.array([10.0, 10.0, 10.0])
_TRI = np.array([[10.0, 2.0, 1.0], [0.0, 9.0, 1.5], [0.0, 0.0, 8.0]])


def _block(n=12, species=("Fe", "Cu")):
    rng = np.random.default_rng(0)
    pos = rng.uniform(1.0, 9.0, size=(n, 3))
    sp = np.array([species[i % len(species)] for i in range(n)])
    return AtomBlock(pos=pos, species=sp, grain=np.array([i * 3 // n for i in range(n)]))


def _write(tmp_path, atoms=None, *, style="atomic", masses=None, cell=None, periodic=(True, True, True),
           vacuum=0.0, provenance=_PROV, name="t.data"):
    atoms = _block() if atoms is None else atoms
    p = tmp_path / name
    L = np.diag(cell) if cell is not None else _L
    write_lammps(p, atoms, L, list(periodic), style, provenance, vacuum=vacuum, masses=masses, cell_matrix=cell)
    return p, atoms, L


def _edit_atom_row(path, row, fn):
    """Apply *fn* to the columns of atom row *row* (0-based) and rewrite the file."""
    lines = path.read_text(encoding="utf-8").split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Atoms")) + 2
    cols = lines[start + row].split()
    lines[start + row] = " ".join(fn(cols))
    path.write_text("\n".join(lines), encoding="utf-8")


def _gate(path, atoms, L, mode, **kw):
    return gate_g10_lammps(path, atoms, L, kw.pop("periodic", [True] * 3), kw.pop("vacuum", 0.0),
                           kw.pop("style", "atomic"), mode=mode, **kw)


def test_c_triclinic_containment_flags_non_finite_coordinates():
    from grainsmith.io.lammps import _check_triclinic_containment

    pos = np.array([[1.0, 1.0, 1.0], [np.nan, 1.0, 1.0], [2.0, np.inf, 1.0]])
    problems = _check_triclinic_containment(pos, _TRI)
    assert problems and "non-finite" in problems[0] and "2 atom" in problems[0]
    # a clean block is unchanged
    assert _check_triclinic_containment(pos[:1], _TRI) == []


@pytest.mark.parametrize("mode", ["full", "sampled"])
@pytest.mark.parametrize("cell", [None, _TRI])
def test_c_g10_refuses_a_nan_coordinate(tmp_path, mode, cell):
    p, atoms, L = _write(tmp_path, cell=cell)
    assert _gate(p, atoms, L, mode, cell_matrix=cell).passed
    _edit_atom_row(p, 0, lambda c: c[:-1] + ["nan"])
    res = _gate(p, atoms, L, mode, cell_matrix=cell)
    assert not res.passed and "non-finite" in res.message


def test_c_g10_full_refuses_a_coordinate_outside_the_orthogonal_box(tmp_path):
    p, atoms, L = _write(tmp_path)
    _edit_atom_row(p, 5, lambda c: [c[0], c[1], "10.5"] + c[3:])
    res = _gate(p, atoms, L, "full")
    assert not res.passed and "outside" in res.message and "atom 6" in res.message


def test_c_g10_sampled_refuses_a_sampled_coordinate_outside_the_orthogonal_box(tmp_path):
    p, atoms, L = _write(tmp_path)
    _edit_atom_row(p, 2, lambda c: c[:2] + ["-0.5"] + c[3:])
    res = _gate(p, atoms, L, "sampled")
    assert not res.passed and "outside" in res.message


def test_c_g10_full_refuses_a_wrong_atom_type_in_the_middle_of_the_file(tmp_path):
    """Sampled mode compares the type of the sampled rows with the species; full mode compared nothing per row."""
    p, atoms, L = _write(tmp_path)
    assert _gate(p, atoms, L, "full").passed
    _edit_atom_row(p, 5, lambda c: [c[0], "2" if c[1] == "1" else "1"] + c[2:])
    res = _gate(p, atoms, L, "full")
    assert not res.passed and "type" in res.message and "atom 6" in res.message


def test_c_g10_refuses_masses_that_differ_from_the_writer(tmp_path):
    p, atoms, L = _write(tmp_path, masses={"Cu": 63.5})
    assert _gate(p, atoms, L, "full", masses={"Cu": 63.5}).passed
    assert _gate(p, atoms, L, "sampled", masses={"Cu": 63.5}).passed
    text = p.read_text(encoding="utf-8").replace("63.5  # Cu", "0.0  # Cu")
    p.write_text(text, encoding="utf-8")
    for mode in ("full", "sampled"):
        res = _gate(p, atoms, L, mode, masses={"Cu": 63.5})
        assert not res.passed and "mass" in res.message and "Cu" in res.message, mode


def test_c_g10_masses_without_overrides_are_the_table_masses(tmp_path):
    p, atoms, L = _write(tmp_path)
    for mode in ("full", "sampled"):
        assert _gate(p, atoms, L, mode).passed


def test_c_g10_off_mode_is_unchanged(tmp_path):
    p, atoms, L = _write(tmp_path)
    _edit_atom_row(p, 0, lambda c: c[:-1] + ["nan"])
    assert _gate(p, atoms, L, "off").passed                    # nothing is read back by definition


def test_c_a_zero_atom_molecular_file_passes_g10(tmp_path):
    """A molecular file with no atom row has no molecule-id column to find: that is not a defect."""
    empty = AtomBlock(pos=np.empty((0, 3)), species=np.array([], dtype=str), grain=np.array([], dtype=np.int64))
    p, atoms, L = _write(tmp_path, empty, style="molecular")
    for mode in ("full", "sampled"):
        res = _gate(p, atoms, L, mode, style="molecular")
        assert res.passed, (mode, res.message)


def test_c_a_multiline_title_cannot_break_the_header(tmp_path):
    prov = Provenance(version="test", timestamp_iso="2026-01-01T00:00:00Z", seed=1,
                      config_sha256="a" * 64, provenance_sha256="b" * 64, title="first line\nsecond line\r\nthird")
    p, atoms, L = _write(tmp_path, provenance=prov)
    head = p.read_text(encoding="utf-8").split("\n")
    assert head[0].startswith("# grainsmith test") and head[0].endswith("| first line second line third")
    assert head[1].startswith("# units metal")
    assert parse_lammps_header(p)["unrecognised"] == []
    assert _gate(p, atoms, L, "full").passed and _gate(p, atoms, L, "sampled").passed


def test_c_a_title_without_a_line_break_is_written_byte_identically(tmp_path):
    prov = Provenance(version="test", timestamp_iso="2026-01-01T00:00:00Z", seed=1,
                      config_sha256="a" * 64, provenance_sha256="b" * 64, title="plain title  with  spaces")
    p, _, _ = _write(tmp_path, provenance=prov)
    assert p.read_text(encoding="utf-8").split("\n")[0].endswith("| plain title  with  spaces")


@pytest.mark.parametrize("mode", ["full", "sampled"])
def test_c_g10_refuses_a_stray_header_line(tmp_path, mode):
    """What a line break in the title used to leave behind: a header line LAMMPS cannot read, which both
    parsers skipped silently."""
    p, atoms, L = _write(tmp_path)
    text = p.read_text(encoding="utf-8").replace("\n\n", "\nsecond line of a title\n\n", 1)
    p.write_text(text, encoding="utf-8")
    res = _gate(p, atoms, L, mode)
    assert not res.passed and "unrecognised header line" in res.message and "second line of a title" in res.message


def test_c_clean_files_keep_their_g10_messages(tmp_path):
    p, atoms, L = _write(tmp_path)
    assert _gate(p, atoms, L, "full").message == "re-parse round-trip OK (12 atoms, 2 types)"
    assert _gate(p, atoms, L, "sampled").message.startswith("sampled round-trip OK (12 atoms, 2 types; header + first/last 12 rows)")


@pytest.mark.parametrize("mode", ["full", "sampled"])
def test_c_a_pipeline_run_with_a_mass_override_passes_g10_and_writes_the_override(tmp_path, mode):
    """The pipeline hands the override to the gate: a run with ``output.lammps.masses`` must not trip G10's
    Masses comparison."""
    from grainsmith.pipeline import run

    raw = _raw(box=12.0, n=2, output={"directory": str(tmp_path / "o"), "methods_snippet": False,
                                      "lammps": {"masses": {"Cu": 60.25}, "g10_readback": mode}})
    res = run(resolve_config(raw))
    g10 = [g for g in res.gates.results() if g.gate == "G10"][0]
    assert g10.passed, g10.message
    assert "60.25  # Cu" in (res.outdir / "polycrystal.data").read_text(encoding="utf-8")


# ===========================================================================
# D. input-file digest re-verified from the bytes actually read (K-9 remainder)
# ===========================================================================

def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _stripes(n=20, period=8, width=4):
    i, j, _k = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    return ((i + 2 * j) % period < width).astype(np.int32)


def _import_cfg(tmp_path, name="field.npy", out="o"):
    path = tmp_path / name
    np.save(path, _stripes())
    raw = _raw(box=40.0, n=2, boundaries={"geometry": "voxel_import", "voxel_import": {"file": str(path)}},
               analysis={"statistics": False}, output={"directory": str(tmp_path / out), "methods_snippet": False})
    raw["grains"] = {}
    return resolve_config(raw)


def test_d_a_label_field_changed_after_resolve_is_refused_at_read_time(tmp_path):
    from grainsmith.pipeline import run

    cfg = _import_cfg(tmp_path)
    vi = cfg.boundaries.voxel_import
    pinned = vi.sha256
    other = _stripes()
    other[0, 0, 0] = 1 - other[0, 0, 0]                              # one voxel
    np.save(vi.file, other)
    with pytest.raises(ConfigError) as ei:
        run(cfg)
    msg = str(ei.value)
    assert "boundaries.voxel_import" in msg and vi.file in msg
    assert pinned in msg and _sha(vi.file) in msg                    # both digests
    assert "changed" in msg


def test_d_a_label_field_changed_while_it_is_being_read_is_refused(tmp_path, monkeypatch):
    import grainsmith.tessellation.voxel_import as VI
    from grainsmith.pipeline import run

    cfg = _import_cfg(tmp_path)
    vi = cfg.boundaries.voxel_import
    real = VI.load_label_field

    def read_then_change(*a, **k):
        out = real(*a, **k)
        other = _stripes()
        other[1, 1, 1] = 1 - other[1, 1, 1]
        np.save(vi.file, other)                                      # a writer replaces the file under the reader
        return out

    monkeypatch.setattr(VI, "load_label_field", read_then_change)
    with pytest.raises(ConfigError, match="changed"):
        run(cfg)


def test_d_an_unchanged_label_field_runs_and_verifies(tmp_path):
    from grainsmith.pipeline import run
    from grainsmith.verify import verify_outdir

    cfg = _import_cfg(tmp_path)
    res = run(cfg)
    assert verify_outdir(res.outdir).exit_code == 0
    assert (res.outdir / "resolved_config.yaml").read_text(encoding="utf-8").count(cfg.boundaries.voxel_import.sha256) == 1


def test_d_a_config_without_a_recorded_digest_is_not_blocked(tmp_path):
    """A RunConfig built by hand (never resolved) has no digest to compare with: the read proceeds."""
    from grainsmith.pipeline import run

    cfg = _import_cfg(tmp_path)
    cfg.boundaries.voxel_import.sha256 = None
    assert run(cfg).atoms is not None


def _cif_raw(path, box=30.0, n=2):
    raw = _raw(box=box, n=n)
    raw["crystal"] = {"cif": {"file": str(path)}}
    return raw


def test_d_a_cif_changed_between_the_digest_and_the_parse_is_refused(tmp_path, monkeypatch):
    pytest.importorskip("ase")
    import grainsmith.config.resolve as R

    cif = tmp_path / "a.cif"
    cif.write_bytes(TINI.read_bytes())
    real_pin = R._pin_input_digest

    def pin_then_change(owner, path, field):
        real_pin(owner, path, field)
        Path(path).write_bytes(Path(path).read_bytes() + b"\n# appended after the digest was taken\n")

    monkeypatch.setattr(R, "_pin_input_digest", pin_then_change)
    with pytest.raises(ConfigError) as ei:
        resolve_config(_cif_raw(cif))
    msg = str(ei.value)
    assert "changed" in msg and str(cif) in msg and "SHA-256" in msg


def test_d_read_cif_crystal_checks_the_bytes_it_parses(tmp_path):
    pytest.importorskip("ase")
    from grainsmith.crystal.cif import read_cif_crystal

    cif = tmp_path / "a.cif"
    cif.write_bytes(TINI.read_bytes())
    good = _sha(cif)
    spec = read_cif_crystal(str(cif), expected_sha256=good)
    assert spec.sg_number == read_cif_crystal(str(cif)).sg_number          # no digest: the old path
    with pytest.raises(ConfigError, match="changed") as ei:
        read_cif_crystal(str(cif), expected_sha256="0" * 64)
    assert good in str(ei.value) and "0" * 64 in str(ei.value)


@pytest.mark.parametrize("name", ["TiNi.cif", "Ti2Ni.cif", "TiNi3.cif", "TiO2_mp-390_conventional_standard.cif",
                                  "synthetic_P1_crystal_80.cif"])
def test_d_parsing_from_memory_gives_the_identical_spec(name):
    """Reading the bytes once and parsing them from memory must not change any value of the spec."""
    pytest.importorskip("ase")
    import dataclasses

    from grainsmith.crystal.cif import read_cif_crystal

    path = REPO / "examples" / "assets" / name
    a = read_cif_crystal(str(path))
    b = read_cif_crystal(str(path), expected_sha256=_sha(path))
    assert dataclasses.asdict(a) == dataclasses.asdict(b)


def test_d_resolved_cif_config_is_unchanged_by_the_read_time_check(tmp_path):
    """Byte identity of the resolved config (and so of config_sha256) for an unchanged CIF."""
    pytest.importorskip("ase")
    from grainsmith.config.resolve import config_sha256

    cif = tmp_path / "a.cif"
    cif.write_bytes(TINI.read_bytes())
    cfg = resolve_config(_cif_raw(cif))
    assert cfg.crystal.cif.sha256 == _sha(cif)
    assert len(config_sha256(cfg)) == 64


# ===========================================================================
# E. odf_mtex writer
# ===========================================================================

def _quats(n=3):
    rng = np.random.default_rng(3)
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def test_e_write_odf_mtex_is_atomic(tmp_path):
    """D-1: the file is written through ``atomic_writer``: a failure half way leaves the previous file whole and
    no ``.tmp`` behind (it used to truncate the destination at ``open``)."""
    from grainsmith.io.texture import write_odf_mtex

    path = tmp_path / "odf_mtex.txt"
    write_odf_mtex(path, _quats(3), np.array([0.2, 0.3, 0.5]), _PROV)
    before = path.read_bytes()
    # three weights but two quaternions: zip(strict=True) raises AFTER the header and two rows were written
    with pytest.raises(ValueError):
        write_odf_mtex(path, _quats(2), np.array([0.2, 0.3, 0.5]), _PROV)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_e_write_odf_mtex_failure_does_not_create_a_partial_file(tmp_path):
    from grainsmith.io.texture import write_odf_mtex

    path = tmp_path / "odf_mtex.txt"
    with pytest.raises(ValueError):
        write_odf_mtex(path, _quats(2), np.array([0.2, 0.3, 0.5]), _PROV)
    assert not path.exists() and not list(tmp_path.glob("*.tmp"))


def test_e_write_odf_mtex_keeps_its_bytes(tmp_path):
    """The atomic writer pins ``newline='\\n'`` and UTF-8, as the previous ``open`` did: same bytes."""
    from grainsmith.io.common import fmt
    from grainsmith.io.texture import write_odf_mtex
    from grainsmith.orientation.quaternion import quat_to_bunge

    q, w = _quats(3), np.array([2.0, 3.0, 5.0])
    path = tmp_path / "odf_mtex.txt"
    write_odf_mtex(path, q, w, _PROV)
    expected = [f"% {_PROV.line()}",
                "% per-grain Bunge Euler angles (degrees) + volume-fraction weights",
                "% MTEX import:",
                "%   ori = loadOrientation_generic('odf_mtex.txt', 'CS', cs, 'ColumnNames', "
                "{'phi1' 'Phi' 'phi2' 'weight'}, 'Bunge', 'degree');",
                "% phi1 Phi phi2 weight"]
    for qi, wi in zip(q, w / w.sum(), strict=True):
        a, b, c = quat_to_bunge(qi)
        expected.append(f"{fmt(a)} {fmt(b)} {fmt(c)} {fmt(wi)}")
    assert path.read_bytes() == ("\n".join(expected) + "\n").encode("utf-8")


@pytest.mark.parametrize("atom_counts", [None, np.array([10, 20, 30])])
def test_e_the_mtex_line_names_the_file_it_is_told(tmp_path, atom_counts):
    """YD-5: the one-liner loads the file name the caller gives (``import_name``); the default stays
    ``odf_mtex.txt`` (tests/test_odf_mdf.py writes the same data under two names and pins equal bytes)."""
    from grainsmith.io.texture import write_odf_mtex

    path = tmp_path / "odf_mtex_alpha.txt"
    write_odf_mtex(path, _quats(3), np.array([1.0, 1.0, 1.0]), _PROV, atom_counts=atom_counts,
                   import_name="odf_mtex_alpha.txt")
    text = path.read_text(encoding="utf-8")
    assert "loadOrientation_generic('odf_mtex_alpha.txt'," in text
    assert "'odf_mtex.txt'" not in text


def test_e_a_multiphase_run_names_each_per_phase_mtex_file_in_its_own_one_liner(tmp_path):
    """YD-5 end to end: ``odf_mtex_<phase>.txt`` used to tell MTEX to load ``odf_mtex.txt`` (a file a
    multiphase run does not write)."""
    from grainsmith.pipeline import run

    outdir = tmp_path / "out"
    cfg = resolve_config({
        "meta": {"title": "yd5", "verbose": 0},
        "seed": {"mode": "fixed", "value": 7},
        "box": {"lengths": [40.0, 40.0, 40.0]},
        "grains": {"number": 6},
        "phases": [
            {"name": "alpha", "fraction": 0.5,
             "crystal": {"space_group": {"number": 194}, "lattice": {"a": 2.951, "c": 4.684},
                         "wyckoff_sites": [{"element": "Ti", "coords": [1.0 / 3.0, 2.0 / 3.0, 0.25],
                                            "letter": "c"}]}},
            {"name": "beta", "fraction": 0.5,
             "crystal": {"space_group": {"number": 229}, "lattice": {"a": 3.32},
                         "wyckoff_sites": [{"element": "Ti", "coords": [0.0, 0.0, 0.0]}]}},
        ],
        "analysis": {"statistics": False},
        "output": {"directory": str(outdir)},
    })
    run(cfg)
    assert not (outdir / "odf_mtex.txt").exists()
    for name in ("alpha", "beta"):
        text = (outdir / f"odf_mtex_{name}.txt").read_text(encoding="utf-8")
        assert f"loadOrientation_generic('odf_mtex_{name}.txt'," in text
        assert "'odf_mtex.txt'" not in text


def test_e_the_default_file_name_gives_the_unchanged_comment(tmp_path):
    from grainsmith.io.texture import write_odf_mtex

    for counts in (None, np.array([1, 2, 3])):
        path = tmp_path / "odf_mtex.txt"
        write_odf_mtex(path, _quats(3), np.array([1.0, 1.0, 1.0]), _PROV, atom_counts=counts)
        assert "loadOrientation_generic('odf_mtex.txt', 'CS', cs, 'ColumnNames'," in path.read_text(encoding="utf-8")


# ===========================================================================
# F. `validate` output for amorphous templates
# ===========================================================================

GLASS = REPO / "tests" / "data" / "glass_Cu_P1_A3_640atoms.cif"


def _amorphous_cfg(tmp_path, phases=False):
    crystal = {"cif": {"file": str(GLASS)}, "phase_kind": "amorphous"}
    raw = {"seed": {"mode": "fixed", "value": 11}, "box": {"lengths": [40.0] * 3}, "grains": {"number": 20},
           "orientation": {"scheme": "random_uniform"}, "output": {"directory": str(tmp_path / "o")}}
    if phases:
        raw["phases"] = [{"name": "cu", "fraction": 0.7, "crystal": copy.deepcopy(CU)},
                         {"name": "glass", "fraction": 0.3, "crystal": crystal}]
    else:
        raw["crystal"] = crystal
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def test_f_validate_labels_an_amorphous_template(tmp_path, capsys):
    pytest.importorskip("ase")
    from grainsmith.cli import _cmd_validate

    rc = _cmd_validate(argparse.Namespace(config=_amorphous_cfg(tmp_path)))
    out = capsys.readouterr().out
    g2 = [ln for ln in out.splitlines() if ln.startswith("G2 OK")]
    assert rc == 0 and len(g2) == 1
    assert "amorphous" in g2[0] and "SG 1 P1" in g2[0] and "640 sites expanded" in g2[0]


def test_f_validate_labels_only_the_amorphous_phase_of_a_multiphase_config(tmp_path, capsys):
    pytest.importorskip("ase")
    from grainsmith.cli import _cmd_validate

    rc = _cmd_validate(argparse.Namespace(config=_amorphous_cfg(tmp_path, phases=True)))
    out = capsys.readouterr().out
    g2 = {ln.split("]")[0].split("[")[1]: ln for ln in out.splitlines() if ln.startswith("G2 OK [")}
    assert rc == 0 and set(g2) == {"cu", "glass"}
    assert "amorphous" in g2["glass"] and "amorphous" not in g2["cu"]
    assert g2["cu"] == "G2 OK [cu]: SG 225 Fm-3m | point group m-3m | hall 523 | 4 sites expanded."


def test_f_validate_of_a_crystalline_config_is_byte_identical(tmp_path, capsys):
    from grainsmith.cli import _cmd_validate

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(_raw(output={"directory": str(tmp_path / "o")})), encoding="utf-8")
    assert _cmd_validate(argparse.Namespace(config=str(cfg))) == 0
    assert capsys.readouterr().out == (
        "G1 OK: schema validation passed.\n"
        "G2 OK: SG 225 Fm-3m | point group m-3m | hall 523 | 4 sites expanded.\n"
        "OK\n")


# ===========================================================================
# G / J.  verify: ordering of the "... and N more" line; dashed manifest lines
# ===========================================================================

_ZERO = "0" * 64


def _fake_outdir(tmp_path, n_files: int, *, dashed: tuple = (), real_digest: bool = False):
    """A hand-written output directory: *n_files* data files listed in
    MANIFEST.txt (with a wrong digest unless *real_digest*), plus one dashed
    line per path in *dashed*."""
    import hashlib

    out = tmp_path / "fake_out"
    out.mkdir()
    lines = [
        "# grainsmith 1.1.1 | 2026-01-01T00:00:00Z | seed=1",
        f"# config_sha256 = {_ZERO}",
        f"# provenance_sha256 = {_ZERO}",
        "# provenance_payload_schema = 1",
        "# sha256  size_bytes  path (relative to this file)",
    ]
    for i in range(n_files):
        name = f"f{i:02d}.dat"
        body = f"payload {i}\n".encode()
        (out / name).write_bytes(body)
        digest = hashlib.sha256(body).hexdigest() if real_digest else _ZERO
        lines.append(f"{digest}  {len(body)}  {name}")
    for rel in dashed:
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("content\n", encoding="utf-8")
        lines.append(f"{'-' * 64}  -  {rel}")
    (out / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def test_g_more_line_is_rendered_after_the_listed_problems(tmp_path):
    from grainsmith.verify import render_report, verify_outdir

    out = _fake_outdir(tmp_path, 13)
    text = render_report(verify_outdir(out))
    rows = [ln.strip() for ln in text.splitlines()]
    i = rows.index("... and 3 more")
    listed = [ln for ln in rows if ln.startswith("f") and "sha256 mismatch" in ln]
    assert len(listed) == 10
    # the "more" line closes the list: it follows every listed problem
    assert rows.index(listed[-1]) < i


def test_g_details_keep_their_producer_order_in_the_report(tmp_path):
    from grainsmith.verify import CheckResult, VerifyReport, parse_manifest, render_report

    out = _fake_outdir(tmp_path, 1)
    chk = CheckResult("demo", "FAIL", "two details", ["z last-by-name", "a first-by-name"])
    rep = VerifyReport(outdir=out, manifest=parse_manifest(out / "MANIFEST.txt"),
                       checks=[chk], running_version="1.1.1")
    lines = render_report(rep).splitlines()
    assert lines.index(" " * 9 + "z last-by-name") < lines.index(" " * 9 + "a first-by-name")


def test_j_dashed_line_for_a_data_file_is_a_failure(tmp_path):
    from grainsmith.verify import verify_outdir

    out = _fake_outdir(tmp_path, 0, dashed=("run.log", "lammps.data"))
    rep = verify_outdir(out)
    fd = next(c for c in rep.checks if c.name == "file-digests")
    assert fd.status == "FAIL" and rep.exit_code == 1
    assert any("lammps.data" in d and "run.log" in d for d in fd.details)


def test_j_dashed_run_log_alone_is_still_skipped_cleanly(tmp_path):
    from grainsmith.verify import verify_outdir

    out = _fake_outdir(tmp_path, 2, dashed=("run.log",), real_digest=True)
    rep = verify_outdir(out)
    fd = next(c for c in rep.checks if c.name == "file-digests")
    assert fd.status == "OK"
    assert fd.summary == "2 verified, 1 without a recorded digest (run.log)"


def test_j_dashed_line_for_a_subdirectory_run_log_is_a_failure(tmp_path):
    # the writer only ever leaves the top-level run.log unhashed
    from grainsmith.verify import verify_outdir

    out = _fake_outdir(tmp_path, 0, dashed=("run.log", "sub/run.log"))
    fd = next(c for c in verify_outdir(out).checks if c.name == "file-digests")
    assert fd.status == "FAIL" and any("sub/run.log" in d for d in fd.details)


# ===========================================================================
# H.  rng.py documents the amorphous draws the pipeline actually makes
# ===========================================================================


class _StopAfterWindows(Exception):
    pass


def test_h_amorphous_rotation_is_drawn_even_when_random_rotation_is_off(tmp_path, monkeypatch):
    """Claim behind the rng.py docstring: the rotation draw is unconditional
    (the stream stays aligned); ``random_rotation: false`` only replaces the
    drawn rotation by the identity afterwards."""
    pytest.importorskip("ase")
    import grainsmith.atoms.amorphous as am
    from grainsmith.config.resolve import load_config
    from grainsmith.pipeline import run

    seen = {}
    real = am.sample_windows

    def spy(n, rng, rotate):
        seen["rotate"] = rotate
        real(n, rng, rotate)
        seen["state_after"] = rng.bit_generator.state["state"]["state"]
        raise _StopAfterWindows

    monkeypatch.setattr(am, "sample_windows", spy)
    states = {}
    base = yaml.safe_load(Path(_amorphous_cfg(tmp_path)).read_text(encoding="utf-8"))
    for flag in (True, False):
        raw = copy.deepcopy(base)
        raw["grains"] = {"number": 200}       # small enough for gate G34 to pass
        raw["crystal"]["amorphous"] = {"random_rotation": flag}
        cfg_path = tmp_path / f"cfg_{flag}.yaml"
        cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        seen.clear()
        with pytest.raises(_StopAfterWindows):
            run(load_config(str(cfg_path)))
        assert seen["rotate"] is True
        states[flag] = seen["state_after"]
    assert states[True] == states[False]


def test_h_rng_docstring_states_the_draw_order_and_that_rotation_is_unconditional():
    from grainsmith import rng

    doc = " ".join((rng.RNGBundle.__doc__ or "").split())
    assert "all translations first" in doc and "then all rotations" in doc
    assert "always drawn" in doc and "identity" in doc


# ===========================================================================
# I.  --max-rss / --site / gnuplot single crystal
# ===========================================================================


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf")])
def test_i_memory_monitor_rejects_a_non_positive_or_non_finite_ceiling(bad):
    from grainsmith.errors import ConfigError
    from grainsmith.memory import MemoryMonitor

    with pytest.raises(ConfigError, match="max_rss_gb"):
        MemoryMonitor(max_rss_gb=bad)


def test_i_memory_monitor_still_accepts_a_positive_ceiling_and_none():
    from grainsmith.memory import MemoryMonitor

    assert MemoryMonitor(max_rss_gb=1e-6).max_rss_bytes == pytest.approx(1e-6 * 1e9, rel=0.08)
    MemoryMonitor(max_rss_gb=None)


@pytest.mark.parametrize("bad", ["-1", "0", "nan", "inf", "-inf"])
def test_i_cli_rejects_a_bad_max_rss(bad, capsys):
    from grainsmith.cli import _build_parser

    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(["generate", "cfg.yaml", "--max-rss", bad])
    assert exc.value.code == 2
    assert "--max-rss" in capsys.readouterr().err


def test_i_cli_accepts_a_positive_max_rss():
    from grainsmith.cli import _build_parser

    ns = _build_parser().parse_args(["generate", "cfg.yaml", "--max-rss", "1.5"])
    assert ns.max_rss == 1.5
    assert _build_parser().parse_args(["generate", "cfg.yaml"]).max_rss is None


@pytest.mark.parametrize("site", ["nan,0,0", "0,inf,0", "0,0,-inf"])
def test_i_info_site_rejects_non_finite_coordinates(site, capsys):
    from grainsmith.cli import _cmd_info

    rc = _cmd_info(argparse.Namespace(sg=225, setting=None, site=site))
    cap = capsys.readouterr()
    assert rc == 1
    assert "Error parsing --site" in cap.err and "finite" in cap.err
    assert "nan" not in cap.out.split("Orbit")[-1]      # no junk orbit printed


def test_i_info_site_orbit_is_unchanged_for_a_finite_site(capsys):
    from grainsmith.cli import _cmd_info

    assert _cmd_info(argparse.Namespace(sg=225, setting=None, site="0.0,0.0,0.0")) == 0
    out = capsys.readouterr().out
    assert "Orbit of 0.0,0.0,0.0 (4 positions):" in out


def test_i_gnuplot_single_crystal_builds_no_voxel_grid(tmp_path, monkeypatch):
    import grainsmith.analysis.grains as grains_mod
    from grainsmith.io.gnuplot import write_gnuplot_bundle
    from grainsmith.tessellation.single import SingleCrystalTessellation

    L = np.array([30.0, 30.0, 30.0])
    tess = SingleCrystalTessellation(L, [True, True, True])
    ref = tmp_path / "ref"
    got = tmp_path / "got"
    write_gnuplot_bundle(ref, tess, L, [True, True, True], _PROV)      # unpatched baseline

    def boom(*a, **k):
        raise AssertionError("a single crystal has no grain boundary: no voxel grid is needed")

    monkeypatch.setattr(grains_mod, "get_voxel_grid", boom)
    write_gnuplot_bundle(got, tess, L, [True, True, True], _PROV)
    for name in sorted(p.name for p in ref.iterdir()):
        assert (got / name).read_bytes() == (ref / name).read_bytes(), name
    gb = (got / "gb_points.dat").read_text().splitlines()
    assert len(gb) == 2 and gb[1] == "# x y z grain_i grain_j"


# ===========================================================================
# K / M.  QA gates: open passes (B6) and the G8 message of a negative weight (B5)
# ===========================================================================

_NAN = float("nan")
_INF = float("inf")


def _qa_atoms(pos):
    return AtomBlock(pos=np.asarray(pos, dtype=np.float64),
                     species=np.array(["Cu"] * len(pos), dtype="U2"),
                     grain=np.zeros(len(pos), dtype=np.int32))


def _qa_dop(**over):
    r = {"element": "C", "nominal": 0.01, "achieved": 0.01,
         "enrichment_target": None, "enrichment_achieved": None}
    r.update(over)
    return r


@pytest.mark.parametrize("cutoff", [0.0, -1.0, -0.5])
def test_k_g7_refuses_a_non_positive_cutoff(cutoff):
    from grainsmith.qa import gate_g7_min_distance

    atoms = _qa_atoms([[1.0, 1.0, 1.0], [1.2, 1.0, 1.0], [10.0, 10.0, 10.0]])
    g = gate_g7_min_distance(atoms, cutoff, [True] * 3, np.full(3, 20.0))
    assert g.gate == "G7" and not g.passed
    assert "cutoff" in g.message and "positive" in g.message
    # fewer than two atoms: still refused
    assert not gate_g7_min_distance(_qa_atoms([[1.0, 1.0, 1.0]]), cutoff, [True] * 3,
                                    np.full(3, 20.0)).passed


def test_k_g7_finite_positive_cutoff_messages_are_unchanged():
    from grainsmith.qa import gate_g7_min_distance

    atoms = _qa_atoms([[1.0, 1.0, 1.0], [1.2, 1.0, 1.0], [10.0, 10.0, 10.0]])
    ok = gate_g7_min_distance(atoms, 0.1, [True] * 3, np.full(3, 20.0))
    assert ok.passed and ok.message == "0 atom pair(s) closer than cutoff=0.1 Å after overlap removal"
    bad = gate_g7_min_distance(atoms, 0.5, [True] * 3, np.full(3, 20.0))
    assert not bad.passed and bad.measured == 1


@pytest.mark.parametrize("counts", [(-5, 100), (5, -100), (-5, -100), (200, 100), (5, 0)])
def test_k_g16_inconsistent_counts_warn_instead_of_reading_ok(counts):
    from grainsmith.qa import gate_g16_curvature

    g = gate_g16_curvature(*counts)
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "inconsistent" in g.message and math.isnan(g.measured)


def test_k_g16_consistent_counts_are_byte_identical():
    from grainsmith.qa import gate_g16_curvature

    assert gate_g16_curvature(1, 100).message == "ok: degenerate curvature samples 1/100 (1.000%)"
    assert gate_g16_curvature(10, 100).message == "WARN: degenerate curvature samples 10/100 (10.000%)"
    assert gate_g16_curvature(0, 0).message == "ok: degenerate curvature samples 0/0 (0.000%)"


@pytest.mark.parametrize("e_t", [-10.0, -1e-9, np.float64(-3.0)])
def test_k_g17_negative_enrichment_target_warns_instead_of_dividing(e_t):
    from grainsmith.qa import gate_g17_doping_composition

    g = gate_g17_doping_composition([_qa_dop(enrichment_target=e_t, enrichment_achieved=10.0)])
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "relative deviation undefined: target enrichment is negative" in g.message


def test_k_g17_zero_and_positive_targets_keep_their_messages():
    from grainsmith.qa import gate_g17_doping_composition

    z = gate_g17_doping_composition([_qa_dop(enrichment_target=0.0, enrichment_achieved=5.0)])
    assert "relative deviation undefined: target enrichment is 0" in z.message
    ok = gate_g17_doping_composition([_qa_dop(achieved=0.0105, enrichment_target=10.0,
                                              enrichment_achieved=10.5)])
    assert ok.message == ("ok: dopant achieved/nominal fraction (and enrichment) — "
                          "C: 0.0105/0.0100, E=10.50/10.00")


def _selfjoin_report(**over):
    r = {"selfjoin_level": "OK", "selfjoin_area_share": 0.0, "selfjoin_n_trd": 0,
         "selfjoin_vol_share": 0.0, "selfjoin_eps0_aw": 0.0}
    r.update(over)
    return r


@pytest.mark.parametrize("key", ["selfjoin_area_share", "selfjoin_vol_share", "selfjoin_eps0_aw"])
@pytest.mark.parametrize("bad", [_NAN, _INF])
def test_k_g32_non_finite_diagnostic_never_prints_ok(key, bad):
    from grainsmith.qa import gate_g32_selfjoin

    g = gate_g32_selfjoin(_selfjoin_report(**{key: bad}))
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "non-finite" in g.message


def test_k_g32_finite_message_is_byte_identical():
    from grainsmith.qa import gate_g32_selfjoin

    g = gate_g32_selfjoin(_selfjoin_report())
    assert g.message == ("ok: self-join level OK: 0 TRD(s) touch their own periodic image (volume "
                         "share 0.000, area share 0.00e+00, area-weighted |eps0| 0.000 A)")


@pytest.mark.parametrize("max_fraction", [0.0, -1.0, _NAN, _INF])
def test_k_g34_refuses_an_invalid_threshold(max_fraction):
    from grainsmith.qa import gate_g34_glass_periodicity

    rows = [{"name": "p", "l_min": 20.0, "grain_ids": [1], "diameters": [10.0]}]
    g = gate_g34_glass_periodicity(rows, max_fraction)
    assert g.gate == "G34" and not g.passed and math.isnan(g.measured)
    assert "threshold" in g.message


def test_m_g8_negative_weighted_deletion_is_not_printed_as_a_deletion():
    from grainsmith.qa import gate_g8_atom_count

    g = gate_g8_atom_count(985, 2, 1.0, 1000.0, n_deleted_eff=-0.375)
    assert "less -" not in g.message and "-0.375" not in g.message
    assert "plus 0.375" in g.message and "2 deleted atoms" in g.message
    # the pass/fail decision and the measured value are unchanged: N_est = rho*V + 0.375
    assert g.passed and g.measured == pytest.approx(abs(985 - 1000.375) / 1000.375)


def test_m_g8_positive_weighted_deletion_message_is_byte_identical():
    from grainsmith.qa import gate_g8_atom_count

    assert "N_est = rho*V less 15 wall-weighted deletions of 20 deleted atoms" in gate_g8_atom_count(
        985, 20, 1.0, 1000.0, n_deleted_eff=15.0).message


# ===========================================================================
# L.  SOURCE_DATE_EPOCH upper bound
# ===========================================================================

_MAX_EPOCH = 253402300799        # 9999-12-31T23:59:59Z, the last second datetime can format


@pytest.mark.parametrize("value", [str(_MAX_EPOCH + 1), "99999999999999", str(10**18), str(10**40)])
def test_l_source_date_epoch_beyond_year_9999_is_a_config_error(monkeypatch, value):
    from grainsmith.errors import ConfigError
    from grainsmith.provenance import run_timestamp_iso, source_date_epoch

    monkeypatch.setenv("SOURCE_DATE_EPOCH", value)
    with pytest.raises(ConfigError, match="SOURCE_DATE_EPOCH"):
        source_date_epoch()
    with pytest.raises(ConfigError, match="SOURCE_DATE_EPOCH"):
        run_timestamp_iso()


def test_l_source_date_epoch_limits_still_work(monkeypatch):
    from grainsmith.provenance import run_timestamp_iso, source_date_epoch

    monkeypatch.setenv("SOURCE_DATE_EPOCH", str(_MAX_EPOCH))
    assert source_date_epoch() == _MAX_EPOCH
    assert run_timestamp_iso() == "9999-12-31T23:59:59Z"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    assert run_timestamp_iso() == "1970-01-01T00:00:00Z"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    assert run_timestamp_iso() == "2023-11-14T22:13:20Z"


# ===========================================================================
# O.  Twin feasibility floors: s_min where the engine applies it (O-7 remainder, main session)
# ===========================================================================
#
# The engine applies two floors (tessellation/twins/engine.py): every piece is >= m_min layers thick
# along a cut normal, and a piece bounded by two PARALLEL coherent planes (the twin slab of a lamella)
# has a mirror-layer separation >= s_min.  A lamella is matrix | twin | matrix, a bsp operation
# matrix | twin.  In a commensurate family the twin slab h is a multiple of 3 (thickness_options).

def _period_brute(P_image, s_min, m_min):
    from grainsmith.tessellation.twins.commensurate.families import thickness_options

    return [q for q in range(1, P_image + 1)
            if P_image % q == 0 and thickness_options(q, s_min, m_min)]


@pytest.mark.parametrize("s_min,m_min", [(3, 3), (4, 3), (3, 4), (5, 5), (6, 3), (7, 8), (9, 9), (10, 4)])
def test_o_every_admissible_period_has_an_admissible_lamella_thickness(s_min, m_min):
    """period_options used to admit P >= 2 max(s_min, m_min) although the twin slab must be a multiple
    of 3: s_min = 4 admitted P = 8, 9, whose thickness_options are empty (a wasted random draw, and an
    explicit family that passed the period check only to fail the thickness check)."""
    from grainsmith.tessellation.twins.commensurate.families import period_options

    for P_image in range(1, 121):
        assert period_options(P_image, s_min, m_min) == _period_brute(P_image, s_min, m_min), P_image


def test_o_period_options_unchanged_for_the_default_floors():
    """s_min = m_min = 3 (every shipped example): the list, and hence every rng.choice, is unchanged."""
    from grainsmith.tessellation.twins.commensurate.families import period_options

    for P_image in range(1, 121):
        assert period_options(P_image, 3, 3) == [q for q in range(6, P_image + 1) if P_image % q == 0]
    assert period_options(None, 4, 3) == []
    assert period_options(0, 4, 3) == [0]


def _twin_floor_raw(*, mode="lamella", s_min=3, m_min=3, box=40.0, n=10, f3=0.3):
    raw = _raw(box=box, n=n)
    raw["twins"] = {"f3_target": f3, "mode": mode, "s_min": s_min, "m_min": m_min}
    return raw


def test_o_rule_34a_lamella_floor_counts_s_min_for_the_twin_slab():
    """Lamella: matrix (>= m_min) | twin (>= max(s_min, m_min)) | matrix (>= m_min).  A 40 A box with
    10 grains (d_eq ~ 23 A) hosts 3 x 3 layers (18.8 A) but not 3 + 9 + 3 layers (31.3 A)."""
    resolve_config(_twin_floor_raw(s_min=3))                      # pin: the default floors fit
    with pytest.raises(ConfigError, match=r"Rule 34a.*s_min=9"):
        resolve_config(_twin_floor_raw(s_min=9))


def test_o_rule_34a_bsp_floor_is_two_m_min_pieces():
    """bsp: matrix | twin, no parallel pair in one operation: s_min does not enter the floor."""
    resolve_config(_twin_floor_raw(mode="bsp", s_min=9))


def test_o_rule_34a_message_unchanged_for_the_default_floors():
    """A box too small for 3 x m_min layers keeps the old message word for word."""
    with pytest.raises(ConfigError) as exc:
        resolve_config(_twin_floor_raw(box=14.0, n=10))
    msg = str(exc.value)
    assert "Rule 34a" in msg and "(3 pieces x m_min=3 layers x d111=2.087 A)" in msg, msg


def _rule35c_warned(caplog, **kw):
    import logging

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="grainsmith.config.resolve"):
        resolve_config(_twin_floor_raw(box=120.0, n=10, f3=0.5, **kw))
    return any("Rule 35c" in r.getMessage() for r in caplog.records)


def test_o_rule_35c_capacity_uses_the_thinnest_admissible_lamella(caplog):
    """f3_max ~ 1/(1 + S_V lambda_min / eta) with lambda_min the thinnest twin slab the engine can
    make: max(s_min, m_min) layers in lamella mode (0.622 at 3 layers, 0.354 at 9 layers here)."""
    assert not _rule35c_warned(caplog, s_min=3)                   # pin: f3 0.5 < f3_max 0.622
    assert _rule35c_warned(caplog, s_min=9)                       # f3 0.5 > f3_max 0.354
