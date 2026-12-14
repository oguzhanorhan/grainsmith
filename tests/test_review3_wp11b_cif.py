"""Primitive-cell CIFs: a clear, early, actionable rejection.

``crystal.cif`` builds the crystal from spglib's CONVENTIONAL standard cell
(grainsmith orientations refer to the crystal frame of that cell), so a CIF
that lists a PRIMITIVE cell (a Materials Project FCC Cu / BCC Fe export, a
rhombohedral 60 deg / 109.47 deg cell, a one-atom P1 file, ...) is refused.
The refusal used to read like a tolerance problem ("inspect the CIF and
adjust crystal.cif.symprec if this is a tolerance artifact" -- no tolerance
changes the atom count of a primitive cell), was a ``CrystalError`` that the
CLI does not catch around the configuration load (a traceback), and gave no
hint what to supply instead.  It is now a ``ConfigError`` (still a
``CrystalError`` for existing callers) that names the problem and the
remedy.
"""
from __future__ import annotations

import argparse

import pytest

pytest.importorskip("ase")
spglib = pytest.importorskip("spglib")

import ase.io  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.build import bulk  # noqa: E402
from ase.spacegroup import crystal  # noqa: E402

from grainsmith.config.resolve import resolve_config  # noqa: E402
from grainsmith.crystal.cif import read_cif_crystal  # noqa: E402
from grainsmith.errors import ConfigError, CrystalError  # noqa: E402

_MP_STYLE_PRIMITIVE_CU = """data_Cu
_symmetry_space_group_name_H-M   '{hm}'
_cell_length_a   2.55600000
_cell_length_b   2.55600000
_cell_length_c   2.55600000
_cell_angle_alpha   60.00000000
_cell_angle_beta   60.00000000
_cell_angle_gamma   60.00000000
_symmetry_Int_Tables_number   {sg}
_chemical_formula_structural   Cu
_cell_volume   11.82
_cell_formula_units_Z   1
loop_
 _symmetry_equiv_pos_site_id
 _symmetry_equiv_pos_as_xyz
  1  'x, y, z'
loop_
 _atom_site_type_symbol
 _atom_site_label
 _atom_site_symmetry_multiplicity
 _atom_site_fract_x
 _atom_site_fract_y
 _atom_site_fract_z
 _atom_site_occupancy
  Cu  Cu0  1  0.00000000  0.00000000  0.00000000  1
"""


def _primitive_of(atoms: Atoms) -> Atoms:
    lat, pos, num = spglib.find_primitive(
        (atoms.cell[:].tolist(), atoms.get_scaled_positions(wrap=True).tolist(),
         atoms.get_atomic_numbers().tolist()), symprec=1e-5)
    return Atoms(numbers=num, cell=lat, scaled_positions=pos, pbc=True)


def _anatase() -> Atoms:
    return crystal(["Ti", "O"], [(0, 0, 0), (0, 0, 0.2081)], spacegroup=141,
                   cellpar=[3.785, 3.785, 9.514, 90, 90, 90], setting=1)


# (label, structure of the primitive cell, atoms in the primitive cell,
#  conventional / primitive multiplicity of the centering)
_PRIMITIVE_CASES = [
    ("fcc_cu_1atom_60deg", lambda: bulk("Cu", "fcc", a=3.615), 1, 4),
    ("bcc_fe_1atom_109deg", lambda: bulk("Fe", "bcc", a=2.866), 1, 2),
    ("diamond_si_2atoms", lambda: bulk("Si", "diamond", a=5.431), 2, 4),
    ("anatase_i_centered", lambda: _primitive_of(_anatase()), 6, 2),
]


@pytest.mark.parametrize("label,build,n_prim,mult", _PRIMITIVE_CASES,
                         ids=[c[0] for c in _PRIMITIVE_CASES])
def test_primitive_cell_cif_is_refused_with_the_conventional_cell_remedy(
        tmp_path, label, build, n_prim, mult):
    path = tmp_path / f"{label}.cif"
    ase.io.write(str(path), build())
    with pytest.raises(ConfigError) as exc_info:
        read_cif_crystal(str(path))
    msg = str(exc_info.value)
    assert "PRIMITIVE" in msg
    assert "conventional standard cell" in msg
    # the numbers that identify the problem: the file's atom count and the
    # conventional cell's, i.e. the centering multiplicity
    assert f"{n_prim} atom" in msg
    assert f"{mult * n_prim} atoms" in msg
    assert f"{mult}x" in msg
    # no tolerance hint: the symprec cannot change the atom count of a
    # primitive cell
    assert "adjust crystal.cif.symprec" not in msg
    assert "symprec cannot fix this" in msg
    # existing callers that catch the crystal-build family keep working
    assert isinstance(exc_info.value, CrystalError)


@pytest.mark.parametrize("hm,sg", [("P 1", 1), ("Fm-3m", 225)],
                         ids=["p1_header", "fm3m_header"])
def test_materials_project_style_primitive_fcc_cu(tmp_path, hm, sg):
    """One-atom 60 deg FCC Cu as the Materials Project writes it, with the
    space group declared as P 1 or with the full-symmetry header: the header
    never rescues a primitive cell."""
    path = tmp_path / "cu_mp.cif"
    path.write_text(_MP_STYLE_PRIMITIVE_CU.format(hm=hm, sg=sg), encoding="utf-8")
    with pytest.raises(ConfigError, match="conventional standard cell"):
        read_cif_crystal(str(path))


def test_rhombohedral_primitive_cell_keeps_its_specific_message(tmp_path):
    """R-centered groups in primitive rhombohedral axes keep their own text
    (and, for the existing contract, are a ``CrystalError`` too)."""
    hex_atoms = crystal(
        "Fe", basis=[[0.213, 0.087, 0.311]], spacegroup=160, setting=1,
        cellpar=[6.0, 6.0, 15.0, 90.0, 90.0, 120.0])
    path = tmp_path / "rhomb_prim.cif"
    ase.io.write(str(path), _primitive_of(hex_atoms))
    with pytest.raises(ConfigError) as exc_info:
        read_cif_crystal(str(path))
    msg = str(exc_info.value)
    assert "R-centered" in msg and "symprec cannot fix this" in msg
    assert isinstance(exc_info.value, CrystalError)


@pytest.mark.parametrize("name,build", [
    ("cu", lambda: bulk("Cu", "fcc", a=3.615, cubic=True)),
    ("fe", lambda: bulk("Fe", "bcc", a=2.866, cubic=True)),
    ("si", lambda: bulk("Si", "diamond", a=5.431, cubic=True)),
    ("anatase", _anatase),
])
def test_conventional_cell_cif_still_reads(tmp_path, name, build):
    path = tmp_path / f"{name}_conventional.cif"
    ase.io.write(str(path), build())
    spec = read_cif_crystal(str(path))
    assert spec.n_atoms_conventional == len(build())


# ---------------------------------------------------------------------------
# the path a user takes: validate / generate
# ---------------------------------------------------------------------------


def _config_text(cif_path, out_dir):
    return (
        "seed: {mode: fixed, value: 1}\n"
        "box: {lengths: [40.0, 40.0, 40.0], periodic: [true, true, true]}\n"
        "grains: {number: 4}\n"
        f"crystal:\n  cif: {{file: {cif_path}}}\n"
        f"output: {{directory: {out_dir}}}\n")


def test_resolve_config_reports_a_primitive_cif_as_a_config_error(tmp_path):
    cif = tmp_path / "cu_prim.cif"
    ase.io.write(str(cif), bulk("Cu", "fcc", a=3.615))
    raw = {
        "seed": {"mode": "fixed", "value": 1},
        "box": {"lengths": [40.0, 40.0, 40.0], "periodic": [True, True, True]},
        "grains": {"number": 4},
        "crystal": {"cif": {"file": str(cif)}},
    }
    with pytest.raises(ConfigError, match="conventional standard cell"):
        resolve_config(raw)


@pytest.mark.parametrize("command", ["validate", "generate"])
def test_cli_prints_a_one_line_diagnostic_not_a_traceback(
        tmp_path, capsys, command):
    from grainsmith import cli

    cif = tmp_path / "cu_prim.cif"
    ase.io.write(str(cif), bulk("Cu", "fcc", a=3.615))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(_config_text(cif, tmp_path / "out"), encoding="utf-8")
    if command == "validate":
        code = cli._cmd_validate(argparse.Namespace(config=str(cfg)))
        prefix = "G1 FAIL:"
    else:
        code = cli._cmd_generate(argparse.Namespace(
            config=str(cfg), jobs=1, max_rss=None))
        prefix = "Configuration error:"
    err = capsys.readouterr().err
    assert code == 1
    assert prefix in err and "conventional standard cell" in err
