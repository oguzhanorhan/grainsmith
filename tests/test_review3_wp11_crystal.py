"""Crystal construction, CIF loading and gate G2 (review findings O5, O6, O7,
YO-6, YD-2, YD-4).

Contracts pinned here:

* O5   gate G2 runs at the user's ``crystal.cif.symprec`` (loader and pipeline,
       every phase of a multiphase run); the manual path keeps VERIFY_SYMPREC.
* O6   an unknown ``space_group.setting`` is a ConfigError that lists the valid
       strings (no silent fall-back to the default setting); ONE rule for
       "H"/"R" shared by ``hall_from_international``, ``family_from_sg`` and the
       pipeline; "R" is refused for a group that has no rhombohedral setting.
* YO-6 the monoclinic unique axis (a/b/c) selects the free cell angle; the
       orthogonality of ``A R A^-1`` is actually checked; ``verify_wyckoff_letters``
       compares spglib's letters case-sensitively (SG 47 has the 27th
       position ``A`` = alpha).
* O7   ``verify_spacegroup`` types atoms by SITE COMPOSITION, and the dominant
       species of an occupancy site is chosen deterministically.
* YD-4 ``cell_matrix`` refuses impossible cells; ``quat_to_bunge`` never
       returns 360.0.

Every "byte-identical for valid input" claim is pinned against an inline copy
of the previous logic or against spglib's own database.
"""
from __future__ import annotations

import argparse

import numpy as np
import pytest
import spglib
import yaml

from grainsmith.config.schema import (
    CifConfig,
    CrystalConfig,
    LatticeConfig,
    SpaceGroupConfig,
    WyckoffSiteConfig,
)
from grainsmith.crystal.cell import cell_matrix, family_from_sg, validate_cellpar
from grainsmith.crystal.pointgroup import (
    _dedupe_quats,
    _matrix_to_quat,
    proper_rotation_quaternions,
)
from grainsmith.crystal.spacegroup import (
    WyckoffSite,
    expand_wyckoff,
    hall_from_international,
    symmetry_ops,
)
from grainsmith.crystal.verify import verify_spacegroup, verify_wyckoff_letters
from grainsmith.errors import ConfigError, CrystalError
from grainsmith.pipeline import _build_crystal

# The seven R-centred trigonal groups: the only ones with an "R" setting.
R_GROUPS = (146, 148, 155, 160, 161, 166, 167)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _spglib_settings():
    """{(number, choice-or-None): first Hall number}, read straight from spglib."""
    ref: dict[tuple[int, str | None], int] = {}
    for hall in range(1, 531):
        info = spglib.get_spacegroup_type(hall)
        ref.setdefault((info.number, None), hall)
        if info.choice:
            ref.setdefault((info.number, info.choice), hall)
    return ref


SPGLIB_REF = _spglib_settings()


def _site(element, coords, letter=None):
    return WyckoffSiteConfig(element=element, coords=list(coords), letter=letter)


def _manual(number, setting, lattice, sites, cif=None):
    """A resolved-looking CrystalConfig built by hand (no file is read)."""
    return CrystalConfig(
        space_group=SpaceGroupConfig(number=number, setting=setting),
        lattice=LatticeConfig(**lattice),
        wyckoff_sites=sites,
        cif=cif,
    )


def _write_batio3_cif(path, dz_angstrom=3e-6, a=4.0):
    """Near-cubic BaTiO3 with Ti displaced along c by ``dz_angstrom``: P4mm
    (SG 99) at symprec <= ~1e-6, the Pm-3m aristotype at the default 1e-4."""
    dz = dz_angstrom / a
    path.write_text(
        "data_batio3\n"
        "_symmetry_space_group_name_H-M 'P 1'\n"
        "_symmetry_Int_Tables_number 1\n"
        f"_cell_length_a {a:.10f}\n_cell_length_b {a:.10f}\n_cell_length_c {a:.10f}\n"
        "_cell_angle_alpha 90.0\n_cell_angle_beta 90.0\n_cell_angle_gamma 90.0\n"
        "loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n"
        "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
        "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
        "Ba1 Ba 0.0 0.0 0.0\n"
        f"Ti1 Ti 0.5 0.5 {0.5 + dz:.12f}\n"
        "O1 O 0.5 0.5 0.0\nO2 O 0.5 0.0 0.5\nO3 O 0.0 0.5 0.5\n",
        encoding="utf-8")
    return path


def _p4mm_sites(dz_angstrom=3e-6, a=4.0):
    return [
        _site("Ba", [0.0, 0.0, 0.0]),
        _site("Ti", [0.5, 0.5, 0.5 + dz_angstrom / a]),
        _site("O", [0.5, 0.5, 0.0]),
        _site("O", [0.5, 0.0, 0.5]),
    ]


def _raw(**crystal_or_phases):
    return {
        "seed": {"mode": "fixed", "value": 1},
        "box": {"lengths": [40.0, 40.0, 40.0], "periodic": [True, True, True]},
        "grains": {"number": 4},
        **crystal_or_phases,
    }


def _cu_manual():
    return {"space_group": {"number": 225}, "lattice": {"a": 3.615},
            "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]}


# ===========================================================================
# O5: G2 runs at the user's crystal.cif.symprec
# ===========================================================================

def test_o5_loader_g2_uses_the_cif_symprec(tmp_path):
    pytest.importorskip("ase")
    from grainsmith.crystal.cif import read_cif_crystal

    cif = _write_batio3_cif(tmp_path / "batio3.cif")
    spec = read_cif_crystal(str(cif), symprec=1e-6)     # loader detects P4mm ...
    assert spec.sg_number == 99                         # ... and G2 must agree
    assert read_cif_crystal(str(cif)).sg_number == 221  # default tolerance: cubic


def test_o5_build_crystal_g2_uses_the_cif_symprec(tmp_path):
    cfg = _manual(99, None, {"a": 4.0, "c": 4.0}, _p4mm_sites(),
                  cif=CifConfig(file=str(tmp_path / "unused.cif"), symprec=1e-6))
    crystal = _build_crystal(cfg, None)
    assert crystal.dataset["number"] == 99


def test_o5_g2_is_not_looser_than_the_users_symprec(tmp_path):
    """At the default 1e-4 the same structure IS cubic: G2 must still refuse a
    requested SG 99 (the fix passes the user's value, it does not relax G2)."""
    cfg = _manual(99, None, {"a": 4.0, "c": 4.0}, _p4mm_sites(),
                  cif=CifConfig(file=str(tmp_path / "unused.cif")))
    with pytest.raises(CrystalError, match="requested SG 99"):
        _build_crystal(cfg, None)


def test_o5_manual_path_keeps_verify_symprec(monkeypatch):
    seen = []
    real = spglib.get_symmetry_dataset

    def spy(cell, symprec=1e-5, **kw):
        seen.append(symprec)
        return real(cell, symprec=symprec, **kw)

    monkeypatch.setattr(spglib, "get_symmetry_dataset", spy)
    from grainsmith.constants import VERIFY_SYMPREC
    cfg = _manual(225, None, {"a": 3.615}, [_site("Cu", [0.0, 0.0, 0.0])])
    _build_crystal(cfg, None)
    assert seen == [VERIFY_SYMPREC]


def test_o5_validate_cli_accepts_a_tight_symprec_cif(tmp_path, capsys):
    pytest.importorskip("ase")
    from grainsmith.cli import _cmd_validate

    cif = _write_batio3_cif(tmp_path / "batio3.cif")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(_raw(crystal={"cif": {"file": str(cif), "symprec": 1e-6}})),
                    encoding="utf-8")
    assert _cmd_validate(argparse.Namespace(config=str(path))) == 0
    assert "G2 OK: SG 99" in capsys.readouterr().out


def test_o5_multiphase_every_phase_uses_its_own_symprec(tmp_path):
    pytest.importorskip("ase")
    from grainsmith.config.resolve import resolve_config

    cif = str(_write_batio3_cif(tmp_path / "batio3.cif"))
    cfg = resolve_config(_raw(phases=[
        {"name": "tight", "fraction": 0.4, "crystal": {"cif": {"file": cif, "symprec": 1e-6}}},
        {"name": "loose", "fraction": 0.3, "crystal": {"cif": {"file": cif}}},
        {"name": "cu", "fraction": 0.3, "crystal": _cu_manual()},
    ]))
    built = [_build_crystal(p.crystal, None, f"phases[{p.name}].crystal") for p in cfg.phases]
    detected = [c.dataset["number"] for c in built]
    requested = [p.crystal.space_group.number for p in cfg.phases]
    assert detected == requested == [99, 221, 225]
    # what summary.csv reports for each phase is the tolerance G2 ran at
    assert [p.crystal.cif.symprec if p.crystal.cif else None for p in cfg.phases] \
        == [1e-6, 1e-4, None]


_BATIO3_MASSES = {"Ba": 137.327, "Ti": 47.867, "O": 15.999}


def _summary(outdir):
    import csv

    with open(outdir / "summary.csv", newline="", encoding="utf-8") as fh:
        return {(r["section"], r["key"]): r["value"] for r in csv.DictReader(fh)}


def test_o5_run_reports_the_tolerance_g2_ran_at(tmp_path):
    pytest.importorskip("ase")
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    cif = str(_write_batio3_cif(tmp_path / "batio3.cif"))
    raw = _raw(crystal={"cif": {"file": cif, "symprec": 1e-6}})
    raw["box"]["lengths"] = [24.0, 24.0, 24.0]
    raw["output"] = {"directory": str(tmp_path / "single"), "lammps": {"masses": _BATIO3_MASSES}}
    res = run(resolve_config(raw))
    assert res.gates.all_passed()
    rows = _summary(res.outdir)
    assert rows[("crystal", "requested_sg")] == rows[("crystal", "detected_sg")] == "99"
    assert float(rows[("crystal", "cif_symprec")]) == 1e-6


def test_o5_multiphase_run_reports_each_phase_tolerance(tmp_path):
    pytest.importorskip("ase")
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    cif = str(_write_batio3_cif(tmp_path / "batio3.cif"))
    raw = _raw(phases=[
        {"name": "tight", "fraction": 0.5, "crystal": {"cif": {"file": cif, "symprec": 1e-6}}},
        {"name": "cu", "fraction": 0.5, "crystal": _cu_manual()},
    ])
    raw["box"]["lengths"] = [30.0, 30.0, 30.0]
    raw["grains"] = {"number": 4}
    raw["output"] = {"directory": str(tmp_path / "multi"), "lammps": {"masses": _BATIO3_MASSES}}
    res = run(resolve_config(raw))
    assert res.gates.all_passed()
    rows = _summary(res.outdir)
    assert rows[("phase:tight", "requested_sg")] == rows[("phase:tight", "detected_sg")] == "99"
    assert float(rows[("phase:tight", "cif_symprec")]) == 1e-6
    assert rows[("phase:cu", "detected_sg")] == "225" and ("phase:cu", "cif_symprec") not in rows


# ===========================================================================
# O6: unknown settings, one H/R rule
# ===========================================================================

@pytest.mark.parametrize("number, setting", [
    (227, "origin2"), (227, "3"), (227, ""), (227, 2), (221, "2"), (14, "B1"),
    (166, "x"), (143, "R"), (150, "R"), (225, "R"), (227, "H"), (14, "H"), (100, "h"),
    (142, "H"), (195, "H"),
])
def test_o6_unknown_setting_is_an_error(number, setting):
    with pytest.raises(ConfigError):
        hall_from_international(number, setting)
    with pytest.raises(ConfigError):
        family_from_sg(number, setting)


def test_o6_error_lists_the_valid_settings():
    with pytest.raises(ConfigError) as exc:
        hall_from_international(227, "origin2")
    msg = str(exc.value)
    assert "'origin2'" in msg and "'1'" in msg and "'2'" in msg
    with pytest.raises(ConfigError, match="no alternative settings"):
        hall_from_international(221, "2")
    with pytest.raises(ConfigError, match=r"rhombohedral \('R'\) setting"):
        family_from_sg(143, "R")


def test_o6_h_is_accepted_for_every_group_143_to_194_and_means_the_default():
    """For groups 143-194 without an R setting the hexagonal axes are the only
    axes: "H" (any case) is the default setting.  The seven R groups keep H as a
    real setting, and everything outside 143-194 still refuses it."""
    n = 0
    for number in range(143, 195):
        for written in ("H", "h"):
            assert hall_from_international(number, written) \
                == hall_from_international(number, "H" if number in R_GROUPS else None)
            assert family_from_sg(number, written) == family_from_sg(number, None)
            n += 1
    assert n == 2 * 52
    assert hall_from_international(194, "H") == hall_from_international(194)
    assert family_from_sg(194, "H") == "hexagonal" and family_from_sg(143, "h") == "trigonal"
    for number in (1, 14, 142, 195, 227):
        with pytest.raises(ConfigError):
            hall_from_international(number, "H")
    # R stays a real setting only where spglib has it; "" stays an error
    with pytest.raises(ConfigError):
        family_from_sg(194, "R")
    with pytest.raises(ConfigError):
        hall_from_international(194, "")


def test_o6_pipeline_accepts_setting_h_on_hcp():
    sites = [_site("Ti", [1 / 3, 2 / 3, 0.25])]
    a = _build_crystal(_manual(194, "H", {"a": 2.95, "c": 4.68}, sites), None)
    b = _build_crystal(_manual(194, None, {"a": 2.95, "c": 4.68}, sites), None)
    assert np.array_equal(a.basis.frac, b.basis.frac) and np.array_equal(a.sym_quats, b.sym_quats)
    assert a.dataset == b.dataset and a.cellpar == b.cellpar


def test_o6_valid_settings_give_the_spglib_hall_number():
    """Byte-identity for every valid (number, setting): the Hall number is the
    first spglib entry with that (number, choice); setting=None is the default."""
    assert len(SPGLIB_REF) > 530 // 2
    for (number, choice), hall in SPGLIB_REF.items():
        assert hall_from_international(number, choice) == hall
    assert hall_from_international(227, "2") == 526
    assert hall_from_international(227, None) == hall_from_international(227, "1") == 525


@pytest.mark.parametrize("number", R_GROUPS)
def test_o6_h_and_r_are_case_insensitive_everywhere(number):
    for lower, upper in (("r", "R"), ("h", "H")):
        assert hall_from_international(number, lower) == hall_from_international(number, upper)
        assert family_from_sg(number, lower) == family_from_sg(number, upper)
    assert family_from_sg(number, "r") == "rhombohedral"
    assert family_from_sg(number, "h") == family_from_sg(number, None) == "trigonal"
    # the family and the symmetry operations always describe the same axes
    for setting in ("R", "r", "H", "h", None):
        choice = spglib.get_spacegroup_type(hall_from_international(number, setting)).choice
        assert (family_from_sg(number, setting) == "rhombohedral") == (choice == "R")


def test_o6_pipeline_builds_the_r_group_in_rhombohedral_axes_for_either_case():
    sites = [_site("Bi", [0.234, 0.234, 0.234])]
    lat = {"a": 4.75, "alpha": 57.2}
    upper = _build_crystal(_manual(166, "R", lat, sites), None)
    lower = _build_crystal(_manual(166, "r", lat, sites), None)
    assert upper.dataset["hall_number"] == lower.dataset["hall_number"]
    assert upper.cellpar.family == lower.cellpar.family == "rhombohedral"
    assert np.array_equal(upper.basis.frac, lower.basis.frac)
    assert np.array_equal(upper.sym_quats, lower.sym_quats)


def test_o6_pipeline_refuses_unknown_settings_and_a_wrong_r():
    si = [_site("Si", [0.125, 0.125, 0.125])]
    with pytest.raises(ConfigError, match="origin2"):
        _build_crystal(_manual(227, "origin2", {"a": 5.431}, si), None)
    with pytest.raises(ConfigError, match="rhombohedral"):
        _build_crystal(_manual(143, "R", {"a": 5.0, "alpha": 60.0}, [_site("X", [0.1, 0.2, 0.3])]),
                       None)


def test_o6_family_routing_is_unchanged_for_every_valid_input():
    """pipeline._build_crystal now calls family_from_sg(number, setting).  The
    previous inline logic is reproduced here; over EVERY valid (number, setting)
    the family is identical, except the monoclinic a/c unique-axis settings
    (YO-6b), which used to get the unique-axis-b angle."""
    def old(number, setting):
        if number <= 2:
            fam = "triclinic"
        elif number <= 15:
            fam = "monoclinic"
        elif number <= 74:
            fam = "orthorhombic"
        elif number <= 142:
            fam = "tetragonal"
        elif number <= 167:
            fam = "trigonal"
        elif number <= 194:
            fam = "hexagonal"
        else:
            fam = "cubic"
        if fam == "trigonal" and setting is not None and setting.upper() == "R":
            fam = "rhombohedral"
        return fam

    checked = 0
    for (number, choice) in SPGLIB_REF:
        variants = [choice] if choice not in ("H", "R") else [choice, choice.lower()]
        for setting in variants:
            new = family_from_sg(number, setting)
            if 3 <= number <= 15 and choice and choice.lstrip("-")[0] != "b":
                assert new.startswith("monoclinic_")
            else:
                assert new == old(number, setting), (number, setting)
            checked += 1
    assert checked > 230
    # "H"/"h" on a group without an H setting is the default (143-194 only)
    for number in range(143, 195):
        if number not in R_GROUPS:
            for written in ("H", "h"):
                assert family_from_sg(number, written) == old(number, None)
                assert hall_from_international(number, written) == SPGLIB_REF[(number, None)]


def test_o6_info_command_reports_the_error(capsys):
    from grainsmith.cli import _cmd_info

    assert _cmd_info(argparse.Namespace(sg=227, setting="origin2", site=None)) == 1
    assert "'2'" in capsys.readouterr().err
    assert _cmd_info(argparse.Namespace(sg=166, setting="r", site=None)) == 0
    assert "Hall number : 459" in capsys.readouterr().out


def test_o6_validate_command_reports_an_unknown_setting_at_g1(tmp_path, capsys):
    from grainsmith.cli import _cmd_validate

    cfg = _raw(crystal={"space_group": {"number": 227, "setting": "origin2"},
                        "lattice": {"a": 5.431},
                        "wyckoff_sites": [{"element": "Si", "coords": [0.125, 0.125, 0.125]}]})
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert _cmd_validate(argparse.Namespace(config=str(path))) == 1
    out = capsys.readouterr()
    assert "G1 FAIL" in out.err and "origin2" in out.err and "'2'" in out.err
    assert "G1 OK" not in out.out


def test_o6_config_resolution_checks_the_setting_for_every_phase():
    from grainsmith.config.resolve import resolve_config

    cu = _cu_manual()
    si = {"space_group": {"number": 227, "setting": "origin2"}, "lattice": {"a": 5.431},
          "wyckoff_sites": [{"element": "Si", "coords": [0.125, 0.125, 0.125]}]}
    with pytest.raises(ConfigError, match=r"crystal.*origin2"):
        resolve_config(_raw(crystal=si))
    with pytest.raises(ConfigError, match=r"phases\[si\].*origin2"):
        resolve_config(_raw(phases=[{"name": "cu", "fraction": 0.5, "crystal": cu},
                                    {"name": "si", "fraction": 0.5, "crystal": si}]))
    bad_r = {**cu, "space_group": {"number": 225, "setting": "R"}}
    with pytest.raises(ConfigError, match="rhombohedral"):
        resolve_config(_raw(crystal=bad_r))
    # valid settings still resolve
    ok = {**si, "space_group": {"number": 227, "setting": "2"}}
    assert resolve_config(_raw(crystal=ok)).crystal.space_group.setting == "2"
    assert resolve_config(_raw(crystal={**cu, "space_group": {"number": 194, "setting": "H"},
                                        "lattice": {"a": 2.95, "c": 4.68},
                                        "wyckoff_sites": [{"element": "Ti",
                                                           "coords": [1 / 3, 2 / 3, 0.25]}]})
                          ).crystal.space_group.setting == "H"


# ===========================================================================
# YO-6(b): monoclinic unique axis
# ===========================================================================

def _unique_axis_from_operations(hall):
    """Independent ground truth: the axis of the 2-fold (or the normal of the
    mirror) of a monoclinic Hall setting, read from spglib's own operations."""
    rots, _ = symmetry_ops(hall)
    for R in rots:
        if int(np.linalg.det(R)) == 1 and int(np.trace(R)) == -1:      # 2-fold
            return "abc"[int(np.argmax(np.diag(R)))]
    for R in rots:
        if int(np.linalg.det(R)) == -1 and int(np.trace(R)) == 1:      # mirror
            return "abc"[int(np.argmin(np.diag(R)))]
    raise AssertionError(hall)


def test_yo6b_family_follows_the_unique_axis_of_the_operations():
    n = 0
    for (number, choice), hall in SPGLIB_REF.items():
        if not 3 <= number <= 15:
            continue
        axis = _unique_axis_from_operations(hall)
        expect = "monoclinic" if axis == "b" else f"monoclinic_{axis}"
        assert family_from_sg(number, choice) == expect, (number, choice)
        n += 1
    assert n >= 100               # 13 groups x (default + every a/b/c setting)


_AXIS_LATTICE = {"b": {"a": 5.0, "b": 6.0, "c": 7.0, "beta": 100.0},
                 "c": {"a": 5.0, "b": 6.0, "c": 7.0, "gamma": 100.0},
                 "a": {"a": 5.0, "b": 6.0, "c": 7.0, "alpha": 100.0}}
_AXIS_SETTING = {4: {"b": "b", "c": "c", "a": "a"},
                 12: {"b": "b1", "c": "c1", "a": "a1"},
                 14: {"b": "b1", "c": "c1", "a": "a1"}}


@pytest.mark.parametrize("number", [4, 12, 14])
@pytest.mark.parametrize("axis", ["b", "c", "a"])
def test_yo6b_g2_passes_and_the_twofold_lies_along_the_unique_cell_vector(number, axis):
    setting = _AXIS_SETTING[number][axis]
    sites = [_site("C", [0.11, 0.23, 0.31])]
    if number == 4:    # two species: one orbit alone has an inversion centre (2/m)
        sites.append(_site("N", [0.37, 0.61, 0.08]))
    crystal = _build_crystal(_manual(number, setting, _AXIS_LATTICE[axis], sites), None)
    assert crystal.dataset["number"] == number
    cp = crystal.cellpar
    assert {"b": (cp.alpha, cp.gamma), "c": (cp.alpha, cp.beta), "a": (cp.beta, cp.gamma)}[axis] \
        == (90.0, 90.0)
    expect_axis = crystal.A[:, "abc".index(axis)]
    expect_axis = expect_axis / np.linalg.norm(expect_axis)
    twofold = [q for q in crystal.sym_quats if abs(q[0]) < 0.5]
    assert len(twofold) == 1
    v = twofold[0][1:] / np.linalg.norm(twofold[0][1:])
    assert abs(float(v @ expect_axis)) == pytest.approx(1.0, abs=1e-12)


def test_yo6b_wrong_free_angle_is_refused_with_the_right_parameter_list():
    with pytest.raises(ConfigError, match="gamma"):
        validate_cellpar(family_from_sg(4, "c"), {"a": 5.0, "b": 6.0, "c": 7.0, "beta": 100.0})
    cp = validate_cellpar(family_from_sg(4, "c"), _AXIS_LATTICE["c"])
    assert (cp.alpha, cp.beta, cp.gamma) == (90.0, 90.0, 100.0)
    cp = validate_cellpar(family_from_sg(4, "a"), _AXIS_LATTICE["a"])
    assert (cp.alpha, cp.beta, cp.gamma) == (100.0, 90.0, 90.0)


def test_yo6b_default_unique_axis_b_is_unchanged():
    cp = validate_cellpar(family_from_sg(14, None), _AXIS_LATTICE["b"])
    assert cp.family == "monoclinic" and (cp.alpha, cp.beta, cp.gamma) == (90.0, 100.0, 90.0)
    for number, setting in [(3, None), (3, "b"), (5, "b1"), (9, "-b1"), (15, "-b3"), (14, "b2")]:
        assert family_from_sg(number, setting) == "monoclinic", (number, setting)


# ===========================================================================
# YO-6(c): orthogonality of A R A^-1 is checked
# ===========================================================================

def _old_proper_rotation_quaternions(A, rotations_frac):
    """Verbatim previous implementation (the bit-identity reference)."""
    Ainv = np.linalg.inv(A)
    quats = []
    for Rf in rotations_frac:
        Rc = A @ Rf.astype(np.float64) @ Ainv
        if abs(np.linalg.det(Rc) - 1.0) > 0.1:
            continue
        U, _, Vt = np.linalg.svd(Rc)
        Rc_ortho = U @ Vt
        if np.linalg.det(Rc_ortho) < 0:
            Vt[-1] *= -1
            Rc_ortho = U @ Vt
        quats.append(_matrix_to_quat(Rc_ortho))
    return np.array(_dedupe_quats(quats), dtype=np.float64)


def test_yo6c_hexagonal_operations_on_a_wrong_angle_cell_are_refused():
    A = cell_matrix(3.0, 3.0, 5.0, 90.0, 90.0, 100.0)
    rots, _ = symmetry_ops(hall_from_international(194))
    with pytest.raises(CrystalError, match="orthogonal"):
        proper_rotation_quaternions(A, rots)


def test_yo6c_rhombohedral_operations_on_hexagonal_axes_are_refused():
    A = cell_matrix(3.0, 3.0, 15.0, 90.0, 90.0, 120.0)
    rots, _ = symmetry_ops(hall_from_international(166, "R"))
    with pytest.raises(CrystalError, match="orthogonal"):
        proper_rotation_quaternions(A, rots)


def test_yo6c_monoclinic_unique_axis_c_operations_on_a_b_cell_are_refused():
    A = cell_matrix(5.0, 6.0, 7.0, 90.0, 100.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(4, "c"))
    with pytest.raises(CrystalError, match="orthogonal"):
        proper_rotation_quaternions(A, rots)


def _cells_for(number, choice):
    if number <= 2:
        return [(3.1, 7.3, 19.0, 43.0, 67.0, 52.0), (5.0, 6.0, 7.0, 80.0, 95.0, 110.0)]
    if number <= 15:
        axis = choice.lstrip("-")[:1] if choice else "b"
        ang = {"b": (90, 100.0, 90), "c": (90, 90, 100.0), "a": (100.0, 90, 90)}[axis]
        ang2 = {"b": (90, 105.2, 90), "c": (90, 90, 105.2), "a": (105.2, 90, 90)}[axis]
        return [(5.0, 4.0, 6.0, *ang), (4.58, 2.85, 30.0, *ang2)]
    if number <= 74:
        return [(3.0, 4.0, 5.0, 90, 90, 90), (2.0, 30.0, 5.0, 90, 90, 90)]
    if number <= 142:
        return [(3.0, 3.0, 5.0, 90, 90, 90), (3.0, 3.0, 40.0, 90, 90, 90)]
    if number <= 167:
        if choice == "R":
            return [(5.0, 5.0, 5.0, 55.0, 55.0, 55.0), (5.0, 5.0, 5.0, 20.0, 20.0, 20.0)]
        return [(3.0, 3.0, 15.0, 90, 90, 120), (3.0, 3.0, 40.0, 90, 90, 120)]
    if number <= 194:
        return [(3.0, 3.0, 5.0, 90, 90, 120), (3.0, 3.0, 50.0, 90, 90, 120)]
    return [(3.6, 3.6, 3.6, 90, 90, 90)]


def _worst_orthogonality_deviation():
    """max ||R_c R_c^T - I|| over every operation of all 530 Hall settings on
    the (deliberately skewed / extreme) cells of ``_cells_for``."""
    worst = 0.0
    for hall in range(1, 531):
        info = spglib.get_spacegroup_type(hall)
        rots, _ = symmetry_ops(hall)
        for cell in _cells_for(info.number, info.choice):
            A = cell_matrix(*cell)
            Ai = np.linalg.inv(A)
            for Rf in rots:
                Rc = A @ Rf.astype(np.float64) @ Ai
                worst = max(worst, float(np.linalg.norm(Rc @ Rc.T - np.eye(3))))
    return worst


def test_yo6c_valid_cells_give_bit_identical_quaternions_for_all_530_settings():
    n = 0
    for hall in range(1, 531):
        info = spglib.get_spacegroup_type(hall)
        rots, _ = symmetry_ops(hall)
        for cell in _cells_for(info.number, info.choice):
            A = cell_matrix(*cell)
            new = proper_rotation_quaternions(A, rots)
            assert np.array_equal(new, _old_proper_rotation_quaternions(A, rots)), (hall, cell)
            n += 1
    assert n >= 530


def test_yo6c_tolerance_sits_between_float_noise_and_a_real_mismatch():
    from grainsmith.crystal.pointgroup import ORTHOGONALITY_TOL

    worst = _worst_orthogonality_deviation()
    assert worst < 1e-12                       # float error of every valid cell
    assert ORTHOGONALITY_TOL >= 1e5 * worst    # >= 5 orders of margin above it
    # a 0.01 degree error of the hexagonal angle is already ~1e-4: caught
    A = cell_matrix(3.0, 3.0, 5.0, 90.0, 90.0, 120.01)
    rots, _ = symmetry_ops(hall_from_international(194))
    assert ORTHOGONALITY_TOL <= 1e-6
    with pytest.raises(CrystalError, match="orthogonal"):
        proper_rotation_quaternions(A, rots)


def test_yo6c_all_improper_operations_still_report_no_proper_rotation():
    A = cell_matrix(3.0, 3.0, 3.0, 90.0, 90.0, 90.0)
    with pytest.raises(CrystalError, match="No proper rotations"):
        proper_rotation_quaternions(A, np.array([-np.eye(3, dtype=int)]))


# ===========================================================================
# O7: occupancy sites in verify_spacegroup / expand_wyckoff
# ===========================================================================

def _expand_221(sites):
    rots, trans = symmetry_ops(hall_from_international(221))
    return expand_wyckoff(sites, rots, trans)


_CUBIC = validate_cellpar("cubic", {"a": 3.6})


def test_o7_same_dominant_element_different_mixtures_are_different_sites():
    basis = _expand_221([WyckoffSite({"Cu": 0.9, "Ni": 0.1}, [0.0, 0.0, 0.0]),
                         WyckoffSite({"Cu": 0.6, "Ni": 0.4}, [0.5, 0.5, 0.5])])
    assert basis.species == ["Cu", "Cu"]
    assert verify_spacegroup(_CUBIC, basis, 221)["number"] == 221   # Pm-3m, not Im-3m


def test_o7_identical_mixtures_on_both_sites_are_one_site_type():
    basis = _expand_221([WyckoffSite({"Cu": 0.7, "Ni": 0.3}, [0.0, 0.0, 0.0]),
                         WyckoffSite({"Ni": 0.3, "Cu": 0.7}, [0.5, 0.5, 0.5])])
    assert verify_spacegroup(_CUBIC, basis, 229)["number"] == 229   # bcc
    with pytest.raises(CrystalError, match="requested SG 221"):
        verify_spacegroup(_CUBIC, basis, 221)
    # equal within the composition tolerance is still equal
    near = _expand_221([WyckoffSite({"Cu": 0.7, "Ni": 0.3}, [0.0, 0.0, 0.0]),
                        WyckoffSite({"Cu": 0.7 + 1e-10, "Ni": 0.3 - 1e-10}, [0.5, 0.5, 0.5])])
    assert verify_spacegroup(_CUBIC, near, 229)["number"] == 229


def test_o7_a_pure_site_equals_a_single_element_occupancy_dict():
    pure = _expand_221([WyckoffSite("Cu", [0.0, 0.0, 0.0]), WyckoffSite("Cu", [0.5, 0.5, 0.5])])
    dict1 = _expand_221([WyckoffSite({"Cu": 1.0}, [0.0, 0.0, 0.0]),
                         WyckoffSite("Cu", [0.5, 0.5, 0.5])])
    assert verify_spacegroup(_CUBIC, pure, 229)["number"] == 229
    assert verify_spacegroup(_CUBIC, dict1, 229)["number"] == 229


def test_o7_fifty_fifty_tie_does_not_depend_on_key_order():
    cu_first = _expand_221([WyckoffSite({"Cu": 0.5, "Ni": 0.5}, [0.0, 0.0, 0.0])])
    ni_first = _expand_221([WyckoffSite({"Ni": 0.5, "Cu": 0.5}, [0.0, 0.0, 0.0])])
    assert cu_first.species == ni_first.species == ["Cu"]      # alphabetically first among ties
    for first, second in (({"Cu": 0.5, "Ni": 0.5}, {"Ni": 0.5, "Cu": 0.5}),
                          ({"Ni": 0.5, "Cu": 0.5}, {"Cu": 0.5, "Ni": 0.5})):
        basis = _expand_221([WyckoffSite(first, [0.0, 0.0, 0.0]),
                             WyckoffSite(second, [0.5, 0.5, 0.5])])
        assert verify_spacegroup(_CUBIC, basis, 229)["number"] == 229
        with pytest.raises(CrystalError):
            verify_spacegroup(_CUBIC, basis, 221)


def test_o7_dominant_species_of_a_non_tied_site_is_the_argmax():
    rng = np.random.default_rng(7)
    elements = ["Al", "Cu", "Fe", "Ni", "Ti", "Zr"]
    for _ in range(200):
        k = int(rng.integers(2, 5))
        names = list(rng.choice(elements, size=k, replace=False))
        w = rng.dirichlet(np.ones(k))
        if np.min(np.diff(np.sort(w))) < 1e-3:
            continue
        occ = {str(n): float(x) for n, x in zip(names, w, strict=True)}
        basis = _expand_221([WyckoffSite(occ, [0.0, 0.0, 0.0])])
        assert basis.species == [max(occ, key=occ.__getitem__)]
        assert basis.occupancy == [occ]


# ===========================================================================
# YD-2: Wyckoff letter case (SG 47 has a 27th position, spglib 'A')
# ===========================================================================

def _pmmm_basis():
    rots, trans = symmetry_ops(hall_from_international(47))
    basis = expand_wyckoff([WyckoffSite("X", [0.1, 0.2, 0.3]), WyckoffSite("Y", [0.0, 0.0, 0.0])],
                           rots, trans)
    ds = verify_spacegroup(validate_cellpar("orthorhombic", {"a": 3.0, "b": 4.0, "c": 5.0}),
                           basis, 47)
    return basis, ds["wyckoffs"]


def test_yd2_spglib_labels_the_general_position_of_pmmm_A():
    _, letters = _pmmm_basis()
    assert letters.count("A") == 8 and letters.count("a") == 1


@pytest.mark.parametrize("written", ["A", "α", "Α", "8α", "8A", "alpha", "ALPHA", "8alpha"])
def test_yd2_the_27th_position_is_written_A_or_alpha_in_sg47(written):
    basis, letters = _pmmm_basis()
    verify_wyckoff_letters([([0.1, 0.2, 0.3], written)], basis, letters, sg_number=47)


def test_yd2_lower_case_a_is_not_the_27th_position():
    basis, letters = _pmmm_basis()
    with pytest.raises(CrystalError, match="mismatch"):
        verify_wyckoff_letters([([0.1, 0.2, 0.3], "a")], basis, letters, sg_number=47)
    with pytest.raises(CrystalError, match="mismatch"):
        verify_wyckoff_letters([([0.0, 0.0, 0.0], "A")], basis, letters, sg_number=47)
    verify_wyckoff_letters([([0.0, 0.0, 0.0], "a")], basis, letters, sg_number=47)
    verify_wyckoff_letters([([0.0, 0.0, 0.0], "1a")], basis, letters, sg_number=47)


def _fcc_basis():
    rots, trans = symmetry_ops(hall_from_international(225))
    basis = expand_wyckoff([WyckoffSite("Cu", [0.0, 0.0, 0.0])], rots, trans)
    letters = verify_spacegroup(validate_cellpar("cubic", {"a": 3.615}), basis, 225)["wyckoffs"]
    return basis, letters


@pytest.mark.parametrize("sg_number", [225, None])
@pytest.mark.parametrize("written", ["4A", "A", "4a", "a"])
def test_yd2_a_bare_capital_A_outside_sg47_folds_to_a_as_before(written, sg_number):
    """Legacy: 'A'..'Z' fold to lower case.  Only SG 47 gives 'A' a meaning of its
    own, so '4A' in Fm-3m (4a) must keep passing, and so must a direct API call
    that does not say which group it is."""
    basis, letters = _fcc_basis()
    verify_wyckoff_letters([([0.0, 0.0, 0.0], written)], basis, letters, sg_number=sg_number)


@pytest.mark.parametrize("sg_number", [225, None])
@pytest.mark.parametrize("written", ["α", "8α", "alpha", "4Alpha"])
def test_yd2_alpha_is_never_a_lower_case_letter(written, sg_number):
    basis, letters = _fcc_basis()
    with pytest.raises(CrystalError, match="mismatch"):
        verify_wyckoff_letters([([0.0, 0.0, 0.0], written)], basis, letters, sg_number=sg_number)


def test_yd2_without_a_group_number_a_bare_A_is_the_legacy_lower_case_a():
    basis, letters = _pmmm_basis()
    verify_wyckoff_letters([([0.0, 0.0, 0.0], "A")], basis, letters)          # 1a, folded
    with pytest.raises(CrystalError, match="mismatch"):
        verify_wyckoff_letters([([0.1, 0.2, 0.3], "A")], basis, letters)
    verify_wyckoff_letters([([0.1, 0.2, 0.3], "α")], basis, letters)         # alpha: always


def test_yd2_pipeline_passes_the_group_number_to_the_letter_check():
    lat = {"a": 3.0, "b": 4.0, "c": 5.0}
    gen, origin = [0.1, 0.2, 0.3], [0.0, 0.0, 0.0]
    for letter in ("A", "α", "8alpha"):
        _build_crystal(_manual(47, None, lat, [_site("X", gen, letter), _site("Y", origin, "a")]), None)
    with pytest.raises(CrystalError, match="mismatch"):
        _build_crystal(_manual(47, None, lat, [_site("X", gen, "a"), _site("Y", origin)]), None)
    # Fm-3m: '4A' is the legacy spelling of 4a
    _build_crystal(_manual(225, None, {"a": 3.615}, [_site("Cu", origin, "4A")]), None)


def test_yd2_cif_with_the_27th_position_round_trips(tmp_path):
    """The CIF loader hands spglib's own letters (including 'A') to the same
    case-sensitive check the manual path uses."""
    pytest.importorskip("ase")
    import ase.io
    from ase import Atoms

    from grainsmith.config.resolve import resolve_config

    basis, _ = _pmmm_basis()
    atoms = Atoms(["X"] * 8 + ["Y"], scaled_positions=basis.frac, cell=[3.0, 4.0, 5.0], pbc=True)
    ase.io.write(str(tmp_path / "pmmm.cif"), atoms)
    cfg = resolve_config(_raw(crystal={"cif": {"file": str(tmp_path / "pmmm.cif")}}))
    assert cfg.crystal.space_group.number == 47
    assert "A" in [s.letter for s in cfg.crystal.wyckoff_sites]
    assert _build_crystal(cfg.crystal, None).dataset["number"] == 47


def test_yd2_lower_case_user_letters_behave_as_before():
    """b2 NiAl: 'a'/'b' (with or without a multiplicity), upper-case B..Z still
    fold to lower case, None is skipped, a wrong letter raises."""
    rots, trans = symmetry_ops(hall_from_international(221))
    basis = expand_wyckoff([WyckoffSite("Ni", [0.0, 0.0, 0.0]), WyckoffSite("Al", [0.5, 0.5, 0.5])],
                           rots, trans)
    letters = verify_spacegroup(validate_cellpar("cubic", {"a": 2.88}), basis, 221)["wyckoffs"]
    for letter in ("b", "1b", "B"):
        verify_wyckoff_letters([([0.5, 0.5, 0.5], letter)], basis, letters)
    verify_wyckoff_letters([([0.5, 0.5, 0.5], None)], basis, letters)
    with pytest.raises(CrystalError, match="mismatch"):
        verify_wyckoff_letters([([0.5, 0.5, 0.5], "a")], basis, letters)


# ===========================================================================
# YD-4: cell_matrix input checks, quat_to_bunge range
# ===========================================================================

@pytest.mark.parametrize("params", [
    (0.0, 3.0, 3.0, 90.0, 90.0, 90.0),
    (-3.0, 3.0, 3.0, 90.0, 90.0, 90.0),
    (3.0, -3.0, 3.0, 90.0, 90.0, 90.0),
    (3.0, 3.0, 0.0, 90.0, 90.0, 90.0),
    (3.0, 3.0, float("nan"), 90.0, 90.0, 90.0),
    (float("inf"), 3.0, 3.0, 90.0, 90.0, 90.0),
    (3.0, 3.0, 3.0, 0.0, 90.0, 90.0),
    (3.0, 3.0, 3.0, 90.0, 180.0, 90.0),
    (3.0, 3.0, 3.0, 90.0, 90.0, 200.0),
    (3.0, 3.0, 3.0, 90.0, 90.0, -10.0),
    (3.0, 3.0, 3.0, 90.0, float("nan"), 90.0),
    (3.0, 3.0, 3.0, 10.0, 10.0, 170.0),     # impossible triple (Gram determinant <= 0)
    (3.0, 3.0, 3.0, 120.0, 120.0, 120.0),   # flat cell, Gram determinant = 0
])
def test_yd4_cell_matrix_refuses_impossible_cells(params):
    with pytest.raises(ConfigError):
        cell_matrix(*params)


def test_yd4_g2_refuses_a_nonpositive_edge_instead_of_building_a_cell():
    from grainsmith.crystal.cell import CellPar

    basis = _expand_221([WyckoffSite("Cu", [0.0, 0.0, 0.0])])
    with pytest.raises(ConfigError, match="a="):
        verify_spacegroup(CellPar(-3.0, -3.0, -3.0, 90.0, 90.0, 90.0, "cubic"), basis, 221)


def test_yd4_valid_cells_are_unchanged():
    A = cell_matrix(5.0, 6.0, 7.0, 80.0, 95.0, 110.0)
    ca, cb, cg = np.cos(np.radians(80.0)), np.cos(np.radians(95.0)), np.cos(np.radians(110.0))
    sg = np.sin(np.radians(110.0))
    v = np.sqrt(1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg)
    expect = np.zeros((3, 3))
    expect[0, 0] = 5.0
    expect[0, 1] = 6.0 * cg
    expect[1, 1] = 6.0 * sg
    expect[0, 2] = 7.0 * cb
    expect[1, 2] = 7.0 * (ca - cb * cg) / sg
    expect[2, 2] = 7.0 * v / sg
    assert np.array_equal(A, expect)


def test_yd4_bunge_angles_never_reach_360():
    from grainsmith.orientation.quaternion import axis_angle_to_quat, quat_to_bunge

    for tiny in (-1e-14, -1e-15, -1e-16, -1e-20):
        phi1, Phi, phi2 = quat_to_bunge(axis_angle_to_quat([0.0, 0.0, 1.0], tiny))
        assert phi1 == 0.0 and Phi == 0.0 and phi2 == 0.0
    from scipy.spatial.transform import Rotation

    for eps in (1e-14, 1e-16):
        x, y, z, w = Rotation.from_euler("ZXZ", [-eps, 45.0, 30.0], degrees=True).as_quat()
        phi1, _, phi2 = quat_to_bunge(np.array([w, x, y, z]))
        assert 0.0 <= phi1 < 360.0 and 0.0 <= phi2 < 360.0


def test_yd4_bunge_is_otherwise_unchanged():
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import quat_to_bunge, quat_to_matrix

    rng = np.random.default_rng(20260613)
    for _ in range(300):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q *= 1.0 if q[0] >= 0 else -1.0
        ang = Rotation.from_matrix(quat_to_matrix(q)).as_euler("ZXZ", degrees=True)
        expect = (float(ang[0]) % 360.0, float(np.clip(ang[1], 0.0, 180.0)), float(ang[2]) % 360.0)
        expect = tuple(0.0 if x >= 360.0 else x for x in (expect[0], expect[1], expect[2]))
        assert quat_to_bunge(q) == expect
