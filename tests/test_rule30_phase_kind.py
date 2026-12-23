"""Rule 30 + ``crystal.phase_kind`` (T1, work item 1).

Rule 30 refuses a cell that spglib DETECTS as P1 and that holds more than
``constants.AMORPHOUS_P1_ATOMS_MIN`` atoms unless ``phase_kind`` is stated;
``phase_kind: amorphous`` is accepted for a detected-P1 cell (Rule 30a refuses
a symmetric one; the amorphous mode itself is tested in
``tests/test_amorphous_mode.py``).  Orientation / misorientation / CSL and the
d_nn overlap cutoff are only defined for a crystal; a melt-quench cell is P1 to
spglib and used to pass every gate silently (the 640-atom amorphous Cu test cell,
tests/data/glass_Cu_P1_A3_640atoms.cif; the benchmark run behind "G2 OK: SG 1 P1",
12/12 gates, is local validation tooling, not published with this repository).

Test cells
----------
* ``tests/data/glass_Cu_P1_A3_640atoms.cif``: the periodic 640-atom amorphous Cu
  test cell (sha256 f64b20ec...), copied verbatim from the local validation tooling
  (not published with this repository).
* TiO2 anatase / TiNi3 (examples/assets): exported under a P1 header but
  detected I4_1/amd / P6_3/mmc -- the rule must read the DETECTED group.
* synthetic P1 crystals: triclinic cells with GENERIC positions drawn from a
  seeded RNG (by construction no symmetry), written with ASE.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("ase")

from grainsmith.config import resolve as resolve_mod
from grainsmith.config.resolve import resolve_config
from grainsmith.constants import AMORPHOUS_P1_ATOMS_MIN
from grainsmith.crystal.cif import read_cif_crystal
from grainsmith.errors import ConfigError
from grainsmith.pipeline import run

GLASS = Path(__file__).parent / "data" / "glass_Cu_P1_A3_640atoms.cif"
GLASS_SHA256 = "f64b20ecff1fc9759b6d59f61d3d34664aa7ed215ab48584eaeb08c56ab5282f"


def _synthetic_p1_cif(path: Path, n_atoms: int, seed: int,
                      dmin: float = 2.0) -> Path:
    """Triclinic cell, ``n_atoms`` Cu at seeded generic positions, minimum
    image distance >= dmin (rejection sampling).  Cell volume scales with N
    so the sampling always terminates (~ 12 A^3/atom)."""
    from ase import Atoms
    from ase.io import write

    rng = np.random.default_rng(seed)
    vol = 12.0 * n_atoms
    # triclinic cell with fixed generic angles; scale so that volume = vol
    a0, b0, c0, al, be, ga = 1.0, 1.13, 1.27, 79.0, 84.0, 71.0
    ca, cb, cg = np.cos(np.radians([al, be, ga]))
    v0 = a0 * b0 * c0 * np.sqrt(1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg)
    s = (vol / v0) ** (1.0 / 3.0)
    cellpar = [a0 * s, b0 * s, c0 * s, al, be, ga]
    atoms = Atoms("Cu", cell=cellpar, pbc=True)
    frac: list[np.ndarray] = []
    while len(frac) < n_atoms:
        f = rng.random(3)
        if frac:
            test = Atoms("Cu" * (len(frac) + 1), cell=cellpar, pbc=True,
                         scaled_positions=np.vstack([frac, f]))
            d = test.get_distances(len(frac), list(range(len(frac))), mic=True)
            if d.min() < dmin:
                continue
        frac.append(f)
    atoms = Atoms("Cu" * n_atoms, cell=cellpar, pbc=True,
                  scaled_positions=np.asarray(frac))
    write(str(path), atoms)
    return path


def _raw(cif: Path, **crystal_extra):
    crystal = {"cif": {"file": str(cif)}}
    crystal.update(crystal_extra)
    return {
        "seed": {"mode": "fixed", "value": 1},
        "box": {"lengths": [40.0, 40.0, 40.0], "periodic": [True, True, True]},
        "grains": {"number": 4},
        "crystal": crystal,
    }


@pytest.fixture(scope="module")
def p1_small(tmp_path_factory):
    p = _synthetic_p1_cif(tmp_path_factory.mktemp("p1") / "p1_small.cif",
                          n_atoms=8, seed=11)
    assert read_cif_crystal(str(p)).sg_number == 1      # by construction P1
    return p


@pytest.fixture(scope="module")
def p1_big(tmp_path_factory):
    n = AMORPHOUS_P1_ATOMS_MIN + 36                      # 100 atoms
    p = _synthetic_p1_cif(tmp_path_factory.mktemp("p1") / "p1_big.cif",
                          n_atoms=n, seed=12)
    spec = read_cif_crystal(str(p))
    assert spec.sg_number == 1 and spec.n_atoms_conventional == n
    return p


# --------------------------------------------------------------------------
# the 640-atom amorphous Cu test cell
# --------------------------------------------------------------------------

def test_glass_fixture_is_the_a3_cell():
    assert hashlib.sha256(GLASS.read_bytes()).hexdigest() == GLASS_SHA256
    spec = read_cif_crystal(str(GLASS))
    assert spec.sg_number == 1 and spec.n_atoms_conventional == 640


def test_glass_rejected_without_phase_kind():
    with pytest.raises(ConfigError) as ei:
        resolve_config(_raw(GLASS))
    msg = str(ei.value)
    assert "P1 cell with 640 atoms" in msg
    assert "phase_kind: amorphous" in msg
    assert "phase_kind: crystalline" in msg
    assert "Rule 30" in msg


def test_glass_amorphous_is_accepted():
    cfg = resolve_config(_raw(GLASS, phase_kind="amorphous"))
    assert cfg.crystal.space_group.number == 1
    assert cfg.crystal.phase_kind == "amorphous"


def test_glass_explicit_crystalline_is_accepted():
    cfg = resolve_config(_raw(GLASS, phase_kind="crystalline"))
    assert cfg.crystal.space_group.number == 1
    assert cfg.crystal.phase_kind == "crystalline"


def test_amorphous_refused_on_a_symmetric_cell(examples_dir):
    """Rule 30a: a cell with detected crystal symmetry is not a glass."""
    raw = _raw(examples_dir / "assets" / "TiNi.cif", phase_kind="amorphous")
    with pytest.raises(ConfigError, match=r"Rule 30a.*space group is 11"):
        resolve_config(raw)
    # a P1-HEADER export of a symmetric crystal is judged by its DETECTED group
    raw = _raw(examples_dir / "assets" / "TiO2_mp-390_conventional_standard.cif",
               phase_kind="amorphous")
    with pytest.raises(ConfigError, match=r"Rule 30a.*space group is 141"):
        resolve_config(raw)


def test_unknown_phase_kind_value_rejected(examples_dir):
    with pytest.raises(ConfigError):
        resolve_config(_raw(examples_dir / "assets" / "TiNi.cif",
                            phase_kind="glassy"))


# --------------------------------------------------------------------------
# detected vs declared group: P1-header exports must not be affected
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name,detected", [
    ("TiO2_mp-390_conventional_standard.cif", 141),    # anatase, I4_1/amd
    ("TiNi3.cif", 194),
])
def test_p1_header_but_higher_detected_symmetry_unaffected(
        examples_dir, name, detected):
    spec = read_cif_crystal(str(examples_dir / "assets" / name))
    assert spec.declared_sg_number == 1 and spec.sg_number == detected
    cfg = resolve_config(_raw(examples_dir / "assets" / name))
    assert cfg.crystal.space_group.number == detected
    assert cfg.crystal.phase_kind is None


def test_anatase_is_unaffected_even_when_the_threshold_is_below_its_size(
        examples_dir, monkeypatch):
    """Anatase has 12 atoms (< 64), so the plain test above cannot tell a rule
    that reads the detected group from one that reads the CIF HEADER (P1).
    Lower the threshold under the cell size: a header-based rule would trip."""
    monkeypatch.setattr(resolve_mod, "AMORPHOUS_P1_ATOMS_MIN", 4)
    cif = examples_dir / "assets" / "TiO2_mp-390_conventional_standard.cif"
    cfg = resolve_config(_raw(cif))
    assert cfg.crystal.space_group.number == 141
    # ... and the same lowered threshold does trip a genuinely P1 cell
    with pytest.raises(ConfigError, match="P1 cell with 640 atoms"):
        resolve_config(_raw(GLASS))


# --------------------------------------------------------------------------
# synthetic P1 crystals (generic positions, by construction)
# --------------------------------------------------------------------------

def test_small_p1_crystal_passes_without_phase_kind_and_runs(p1_small, tmp_path):
    raw = _raw(p1_small)
    raw["output"] = {"directory": str(tmp_path / "out")}
    cfg = resolve_config(raw)
    assert cfg.crystal.space_group.number == 1
    assert cfg.crystal.phase_kind is None
    res = run(cfg)
    assert res.gates.all_passed()


def test_large_p1_crystal_needs_phase_kind(p1_big):
    with pytest.raises(ConfigError, match=r"P1 cell with 100 atoms"):
        resolve_config(_raw(p1_big))
    cfg = resolve_config(_raw(p1_big, phase_kind="crystalline"))
    assert cfg.crystal.space_group.number == 1
    # the same cell may be declared amorphous instead (a P1 cell either way)
    assert resolve_config(_raw(p1_big, phase_kind="amorphous")
                          ).crystal.phase_kind == "amorphous"


def test_threshold_is_exclusive(tmp_path, monkeypatch):
    """'more than AMORPHOUS_P1_ATOMS_MIN atoms' -> N == MIN passes, N == MIN+1 trips."""
    n = 12
    monkeypatch.setattr(resolve_mod, "AMORPHOUS_P1_ATOMS_MIN", n)
    at = _synthetic_p1_cif(tmp_path / "n12.cif", n, seed=3)
    above = _synthetic_p1_cif(tmp_path / "n13.cif", n + 1, seed=4)
    assert resolve_config(_raw(at)).crystal.space_group.number == 1
    with pytest.raises(ConfigError, match=r"P1 cell with 13 atoms"):
        resolve_config(_raw(above))


# --------------------------------------------------------------------------
# multiphase blocks and the manual path
# --------------------------------------------------------------------------

def _cu_phase(name="cu", fraction=0.5):
    return {"name": name, "fraction": fraction, "crystal": {
        "space_group": {"number": 225}, "lattice": {"a": 3.615},
        "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]}}


def _two_phase(glass_extra=None):
    crystal = {"cif": {"file": str(GLASS)}}
    crystal.update(glass_extra or {})
    return {
        "seed": {"mode": "fixed", "value": 1},
        "box": {"lengths": [60.0, 60.0, 60.0], "periodic": [True, True, True]},
        "grains": {"number": 4},
        "phases": [_cu_phase(), {"name": "glass", "fraction": 0.5,
                                 "crystal": crystal}],
    }


def test_phase_block_glass_rejected_and_named():
    with pytest.raises(ConfigError, match=r"phases\[glass\]\.crystal.*P1 cell with 640"):
        resolve_config(_two_phase())
    cfg = resolve_config(_two_phase({"phase_kind": "amorphous"}))
    assert cfg.phases[1].crystal.phase_kind == "amorphous"
    cfg = resolve_config(_two_phase({"phase_kind": "crystalline"}))
    assert cfg.phases[1].crystal.phase_kind == "crystalline"
    assert cfg.phases[0].crystal.phase_kind is None


def _manual_p1(n_sites, **extra):
    rng = np.random.default_rng(5)
    sites = [{"element": "Cu", "coords": [float(x) for x in rng.random(3)]}
             for _ in range(n_sites)]
    crystal = {"space_group": {"number": 1},
               "lattice": {"a": 10.0, "b": 10.0, "c": 10.0,
                           "alpha": 80.0, "beta": 85.0, "gamma": 75.0},
               "wyckoff_sites": sites}
    crystal.update(extra)
    return {"seed": {"mode": "fixed", "value": 1},
            "box": {"lengths": [40.0, 40.0, 40.0],
                    "periodic": [True, True, True]},
            "grains": {"number": 4}, "crystal": crystal}


def test_manual_path_p1_follows_the_same_rule():
    resolve_config(_manual_p1(AMORPHOUS_P1_ATOMS_MIN))          # == MIN: ok
    with pytest.raises(ConfigError, match=r"P1 cell with 65 atoms"):
        resolve_config(_manual_p1(AMORPHOUS_P1_ATOMS_MIN + 1))
    cfg = resolve_config(_manual_p1(AMORPHOUS_P1_ATOMS_MIN + 1,
                                    phase_kind="crystalline"))
    assert cfg.crystal.phase_kind == "crystalline"
    # amorphous on the manual path: P1 declared -> accepted ...
    assert resolve_config(_manual_p1(5, phase_kind="amorphous")
                          ).crystal.phase_kind == "amorphous"
    # ... a declared group other than P1 -> Rule 30a
    raw = _manual_p1(5, phase_kind="amorphous")
    raw["crystal"]["space_group"] = {"number": 2}
    with pytest.raises(ConfigError, match=r"Rule 30a.*space group is 2"):
        resolve_config(raw)


# --------------------------------------------------------------------------
# provenance: an unset phase_kind leaves resolved_config byte-identical
# --------------------------------------------------------------------------

def test_unset_phase_kind_is_not_in_the_resolved_config(examples_dir):
    cfg = resolve_config(_raw(examples_dir / "assets" / "TiNi.cif"))
    dumped = yaml.safe_load(resolve_mod._config_yaml(cfg))
    assert "phase_kind" not in dumped["crystal"]
    assert "phase_kind" not in yaml.dump(cfg.model_dump(mode="json"))


def test_explicit_phase_kind_is_recorded_and_reloads():
    cfg = resolve_config(_raw(GLASS, phase_kind="crystalline"))
    dumped = yaml.safe_load(resolve_mod._config_yaml(cfg))
    assert dumped["crystal"]["phase_kind"] == "crystalline"
    again = resolve_config(dumped)
    assert again.crystal.phase_kind == "crystalline"
    assert resolve_mod.config_sha256(again) == resolve_mod.config_sha256(cfg)
