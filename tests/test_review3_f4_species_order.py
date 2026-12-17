"""Regression tests for w13-f4: the species of a mixed site do not depend on the YAML order.

A ``wyckoff_sites`` entry whose ``element`` is a mapping (``{Cu: 0.9, Ni: 0.1}``) draws the species
of every atom of that site with ``rng.choice``.  The draw used to follow the order in which the
mapping was written, while ``resolved_config.yaml`` and ``config_sha256`` list the keys sorted: two
spellings of one composition shared a ``config_sha256`` but placed the species differently, and a
re-run from ``resolved_config.yaml`` could not regenerate a run written in another order.  The draw
now runs over the species sorted by symbol (probabilities permuted along), so

* an alphabetically written mapping draws exactly as before, and
* any other order draws as its alphabetical spelling.

Only the order of the draw changes: LAMMPS atom types stay the alphabetical order of the species
present (``io.lammps.species_type_map``), which is asserted here as well.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from grainsmith.atoms.fill import fill_grain
from grainsmith.config.resolve import config_sha256, resolve_config
from grainsmith.crystal.cell import cell_matrix
from grainsmith.pipeline import run
from grainsmith.tessellation.flat import FlatTessellation

_A = 3.0
_Q_ID = np.array([1.0, 0.0, 0.0, 0.0])
_FRAC_ONE_SITE = np.array([[0.0, 0.0, 0.0]])


def _rng(seed: int = 5) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def _fill(occ: dict[str, float], seed: int = 5):
    """One grain, one lattice site per cell (simple cubic, 6^3 cells), the given occupancy."""
    n_cells = 6
    L = np.array([n_cells * _A] * 3)
    tess = FlatTessellation(np.array([[0.47, 0.52, 0.49]]) * L, L, [True, True, True])
    A = cell_matrix(_A, _A, _A, 90.0, 90.0, 90.0)
    return fill_grain(0, tess, _FRAC_ONE_SITE, ["Cu"], [occ], A, _Q_ID, L, [True, True, True], _rng(seed))


def _reference_draw(symbols: list[str], probs: list[float], count: int, seed: int = 5) -> np.ndarray:
    """The draw of an alphabetically written mapping as it was before the change."""
    p = np.array(probs, dtype=np.float64)
    p /= p.sum()
    return _rng(seed).choice(symbols, size=count, p=p)


# --------------------------------------------------------------------------- fill level

def test_alphabetical_mapping_draws_as_before():
    """The alphabetically written mapping is the reference draw: nothing moves for existing configs."""
    block = _fill({"Cu": 0.9, "Ni": 0.1})
    ref = _reference_draw(["Cu", "Ni"], [0.9, 0.1], len(block))
    assert np.array_equal(block.species, ref)
    assert {"Cu", "Ni"} <= set(block.species.tolist())  # the draw is not degenerate


def test_reversed_mapping_draws_as_its_alphabetical_spelling():
    alpha = _fill({"Cu": 0.9, "Ni": 0.1})
    reverse = _fill({"Ni": 0.1, "Cu": 0.9})
    assert np.array_equal(alpha.species, reverse.species)
    assert np.array_equal(alpha.pos, reverse.pos)


@pytest.mark.parametrize("order", [
    ("Au", "Cu", "Ni"), ("Au", "Ni", "Cu"), ("Cu", "Au", "Ni"),
    ("Cu", "Ni", "Au"), ("Ni", "Au", "Cu"), ("Ni", "Cu", "Au"),
])
def test_three_species_every_order_gives_the_alphabetical_draw(order):
    fractions = {"Au": 0.5, "Cu": 0.3, "Ni": 0.2}
    block = _fill({sp: fractions[sp] for sp in order})
    ref = _reference_draw(["Au", "Cu", "Ni"], [0.5, 0.3, 0.2], len(block))
    assert np.array_equal(block.species, ref)


# ------------------------------------------------------------------------- pipeline level

def _raw(element: dict[str, float], outdir: Path) -> dict:
    """A small mixed-site run: ~30 A box, 2 grains, Cu-Ni on the 4a site of Fm-3m."""
    return {
        "meta": {"title": "mixed site order", "verbose": 0},
        "seed": {"mode": "fixed", "value": 4711},
        "box": {"lengths": [30.0, 30.0, 30.0], "periodic": [True, True, True], "vacuum": 0.0},
        "grains": {"number": 2, "min_seed_distance": "auto", "lloyd_iterations": 0},
        "crystal": {
            "space_group": {"number": 225},
            "lattice": {"a": 3.606},
            "wyckoff_sites": [{"element": element, "coords": [0.0, 0.0, 0.0], "letter": "a"}],
        },
        "orientation": {"scheme": "random_uniform"},
        "boundaries": {
            "geometry": "flat",
            "overlap_removal": {"enabled": True, "cutoff": "0.85*d_nn", "policy": "delete_shallower"},
        },
        "analysis": {"voxel_grid": "auto", "gb_character": False, "csl": False, "per_atom_margin": False},
        "output": {
            "directory": str(outdir),
            "lammps": {"filename": "polycrystal.data", "atom_style": "molecular"},
            "xyz": {"enabled": False},
            "gnuplot": {"enabled": False},
            "mesh": {"enabled": False},
        },
    }


def _body(outdir: Path) -> list[str]:
    """The LAMMPS data file without its first line (the provenance header: timestamp, digests)."""
    return (Path(outdir) / "polycrystal.data").read_text(encoding="utf-8").splitlines()[1:]


def _written_keys(raw: dict) -> list[str]:
    return list(raw["crystal"]["wyckoff_sites"][0]["element"])


def test_yaml_order_does_not_change_the_model(tmp_path: Path):
    alpha = _raw({"Cu": 0.9, "Ni": 0.1}, tmp_path / "alpha")
    reverse = _raw({"Ni": 0.1, "Cu": 0.9}, tmp_path / "reverse")
    assert _written_keys(alpha) == ["Cu", "Ni"]
    assert _written_keys(reverse) == ["Ni", "Cu"]

    # the configuration digest does not tell the spellings apart (same output directory string)
    same_dir = tmp_path / "same_dir"
    assert (config_sha256(resolve_config(_raw({"Cu": 0.9, "Ni": 0.1}, same_dir)))
            == config_sha256(resolve_config(_raw({"Ni": 0.1, "Cu": 0.9}, same_dir))))

    res_a = run(resolve_config(alpha))
    res_r = run(resolve_config(reverse))

    species_a = np.asarray(res_a.atoms.species)
    assert {"Cu", "Ni"} <= set(species_a.tolist())  # the mixed site really is mixed
    assert np.array_equal(species_a, np.asarray(res_r.atoms.species))
    assert np.array_equal(res_a.atoms.pos, res_r.atoms.pos)
    assert _body(res_a.outdir) == _body(res_r.outdir)
    # atom types come from the alphabetical order of the species present, not from the draw
    assert "# type 1 = Cu" in (Path(res_r.outdir) / "polycrystal.data").read_text(encoding="utf-8")


def test_rerun_from_resolved_config_regenerates_the_model(tmp_path: Path):
    first = run(resolve_config(_raw({"Ni": 0.1, "Cu": 0.9}, tmp_path / "first")))

    # resolved_config.yaml lists the species alphabetically whatever the input order was
    raw_back = yaml.safe_load((Path(first.outdir) / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert _written_keys(raw_back) == ["Cu", "Ni"]

    raw_again = copy.deepcopy(raw_back)
    raw_again["output"]["directory"] = str(tmp_path / "second")
    second = run(resolve_config(raw_again))

    assert np.array_equal(first.atoms.species, second.atoms.species)
    assert np.array_equal(first.atoms.pos, second.atoms.pos)
    assert _body(first.outdir) == _body(second.outdir)
