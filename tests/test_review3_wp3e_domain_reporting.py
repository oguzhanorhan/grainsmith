"""summary.csv and METHODS name the crystal domains of a twinned microstructure.

The grain statistics of a twin run count crystal domains (pieces joined by ``identity_perfect`` contacts are one
crystal), while ``grains,number``, grains.csv and the atom files count the construction pieces.  A run with a domain
of several pieces says so: summary.csv carries ``grains,n_crystal_domains`` and METHODS.md names both numbers.  Runs
whose domains are all single pieces (every non-twin run, the commensurate film) are unchanged.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "twins"


def _run_example(tmp_path, name):
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    raw = yaml.safe_load((EXAMPLES / name).read_text(encoding="utf-8"))
    raw["meta"]["verbose"] = 0
    raw["output"]["directory"] = str(tmp_path / "out")
    return run(resolve_config(raw))


def _summary(res):
    with open(Path(res.outdir) / "summary.csv", newline="") as fh:
        return {(r["section"], r["key"]): r["value"] for r in csv.DictReader(fh)}


@pytest.fixture(scope="module")
def sc9(tmp_path_factory):
    return _run_example(tmp_path_factory.mktemp("sc9"), "cu_commensurate_single_crystal_twins.yaml")


def test_summary_names_the_crystal_domains_next_to_the_pieces(sc9):
    rows = _summary(sc9)
    assert rows[("grains", "number")] == "7"                       # pieces: grains.csv rows, atom grain ids
    assert rows[("grains", "n_crystal_domains")] == "2"            # the unit of the grain statistics
    keys = list(rows)
    assert keys.index(("grains", "n_crystal_domains")) == keys.index(("grains", "number")) + 1


def test_methods_names_the_crystal_domains_of_the_pieces(sc9):
    text = (Path(sc9.outdir) / "METHODS.md").read_text(encoding="utf-8")
    assert "The 7 twin pieces form 2 crystal domains" in text
    assert "statistics.csv" in text.split("The 7 twin pieces form 2 crystal domains", 1)[1].split("\n", 1)[0]


def test_a_run_without_a_multi_piece_domain_has_neither(tmp_path):
    res = _run_example(tmp_path, "cu_commensurate_film.yaml")
    assert ("grains", "n_crystal_domains") not in _summary(res)
    assert "crystal domains" not in (Path(res.outdir) / "METHODS.md").read_text(encoding="utf-8")
