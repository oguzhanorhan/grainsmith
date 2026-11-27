"""End-to-end coherent-twin runs: outputs, gates, atomistic checks, determinism."""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial import cKDTree

from grainsmith.atoms.fill import AtomBlock, fill_grains
from grainsmith.config.resolve import resolve_config
from grainsmith.io.reports import GRAINS_COLUMNS
from grainsmith.pipeline import run
from grainsmith.rng import make_rng
from grainsmith.tessellation.twins.builder import build_exact
from tests.twins_common import A_CU, make_flat, params

D_NN = A_CU / np.sqrt(2.0)
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "twins" / "cu_hplus_twins.yaml"


def raw_config(tmp_path, family="power", box=80.0, n=6, **twins):
    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    raw["meta"]["verbose"] = 0
    raw["box"]["lengths"] = [box] * 3
    raw["grains"]["number"] = n
    raw["analysis"] = {"gb_character": True, "csl": True}
    raw["output"]["directory"] = str(tmp_path / "out")
    raw["twins"].update(twins)
    if family == "flat":
        raw["grains"].pop("size_distribution")
    elif family == "additive":
        raw["grains"].pop("size_distribution")
        raw["boundaries"] = {"geometry": "curved",
                             "curved": {"method": "additive_weights", "weight_sigma": 3.0},
                             "overlap_removal": raw["boundaries"]["overlap_removal"]}
        raw["analysis"] = {"gb_character": False, "csl": False}
    return raw


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def min_pbc_distance(pos, L):
    tree = cKDTree(np.mod(pos, L), boxsize=L)
    d, _ = tree.query(np.mod(pos, L), k=2)
    return float(d[:, 1].min())


@pytest.mark.parametrize("family", ["flat", "power"])
def test_pipeline_polytope_families(tmp_path, family):
    res = run(resolve_config(raw_config(tmp_path, family)))
    g = {r.gate: r for r in res.gates.results()}
    for gid in ("G7", "G27", "G28", "G29", "G30"):
        assert g[gid].passed, (gid, g[gid].message)
    assert res.gates.all_passed()
    tw = res.twins.report
    assert abs(tw["f3_coherent"] - 0.30) <= 2e-3 and tw["n_registry_failures"] == 0
    # the final gate: minimum interatomic distance INCLUDING periodic images >= overlap cutoff
    cutoff = 0.85 * D_NN
    L = np.array([80.0] * 3)
    assert min_pbc_distance(res.atoms.pos, L) >= cutoff - 1e-9
    # outputs
    out = Path(res.outdir)
    grains = read_csv(out / "grains.csv")
    assert list(grains[0])[:len(GRAINS_COLUMNS)] == GRAINS_COLUMNS
    assert {"parent_envelope_id", "generation", "twin_role", "twin_plane_hkl",
            "lamella_layers", "mirror_separation"} <= set(grains[0])
    assert len(grains) == res.twins.n_pieces and {int(r["parent_envelope_id"]) for r in grains} == set(range(6))
    bnd = read_csv(out / "boundaries.csv")
    assert {"coherent", "coherent_area_A2", "boundary_type", "sigma_exact"} <= set(bnd[0])
    coh = [r for r in bnd if r["coherent"] == "True"]
    assert coh and all(r["boundary_type"] == "coherent_twin" and r["sigma_exact"] == "3" for r in coh)
    assert sum(int(r["n_overlap_deleted"]) for r in coh) == 0      # no atom deleted across a coherent plane
    for f in ("twins_report.csv", "twins_report.md", "twins_contacts.csv", "METHODS.md"):
        assert (out / f).is_file()
    assert "coherent {111}" in (out / "METHODS.md").read_text(encoding="utf-8")
    # LAMMPS: orthogonal box, no tilt line, atom_style unchanged
    lmp = (out / "cu_hplus_twins.lmp").read_text(encoding="utf-8")
    assert "xy xz yz" not in lmp and "xlo xhi" in lmp and "atomic" in lmp.splitlines()[0:20].__str__() + lmp[:2000]


def test_atoms_before_overlap_removal_have_no_pair_below_cutoff_across_coherent_faces():
    """Atomistic check of the construction itself (before any overlap deletion): pairs closer
    than 0.85 d_nn never occur between two pieces whose boundary is purely coherent."""
    tess, q, L, rng = make_flat(5, 75.0, 2, True)
    r = build_exact(tess, q, params(f3_target=None, budget=__import__(
        "grainsmith.tessellation.twins.params", fromlist=["Budget"]).Budget(max_candidates=400)), rng)
    frac = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    rngs = make_rng(1).occupancy_streams(r.n_pieces)
    blocks = fill_grains(r.tess, frac, ["Cu"] * 4, [None] * 4, A_CU * np.eye(3), r.quats, L,
                         [True] * 3, rngs=rngs, store_margin=False, a_clip=0.0, jobs=1)
    atoms = AtomBlock.concatenate(blocks)
    pos = np.mod(atoms.pos, L)
    tree = cKDTree(pos, boxsize=L)
    pairs = tree.query_pairs(0.85 * D_NN, output_type="ndarray")
    gi, gj = atoms.grain[pairs[:, 0]], atoms.grain[pairs[:, 1]]
    ct = r.contacts
    area = {}
    for a, b, ar, lab in zip(ct["a"], ct["b"], ct["area"], ct["label"], strict=True):
        k = (min(a, b), max(a, b))
        d = area.setdefault(k, [0.0, 0.0])
        d[0] += ar
        d[1] += ar if lab == "coherent_twin" else 0.0
    pure = {k for k, (t, c) in area.items() if k[0] != k[1] and c >= t * (1 - 1e-12)}
    assert pure, "no purely coherent piece pair in this model"
    bad = [(int(a), int(b)) for a, b in zip(gi, gj, strict=True) if (min(a, b), max(a, b)) in pure]
    assert bad == []
    # whole-model sanity: all overlapping pairs belong to non-coherent boundaries (or none)
    assert all((min(a, b), max(a, b)) not in pure for a, b in zip(gi, gj, strict=True))


def test_same_seed_bit_identical_outputs_and_jobs_invariant(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")      # freeze the provenance timestamp
    files = ("grains.csv", "boundaries.csv", "twins_contacts.csv", "twins_report.csv",
             "twins_report.md", "cu_hplus_twins.lmp", "METHODS.md")
    runs = []
    for jobs in (1, 1, 2):                                      # same output directory: the config hash is in the headers
        res = run(resolve_config(raw_config(tmp_path, "flat", box=70.0, n=5)), jobs=jobs)
        runs.append((res.atoms.pos.copy(), res.twins.report["geometry_sha256_16"],
                     {f: (Path(res.outdir) / f).read_bytes() for f in files}))
    for other in runs[1:]:
        assert np.array_equal(runs[0][0], other[0])
        assert runs[0][1] == other[1]
        for f in files:
            assert runs[0][2][f] == other[2][f], f


def test_no_twins_run_has_no_twin_outputs_and_unchanged_grain_columns(tmp_path):
    raw = raw_config(tmp_path, "flat", box=60.0, n=4)
    del raw["twins"]
    res = run(resolve_config(raw))
    out = Path(res.outdir)
    assert not list(out.glob("twins_*")) and res.twins is None
    assert list(read_csv(out / "grains.csv")[0]) == GRAINS_COLUMNS
    assert "\ntwins:" not in (out / "resolved_config.yaml").read_text(encoding="utf-8")
    assert "G27" not in {r.gate for r in res.gates.results()}


def test_pipeline_capacity_and_summary_rows(tmp_path):
    res = run(resolve_config(raw_config(tmp_path, "flat", f3_target="capacity",
                                        budget={"max_candidates": 300})))
    rows = read_csv(Path(res.outdir) / "summary.csv")
    tw = {r["key"]: r["value"] for r in rows if r["section"] == "twins"}
    assert tw["f3_target"] == "capacity" and float(tw["f3_coherent"]) > 0.2
    gates = {r["key"] for r in rows if r["section"] == "gates"}
    assert {"G27", "G28", "G29", "G30", "G31", "G32"} <= gates
