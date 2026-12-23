"""Commensurate mode end to end: reproduction of the small-N prototype structures, the hard
minimum-distance gate (independent PBC check), stacking-fault freedom (CNA), zero self-join, seeded
determinism and the LAMMPS header.

Reference numbers (atom counts, theory/audit verdicts, overlap-pair counts) are the rows of the small-N
study's CSVs (smalln_tier2_film.csv, smalln_tier2_n1.csv, smalln_tier2_n2.csv; local validation tooling,
not published with this repository), read from those files, not typed from memory.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from grainsmith.config.resolve import resolve_config
from grainsmith.errors import ConfigError
from grainsmith.pipeline import run
from tests.twins_commensurate_common import (
    A_CU,
    CUT,
    D111,
    D_NN,
    cna,
    hcp_layers_z,
    min_pbc_distance,
    raw,
)

LAYER_AREA = math.sqrt(3.0) / 2.0 * D_NN ** 2        # area per atom of a {111} layer


def gates(res):
    return {g.gate: g for g in res.gates.results()}


def go(tmp_path, comm, **kw):
    return run(resolve_config(raw(tmp_path, comm, **kw)))


def assert_gates_and_distance(res):
    g = gates(res)
    for gid in ("G7", "G8", "G27", "G28", "G29", "G30", "G32"):
        assert g[gid].passed, (gid, g[gid].message)
    L = np.array(res.config.box.lengths)
    # independent gate check (not the pipeline's own): minimum PBC distance >= overlap cutoff
    assert min_pbc_distance(res.atoms.pos, L) >= CUT - 1e-9
    rep = res.twins.report
    assert rep["n_registry_failures"] == 0 and rep["n_separation_below_smin"] == 0
    # m_min at creation is period-aware (lamella and matrix thickness of every family / stack domain)
    assert rep["n_creation_below_mmin"] == 0 or math.isnan(rep["creation_min_extent_layers"])
    if rep["n_families"]:
        assert rep["creation_min_extent_layers"] >= 3.0
    assert rep["identity_contacts"]["inherited"] == 0 and rep["identity_contacts"]["new_misfit"] == 0
    assert rep["final_identity_misfit_max_A"] < 1e-9


# ---- film: smalln_tier2_film.csv ---------------------------------------------------------
# (layers, n_atoms, cna_hcp, n_twin_planes) of the PASSING named cases (theory_periodic = audit_ok = True)
FILM_PASS = [
    ([6, 6, 6], 864, 96, 2), ([4, 5, 4], 624, 96, 2), ([3, 9, 3], 720, 96, 2),
    ([6, 3, 6, 3, 6], 1152, 192, 4), ([4, 7, 4, 7, 6], 1344, 192, 4),
    ([3, 6, 3, 6, 3, 6, 3], 1440, 288, 6),
]
# the FAILING named cases (theory_periodic = audit_ok = False)
FILM_FAIL = [[5, 5, 5], [4, 5, 5], [4, 4, 4], [7, 3, 4], [5, 5, 5, 5, 5], [4, 7, 4, 7, 5],
             [5, 5, 5, 5, 5, 5, 5]]


@pytest.mark.parametrize("layers,n_atoms,n_hcp,n_planes", FILM_PASS)
def test_film_reproduces_prototype_rows(tmp_path, layers, n_atoms, n_hcp, n_planes):
    res = go(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=layers))
    assert_gates_and_distance(res)
    assert len(res.atoms) == n_atoms and res.n_deleted == 0       # 4 V / a^3 exactly, nothing deleted
    L = np.array(res.config.box.lengths)
    c = cna(res.atoms.pos, L)
    assert int((c == 2).sum()) == n_hcp and int((c == 0).sum()) == 0
    z = hcp_layers_z(res.atoms.pos, L)
    assert len(z) == n_planes                                      # ONE hcp layer per twin plane
    gaps = np.diff(np.r_[z, z[0] + L[2]]) / D111
    assert gaps.min() > 2.999                                      # s >= 3: no ISF (s=1) / ESF (s=2)
    assert res.twins.report["film_alternating_sum_mod3"] == 0


@pytest.mark.parametrize("layers", FILM_FAIL)
def test_film_mod3_violations_are_refused_not_built(tmp_path, layers):
    with pytest.raises(ConfigError, match="mod-3"):
        resolve_config(raw(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=layers)))


def test_film_even_number_of_domains_is_a_periodic_nanotwin(tmp_path):
    """X|T|X|T with a twin plane ON the periodic boundary (not in the prototype study; verified by CNA)."""
    res = go(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=[6, 6]))
    assert_gates_and_distance(res)
    L = np.array(res.config.box.lengths)
    z = hcp_layers_z(res.atoms.pos, L)
    assert len(z) == 2 and np.diff(np.r_[z, z[0] + L[2]]).min() / D111 == pytest.approx(6.0, abs=1e-6)
    assert res.twins.report["min_mirror_separation"] == 6


def test_film_random_stack_is_seeded_and_periodic(tmp_path):
    comm = dict(kind="film", lateral_cells=[6, 4], n_domains=4, total_layers=40)
    tw = {"thickness": {"median_layers": 8, "sigma": 0.4}}
    a = go(tmp_path / "a", comm, seed=5, twins=tw)
    b = go(tmp_path / "b", comm, seed=5, twins=tw)
    c = go(tmp_path / "c", comm, seed=6, twins=tw)
    la, lb, lc = (r.twins.report["film_layers"] for r in (a, b, c))
    assert la == lb and sum(la) == 40 and len(la) == 4 and min(la) >= 3 and la != lc
    assert_gates_and_distance(a)


# ---- single crystal: smalln_tier2_n1.csv -------------------------------------------------
# (ncell, variant, period, thickness, offset, n_atoms) from the rows 'g0v<k>P<P>h<h>p<p>' of the single-family cases
SC_ROWS = [(6, "111", 6, 3, 3, 864), (7, "111", 7, 3, 2, 1372), (8, "111", 8, 3, 2, 2048),
           (6, "-111", 6, 3, 1, 864), (6, "1-11", 6, 3, 2, 864), (6, "11-1", 6, 3, 1, 864)]


@pytest.mark.parametrize("n,var,P,h,p,n_atoms", SC_ROWS)
def test_single_crystal_family_reproduces_prototype_rows(tmp_path, n, var, P, h, p, n_atoms):
    comm = dict(kind="single_crystal", cells=[n] * 3,
                families=[dict(grain=0, variant=var, period_layers=P, thickness_layers=h, offset_layers=p)])
    res = go(tmp_path, comm)
    assert_gates_and_distance(res)
    assert len(res.atoms) == n_atoms and res.n_deleted == 0
    L = np.array(res.config.box.lengths)
    c = cna(res.atoms.pos, L)
    assert int((c == 0).sum()) == 0                                # fcc + hcp only
    ct = res.twins.contacts
    area_coh = float(ct["area"][ct["label"] == "coherent_twin"].sum())
    assert int((c == 2).sum()) == round(area_coh / LAYER_AREA)    # hcp atoms = coherent twin-plane layers
    assert res.twins.report["share_identity_new_misfit"] == 0.0
    assert res.twins.report["f3_interface"] == pytest.approx(1.0)  # single family: every interface is coherent


def test_plain_single_crystal_is_a_perfect_crystal(tmp_path):
    res = go(tmp_path, dict(kind="single_crystal", cells=[6, 7, 8]))
    assert_gates_and_distance(res)
    assert len(res.atoms) == 4 * 6 * 7 * 8 and res.n_deleted == 0 and res.twins.n_pieces == 1
    assert min_pbc_distance(res.atoms.pos, res.config.box.lengths) == pytest.approx(D_NN)


# ---- self-join is zero BY DEFINITION; control: an incommensurate box is not ------------
def test_selfjoin_misfit_is_zero_in_commensurate_models_and_nonzero_otherwise(tmp_path):
    from grainsmith.tessellation.twins import crystallography as xtal
    for comm in (dict(kind="film", lateral_cells=[6, 4], layers=[6, 6, 6]),
                 dict(kind="single_crystal", cells=[9, 9, 9]),
                 dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5])):
        rep = go(tmp_path / comm["kind"], comm).twins.report
        assert rep["selfjoin_n_faces"] >= 3 and rep["selfjoin_eps0_max"] < 1e-9
        assert rep["final_identity_contacts_n"] >= 3 and rep["final_identity_misfit_max_A"] < 1e-9
        assert rep["identity_contacts"]["inherited"] == 0
    # a twinned stack of 13 layers is periodic only THROUGH its twin planes: the untwinned parent is
    # incommensurate along z (13 is not a multiple of 3) but the finished model has zero misfit
    rep = go(tmp_path / "f454", dict(kind="film", lateral_cells=[6, 4], layers=[4, 5, 4])).twins.report
    assert rep["selfjoin_eps0_max"] > 1.0 and rep["final_identity_misfit_max_A"] < 1e-9
    # control: the same lattice rotated by 15 deg about z in a 10-cell box is incommensurate
    th = math.radians(15.0)
    R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1.0]])
    eps = np.linalg.norm(xtal.misfit_vector_lab(R, np.array([10 * A_CU, 0, 0]), A_CU))
    assert eps > 0.2


# ---- bicrystal: smalln_tier2_n2.csv ------------------------------------------------------
# (sigma, boundary_plane, lateral_multiples, atoms before removal, t_scan_overlap_pairs, Ly, Lz, disorientation)
BI_PLAIN = [(5, (3, 1), (3, 5), 1500, 30, 17.147451, 18.075, 36.8699),
            (13, (5, 1), (2, 5), 1560, 40, 18.432956, 18.075, 22.6199),
            (17, (4, 1), (1, 5), 1360, 20, 14.905027, 18.075, 28.0725)]


@pytest.mark.parametrize("sigma,hk,mult,n_gen,pairs,Ly,Lz,dis", BI_PLAIN)
def test_plain_bicrystals_reproduce_prototype_rows(tmp_path, sigma, hk, mult, n_gen, pairs, Ly, Lz, dis):
    res = go(tmp_path, dict(kind="bicrystal", boundary_plane=[hk[0], hk[1], 0], sigma=sigma,
                            lateral_multiples=list(mult)))
    assert_gates_and_distance(res)
    L = res.config.box.lengths
    assert L[1] == pytest.approx(Ly, abs=1e-5) and L[2] == pytest.approx(Lz, abs=1e-5)
    assert res.n_generated == n_gen
    assert res.twins.report["translation_scan_overlap_pairs"] == pairs          # same deterministic scan
    assert 0 < res.n_deleted <= pairs                                           # only the two boundaries delete
    rows = list(csv.DictReader(open(Path(res.outdir) / "boundaries.csv", encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["csl_sigma"].rstrip("ab") == str(sigma)                # Sigma from boundaries.csv
    assert float(rows[0]["misorientation_deg"]) == pytest.approx(dis, abs=1e-3)
    assert min_pbc_distance(res.atoms.pos, L) >= CUT - 1e-9


def test_bicrystal_with_internal_twin_families(tmp_path):
    comm = dict(kind="bicrystal", boundary_plane=[3, 1, 0], lateral_multiples=[6, 6], families=[
        dict(grain=0, variant="111", period_layers=6, thickness_layers=3, offset_layers=0),
        dict(grain=1, variant="-111", period_layers=6, thickness_layers=3, offset_layers=2)])
    res = go(tmp_path, comm)
    assert_gates_and_distance(res)
    assert res.n_generated == 3600 and np.allclose(res.config.box.lengths[:2], [57.158169, 34.294901], atol=1e-5)
    rep = res.twins.report
    assert rep["n_coherent_contacts"] > 0 and rep["share_incoherent_S3"] == 0.0
    # no atom is deleted across a purely coherent boundary (G28), and every coherent contact is in registry
    g = gates(res)["G28"]
    assert g.passed and g.measured == 0


def test_translation_can_be_given_explicitly(tmp_path):
    comm = dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5], grain2_translation=[0.25, 0.0, 0.5])
    res = go(tmp_path, comm)
    assert res.twins.report["translation_mode"] == "explicit"
    assert min_pbc_distance(res.atoms.pos, res.config.box.lengths) >= CUT - 1e-9


# ---- seeded random families ---------------------------------------------------------------
def test_random_families_are_seeded_and_gated(tmp_path):
    comm = dict(kind="single_crystal", cells=[9, 9, 9], random_families=dict(n_families=3, trials=60))
    a = go(tmp_path / "a", comm, seed=3)
    b = go(tmp_path / "b", comm, seed=3)
    c = go(tmp_path / "c", comm, seed=4)
    assert a.twins.report["families"] == b.twins.report["families"]
    assert a.twins.report["geometry_sha256_16"] == b.twins.report["geometry_sha256_16"]
    assert np.array_equal(a.atoms.pos, b.atoms.pos)
    assert a.twins.report["n_families"] >= 1
    assert_gates_and_distance(a)
    assert_gates_and_distance(c)


# ---- determinism, jobs invariance, LAMMPS header -------------------------------------------
def test_same_seed_bit_identical_and_jobs_invariant(tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    files = ("grains.csv", "boundaries.csv", "twins_contacts.csv", "twins_report.csv",
             "twins_report.md", "model.lmp", "METHODS.md", "resolved_config.yaml")
    comm = dict(kind="bicrystal", boundary_plane=[3, 1, 0], lateral_multiples=[6, 6],
                random_families=dict(n_families=2, trials=40))
    runs = []
    for jobs in (1, 1, 2):
        res = run(resolve_config(raw(tmp_path, comm, seed=9)), jobs=jobs)
        runs.append((res.atoms.pos.copy(), res.twins.report["geometry_sha256_16"],
                     {f: (Path(res.outdir) / f).read_bytes() for f in files}))
    for other in runs[1:]:
        assert np.array_equal(runs[0][0], other[0]) and runs[0][1] == other[1]
        for f in files:
            assert runs[0][2][f] == other[2][f], f


def test_lammps_header_is_orthogonal_and_consistent(tmp_path):
    res = go(tmp_path, dict(kind="film", lateral_cells=[6, 4], layers=[6, 6, 6]))
    txt = (Path(res.outdir) / "model.lmp").read_text(encoding="utf-8")
    head = txt.split("Atoms")[0]
    assert " xy xz yz" not in head                                  # orthogonal geometry, no tilt line
    L = res.config.box.lengths
    for ax, key in enumerate(("xlo xhi", "ylo yhi", "zlo zhi")):
        line = next(ln for ln in head.splitlines() if ln.rstrip().endswith(key))
        lo, hi = (float(v) for v in line.split()[:2])
        assert hi - lo == pytest.approx(L[ax], rel=1e-9) and lo == pytest.approx(0.0, abs=1e-12)
    assert "atom_style atomic" in txt or "# atom_style: atomic" in txt.lower() or "atomic" in head.lower()
    assert f"{len(res.atoms)} atoms" in head


def test_outputs_and_methods_text_describe_commensurate_geometry(tmp_path):
    res = go(tmp_path, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5]))
    out = Path(res.outdir)
    md = (out / "twins_report.md").read_text(encoding="utf-8")
    assert "commensurate mode" in md and "Sigma5" in md and "G32 self-join misfit" in md
    methods = (out / "METHODS.md").read_text(encoding="utf-8")
    assert "COMMENSURATE" in methods and "Grain centres were placed" not in methods
    assert "drawn Haar-uniformly" not in methods
    g = gates(res)
    assert g["G31"].passed and "n/a" in g["G31"].message
