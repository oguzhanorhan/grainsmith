"""Per-atom twin identification: molecule id = parent*TWIN_ID_BASE + twin index (twin runs).

Covers the encoding, the orientation-based twin index (k = 0 for near / far / twice-reflected
pieces that carry the parent lattice), the capacity guard, the LAMMPS / extxyz / grains.csv
outputs of every twin code path (sampled, polytope, commensurate) and the byte identity of
twin-free output.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")          # sampled engine

from grainsmith.atoms.fill import AtomBlock
from grainsmith.config.resolve import resolve_config
from grainsmith.constants import TWIN_ID_BASE, TWIN_PARENT_ORIENTATION_TOL_DEG
from grainsmith.errors import ConfigError
from grainsmith.io import Provenance, gate_g10_lammps, parse_lammps, write_extxyz, write_lammps
from grainsmith.pipeline import run
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins import ids
from tests.test_twins_pipeline import raw_config
from tests.twins_commensurate_common import raw as comm_raw

PROV = Provenance(version="0.1.0", timestamp_iso="2026-06-11T00:00:00Z", seed=42,
                  config_sha256="abcdef012345" + "0" * 52,
                  provenance_sha256="fedcba987654" + "0" * 52, title="twin id test")
L = np.array([20.0, 20.0, 20.0])


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rot_z(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---- encoding / decoding / numbering --------------------------------------------------------
def test_constant_and_roundtrip():
    assert TWIN_ID_BASE == 1000
    p = np.array([1, 1, 2, 17, 300])
    k = np.array([0, 2, 1, 999, 0])
    code = ids.encode(p, k)
    assert code.tolist() == [1000, 1002, 2001, 17999, 300000]
    p2, k2 = ids.decode(code)
    assert p2.tolist() == p.tolist() and k2.tolist() == k.tolist()
    assert ids.labels(p, k) == ["1_0", "1_2", "2_1", "17_999", "300_0"]
    assert ids.labels([1], [2]) == ["1_2"] and int(ids.encode([1], [2])[0]) == 1002


def test_parent_orientation_decided_by_orientation_not_role():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(3, 3))
    R0, _ = np.linalg.qr(A)
    if np.linalg.det(R0) < 0:
        R0[:, 0] *= -1
    v = xtal.VARIANTS[0].astype(float)
    v2 = xtal.VARIANTS[2].astype(float)
    Rt = R0 @ xtal.rot180(v)                       # twin of the parent
    R_twice = Rt @ xtal.rot180(v)                  # reflected twice through the same plane family
    R_sym = R0 @ xtal.CUBIC_O[7]                   # same lattice, symmetry-equivalent rotation
    R_s9 = Rt @ xtal.rot180(v2)                    # second-generation Sigma9 orientation
    R = np.array([R0, Rt, R_twice, R_sym, R_s9, Rt])
    dis = ids.parent_disorientation_deg(R, np.broadcast_to(R0, R.shape))
    assert dis[0] < 1e-9 and dis[2] < 1e-6 and dis[3] < 1e-6        # parent orientation
    assert dis[1] == pytest.approx(60.0, abs=1e-6) and dis[4] > 1.0   # twin, Sigma9
    assert TWIN_PARENT_ORIENTATION_TOL_DEG > 1e-9
    k = ids.assign_twin_index(np.zeros(6, dtype=int), dis)
    assert k.tolist() == [0, 1, 0, 0, 2, 3]


def test_twin_index_numbered_per_parent_in_piece_order():
    trd = np.array([0, 0, 1, 0, 1, 2, 1])
    dis = np.array([0.0, 60.0, 0.0, 60.0, 60.0, 0.0, 60.0])
    k = ids.assign_twin_index(trd, dis)
    assert k.tolist() == [0, 1, 0, 2, 1, 0, 2]
    assert ids.encode(trd + 1, k).tolist() == [1000, 1001, 2000, 1002, 2001, 3000, 2002]


def test_capacity_guard():
    trd = np.zeros(TWIN_ID_BASE, dtype=int)             # TWIN_ID_BASE twin pieces -> k_max = BASE
    dis = np.full(TWIN_ID_BASE, 60.0)
    k = ids.assign_twin_index(trd, dis)
    assert k.max() == TWIN_ID_BASE
    with pytest.raises(ConfigError, match="TWIN_ID_BASE"):
        ids.check_capacity(trd, k)
    ids.check_capacity(trd[:-1], k[:-1])                       # k_max = TWIN_ID_BASE - 1 is fine
    with pytest.raises(ConfigError, match="32-bit"):
        ids.check_capacity(np.array([3_000_000]), np.array([0]))


# ---- writers ---------------------------------------------------------------------------------
def _block():
    return AtomBlock(
        pos=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 1.0], [10.0, 10.0, 10.0], [19.5, 0.2, 7.0],
                      [7.0, 7.0, 7.0]]),
        species=np.array(["Cu"] * 5, dtype="U2"),
        grain=np.array([0, 1, 2, 2, 3], dtype=np.int32))


MOL = np.array([1000, 1001, 2000, 1002])                  # per grain / piece


def test_lammps_twin_codes_header_and_gate(tmp_path):
    atoms = _block()
    path = tmp_path / "t.lmp"
    write_lammps(path, atoms, L, [True] * 3, "molecular", PROV, mol_of_grain=MOL)
    parsed = parse_lammps(path)
    assert parsed["mol"].tolist() == [1000, 1001, 2000, 2000, 1002]
    text = path.read_text()
    assert "molecule id = parent grain number * 1000 + twin index" in text.splitlines()[1]
    assert "twin index 0 = parent orientation" in text.splitlines()[1]
    for mode in ("full", "sampled"):
        ok = gate_g10_lammps(path, atoms, L, [True] * 3, 0.0, "molecular", mode=mode,
                             mol_of_grain=MOL)
        assert ok.passed, ok.message
        bad = gate_g10_lammps(path, atoms, L, [True] * 3, 0.0, "molecular", mode=mode)
        assert not bad.passed                                 # grain+1 contract no longer holds
    atoms_only = tmp_path / "a.lmp"                           # atomic style: no molecule column
    write_lammps(atoms_only, atoms, L, [True] * 3, "atomic", PROV, mol_of_grain=MOL)
    assert parse_lammps(atoms_only)["mol"] is None


def test_lammps_without_twin_codes_is_unchanged(tmp_path):
    atoms = _block()
    a, b = tmp_path / "a.lmp", tmp_path / "b.lmp"
    write_lammps(a, atoms, L, [True] * 3, "molecular", PROV)
    write_lammps(b, atoms, L, [True] * 3, "molecular", PROV,
                 mol_of_grain=np.arange(4) + 1)
    la, lb = a.read_text().splitlines(), b.read_text().splitlines()
    assert "(molecule id = grain id, 1-based)" in la[1]
    assert la[0] == lb[0] and la[2:] == lb[2:]                 # only the comment line differs
    assert parse_lammps(a)["mol"].tolist() == [1, 2, 3, 3, 4]


def test_extxyz_columns_and_parallel_identity(tmp_path, monkeypatch):
    atoms = _block()
    tw = dict(parent_grain=np.array([1, 1, 2, 1]), twin_id=np.array([0, 1, 0, 2]))
    p1 = tmp_path / "t.extxyz"
    write_extxyz(p1, atoms, L, [True] * 3, PROV, twin_ids=tw)
    lines = p1.read_text().splitlines()
    assert "Properties=species:S:1:pos:R:3:grain:I:1:parent_grain:I:1:twin_id:I:1 " in lines[1]
    # only the species column is a string (grain_twin is a grains.csv label, not an extxyz column)
    assert lines[1].split("Properties=")[1].split()[0].split(":")[1::3] == ["S", "R", "I", "I", "I"]
    rows = [r.split() for r in lines[2:]]
    assert [r[4:] for r in rows] == [["0", "1", "0"], ["1", "1", "1"], ["2", "2", "0"],
                                     ["2", "2", "0"], ["3", "1", "2"]]
    import grainsmith.io.lammps as _l
    import grainsmith.io.xyz as _x
    monkeypatch.setattr(_x, "WRITE_CHUNK", 2)
    monkeypatch.setattr(_l, "WRITE_CHUNK", 2)
    p2 = tmp_path / "t2.extxyz"
    write_extxyz(p2, atoms, L, [True] * 3, PROV, twin_ids=tw, jobs=2)
    assert p1.read_bytes() == p2.read_bytes()
    m1, m2 = tmp_path / "m1.lmp", tmp_path / "m2.lmp"
    write_lammps(m1, atoms, L, [True] * 3, "molecular", PROV, mol_of_grain=MOL)
    write_lammps(m2, atoms, L, [True] * 3, "molecular", PROV, mol_of_grain=MOL, jobs=2)
    assert m1.read_bytes() == m2.read_bytes()
    # no twin ids -> the column set of a twin-free run
    p0 = tmp_path / "n.extxyz"
    write_extxyz(p0, atoms, L, [True] * 3, PROV)
    assert "Properties=species:S:1:pos:R:3:grain:I:1 " in p0.read_text().splitlines()[1]
    assert len(p0.read_text().splitlines()[2].split()) == 5


def test_extxyz_readable_by_ase(tmp_path):
    ase_io = pytest.importorskip("ase.io")
    atoms = _block()
    tw = dict(parent_grain=np.array([1, 1, 2, 1]), twin_id=np.array([0, 1, 0, 2]))
    p = tmp_path / "t.extxyz"
    write_extxyz(p, atoms, L, [True] * 3, PROV, twin_ids=tw)
    a = ase_io.read(p, format="extxyz")
    assert a.arrays["grain"].tolist() == [0, 1, 2, 2, 3]
    assert a.arrays["parent_grain"].tolist() == [1, 1, 2, 2, 1]
    assert a.arrays["twin_id"].tolist() == [0, 1, 0, 0, 2]
    assert "grain_twin" not in a.arrays                      # a string column: not in the extxyz file


# ---- pipeline: every twin code path --------------------------------------------------------
def _molecular(raw, tmp_path):
    raw["output"]["lammps"] = {"filename": "m.lmp", "atom_style": "molecular", "g10_readback": "full"}
    raw["output"]["xyz"] = {"enabled": True}
    raw["meta"]["verbose"] = 0
    return raw


def _check_run(res):
    """Everything the user relies on: per-atom code == grains.csv code == decode(parent, k)."""
    out = Path(res.outdir)
    tw = res.twins
    gr = read_csv(out / "grains.csv")
    assert len(gr) == tw.n_pieces
    assert list(gr[0])[-3:] == ["twin_id", "molecule_id", "grain_twin"]
    mol_g = np.array([int(r["molecule_id"]) for r in gr])
    k_g = np.array([int(r["twin_id"]) for r in gr])
    par_g = np.array([int(r["parent_envelope_id"]) for r in gr]) + 1
    assert np.array_equal(mol_g, par_g * TWIN_ID_BASE + k_g)
    assert [r["grain_twin"] for r in gr] == [f"{p}_{k}" for p, k in zip(par_g, k_g, strict=True)]
    # every atom: LAMMPS molecule id == its piece's molecule_id
    parsed = parse_lammps(out / "m.lmp")
    grain = res.atoms.grain.astype(np.int64)
    assert np.array_equal(parsed["mol"], mol_g[grain])
    # extxyz columns
    lines = (out / "polycrystal.extxyz").read_text().splitlines()
    assert "grain:I:1:parent_grain:I:1:twin_id:I:1 " in lines[1] and "grain_twin" not in lines[1]
    rows = [ln.split() for ln in lines[2:]]
    assert np.array_equal(np.array([int(r[4]) for r in rows]), grain)
    assert np.array_equal(np.array([int(r[5]) for r in rows]), par_g[grain])
    assert np.array_equal(np.array([int(r[6]) for r in rows]), k_g[grain])
    assert all(len(r) == 7 for r in rows)                     # species x y z grain parent_grain twin_id
    # orientation rule: k = 0 <=> parent lattice (disorientation below the stated tolerance)
    assert np.array_equal(k_g == 0, tw.parent_dis_deg < TWIN_PARENT_ORIENTATION_TOL_DEG)
    gen = np.array([int(r["generation"]) for r in gr])
    role = np.array([r["twin_role"] for r in gr])
    assert np.all(k_g[gen == 0] == 0)                                  # near / far / root
    assert np.all(k_g[role == "root"] == 0)
    # twin pieces of one parent are numbered 1..m in ascending piece id
    for p in np.unique(par_g):
        kk = k_g[par_g == p]
        assert kk[kk > 0].tolist() == list(range(1, int((kk > 0).sum()) + 1))
    # header / reports state the convention
    head = (out / "m.lmp").read_text().splitlines()[1]
    assert "molecule id = parent grain number * 1000 + twin index" in head
    assert "molecule id = parent grain number * 1000 + twin index" in (out / "METHODS.md").read_text() \
        or "parent grain number × 1000 + the twin index" in (out / "METHODS.md").read_text()
    assert "molecule id = parent grain number * 1000" in (out / "twins_report.md").read_text()
    return mol_g, k_g


@pytest.mark.parametrize("engine", ["polytope", "sampled"])
def test_pipeline_random_twins(tmp_path, engine):
    kw = {} if engine == "polytope" else {"f3_target": 0.25}
    raw = _molecular(raw_config(tmp_path, "flat" if engine == "polytope" else "additive",
                                box=80.0, n=6, **kw), tmp_path)
    res = run(resolve_config(raw))
    assert res.twins.report["engine"] == ("polytope" if engine == "polytope" else "sampled")
    mol, k = _check_run(res)
    assert (k > 0).any() and (k == 0).any()
    # near AND far pieces of a parent share its code (k = 0)
    gr = read_csv(Path(res.outdir) / "grains.csv")
    for role in ("near", "far"):
        sel = [int(r["twin_id"]) for r in gr if r["twin_role"] == role and int(r["generation"]) == 0]
        assert sel and set(sel) == {0}


def test_non_twin_run_is_unchanged(tmp_path):
    raw = _molecular(raw_config(tmp_path, "flat", box=60.0, n=4), tmp_path)
    del raw["twins"]
    res = run(resolve_config(raw))
    out = Path(res.outdir)
    head = (out / "m.lmp").read_text().splitlines()[1]
    assert head.endswith("(molecule id = grain id, 1-based)")
    parsed = parse_lammps(out / "m.lmp")
    assert np.array_equal(parsed["mol"], res.atoms.grain.astype(np.int64) + 1)
    lines = (out / "polycrystal.extxyz").read_text().splitlines()
    assert "Properties=species:S:1:pos:R:3:grain:I:1 " in lines[1] and len(lines[2].split()) == 5
    assert "twin_id" not in (out / "grains.csv").read_text().splitlines()[0]
    assert "twin" not in (out / "METHODS.md").read_text().lower()


COMM = {
    "bicrystal": dict(kind="bicrystal", boundary_plane=[3, 1, 0], lateral_multiples=[6, 6], families=[
        dict(grain=0, variant="111", period_layers=6, thickness_layers=3, offset_layers=0),
        dict(grain=1, variant="-111", period_layers=6, thickness_layers=3, offset_layers=2)]),
    "film": dict(kind="film", lateral_cells=[6, 4], layers=[6, 6, 6]),
    "single_crystal": dict(kind="single_crystal", cells=[6, 6, 6], families=[
        dict(grain=0, variant="111", period_layers=6, thickness_layers=3, offset_layers=3)]),
}


@pytest.mark.parametrize("kind", ["bicrystal", "film", "single_crystal"])
def test_pipeline_commensurate(tmp_path, kind):
    r = comm_raw(tmp_path, COMM[kind])
    _molecular(r, tmp_path)
    res = run(resolve_config(r))
    mol, k = _check_run(res)
    assert (k > 0).any()
    n_parents = len(set(res.twins.trd_of.tolist()))
    assert n_parents == (2 if kind == "bicrystal" else 1)      # P = slab number of the construction
    assert set((mol // TWIN_ID_BASE).tolist()) == set(range(1, n_parents + 1))
