"""Amorphous phases (``crystal.phase_kind: amorphous``; T1 work item 2).

What is pinned here
-------------------
* the RNG contract: the ``amorphous`` stream is APPENDED, the first eight streams
  are bit-identical to what they were;
* the glass cell metrics on the 640-atom amorphous Cu test cell
  (tests/data/glass_Cu_P1_A3_640atoms.cif: r1 = 2.47 A, shortest pair 2.3278 A) and the
  helpers behind gates G33-G35;
* Rules 30b-30g (what is undefined without a crystal frame) and gates G33
  (cutoff below the glass' own pairs) and G34 (artificial periodicity, checked
  BEFORE the fill);
* a single-phase and a Cu + glass run: all gates pass, boundary character
  ``amorphous`` / ``interphase`` with undefined misorientation, no mdf/ODF file
  for the glass, per-grain window columns;
* the physical content: every atom of an amorphous grain is an exact periodic
  copy of the glass cell (window = translation + rotation), cross-grain pairs
  are judged with the g(r)-based cutoff, and the minimum interatomic distance
  (checked with an INDEPENDENT periodic k-d tree, not grainsmith code) is not
  below the resolved cutoff;
* same seed -> bit-identical output, also across worker counts.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("ase")

from scipy.spatial import cKDTree

from grainsmith.atoms import amorphous as am
from grainsmith.config.resolve import resolve_config
from grainsmith.constants import (
    AMORPHOUS_GR_ATOMS_MIN,
    AMORPHOUS_GR_BIN_A,
)
from grainsmith.errors import ConfigError, QAGateError
from grainsmith.pipeline import run
from grainsmith.rng import STAGE_NAMES, make_rng

GLASS = Path(__file__).parent / "data" / "glass_Cu_P1_A3_640atoms.cif"
GLASS_SHA256 = "f64b20ecff1fc9759b6d59f61d3d34664aa7ed215ab48584eaeb08c56ab5282f"
A3_R_MIN = 2.3278285688394584       # shortest pair of the 640-atom amorphous Cu test cell, 2.3278 A
A3_R1 = 2.47                        # first g(r) peak of the same cell (0.02 A bins)

CU = {"name": "cu", "fraction": 0.7, "crystal": {
    "space_group": {"number": 225}, "lattice": {"a": 3.615},
    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]}}


def _raw(out: Path, *, grains=100, box=40.0, seed=11, glass_extra=None,
         phases=False, overlap=None, lloyd=0, **top):
    """The 640-atom amorphous Cu test cell in a 40 A box with 100 grains: the largest cell has D/l_min =
    0.917 < 1 (gate G34 passes), the grains are small but the run is fast."""
    crystal = {"cif": {"file": str(GLASS)}, "phase_kind": "amorphous"}
    crystal.update(glass_extra or {})
    raw = {
        "seed": {"mode": "fixed", "value": seed},
        "box": {"lengths": [box] * 3, "periodic": [True] * 3},
        "grains": {"number": grains, "lloyd_iterations": lloyd},
        "orientation": {"scheme": "random_uniform"},
        "boundaries": {"geometry": "flat", "overlap_removal": overlap or {
            "enabled": True, "cutoff": "0.85*d_nn", "policy": "delete_shallower"}},
        "analysis": {"voxel_grid": "auto", "gb_character": True, "csl": False},
        "output": {"directory": str(out)},
    }
    if phases:
        raw["phases"] = [dict(CU), {"name": "glass", "fraction": 0.3,
                                    "crystal": crystal}]
    else:
        raw["crystal"] = crystal
    raw.update(top)
    return raw


def _rows(path: Path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _summary(path: Path) -> dict:
    return {(r["section"], r["key"]): r["value"] for r in _rows(path)}


@pytest.fixture(scope="module")
def single(tmp_path_factory):
    out = tmp_path_factory.mktemp("single")
    res = run(resolve_config(_raw(out / "o")))
    return res


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    out = tmp_path_factory.mktemp("mixed")
    res = run(resolve_config(_raw(out / "o", phases=True)))
    return res


# --------------------------------------------------------------------------
# RNG contract (item 1)
# --------------------------------------------------------------------------

def test_rng_prefix_streams():
    """STAGE_NAMES gained 'amorphous' at the END: SeedSequence.spawn(k) child i
    depends only on i, so every earlier stream is bit-identical to a bundle
    built with the eight old names."""
    assert STAGE_NAMES[-1] == "amorphous" and len(STAGE_NAMES) == 9
    assert STAGE_NAMES[:8] == ("seeding", "orientation", "fields", "occupancy",
                               "sizes", "mdf", "doping", "twins")
    for seed in (0, 1, 271828, 2**40 + 3):
        new = make_rng(seed)
        old = np.random.SeedSequence(seed).spawn(8)      # the pre-amorphous spawn
        for name, child in zip(STAGE_NAMES[:8], old, strict=True):
            ref = np.random.Generator(np.random.PCG64(child)).random(16)
            assert np.array_equal(getattr(new, name).random(16), ref), name
        # the new stream is a ninth, distinct child
        child9 = np.random.SeedSequence(seed).spawn(9)[8]
        got = np.random.Generator(np.random.PCG64(child9)).random(4)
        assert np.array_equal(make_rng(seed).amorphous.random(4), got)


def test_sample_windows_contract():
    a = am.sample_windows(7, np.random.default_rng(3), True)
    b = am.sample_windows(7, np.random.default_rng(3), True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    shift, q = a
    assert shift.shape == (7, 3) and (shift >= 0).all() and (shift < 1).all()
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0)
    shift0, q0 = am.sample_windows(7, np.random.default_rng(3), False)
    assert np.array_equal(shift0, shift)                # translations unchanged
    assert (q0 == np.array([1.0, 0, 0, 0])).all()       # identity, no rotation


# --------------------------------------------------------------------------
# glass cell metrics (item 3, 4)
# --------------------------------------------------------------------------

def _a3_cell():
    from ase.io import read
    at = read(str(GLASS))
    return np.array(at.cell).T, at.positions


def test_glass_fixture_is_the_a3_cell():
    assert hashlib.sha256(GLASS.read_bytes()).hexdigest() == GLASS_SHA256


def test_a3_r1_reproduced():
    """640-atom amorphous Cu test cell (tests/data/glass_Cu_P1_A3_640atoms.cif):
    r1 = 2.47 A (centre of the highest 0.02 A bin, g(r1) =
    8.40) and the shortest pair 2.3278 A on this very cell."""
    assert AMORPHOUS_GR_BIN_A == 0.02
    A, cart = _a3_cell()
    r, g = am.radial_distribution(cart, A, 0.5 * am.min_perpendicular_width(A),
                                  AMORPHOUS_GR_BIN_A)
    assert am.first_peak_position(r, g) == pytest.approx(A3_R1, abs=1e-9)
    assert g.max() == pytest.approx(8.40, abs=0.01)
    from grainsmith.atoms.fill import _compute_d_nn
    frac = np.linalg.solve(A, cart.T).T
    d_nn = _compute_d_nn(frac, A)
    assert d_nn == pytest.approx(A3_R_MIN, abs=1e-9)
    info = am.glass_cell_info(cart, A, d_nn, d_ref_user=None,
                              random_rotation=True, label="t")
    assert info.r1_A == pytest.approx(A3_R1, abs=1e-9)
    assert info.d_ref_A == info.r1_A and info.d_ref_source == "g(r) first peak"
    assert info.d_min_A == pytest.approx(A3_R_MIN)
    assert info.l_min_A == pytest.approx(19.623005303026783)
    assert info.d_min_A / info.r1_A == pytest.approx(0.942, abs=5e-4)   # 94.2 %


def test_user_d_ref_overrides_and_r1_still_reported():
    A, cart = _a3_cell()
    info = am.glass_cell_info(cart, A, A3_R_MIN, d_ref_user=2.2,
                              random_rotation=False, label="t")
    assert info.d_ref_A == 2.2 and "user" in info.d_ref_source
    assert info.r1_A == pytest.approx(A3_R1) and info.random_rotation is False


def test_small_cell_needs_a_user_d_ref():
    A = np.diag([8.0, 8.0, 8.0])
    cart = np.random.default_rng(0).random((20, 3)) * 8.0
    assert len(cart) < AMORPHOUS_GR_ATOMS_MIN
    with pytest.raises(ConfigError, match=r"crystal\.amorphous\.d_ref"):
        am.glass_cell_info(cart, A, 1.0, d_ref_user=None,
                           random_rotation=True, label="phases[g].crystal")
    ok = am.glass_cell_info(cart, A, 1.0, d_ref_user=2.0,
                            random_rotation=True, label="x")
    assert ok.d_ref_A == 2.0 and np.isnan(ok.r1_A)


def test_radial_distribution_ideal_gas_and_fcc():
    """Normalisation: an ideal gas has g ~ 1; the FCC first peak is the bond."""
    rng = np.random.default_rng(1)
    L = 30.0
    A = np.diag([L] * 3)
    g = am.radial_distribution(rng.random((6000, 3)) * L, A, 8.0, 0.5)[1]
    assert abs(g[4:].mean() - 1.0) < 0.02
    a = 3.615
    cells = np.array([[i, j, k] for i in range(6) for j in range(6) for k in range(6)])
    fcc = np.vstack([(cells + b) * a for b in
                     ([0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5])])
    r, g = am.radial_distribution(fcc, np.diag([6 * a] * 3), 5.0, 0.02)
    assert am.first_peak_position(r, g) == pytest.approx(a / np.sqrt(2), abs=0.02)


def test_lattice_helpers_on_a_skewed_cell():
    # a skewed basis of the cubic lattice 5 A: columns (5,0,0), (5,5,0), (5,5,5)
    A = np.array([[5, 5, 5], [0, 5, 5], [0, 0, 5]], dtype=float)
    assert am.shortest_lattice_vector(A) == pytest.approx(5.0)
    assert am.min_perpendicular_width(A) == pytest.approx(5.0 / np.sqrt(2))
    # the perpendicular width of the SKEWED basis is below the shortest vector
    assert am.min_perpendicular_width(A) <= am.shortest_lattice_vector(A) + 1e-12


# --------------------------------------------------------------------------
# Rules 30b-30g
# --------------------------------------------------------------------------

@pytest.mark.parametrize("patch,rule", [
    ({"orientation": {"scheme": "fixed", "fixed": {"euler_bunge_deg": [0, 0, 0]}}}, "30b"),
    ({"orientation": {"scheme": "fiber", "fiber": {
        "crystal_axis": [1, 1, 1], "sample_direction": "z", "spread_deg": 5.0}}}, "30b"),
    ({"orientation": {"scheme": "odf_components", "components": [
        {"weight": 1.0, "random": True}]}}, "30b"),
    ({"orientation": {"scheme": "random_uniform", "mdf_target": {
        "type": "haar_random"}}}, "30c"),
    ({"analysis": {"csl": True}}, "30d"),
    ({"doping": {"dopants": [{"element": "Zr", "mode": "substitutional",
                              "concentration": 0.01}]}}, "30e"),
    ({"twins": {"f3_target": 0.5}}, "30f"),
])
def test_amorphous_sub_rules_refuse(tmp_path, patch, rule):
    raw = _raw(tmp_path / "o")
    raw.update(patch)
    with pytest.raises(ConfigError, match=f"Rule {rule}"):
        resolve_config(raw)


def test_sub_rules_also_apply_to_a_phase_block(tmp_path):
    raw = _raw(tmp_path / "o", phases=True)
    raw["orientation"] = {"scheme": "from_list", "from_list": []}
    with pytest.raises(ConfigError, match=r"Rule 30b.*phases\[glass\]"):
        resolve_config(raw)


def test_rule_30g_options_need_amorphous(tmp_path):
    raw = _raw(tmp_path / "o", glass_extra={"phase_kind": "crystalline",
                                            "amorphous": {"d_ref": 2.4}})
    with pytest.raises(ConfigError, match="Rule 30g"):
        resolve_config(raw)
    ok = resolve_config(_raw(tmp_path / "o", glass_extra={
        "amorphous": {"d_ref": 2.4, "random_rotation": False}}))
    assert ok.crystal.amorphous.d_ref == 2.4 and ok.crystal.amorphous.random_rotation is False
    dumped = yaml.safe_load(
        __import__("grainsmith.config.resolve", fromlist=["x"])._config_yaml(ok))
    assert dumped["crystal"]["amorphous"] == {"d_ref": 2.4, "random_rotation": False}
    # unset block is not serialised (resolved_config / SHA of every old config unchanged)
    plain = resolve_config(_raw(tmp_path / "o"))
    assert "amorphous" not in plain.model_dump(mode="json")["crystal"]


# --------------------------------------------------------------------------
# gates G34 (periodicity) and G33 (cutoff vs the glass' own pairs)
# --------------------------------------------------------------------------

def test_periodicity_gate_triggers_before_the_fill(tmp_path):
    """40 grains in 40 A: the largest cell is 23.4 A across, more than the
    19.62 A shortest lattice vector of the glass -> refuse, nothing filled."""
    out = tmp_path / "o"
    with pytest.raises(QAGateError) as ei:
        run(resolve_config(_raw(out, grains=40)))
    msg = str(ei.value)
    assert "Gate G34" in msg and "larger glass cell" in msg
    assert "19.62" in msg
    assert not list(out.glob("*.data"))                 # stopped before any atom


def test_periodicity_gate_passes_and_is_recorded(single):
    g = {r.gate: r for r in single.gates.results()}
    assert g["G34"].passed and 0.0 < g["G34"].measured < 1.0
    assert single.gates.all_passed()


def test_g33_user_d_ref_too_large_is_refused(tmp_path):
    """d_ref = 3.0 -> cutoff 0.85*3.0 = 2.55 A > the glass' own shortest pair
    2.3278 A: the glass would count its own atoms as overlaps."""
    with pytest.raises(QAGateError, match=r"Gate G33.*not below the glass cell's own shortest pair"):
        run(resolve_config(_raw(tmp_path / "o", glass_extra={"amorphous": {"d_ref": 3.0}})))
    with pytest.raises(QAGateError, match="Gate G33"):
        run(resolve_config(_raw(tmp_path / "o2", overlap={
            "enabled": True, "cutoff": 2.4, "policy": "delete_shallower"})))


def test_user_d_ref_is_used_and_written(tmp_path):
    res = run(resolve_config(_raw(tmp_path / "o", glass_extra={
        "amorphous": {"d_ref": 2.3, "random_rotation": False}})))
    s = _summary(res.outdir / "summary.csv")
    assert float(s[("overlap", "cutoff_A")]) == pytest.approx(0.85 * 2.3)
    assert "user" in s[("crystal", "d_ref_source")]
    assert float(s[("crystal", "glass_r1_A")]) == pytest.approx(A3_R1)
    gq = [(r["glass_q_w"], r["glass_q_x"]) for r in _rows(res.outdir / "grains.csv")]
    assert all(float(w) == 1.0 and float(x) == 0.0 for w, x in gq)   # no rotation


# --------------------------------------------------------------------------
# single-phase run: provenance, gates, outputs
# --------------------------------------------------------------------------

def test_cutoff_resolves_to_d_ref_and_is_written(single):
    cutoff = 0.85 * A3_R1
    s = _summary(single.outdir / "summary.csv")
    assert float(s[("overlap", "cutoff_A")]) == pytest.approx(cutoff)
    assert float(s[("overlap", "cutoff_length_scale_A")]) == pytest.approx(A3_R1)
    assert "d_ref" in s[("overlap", "cutoff_length_scale_rule")]
    assert float(s[("crystal", "d_nn_A")]) == pytest.approx(A3_R_MIN)     # own pair kept
    assert s[("crystal", "phase_kind")] == "amorphous"
    assert float(s[("crystal", "glass_r1_A")]) == pytest.approx(A3_R1)
    md = (single.outdir / "METHODS.md").read_text()
    assert "d_ref" in md and "amorphous" in md and "'<f>*d_nn' resolves to <f>*d_ref" in md
    g33 = s[("gates", "G33")]
    assert g33.startswith("PASS") and "own shortest pair" in g33


def test_boundaries_and_grains_outputs_single_phase(single):
    out = single.outdir
    b = _rows(out / "boundaries.csv")
    chars = {r["character"] for r in b}
    assert chars <= {"amorphous", "undefined"} and "amorphous" in chars
    for r in b:
        if r["character"] == "amorphous":
            assert r["misorientation_deg"] == "nan" and r["character_angle_deg"] == "nan"
            assert (r["axis_u"], r["axis_v"], r["axis_w"]) == ("0", "0", "0")
            assert r["csl_sigma"] == "" and r["plane_i_hkl"] == "(0 0 0)"
    assert not (out / "mdf.csv").exists() and not (out / "odf_mtex.txt").exists()
    gr = _rows(out / "grains.csv")
    for r in gr:                         # no crystal orientation; the window is recorded
        assert r["q_w"] == "nan" and r["euler_phi1_deg"] == "nan" and r["z_plane_hkl"] == ""
        assert 0.0 <= float(r["glass_shift_a"]) < 1.0
        assert np.linalg.norm([float(r[f"glass_q_{c}"]) for c in "wxyz"]) == pytest.approx(1.0)
    st = _summary(out / "summary.csv")
    assert st[("statistics:gb_character", "area_fraction_amorphous")] == "1.0"
    assert not any(k[0] == "statistics:mdf" for k in st)
    ids = {r.gate for r in single.gates.results()}
    assert {"G33", "G34", "G35", "G7"} <= ids and "G23" not in ids and "G26" not in ids


def test_window_is_an_exact_periodic_copy_of_the_glass(single):
    """Every atom of an amorphous grain, taken back through R(q)^T and the
    window translation t, is a glass-cell atom plus an integer lattice vector:
    the grains are exact windows of the periodic glass (max deviation ~ 1e-9 A)."""
    from grainsmith.orientation.quaternion import quat_to_matrix
    A, cart = _a3_cell()
    frac = np.linalg.solve(A, cart.T).T % 1.0
    tree = cKDTree(frac, boxsize=1.0)
    rows = _rows(single.outdir / "grains.csv")
    seeds = single.tess.seeds
    atoms = single.atoms
    worst = 0.0
    for gid in (0, 17, 53, 80):
        t = np.array([float(rows[gid][f"glass_shift_{c}"]) for c in "abc"])
        R = quat_to_matrix(np.array([float(rows[gid][f"glass_q_{c}"]) for c in "wxyz"]))
        sel = atoms.pos[atoms.grain == gid]
        u = np.linalg.solve(A, (R.T @ (sel - seeds[gid]).T)) .T - t
        d, _ = tree.query(u % 1.0)
        worst = max(worst, float(np.max(d)) * 19.623)
    assert worst < 1e-8


def test_independent_min_distance_is_not_below_the_cutoff(single, mixed):
    """THE hard gate, re-derived without grainsmith code: a periodic cKDTree on
    the written positions."""
    for res in (single, mixed):
        cutoff = float(_summary(res.outdir / "summary.csv")[("overlap", "cutoff_A")])
        L = np.asarray(res.config.box.lengths, dtype=float)
        pos = res.atoms.pos % L
        d = cKDTree(pos, boxsize=L).query(pos, k=2)[0][:, 1]
        assert d.min() > cutoff, (d.min(), cutoff)


def test_cross_grain_pairs_use_the_r1_cutoff_and_intra_grain_pairs_are_the_glass(single):
    """Item 4.  With the 0.85*d_nn cutoff = 1.979 A, the benchmark run on the 640-atom amorphous Cu
    test cell (tests/data/glass_Cu_P1_A3_640atoms.cif; local validation tooling, not published with
    this repository) gave 95 cross-grain pairs in (0.85 r_min, 0.85 r1) in this geometry class;
    with d_ref = r1 there is none, and
    no pair inside a grain is below the glass' own shortest pair (so the
    intra-grain exemption of overlap removal never fires)."""
    L = np.asarray(single.config.box.lengths, dtype=float)
    pos = single.atoms.pos % L
    grain = single.atoms.grain
    pairs = cKDTree(pos, boxsize=L).query_pairs(0.85 * A3_R1 + 1e-9, output_type="ndarray")
    assert len(pairs) == 0
    pairs = cKDTree(pos, boxsize=L).query_pairs(A3_R_MIN - 1e-6, output_type="ndarray")
    same = grain[pairs[:, 0]] == grain[pairs[:, 1]]
    assert not same.any()                       # inside a grain: >= the glass' own pair
    # direct (unwrapped) distances inside each grain
    for gid in range(0, 100, 9):
        p = single.atoms.pos[grain == gid]
        if len(p) > 1:
            dd = cKDTree(p).query(p, k=2)[0][:, 1]
            assert dd.min() >= A3_R_MIN - 1e-9


def test_g35_not_evaluated_is_stated(single):
    """100 grains of ~7 A: no atom deeper than the 4.9 A shell -> stated, not a pass."""
    g35 = {r.gate: r for r in single.gates.results()}["G35"]
    assert g35.passed and g35.measured is None
    assert "NOT EVALUATED" in g35.message


def test_g35_evaluated_and_small(tmp_path):
    """40 grains (Lloyd-relaxed, largest D/l_min 0.987) leave 38 interior atoms: the
    relative L2 distance of g(r) output vs input is far below the warn level."""
    from grainsmith.constants import AMORPHOUS_GR_DIAG_WARN
    res = run(resolve_config(_raw(tmp_path / "o", grains=40, lloyd=5)))
    g = {r.gate: r for r in res.gates.results()}
    assert g["G34"].measured == pytest.approx(0.9868588575187033, abs=1e-9)
    assert g["G35"].measured is not None and g["G35"].measured < AMORPHOUS_GR_DIAG_WARN
    assert g["G35"].message.startswith("ok:")


def test_gate_functions_hard_and_warn_semantics():
    from grainsmith.qa import (
        gate_g33_glass_cutoff,
        gate_g34_glass_periodicity,
        gate_g35_glass_gr,
    )
    row = {"name": "g", "d_min": 2.33, "r1": 2.47, "d_ref": 2.47, "source": "s"}
    assert gate_g33_glass_cutoff([row], 2.0995, "0.85*d_nn").passed
    bad = gate_g33_glass_cutoff([row], 2.33, "2.33")        # equal to d_min: not below
    assert not bad.passed and "Use a factor below" in bad.message
    rows = [{"name": "g", "l_min": 20.0, "grain_ids": np.array([3, 4]),
             "diameters": np.array([10.0, 19.99])}]
    ok = gate_g34_glass_periodicity(rows, 1.0)
    assert ok.passed and ok.measured == pytest.approx(19.99 / 20.0)
    rows[0]["diameters"] = np.array([10.0, 20.0])            # D == l_min: refused
    assert not gate_g34_glass_periodicity(rows, 1.0).passed
    g35 = gate_g35_glass_gr([{"name": "g", "eps": 0.4, "n_centres": 80, "n_grains": 3,
                              "r_hi": 4.9, "shell": 4.9}], 0.25)
    assert g35.passed and g35.message.startswith("WARN:")     # warn-only: never fails


def test_gr_l2_distance_separates_a_wrong_structure():
    """An ideal-gas g(r) (what a structureless fill would give) is at relative
    distance 1 from the glass g(r); the glass against itself is 0."""
    A, cart = _a3_cell()
    info = am.glass_cell_info(cart, A, A3_R_MIN, d_ref_user=None,
                              random_rotation=True, label="t")
    e, g = info.diag_edges, info.diag_g
    assert am.gr_l2_distance(g, g, e, info.d_min_A) == 0.0
    assert am.gr_l2_distance(np.ones_like(g), g, e, info.d_min_A) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Cu + glass nanocomposite
# --------------------------------------------------------------------------

def test_multiphase_character_and_outputs(mixed):
    out = mixed.outdir
    gr = _rows(out / "grains.csv")
    b = _rows(out / "boundaries.csv")
    kinds = set()
    for r in b:
        pi, pj = r["phase_i"], r["phase_j"]
        if r["character"] == "undefined":
            continue
        if pi == "glass" and pj == "glass":
            assert r["character"] == "amorphous" and r["misorientation_deg"] == "nan"
        elif pi != pj:
            assert r["character"] == "interphase" and r["misorientation_deg"] == "nan"
            glass_side = "plane_i_hkl" if pi == "glass" else "plane_j_hkl"
            cu_side = "plane_j_hkl" if pi == "glass" else "plane_i_hkl"
            assert r[glass_side] == "(0 0 0)" and r[cu_side] != "(0 0 0)"
        else:
            assert r["character"] in ("tilt", "twist", "mixed")
            assert float(r["misorientation_deg"]) > 0.0
        kinds.add(r["character"])
    assert {"amorphous", "interphase"} <= kinds
    for r in gr:
        if r["phase"] == "glass":
            assert r["q_w"] == "nan" and r["glass_q_w"] != "nan"
        else:
            assert r["q_w"] != "nan" and r["glass_q_w"] == "nan"
    assert (out / "mdf_cu.csv").exists() and (out / "odf_mtex_cu.txt").exists()
    assert not (out / "mdf_glass.csv").exists() and not (out / "odf_mtex_glass.txt").exists()
    s = _summary(out / "summary.csv")
    assert s[("phase:glass", "d_ref_source")] == "g(r) first peak"
    assert ("phase:cu", "phase_kind") not in s
    assert ("odf", "weighting_tv_volume_vs_atoms_cu") in s
    assert ("odf", "weighting_tv_volume_vs_atoms_glass") not in s
    assert not any(k[0] == "statistics:mdf:glass" for k in s)
    assert ("statistics:mdf:cu", "n_boundaries") in s
    assert mixed.gates.all_passed()


def test_multiphase_cutoff_is_the_minimum_over_phases_and_reported(mixed):
    s = _summary(mixed.outdir / "summary.csv")
    d_cu = float(s[("phase:cu", "d_nn_A")])
    assert float(s[("overlap", "cutoff_length_scale_A")]) == pytest.approx(min(d_cu, A3_R1))
    assert float(s[("overlap", "cutoff_A")]) == pytest.approx(0.85 * A3_R1)
    rule = s[("overlap", "cutoff_length_scale_rule")]
    assert "cu: d_nn=" in rule and "glass: d_ref=2.47" in rule


def test_crystalline_grains_of_a_mixed_run_keep_their_orientation_draws(tmp_path):
    """random_uniform draws one quaternion per grain: replacing the glass grains'
    draws must not shift the crystalline grains' draws."""
    r1 = run(resolve_config(_raw(tmp_path / "a", phases=True)))
    q = r1.quats
    from grainsmith.orientation import random_uniform
    ref = random_uniform(100, make_rng(11).orientation)
    cry = r1.phase_of == 0
    assert np.array_equal(q[cry], ref[cry])
    assert not np.array_equal(q[~cry], ref[~cry])        # replaced by glass windows


# --------------------------------------------------------------------------
# determinism (item: same seed -> bit-identical)
# --------------------------------------------------------------------------

def _snapshot(outdir: Path) -> dict[str, bytes]:
    """Bytes of every output except the files that legitimately record the
    worker count / wall time (run.log, summary.csv, microstructure.json and the
    MANIFEST that hashes them)."""
    skip = {"run.log", "MANIFEST.txt", "summary.csv", "microstructure.json"}
    return {f.name: f.read_bytes() for f in sorted(outdir.iterdir())
            if f.name not in skip}


def test_same_seed_is_bit_identical_and_jobs_invariant(tmp_path, monkeypatch):
    """Same seed, same config -> every output byte identical (timestamp frozen
    with SOURCE_DATE_EPOCH, as the golden-hash tool does), for jobs = 1 and 2; a
    different seed changes the model."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    out = tmp_path / "o"
    a = run(resolve_config(_raw(out, phases=True)))
    snap_a, pos_a, q_a = _snapshot(out), a.atoms.pos.copy(), a.quats.copy()
    b = run(resolve_config(_raw(out, phases=True)), jobs=2)
    assert np.array_equal(pos_a, b.atoms.pos) and np.array_equal(q_a, b.quats)
    snap_b = _snapshot(out)
    assert snap_a.keys() == snap_b.keys()
    assert [k for k in snap_a if snap_a[k] != snap_b[k]] == []
    c = run(resolve_config(_raw(tmp_path / "c", phases=True, seed=12)))
    assert not np.array_equal(q_a, c.quats)
