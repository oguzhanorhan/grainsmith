"""WP-4 of the third source review: QA gates, twin report, amorphous G35.

Each block pins one finding; the tests state the contract:

* Y-7 / K5 -- G28 counts deletions at the COHERENT contact of a pair that also touches elsewhere
  (periodic seam, incoherent contact).  The pair-level skip ("the pair is not purely coherent")
  used to hide them from a HARD gate.
* YY-12 -- a non-finite measurement never passes a gate.  ``max(0.0, nan) == 0.0`` made G27 (and
  the largest-ratio loop of G34) pass a NaN closure; warn gates written as ``x > tol`` printed
  "ok" for NaN.
* Y-1 -- G35's "interior" atoms of a free-surface box are also at least ``shell_width`` from every
  free wall (a wall face carries no neighbour atoms; the grain-boundary margin ignores it).
* O-8 -- no G26 row for a multiphase run without a crystalline phase (the single-phase
  all-amorphous run has none either).
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grainsmith.atoms.fill import AtomBlock
from grainsmith.atoms.overlap import OverlapLedger, remove_overlaps
from grainsmith.io.twins_report import n_deleted_coherent
from grainsmith.qa import (
    TWIN_CLOSURE_TOL,
    gate_g9_composition,
    gate_g12_mdf_target,
    gate_g13_hurst,
    gate_g15_phase_fractions,
    gate_g19_reassigned_fraction,
    gate_g21_gauss_bonnet,
    gate_g24_final_volume_targets,
    gate_g27_twin_closure,
    gate_g34_glass_periodicity,
    gate_g35_glass_gr,
)
from grainsmith.tessellation.flat import FlatTessellation

NAN = float("nan")


# ===========================================================================
# Y-7 / K5 -- G28 mixed pairs
# ===========================================================================

L20 = np.array([20.0, 20.0, 20.0])
PER = [True, True, True]


def _tess():
    return FlatTessellation(np.array([[5.0, 10.0, 10.0], [15.0, 10.0, 10.0]]), L20, PER)


def _atoms(pos, grain):
    return AtomBlock(pos=np.asarray(pos, dtype=np.float64),
                     species=np.array(["Cu"] * len(grain), dtype="U2"),
                     grain=np.asarray(grain, dtype=np.int32))


def _res(contacts):
    """contacts: list of (a, b, shift, area, label); contact (a, b, s) means x_a = y_b + s."""
    return SimpleNamespace(contacts=dict(
        a=np.array([c[0] for c in contacts]), b=np.array([c[1] for c in contacts]),
        shift=np.array([c[2] for c in contacts], dtype=float),
        area=np.array([c[3] for c in contacts], dtype=float),
        label=np.array([c[4] for c in contacts], dtype="U20"),
        strict_code=np.full(len(contacts), 0)))


def _reports(ledger):
    return [SimpleNamespace(grain_i=i, grain_j=j, n_overlap_deleted=n)
            for (i, j), n in ledger.deletions_by_pair.items()]


def _ledger(pos, grain):
    _, led = remove_overlaps(_atoms(pos, grain), _tess(), cutoff=2.0, policy="keep_lower_id",
                             periodic=PER, box_lengths=L20, record_images=True)
    return led


# Two deleted pairs of the SAME two pieces (0, 1): one touching inside the box (image 0), one
# across the x periodic face (image (20, 0, 0), i.e. a contact with shift (-20, 0, 0)).
_TWO_IMAGES = ([[9.5, 3, 3], [10.5, 3, 3], [0.5, 15, 15], [19.5, 15, 15]], [0, 1, 0, 1])
_COH, _INC = "coherent_twin", "incoherent_S3"


def test_mixed_pair_deletion_at_its_coherent_image_is_counted():
    """The pair has a coherent contact in the box (shift 0) AND an incoherent contact across the
    x face.  The deletion inside the box sits at the coherent contact -> counted; the one across
    the face sits at the incoherent contact -> not counted."""
    led = _ledger(*_TWO_IMAGES)
    assert led.deletions_by_pair == {(0, 1): 2}
    res = _res([(0, 1, (0, 0, 0), 100.0, _COH), (0, 1, (-20, 0, 0), 5.0, _INC)])
    assert n_deleted_coherent(res, _reports(led), led) == 1


def test_mixed_pair_coherent_contact_across_the_periodic_face():
    """Same two deletions, the coherent contact is the one across the face (shift (-20, 0, 0)):
    now the seam deletion is the coherent one, the in-box deletion is not."""
    led = _ledger(*_TWO_IMAGES)
    res = _res([(0, 1, (-20, 0, 0), 100.0, _COH), (0, 1, (0, 0, 0), 5.0, _INC)])
    assert n_deleted_coherent(res, _reports(led), led) == 1
    # the reversed listing (1, 0, +20) is the same contact
    res = _res([(1, 0, (20, 0, 0), 100.0, _COH), (0, 1, (0, 0, 0), 5.0, _INC)])
    assert n_deleted_coherent(res, _reports(led), led) == 1


def test_mixed_pair_deletion_only_at_the_incoherent_contact_is_not_counted():
    led = _ledger([[0.5, 15, 15], [19.5, 15, 15]], [0, 1])          # image (20, 0, 0) only
    res = _res([(0, 1, (0, 0, 0), 100.0, _COH), (0, 1, (-20, 0, 0), 5.0, _INC)])
    assert led.deletions_by_pair == {(0, 1): 1}
    assert n_deleted_coherent(res, _reports(led), led) == 0


def test_mixed_pair_image_shared_with_a_non_coherent_contact_is_not_certified():
    """A deletion at an image where the pair ALSO has a non-coherent contact cannot be assigned
    to the coherent plane (``tests/test_twins_g28_image`` pins this as 'never counted')."""
    led = _ledger([[9.5, 10, 10], [10.5, 10, 10]], [0, 1])
    res = _res([(0, 1, (0, 0, 0), 100.0, _COH), (0, 1, (0, 0, 0), 5.0, _INC)])
    assert n_deleted_coherent(res, _reports(led), led) == 0


def test_mixed_pair_without_image_bookkeeping_is_never_counted():
    """Image-blind fallback: the pair-level count cannot say which contact a deletion belongs to,
    so a mixed pair stays uncounted (as before); a purely coherent pair is counted as before."""
    led_blind = OverlapLedger()
    led_blind.record("Cu", 0, 1)
    mixed = _res([(0, 1, (0, 0, 0), 100.0, _COH), (0, 1, (-20, 0, 0), 5.0, _INC)])
    assert n_deleted_coherent(mixed, _reports(led_blind), led_blind) == 0
    assert n_deleted_coherent(mixed, _reports(led_blind)) == 0
    pure = _res([(0, 1, (0, 0, 0), 100.0, _COH)])
    assert n_deleted_coherent(pure, _reports(led_blind), led_blind) == 1
    assert n_deleted_coherent(pure, _reports(led_blind)) == 1


def test_purely_coherent_pair_image_logic_is_unchanged():
    led = _ledger(*_TWO_IMAGES)
    res = _res([(0, 1, (0, 0, 0), 100.0, _COH)])
    assert n_deleted_coherent(res, _reports(led), led) == 1
    res = _res([(0, 1, (-20, 0, 0), 100.0, _COH)])
    assert n_deleted_coherent(res, _reports(led), led) == 1
    res = _res([(0, 1, (0, -20, 0), 100.0, _COH)])           # a face that was not crossed
    assert n_deleted_coherent(res, _reports(led), led) == 0


# ===========================================================================
# YY-12 (a) -- G27
# ===========================================================================

_G27_KEYS = ("max_trd_volume_closure_rel", "box_volume_closure_rel",
             "max_piece_area_closure_rel", "total_area_bookkeeping_err_rel")


def _audit27(**over):
    d = dict.fromkeys(_G27_KEYS, 0.0)
    d.update(over)
    return d


@pytest.mark.parametrize("key,name", list(zip(_G27_KEYS, ("TRD volume", "box volume",
                                                            "piece surface area",
                                                            "total area bookkeeping"),
                                                strict=True)))
def test_g27_nan_term_fails_wherever_it_sits(key, name):
    """``max(0.0, nan) == 0.0`` made a NaN term invisible unless it was the first argument."""
    g = gate_g27_twin_closure(_audit27(**{key: NAN}))
    assert g.gate == "G27" and not g.passed and math.isnan(g.measured)
    assert f"NON-FINITE term(s): {name}" in g.message


@pytest.mark.parametrize("key", _G27_KEYS)
def test_g27_inf_term_fails(key):
    assert not gate_g27_twin_closure(_audit27(**{key: math.inf})).passed


def test_g27_message_prints_all_four_terms():
    g = gate_g27_twin_closure(_audit27(max_trd_volume_closure_rel=1e-15,
                                       box_volume_closure_rel=2e-15,
                                       max_piece_area_closure_rel=3e-15,
                                       total_area_bookkeeping_err_rel=4e-15))
    for token in ("1.00e-15", "2.00e-15", "3.00e-15", "4.00e-15"):
        assert token in g.message, g.message
    assert "area bookkeeping" in g.message


def test_g27_finite_decisions_are_unchanged():
    ok = gate_g27_twin_closure(_audit27(box_volume_closure_rel=TWIN_CLOSURE_TOL))
    assert ok.passed and ok.measured == pytest.approx(TWIN_CLOSURE_TOL)
    assert gate_g27_twin_closure(_audit27()).passed
    bad = gate_g27_twin_closure(_audit27(total_area_bookkeeping_err_rel=2 * TWIN_CLOSURE_TOL))
    assert not bad.passed and bad.measured == pytest.approx(2 * TWIN_CLOSURE_TOL)


# ===========================================================================
# YY-12 (b) -- G34
# ===========================================================================

def _g34_rows(diam):
    return [{"name": "g", "l_min": 20.0, "grain_ids": np.arange(len(diam)),
             "diameters": np.asarray(diam, dtype=float)}]


@pytest.mark.parametrize("diam", [[NAN], [NAN, 10.0], [10.0, NAN], [10.0, NAN, 5.0]])
def test_g34_nan_diameter_fails(diam):
    g = gate_g34_glass_periodicity(_g34_rows(diam), 1.0)
    assert g.gate == "G34" and not g.passed
    assert "non-finite" in g.message.lower()


def test_g34_inf_diameter_fails():
    assert not gate_g34_glass_periodicity(_g34_rows([math.inf]), 1.0).passed


def test_g34_non_finite_l_min_fails():
    rows = _g34_rows([10.0])
    rows[0]["l_min"] = NAN
    assert not gate_g34_glass_periodicity(rows, 1.0).passed


def test_g34_finite_decisions_are_unchanged():
    ok = gate_g34_glass_periodicity(_g34_rows([10.0, 19.99]), 1.0)
    assert ok.passed and ok.measured == pytest.approx(19.99 / 20.0)
    assert not gate_g34_glass_periodicity(_g34_rows([10.0, 20.0]), 1.0).passed
    assert gate_g34_glass_periodicity(_g34_rows([]), 1.0).passed


# ===========================================================================
# YY-12 (c) -- warn gates: a failed measurement never prints "ok"
# ===========================================================================

def _g35(eps):
    return gate_g35_glass_gr([{"name": "g", "eps": eps, "n_centres": 80, "n_grains": 3,
                               "r_hi": 4.9, "shell": 4.9}], 0.25)


_WARN_CASES = {
    "G9": lambda v: gate_g9_composition({"Cu": 10}, {"Cu": v}),
    "G12": lambda v: gate_g12_mdf_target(v, 0.1),
    "G13": lambda v: gate_g13_hurst(v, 0.7),
    "G15": lambda v: gate_g15_phase_fractions(np.array([v, 0.5]), np.array([0.5, 0.5]),
                                              ["a", "b"], 0.05),
    "G19": lambda v: gate_g19_reassigned_fraction(v),
    "G21": lambda v: gate_g21_gauss_bonnet(np.array([1.0, v])),
    "G24": lambda v: gate_g24_final_volume_targets(np.array([1.0, v]), np.array([1.0, 1.0])),
    "G35": _g35,
}


@pytest.mark.parametrize("gid", sorted(_WARN_CASES))
def test_warn_gate_nan_measurement_warns_never_ok(gid):
    """``nan > tol`` is False: a warn level written that way printed 'ok' for a failed measurement."""
    g = _WARN_CASES[gid](NAN)
    assert g.gate == gid
    assert g.passed                                  # warn-only gates never fail the run
    assert g.message.startswith("WARN:"), g.message
    assert "non-finite" in g.message.lower()


@pytest.mark.parametrize("gid", sorted(_WARN_CASES))
def test_warn_gate_inf_measurement_warns(gid):
    g = _WARN_CASES[gid](math.inf)
    assert g.passed and g.message.startswith("WARN:"), g.message


@pytest.mark.parametrize("gid,good,expect_ok", [
    ("G9", 1.0, True), ("G12", 0.05, True), ("G13", 0.7, True), ("G15", 0.5, True),
    ("G19", 0.0, True), ("G21", 1.0, True), ("G24", 1.0, True), ("G35", 0.1, True),
])
def test_warn_gate_finite_decisions_are_unchanged(gid, good, expect_ok):
    g = _WARN_CASES[gid](good)
    assert g.message.startswith("ok:") == expect_ok, g.message


def test_g35_non_finite_eps_is_not_dropped_by_the_largest_value_loop():
    """``max([nan, 0.1]) -> nan`` but ``max([0.1, nan]) -> 0.1``: the order must not matter."""
    rows = [{"name": n, "eps": e, "n_centres": 80, "n_grains": 3, "r_hi": 4.9, "shell": 4.9}
            for n, e in (("a", 0.1), ("b", NAN))]
    for order in (rows, rows[::-1]):
        g = gate_g35_glass_gr(order, 0.25)
        assert g.message.startswith("WARN:") and g.passed


# ===========================================================================
# Y-1 -- G35 interior atoms stay away from free walls
# ===========================================================================

def _flat_free_z():
    """Two slab grains (split at x = 15) of a 30 A box, free in z."""
    return FlatTessellation(np.array([[7.5, 15.0, 15.0], [22.5, 15.0, 15.0]]),
                            np.array([30.0, 30.0, 30.0]), [True, True, False])


def _single(periodic):
    from grainsmith.tessellation.single import SingleCrystalTessellation
    return SingleCrystalTessellation(np.array([30.0, 30.0, 30.0]), periodic)


_EDGES = np.linspace(0.0, 4.0, 5)
_SHELL = 4.0


def _centres(tess, pos, grain_id=0):
    pos = np.asarray(pos, dtype=float)
    grain = np.full(len(pos), grain_id, dtype=np.int32)
    _, n_c, n_used = _hist(tess, pos, grain, grain_id)
    return n_c, n_used


def _hist(tess, pos, grain, gid):
    from grainsmith.atoms.amorphous import gr_interior_histogram
    return gr_interior_histogram(pos, grain, tess, [gid], _EDGES, _SHELL)


def test_g35_single_grain_excludes_atoms_near_a_free_wall():
    # z = 1 and z = 29 are within 4 A of the free walls; z = 15 is deep inside
    pos = [[15.0, 15.0, 1.0], [15.0, 15.0, 15.0], [15.0, 15.0, 29.0]]
    assert _centres(_single([True, True, False]), pos) == (1, 1)
    # the periodic-z box keeps the same atoms away for the same reason (the self-image boundary)
    assert _centres(_single([True, True, True]), pos) == (1, 1)


def test_g35_flat_grain_excludes_atoms_near_a_free_wall():
    tess = _flat_free_z()
    pos = [[7.5, 15.0, 1.0], [7.5, 15.0, 15.0], [7.5, 15.0, 29.0]]
    assert int(tess.grain_of(np.array(pos)).max()) == 0
    assert _centres(tess, pos) == (1, 1)


def test_g35_free_wall_distance_uses_the_wall_nearest_to_each_atom():
    tess = _single([True, True, False])
    # just beyond shell_width from either wall is interior, just inside it is not
    pos = [[15.0, 15.0, 4.001], [15.0, 15.0, 3.999], [15.0, 15.0, 25.999], [15.0, 15.0, 26.001]]
    assert _centres(tess, pos) == (2, 1)


def test_g35_only_the_free_axes_matter():
    """Free in x only: atoms at x = 1 are excluded, atoms near the periodic faces y/z are decided
    by the grain margin exactly as before (here: the single-grain periodic self-image faces)."""
    tess = _single([False, True, True])
    pos = [[1.0, 15.0, 15.0], [15.0, 15.0, 15.0], [29.0, 15.0, 15.0], [15.0, 1.0, 15.0]]
    assert _centres(tess, pos) == (1, 1)


def test_g35_fully_periodic_histogram_is_unchanged():
    """No free axis: bit-identical to the grain-margin selection."""
    rng = np.random.default_rng(5)
    pos = rng.random((200, 3)) * 30.0
    tess = _single([True, True, True])
    grain = np.zeros(len(pos), dtype=np.int32)
    total, n_c, n_used = _hist(tess, pos, grain, 0)
    from scipy.spatial import cKDTree
    core = pos[tess.margin(pos, 0) >= _SHELL]
    ref = np.diff(cKDTree(core).count_neighbors(cKDTree(pos), _EDGES).astype(np.float64))
    assert n_c == len(core) and n_used == 1
    assert np.array_equal(total, ref)


# ===========================================================================
# O-8 -- no G26 row without a crystalline phase (multiphase, all amorphous)
# ===========================================================================

GLASS = Path(__file__).parent / "data" / "glass_Cu_P1_A3_640atoms.cif"
_CU = {"space_group": {"number": 225}, "lattice": {"a": 3.615},
       "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]}


def _multiphase_run(tmp_path, monkeypatch, crystalline: bool):
    pytest.importorskip("ase")
    import grainsmith.constants as C
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    # 20 A box / 4 grains: cells larger than the 19.6 A glass cell would trip G34 -- not what
    # this test is about (G34 has its own); disable it for speed.
    monkeypatch.setattr(C, "AMORPHOUS_PERIODICITY_MAX_FRACTION", 100.0)
    glass = {"cif": {"file": str(GLASS)}, "phase_kind": "amorphous"}
    phases = [{"name": "g1", "fraction": 0.5, "crystal": dict(glass)},
              {"name": "g2", "fraction": 0.5,
               "crystal": dict(_CU) if crystalline else dict(glass)}]
    raw = {
        "seed": {"mode": "fixed", "value": 11},
        "box": {"lengths": [20.0] * 3, "periodic": [True] * 3},
        "grains": {"number": 4, "lloyd_iterations": 0},
        "orientation": {"scheme": "random_uniform"},
        "phases": phases,
        "boundaries": {"geometry": "flat", "overlap_removal": {
            "enabled": True, "cutoff": "0.85*d_nn", "policy": "delete_shallower"}},
        "analysis": {"voxel_grid": "auto", "gb_character": True, "csl": False},
        "output": {"directory": str(tmp_path / "o")},
    }
    return run(resolve_config(raw))


def test_all_amorphous_multiphase_run_has_no_g26_row(tmp_path, monkeypatch):
    res = _multiphase_run(tmp_path, monkeypatch, crystalline=False)
    ids = {r.gate for r in res.gates.results()}
    assert {"G33", "G34", "G35"} <= ids
    assert "G26" not in ids                 # an empty 'per phase: .' row used to be recorded


def test_multiphase_run_with_a_crystalline_phase_still_reports_g26(tmp_path, monkeypatch):
    res = _multiphase_run(tmp_path, monkeypatch, crystalline=True)
    g26 = [r for r in res.gates.results() if r.gate == "G26"]
    assert len(g26) == 1
    assert g26[0].measured is not None and len(g26[0].measured) == 1   # the one crystalline phase


# ===========================================================================
# R-4 / B5 -- a HARD gate fails closed on a non-finite / invalid measurement
# ===========================================================================

INF = math.inf


@pytest.mark.parametrize("l_min", [INF, -20.0, 0.0, -INF, NAN])
def test_g34_invalid_shortest_lattice_vector_fails_closed(l_min):
    """``shortest_lattice_vector`` starts from ``best = inf``: ``d / inf == 0`` passed the gate;
    ``d / -20 < 0`` passed as measured = -1; a Python-float ``0.0`` raised ZeroDivisionError."""
    rows = _g34_rows([10.0, 12.0])
    rows[0]["l_min"] = l_min
    rows[0]["diameters"] = [10.0, 12.0]            # plain floats: no numpy division semantics
    g = gate_g34_glass_periodicity(rows, 1.0)
    assert g.gate == "G34" and not g.passed
    assert "refused" in g.message and "shortest lattice vector" in g.message


@pytest.mark.parametrize("l_min", [INF, -20.0, 0.0, NAN])
def test_g34_invalid_shortest_lattice_vector_fails_even_without_grains(l_min):
    """An amorphous phase that holds no grain still has an invalid glass cell."""
    rows = [{"name": "g", "l_min": l_min, "grain_ids": [], "diameters": []}]
    g = gate_g34_glass_periodicity(rows, 1.0)
    assert not g.passed
    assert "phase g" in g.message and "refused" in g.message


@pytest.mark.parametrize("d", [-1.0, -INF, NAN, INF])
def test_g34_invalid_diameter_fails_closed(d):
    g = gate_g34_glass_periodicity(_g34_rows([10.0, d]), 1.0)
    assert not g.passed and "refused" in g.message


def test_g34_valid_rows_keep_the_finite_message_byte_for_byte():
    ok = gate_g34_glass_periodicity(_g34_rows([10.0, 19.99]), 1.0)
    assert ok.message == ("2 amorphous grain(s): largest D/l_min = 0.999 (grain 1 of phase g: "
                          "diameter 19.99 A vs shortest lattice vector 20.00 A) < 1 - no grain "
                          "can contain two exact replicas of its glass cell")
    bad = gate_g34_glass_periodicity(_g34_rows([10.0, 25.0]), 1.0)
    assert not bad.passed and bad.measured == pytest.approx(1.25)
    assert bad.message.startswith("artificial periodicity: grain 1 of phase g")


def test_gr_l2_distance_returns_nan_when_the_reference_has_no_variance():
    """``d_min < r_hi < ceil(d_min / dr) * dr``: the mask keeps no bin (or only bins with
    g_in == 1), ``den == 0`` raised ZeroDivisionError and aborted the pipeline."""
    from grainsmith.atoms.amorphous import gr_l2_distance
    edges = np.arange(0.0, 5.0 + 1e-9, 0.1)
    g = np.ones(len(edges) - 1)
    # no bin above r_lo
    assert math.isnan(gr_l2_distance(g, g, edges, r_lo=5.0))
    # bins above r_lo exist but the reference equals 1 everywhere: den == 0
    assert math.isnan(gr_l2_distance(g * 2.0, g, edges, r_lo=2.0))


def test_gr_l2_distance_finite_values_are_unchanged():
    from grainsmith.atoms.amorphous import gr_l2_distance
    edges = np.arange(0.0, 1.0 + 1e-9, 0.25)
    g_in = np.array([0.0, 2.0, 0.0, 1.0])
    g_out = np.array([0.0, 1.0, 0.0, 1.0])
    # mask = edges[1:] > 0.25 -> bins 1..3; num = 1, den = 1 + 1 + 0
    assert gr_l2_distance(g_out, g_in, edges, 0.25) == pytest.approx(math.sqrt(0.5))


def test_g35_reports_a_non_finite_eps_with_a_clear_message():
    g = _g35(NAN)
    assert g.passed and g.message.startswith("WARN:")
    assert "non-finite measurement" in g.message
    assert g.measured is not None and math.isnan(g.measured)


def test_g21_single_inf_grain_is_one_non_finite_grain_not_a_leak():
    """``abs(inf) > 4 pi`` is True: one ``[inf]`` grain used to be counted twice and printed a
    spurious "leaked more than one topological unit" advice next to the non-finite note."""
    g = gate_g21_gauss_bonnet(np.array([INF]))
    assert g.passed and g.message.startswith("WARN: 1 grain(s)")
    assert "1 of them non-finite" in g.message
    assert "exceeds one topological unit" not in g.message
    assert gate_g21_gauss_bonnet(np.array([-INF, 1.0])).message.startswith("WARN: 1 grain(s)")
    nan = gate_g21_gauss_bonnet(np.array([NAN]))
    assert (nan.message.startswith("WARN: 1 grain(s)")
            and "exceeds one topological unit" not in nan.message)


def test_g21_finite_leak_and_non_finite_are_counted_separately():
    g = gate_g21_gauss_bonnet(np.array([100.0, INF, NAN, 1.0]))
    assert g.message.startswith("WARN: 3 grain(s)")        # one finite leak + two non-finite
    assert "2 of them non-finite" in g.message and "exceeds one topological unit" in g.message
    assert gate_g21_gauss_bonnet(np.array([100.0, 1.0])).message.startswith("WARN: 1 grain(s)")


# ===========================================================================
# R-4 / B6 -- the remaining qa gates
# ===========================================================================

def _g33_rows(*d_min):
    return [{"name": f"p{i}", "d_min": d, "r1": 2.5, "d_ref": 2.47, "source": "test"}
            for i, d in enumerate(d_min)]


@pytest.mark.parametrize("rows", [_g33_rows(INF), _g33_rows(0.0), _g33_rows(-1.0),
                                  _g33_rows(2.3, NAN), _g33_rows(2.3, INF), _g33_rows(NAN)])
def test_g33_invalid_d_min_fails_closed(rows):
    from grainsmith.qa import gate_g33_glass_cutoff
    g = gate_g33_glass_cutoff(rows, 2.0, "2.0")
    assert g.gate == "G33" and not g.passed
    assert "refused" in g.message and "d_min" in g.message


def test_g33_non_finite_cutoff_fails_closed():
    from grainsmith.qa import gate_g33_glass_cutoff
    for cutoff in (NAN, INF):
        g = gate_g33_glass_cutoff(_g33_rows(2.3), cutoff, "x")
        assert not g.passed and "refused" in g.message


def test_g33_finite_decisions_and_messages_are_unchanged():
    from grainsmith.qa import gate_g33_glass_cutoff
    ok = gate_g33_glass_cutoff(_g33_rows(2.3278), 2.0995, "0.85*d_nn")
    assert ok.passed and ok.measured == pytest.approx(2.0995 / 2.3278)
    assert ok.message.startswith("cutoff 2.0995 A (from '0.85*d_nn'")
    bad = gate_g33_glass_cutoff(_g33_rows(2.33), 2.33, "2.33")
    assert not bad.passed and bad.message.startswith("cutoff 2.3300 A is not below")


def _rep32(**over):
    rep = {"final_identity_misfit_max_A": 0.0, "final_identity_contacts_n": 3,
           "selfjoin_n_faces": 0, "selfjoin_eps0_max": 0.0}
    rep.update(over)
    return rep


@pytest.mark.parametrize("worst", [-INF, -1.0, -1e-30, INF, NAN])
def test_g32_commensurate_invalid_misfit_fails_closed(worst):
    from grainsmith.qa import gate_g32_selfjoin
    g = gate_g32_selfjoin(_rep32(final_identity_misfit_max_A=worst), commensurate=True)
    assert g.gate == "G32" and not g.passed


def test_g32_commensurate_finite_decisions_are_unchanged():
    from grainsmith.qa import gate_g32_selfjoin
    from grainsmith.qa import COMMENSURATE_EPS_TOL
    assert gate_g32_selfjoin(_rep32(), commensurate=True).passed
    assert gate_g32_selfjoin(_rep32(final_identity_misfit_max_A=COMMENSURATE_EPS_TOL),
                             commensurate=True).passed
    assert not gate_g32_selfjoin(_rep32(final_identity_misfit_max_A=2 * COMMENSURATE_EPS_TOL),
                                 commensurate=True).passed


@pytest.mark.parametrize("v", [-1e-9, -1.0])
def test_g27_negative_term_fails_closed(v):
    g = gate_g27_twin_closure(_audit27(box_volume_closure_rel=v))
    assert not g.passed and "NEGATIVE" in g.message


def test_g7_non_finite_cutoff_fails_closed():
    from grainsmith.qa import gate_g7_min_distance
    atoms = _atoms([[1.0, 1.0, 1.0], [1.2, 1.0, 1.0], [10.0, 10.0, 10.0]], [0, 0, 0])
    for cutoff in (NAN, INF, -INF):
        g = gate_g7_min_distance(atoms, cutoff, PER, L20)
        assert g.gate == "G7" and not g.passed
        assert "cutoff" in g.message and "not finite" in g.message
    # fewer than two atoms: the invalid cutoff is still refused
    assert not gate_g7_min_distance(_atoms([[1.0, 1.0, 1.0]], [0]), NAN, PER, L20).passed
    # finite behaviour unchanged
    ok = gate_g7_min_distance(atoms, 0.1, PER, L20)
    assert ok.passed and ok.measured == 0
    bad = gate_g7_min_distance(atoms, 0.5, PER, L20)
    assert not bad.passed and bad.measured == 1


@pytest.mark.parametrize("args", [
    (100, 0, NAN, 100.0), (100, 0, 1.0, NAN), (100, 0, INF, 100.0), (NAN, 0, 1.0, 100.0),
    (100, NAN, 1.0, 100.0)])
def test_g8_non_finite_input_never_prints_ok(args):
    """``nan > 0.05`` is False: the level read "ok" while ``passed`` was False."""
    from grainsmith.qa import gate_g8_atom_count
    g = gate_g8_atom_count(*args)
    assert g.gate == "G8" and not g.passed
    assert not g.message.startswith("ok"), g.message
    assert g.message.startswith("FAIL:") and "non-finite" in g.message


def test_g8_finite_messages_are_unchanged():
    from grainsmith.qa import gate_g8_atom_count
    assert gate_g8_atom_count(1000, 0, 1.0, 1000.0).message == (
        "ok: N_final=1000 vs N_est=1000 (rel. dev. 0.000%; warn > 2%, fail > 5%)")
    assert gate_g8_atom_count(970, 0, 1.0, 1000.0).message == (
        "WARN: N_final=970 vs N_est=1000 (rel. dev. 3.000%; warn > 2%, fail > 5%)")
    g = gate_g8_atom_count(900, 0, 1.0, 1000.0)
    assert not g.passed and g.message.startswith("FAIL: N_final=900 vs N_est=1000")
    assert gate_g8_atom_count(5, 10, 0.0, 1.0).message == "theoretical atom count is non-positive"


def test_g14_nan_misfit_warns_wherever_it_sits():
    """``max`` drops a NaN that is not its first element: ``{0: ok, 1: nan}`` read commensurate."""
    from grainsmith.qa import gate_g14_commensurate
    for misfits in ({0: (0.0, 0.0), 1: (NAN, NAN)}, {0: (NAN, NAN), 1: (0.0, 0.0)},
                    {0: (NAN, NAN)}, {0: (0.0, INF)}):
        g = gate_g14_commensurate(misfits)
        assert g.passed and g.message.startswith("WARN:"), g.message
        assert "non-finite" in g.message.lower()
    ok = gate_g14_commensurate({0: (0.0, 1e-15), 2: (0.0, 0.0)})
    assert ok.message.startswith("ok: lattice commensurate with the box")


def _dop(**over):
    r = {"element": "C", "nominal": 0.01, "achieved": 0.01,
         "enrichment_target": None, "enrichment_achieved": None}
    r.update(over)
    return r


@pytest.mark.parametrize("rows", [
    [_dop(), _dop(achieved=NAN)], [_dop(achieved=NAN), _dop()], [_dop(nominal=NAN)],
    [_dop(enrichment_target=NAN, enrichment_achieved=10.0)],
    [_dop(enrichment_target=10.0, enrichment_achieved=NAN)]])
def test_g17_nan_never_prints_ok(rows):
    from grainsmith.qa import gate_g17_doping_composition
    g = gate_g17_doping_composition(rows)
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "non-finite" in g.message.lower() or "E=n/a" in g.message


def test_g17_finite_message_is_unchanged():
    from grainsmith.qa import gate_g17_doping_composition
    g = gate_g17_doping_composition([_dop(achieved=0.0105, enrichment_target=10.0,
                                          enrichment_achieved=10.5)])
    assert g.message == ("ok: dopant achieved/nominal fraction (and enrichment) — "
                         "C: 0.0105/0.0100, E=10.50/10.00")
    assert g.measured == pytest.approx(0.0005)


def test_g22_non_finite_measurement_never_prints_ok():
    from tests.test_odf_gates import _rng, _sym_cubic
    from grainsmith.orientation.samplers import random_uniform
    from grainsmith.qa import gate_g22_odf_fidelity
    sym = _sym_cubic()
    n = 16
    q = random_uniform(n, _rng(5))
    v = _rng(7).lognormal(0.0, 0.7, n)
    perm = np.arange(n)
    q_nan = q.copy()
    q_nan[0] = NAN
    # a NaN orientation makes the kernel discrepancy NaN (mmd_vs_count = nan)
    g = gate_g22_odf_fidelity(v, perm, q_nan, sym, None, 0.5, 10.0, 8,
                              memory_limit_bytes=1e9, memory_limit_source="t")
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "non-finite" in g.message.lower()
    # a NaN cap or a NaN annealer drift is a failed comparison, not "no deviation"
    for kw in (dict(odf_drift_final_annealer=None, odf_drift_max=NAN),
               dict(odf_drift_final_annealer=NAN, odf_drift_max=0.5)):
        g = gate_g22_odf_fidelity(v, perm, q, sym, kw["odf_drift_final_annealer"],
                                  kw["odf_drift_max"], 10.0, 8,
                                  memory_limit_bytes=0.0, memory_limit_source="t")
        assert g.passed and g.message.startswith("WARN:"), g.message
        assert "non-finite" in g.message.lower()
    # finite inputs: "ok" as before
    good = gate_g22_odf_fidelity(v, perm, q, sym, 0.0, 0.5, 10.0, 8,
                                 memory_limit_bytes=1e9, memory_limit_source="t")
    assert good.message.startswith("ok:")


def test_g31_capacity_branch_nan_never_prints_ok():
    from grainsmith.qa import gate_g31_twin_targets
    rep = {"f3_coherent": NAN, "f3_target": "capacity", "tolerance": 0.01,
           "build_stop_reason": "done"}
    g = gate_g31_twin_targets(rep)
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "non-finite" in g.message.lower()
    rep["f3_coherent"] = INF
    assert gate_g31_twin_targets(rep).message.startswith("WARN:")
    rep["f3_coherent"] = 0.4123
    assert gate_g31_twin_targets(rep).message == (
        "ok: f3 capacity = 0.4123 (stop: done)")


# ===========================================================================
# K-6 -- free-surface slabs keep both wall planes; G8 weights them (Euler-Maclaurin)
# ===========================================================================
#
# ``fill_grain`` cut the free axis with exact ``0 <= z <= L``: float64 rounding put whole wall
# planes at -8.9e-16 or L + 1e-15 and deleted them at random, while SingleCrystalTessellation.owns
# (window [-tol, 1 + tol], tol = SINGLE_WINDOW_TOL) owns both walls.  The cut is now
# ``[-tol*L, (1+tol)*L]`` and the atoms in the tolerance bands are CLAMPED onto the wall plane (a
# LAMMPS ``boundary f`` box with vacuum = 0 loses atoms outside [0, L] at step 0).  The kept wall
# planes make N_final exceed rho*V; G8 compares the solid-angle weight sum N_eff = sum 2^(-k_i)
# with N_est (k_i = number of free walls atom i sits on).

_FCC = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
_SC = np.zeros((1, 3))
_Q_ID = np.array([1.0, 0.0, 0.0, 0.0])


def _cubic_fill(frac, n_cells, periodic, a=3.615):
    from grainsmith.atoms.fill import fill_grain
    from grainsmith.tessellation.single import SingleCrystalTessellation
    L = np.full(3, float(f"{n_cells * a:.6f}"))              # the config literal (36.15, not 3.615 * 10)
    tess = SingleCrystalTessellation(L, periodic)
    rng = np.random.Generator(np.random.PCG64(0))
    blk = fill_grain(0, tess, frac, ["Cu"] * len(frac), [None] * len(frac), a * np.eye(3),
                     _Q_ID, L, periodic, rng)
    return blk, L, len(frac) * n_cells ** 3, a ** -3 * len(frac)


@pytest.mark.parametrize("frac,n,periodic,n_final,n_eff", [
    (_FCC, 10, [True, True, False], 4200, 4000),          # Cu(100) slab
    (_FCC, 5, [True, False, False], 605, 500),            # nanowire
    (_FCC, 5, [False, False, False], 665, 500),           # nanocube
    (_SC, 4, [False, False, False], 125, 64),             # SC nanocube
    (_FCC, 4, [True, True, True], 256, 256),              # fully periodic: no wall
])
def test_k6_free_surface_box_keeps_every_wall_plane_and_neff_is_rho_v(frac, n, periodic,
                                                                        n_final, n_eff):
    from grainsmith.qa import free_wall_weighted_count
    blk, L, _, rho = _cubic_fill(frac, n, periodic)
    assert len(blk) == n_final
    for ax in range(3):
        if not periodic[ax]:
            z = blk.pos[:, ax]
            assert z.min() == 0.0 and z.max() == L[ax]       # both walls present, clamped exactly
    assert free_wall_weighted_count(blk.pos, L, periodic) == pytest.approx(n_eff, abs=1e-9)
    assert n_eff == pytest.approx(rho * float(np.prod(L)), rel=1e-12)


def test_k6_fill_clamps_the_tolerance_band_onto_the_wall_and_leaves_inner_atoms_alone():
    """The 10-cell Cu slab at the config literal L = 36.15: the wall planes come out of the
    lattice arithmetic at -3.6e-15 / L + 7e-15; they are kept AND put exactly on the wall.  Every
    atom strictly inside is the unclamped lattice site, bit for bit."""
    blk, L, _, _ = _cubic_fill(_FCC, 10, [True, True, False])
    a = 3.615
    z = blk.pos[:, 2]
    assert z.min() == 0.0 and z.max() == L[2]
    assert np.sum(z == 0.0) == 200 and np.sum(z == L[2]) == 200       # 10 x 10 x 2 atoms per wall
    ref = a * (0.5 * np.arange(-10, 11)) + L[2] / 2.0                # fill: A @ (T + f) + seed
    inner = np.unique(z[(z > 0.0) & (z < L[2])])
    ref_inner = np.unique(ref[1:-1])
    assert np.array_equal(inner, ref_inner)
    # x / y are periodic: not clamped, still the torus window
    assert blk.pos[:, 0].min() >= -1e-12 * L[0] and blk.pos[:, 0].max() < L[0]


def test_k6_free_wall_weighted_count_is_the_plain_count_without_wall_atoms():
    from grainsmith.qa import free_wall_weighted_count
    rng = np.random.default_rng(3)
    pos = rng.random((500, 3)) * 30.0
    assert free_wall_weighted_count(pos, L20 * 1.5, [True, False, False]) == 500.0
    assert free_wall_weighted_count(pos, L20 * 1.5, [False, False, False]) == 500.0
    # a periodic axis never carries a wall: atoms at 0 / L of a periodic axis weigh 1
    wall = np.array([[0.0, 5.0, 5.0], [20.0, 5.0, 5.0], [10.0, 5.0, 5.0]])
    assert free_wall_weighted_count(wall, L20, [True, True, True]) == 3.0
    assert free_wall_weighted_count(wall, L20, [False, True, True]) == 2.0       # 1/2 + 1/2 + 1
    corner = np.array([[0.0, 0.0, 0.0], [20.0, 20.0, 20.0], [0.0, 20.0, 10.0]])
    assert free_wall_weighted_count(corner, L20, [False, False, False]) == 0.125 + 0.125 + 0.25


def test_g8_neff_is_optional_and_keeps_the_plain_message_byte_for_byte():
    from grainsmith.qa import gate_g8_atom_count
    plain = gate_g8_atom_count(1000, 0, 1.0, 1000.0)
    for n_eff in (None, 1000, 1000.0):
        g = gate_g8_atom_count(1000, 0, 1.0, 1000.0, n_eff=n_eff)
        assert (g.passed, g.measured, g.message) == (plain.passed, plain.measured, plain.message)
    assert "N_eff" not in plain.message


def test_g8_with_wall_weights_measures_neff_and_prints_both_counts():
    from grainsmith.qa import gate_g8_atom_count
    # Cu(100) 10^3 slab: N_final = 4200 is 5 % above rho*V (5.000000000000001 % with the real
    # rho = 4 / 3.615^3, V = 36.15^3: a hard FAIL); N_eff = 4000
    rho, vol = 4.0 / 3.615 ** 3, 36.15 ** 3
    plain = gate_g8_atom_count(4200, 0, rho, vol)
    assert plain.measured == pytest.approx(0.05, abs=1e-12)
    g = gate_g8_atom_count(4200, 0, rho, vol, n_eff=4000.0)
    assert g.passed and g.measured < 1e-12
    assert g.message.startswith("ok: N_final=4200 (free-wall weighted N_eff=4000.0) vs "
                                "N_est=4000 (rel. dev. 0.000%")
    # a real defect is still caught on the weighted count
    assert not gate_g8_atom_count(4200, 0, rho, vol, n_eff=3700.0).passed
    nan = gate_g8_atom_count(4200, 0, rho, vol, n_eff=NAN)
    assert not nan.passed and not nan.message.startswith("ok")


def _slab_run(tmp_path, lengths=(36.15, 36.15, 36.15), periodic=(True, True, False), doping=None):
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    box = {"lengths": list(lengths), "periodic": list(periodic)}
    if not all(periodic):
        box["vacuum"] = 10.0
    raw = {
        "seed": {"mode": "fixed", "value": 7},
        "box": box,
        "grains": {"number": 1},
        "crystal": {"space_group": {"number": 225}, "lattice": {"a": 3.615},
                    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]},
        "orientation": {"scheme": "fixed", "fixed": {"euler_bunge_deg": [0.0, 0.0, 0.0]}},
        "output": {"directory": str(tmp_path / "out")},
    }
    if doping is not None:
        raw["doping"] = doping
    return run(resolve_config(raw))


def test_k6_e2e_cu_slab_keeps_both_wall_layers_and_g8_passes_through_neff(tmp_path):
    """HEAD: 3800 atoms (both wall layers deleted, G8 deviation exactly 5.0 %).  Now 4200 atoms
    (the {100} wall planes are 200 atoms each) and G8 = N_eff 4000 vs N_est 4000."""
    res = _slab_run(tmp_path)
    assert len(res.atoms) == 4200
    g8 = {r.gate: r for r in res.gates.results()}["G8"]
    assert g8.passed and g8.measured == pytest.approx(0.0, abs=1e-12)
    assert "N_final=4200 (free-wall weighted N_eff=4000.0) vs N_est=4000" in g8.message
    z = res.atoms.pos[:, 2]
    assert z.min() == 0.0 and z.max() == pytest.approx(36.15) and z.max() <= 36.15


def test_k6_e2e_periodic_run_g8_message_is_the_plain_one(tmp_path):
    res = _slab_run(tmp_path, periodic=(True, True, True))
    g8 = {r.gate: r for r in res.gates.results()}["G8"]
    assert g8.message == ("ok: N_final=4000 vs N_est=4000 (rel. dev. 0.000%; warn > 2%, "
                          "fail > 5%)")


# ===========================================================================
# R-4b -- G8 weights the deleted wall atoms, material density rows, G28 wording, zero divisors
# ===========================================================================
#
# K-6 made G8 compare N_eff = sum 2^(-k_i) with N_est, but N_est still subtracted the UNWEIGHTED
# deletion count: an overlap-deleted atom that sat on a free wall removes only 2^(-k) of a site, so
# N_est = rho*V - sum_deleted 2^(-k_i) (= N_eff(host before deletion) - N_eff(host after)).  The same
# weighting applies to the summary.csv "material" density rows (a Cu(100) 10-cell slab read 9.38
# g/cm3 instead of the bulk 8.93).  G28's message said "purely coherent boundaries" for a count
# that is taken at the LISTED coherent contacts.  G17 / G33 divided by a zero target / d_ref.

def _summary_values(outdir):
    import csv
    with open(Path(outdir) / "summary.csv", newline="", encoding="utf-8") as fh:
        return {(r["section"], r["key"]): r["value"] for r in csv.DictReader(fh)}


def _wall_weights(pos, L, periodic):
    """Independent re-implementation of the 2^(-k) weight of every atom (k = free walls it is ON)."""
    from grainsmith.constants import SINGLE_WINDOW_TOL
    k = np.zeros(len(pos), dtype=int)
    for ax in range(3):
        if not periodic[ax]:
            tol = SINGLE_WINDOW_TOL * L[ax]
            k += (np.abs(pos[:, ax]) <= tol) | (np.abs(pos[:, ax] - L[ax]) <= tol)
    return 0.5 ** k


# ---- item 1: G8 N_est = rho*V - weighted deletions -------------------------------------------------

@pytest.mark.parametrize("n_deleted_eff", [None, 30, 30.0])
def test_r4b_g8_deleted_weight_is_optional_and_plain_message_unchanged(n_deleted_eff):
    from grainsmith.qa import gate_g8_atom_count
    plain = gate_g8_atom_count(970, 30, 1.0, 1000.0)
    g = gate_g8_atom_count(970, 30, 1.0, 1000.0, n_deleted_eff=n_deleted_eff)
    assert (g.passed, g.measured, g.message) == (plain.passed, plain.measured, plain.message)
    assert "wall-weighted" not in g.message
    # combined with the survivor weights, equal deletion counts are still the plain message
    withn = gate_g8_atom_count(1000, 30, 1.0, 1000.0, n_eff=1000.0)
    assert gate_g8_atom_count(1000, 30, 1.0, 1000.0, n_eff=1000.0,
                              n_deleted_eff=n_deleted_eff).message == withn.message


def test_r4b_g8_weighted_deletions_enter_n_est_and_the_message_says_so():
    from grainsmith.qa import gate_g8_atom_count
    # 20 atoms deleted, 10 of them on a free face (weight 1/2) -> 15 sites of volume removed
    g = gate_g8_atom_count(985, 20, 1.0, 1000.0, n_deleted_eff=15.0)
    assert g.passed and g.measured == 0.0
    assert g.message.startswith(
        "ok: N_final=985 vs N_est=985 (rel. dev. 0.000%; warn > 2%, fail > 5%")
    assert "15 wall-weighted deletions of 20 deleted atoms" in g.message
    # the unweighted gate would have expected 980
    plain = gate_g8_atom_count(985, 20, 1.0, 1000.0)
    assert plain.measured == pytest.approx(5.0 / 980.0)
    # a real defect is still caught on the weighted estimate
    assert not gate_g8_atom_count(900, 20, 1.0, 1000.0, n_deleted_eff=15.0).passed
    # a fractional weighted count prints without noise
    assert "197.5 wall-weighted deletions of 200 deleted atoms" in gate_g8_atom_count(
        985, 200, 1.0, 1200.0, n_deleted_eff=197.5).message


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_r4b_g8_non_finite_weighted_deletions_never_read_ok(bad):
    from grainsmith.qa import gate_g8_atom_count
    g = gate_g8_atom_count(985, 20, 1.0, 1000.0, n_deleted_eff=bad)
    assert not g.passed and not g.message.startswith("ok"), g.message
    # +inf deletions make the theoretical count -inf: the existing non-positive refusal (as for an
    # infinite unweighted n_deleted); NaN / -inf are the non-finite refusal
    assert (g.message == "theoretical atom count is non-positive" if bad == INF else
            g.message.startswith("FAIL:") and "non-finite" in g.message)


def test_r4b_e2e_slab_with_deleted_wall_atoms_g8_uses_the_weighted_deletion(tmp_path):
    """x is 0.2 A longer than ten cells: the lattice planes at both ends of the free-z slab sit 0.2 A
    apart through the periodic seam and overlap removal deletes one whole {100} half-plane: 21 layers
    x 10 atoms = 210 atoms, of which the two wall layers (z = 0, z = L; 10 atoms each) weigh 1/2: the
    deleted volume is 200 sites.  HEAD subtracted 210 (N_est = 3812)."""
    from grainsmith.qa import free_wall_weighted_count
    res = _slab_run(tmp_path, lengths=(36.35, 36.15, 36.15))
    L = np.array([36.35, 36.15, 36.15])
    assert res.n_generated == 4410 and res.n_deleted == 210 and len(res.atoms) == 4200
    n_eff = free_wall_weighted_count(res.atoms.pos, L, [True, True, False])
    assert n_eff == 4000.0
    rho = float(_summary_values(res.outdir)["crystal", "number_density_per_A3"])
    n_est = rho * float(np.prod(L)) - 200.0
    assert round(n_est) == 3822
    g8 = {r.gate: r for r in res.gates.results()}["G8"]
    assert g8.measured == pytest.approx(abs(n_eff - n_est) / n_est, rel=1e-12)
    assert "N_est=3822" in g8.message and "N_est=3812" not in g8.message
    assert "200 wall-weighted deletions of 210 deleted atoms" in g8.message


@pytest.mark.parametrize("periodic", [(True, True, False), (True, True, True)])
def test_r4b_g8_and_density_rows_are_the_plain_ones_without_wall_atoms(tmp_path, periodic):
    """Bit-identity guard: a random-orientation polycrystal with overlap deletions has no atom on a
    wall (k = 0 for all), so G8 is the plain gate on the unweighted deletion count and the material
    density rows are len(atoms)/V and total_mass/V exactly."""
    from grainsmith.config.resolve import resolve_config
    from grainsmith.constants import AMU_PER_A3_TO_G_PER_CM3
    from grainsmith.pipeline import run
    from grainsmith.qa import free_wall_weighted_count, gate_g8_atom_count
    box = {"lengths": [40.0, 40.0, 40.0], "periodic": list(periodic)}
    if not all(periodic):
        box["vacuum"] = 5.0
    raw = {"seed": {"mode": "fixed", "value": 3}, "box": box, "grains": {"number": 4},
           "crystal": {"space_group": {"number": 225}, "lattice": {"a": 3.615},
                       "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}]},
           "orientation": {"scheme": "random_uniform"},
           "output": {"directory": str(tmp_path / "out")}}
    res = run(resolve_config(raw))
    L = np.array([40.0, 40.0, 40.0])
    assert res.n_deleted > 0
    assert free_wall_weighted_count(res.atoms.pos, L, list(periodic)) == float(len(res.atoms))
    s = _summary_values(res.outdir)
    plain = gate_g8_atom_count(len(res.atoms), res.n_deleted,
                               float(s["crystal", "number_density_per_A3"]), float(np.prod(L)))
    g8 = {r.gate: r for r in res.gates.results()}["G8"]
    assert (g8.passed, g8.measured, g8.message) == (plain.passed, plain.measured, plain.message)
    assert "wall-weighted" not in g8.message and "N_eff" not in g8.message
    V = float(np.prod(L))
    mass = float(s["atoms", "mass_total_amu"])
    assert float(s["atoms", "number_density_material_per_A3"]) == len(res.atoms) / V
    assert float(s["atoms", "density_material_g_cm3"]) == mass / V * AMU_PER_A3_TO_G_PER_CM3


# ---- item 2: summary.csv material density rows ---------------------------------------------------

def test_r4b_slab_material_density_rows_are_the_bulk_density_export_rows_are_literal(tmp_path):
    """Cu(100) 10-cell slab: 4200 atoms, N_eff = 4000.  HEAD wrote 9.381 g/cm3 (+5 %) for the
    material density; the weighted value equals the fully periodic crystal's 8.9345."""
    from grainsmith.constants import AMU_PER_A3_TO_G_PER_CM3
    slab = _slab_run(tmp_path / "slab")
    bulk = _slab_run(tmp_path / "bulk", periodic=(True, True, True))
    s, b = _summary_values(slab.outdir), _summary_values(bulk.outdir)
    L = np.full(3, 36.15)
    V = float(np.prod(L))
    V_export = float(np.prod(L + np.array([0.0, 0.0, 10.0])))
    m_cu = float(s["lammps_masses", "Cu"])
    assert len(slab.atoms) == 4200 and len(bulk.atoms) == 4000
    assert float(s["atoms", "number_density_material_per_A3"]) == pytest.approx(4000.0 / V, rel=1e-12)
    assert float(s["atoms", "density_material_g_cm3"]) == pytest.approx(
        float(b["atoms", "density_material_g_cm3"]), rel=1e-12)
    assert float(s["atoms", "density_material_g_cm3"]) == pytest.approx(
        4000.0 * m_cu / V * AMU_PER_A3_TO_G_PER_CM3, rel=1e-12)
    # literal quantities: the atoms that are in the file, the exported box including the vacuum
    assert float(s["atoms", "mass_total_amu"]) == pytest.approx(4200 * m_cu, rel=1e-12)
    assert float(s["atoms", "number_density_export_per_A3"]) == pytest.approx(4200 / V_export, rel=1e-12)
    assert float(s["atoms", "density_export_g_cm3"]) == pytest.approx(
        4200 * m_cu / V_export * AMU_PER_A3_TO_G_PER_CM3, rel=1e-12)
    # the periodic crystal is untouched
    assert float(b["atoms", "number_density_material_per_A3"]) == 4000 / V


def test_r4b_doped_slab_material_density_uses_the_weighted_mass_of_the_final_atoms(tmp_path):
    """Doping happens after the G8 snapshot; the density rows see the FINAL atoms: every atom (host or
    dopant) weighs 2^(-k) at its own position and carries its own mass."""
    from grainsmith.constants import AMU_PER_A3_TO_G_PER_CM3
    res = _slab_run(tmp_path, doping={"dopants": [
        {"element": "Ni", "mode": "substitutional", "host": "Cu", "concentration": 0.05}]})
    s = _summary_values(res.outdir)
    L = np.full(3, 36.15)
    V = float(np.prod(L))
    mass = {sp: float(s["lammps_masses", sp]) for sp in ("Cu", "Ni")}
    w = _wall_weights(res.atoms.pos, L, [True, True, False])
    m_i = np.array([mass[sp] for sp in res.atoms.species])
    n_ni = int(np.sum(res.atoms.species == "Ni"))
    assert n_ni > 0 and np.sum(w) == 4000.0
    assert 0.5 in w and 0.25 not in w                       # a slab has faces only
    assert float(s["atoms", "number_density_material_per_A3"]) == pytest.approx(
        float(np.sum(w)) / V, rel=1e-12)
    assert float(s["atoms", "density_material_g_cm3"]) == pytest.approx(
        float(np.sum(m_i * w)) / V * AMU_PER_A3_TO_G_PER_CM3, rel=1e-12)
    assert float(s["atoms", "mass_total_amu"]) == pytest.approx(float(np.sum(m_i)), rel=1e-12)
    # not the unweighted mass over V (which a wall-heavy dopant draw would make 5 % too large)
    assert float(s["atoms", "density_material_g_cm3"]) != pytest.approx(
        float(np.sum(m_i)) / V * AMU_PER_A3_TO_G_PER_CM3, rel=1e-3)


# ---- item 3: G28 message --------------------------------------------------------------------------

def test_r4b_g28_message_says_what_was_counted():
    from grainsmith.qa import gate_g28_twin_registry
    audit = dict(n_registry_failures=0, n_coherent_contacts=7)
    img = gate_g28_twin_registry(audit, 3, image_aware=True)
    assert img.message == ("0 of 7 coherent contacts fail the 3-D registry test; "
                           "3 atoms deleted at listed coherent contacts")
    assert "purely coherent" not in img.message
    pair = gate_g28_twin_registry(audit, 3, image_aware=False)
    assert pair.message == ("0 of 7 coherent contacts fail the 3-D registry test; "
                            "3 atoms deleted across purely coherent boundaries")
    # a caller that does not say keeps the (weaker) pair-level wording
    assert gate_g28_twin_registry(audit, 3).message == pair.message
    # pass / fail / measured do not depend on the wording
    for flag in (True, False):
        g = gate_g28_twin_registry(audit, 3, image_aware=flag)
        assert not g.passed and g.measured == 3
        assert gate_g28_twin_registry(audit, 0, image_aware=flag).passed
        none = gate_g28_twin_registry(audit, None, image_aware=flag)
        assert none.passed and none.message.endswith("atomistic check not evaluated")


# ---- item 4: zero divisors -------------------------------------------------------------------------

def _no_warnings():
    import warnings
    cm = warnings.catch_warnings()
    cm.__enter__()
    warnings.simplefilter("error")
    return cm


@pytest.mark.parametrize("e_t", [0.0, -0.0, np.float64(0.0)])
@pytest.mark.parametrize("e_a", [0.0, 5.0, np.float64(5.0), np.float64(0.0)])
def test_r4b_g17_zero_enrichment_target_warns_instead_of_dividing(e_t, e_a):
    from grainsmith.qa import gate_g17_doping_composition
    cm = _no_warnings()
    try:
        g = gate_g17_doping_composition([_dop(enrichment_target=e_t, enrichment_achieved=e_a)])
    finally:
        cm.__exit__(None, None, None)
    assert g.passed and g.message.startswith("WARN:"), g.message
    assert "relative deviation undefined: target enrichment is 0" in g.message
    assert g.measured == 0.0                                  # the composition drift itself is measured


def test_r4b_g17_non_finite_enrichment_target_does_not_warn_numpy():
    from grainsmith.qa import gate_g17_doping_composition
    cm = _no_warnings()
    try:
        g = gate_g17_doping_composition([_dop(enrichment_target=np.float64(INF),
                                              enrichment_achieved=np.float64(10.0))])
    finally:
        cm.__exit__(None, None, None)
    assert g.passed and g.message.startswith("WARN:") and "non-finite" in g.message.lower()


def test_r4b_g17_finite_nonzero_targets_are_byte_identical():
    from grainsmith.qa import gate_g17_doping_composition
    for e_t, e_a, level in ((10.0, 10.5, "ok"), (np.float64(10.0), np.float64(10.5), "ok"),
                            (10.0, 20.0, "WARN"), (2.5, 2.0, "WARN")):
        g = gate_g17_doping_composition([_dop(achieved=0.0105, enrichment_target=e_t,
                                              enrichment_achieved=e_a)])
        assert g.message == (f"{level}: dopant achieved/nominal fraction (and enrichment) — "
                             f"C: 0.0105/0.0100, E={float(e_a):.2f}/{float(e_t):.2f}")
        assert g.measured == pytest.approx(0.0005)


def _g33_row(d_min, d_ref):
    return {"name": "p0", "d_min": d_min, "r1": 2.5, "d_ref": d_ref, "source": "test"}


@pytest.mark.parametrize("d_ref", [0.0, -1.0, NAN, INF, -INF, np.float64(0.0), np.float64(NAN)])
@pytest.mark.parametrize("cutoff", [2.0, 2.4])               # below / not below d_min = 2.33
def test_r4b_g33_invalid_d_ref_fails_closed_without_dividing(d_ref, cutoff):
    from grainsmith.qa import gate_g33_glass_cutoff
    cm = _no_warnings()
    try:
        g = gate_g33_glass_cutoff([_g33_row(2.33, d_ref)], cutoff, "x")
    finally:
        cm.__exit__(None, None, None)
    assert g.gate == "G33" and not g.passed
    assert "refused" in g.message and "d_ref" in g.message
    assert math.isnan(g.measured)


def test_r4b_g33_invalid_d_ref_of_one_phase_among_valid_ones_is_refused():
    from grainsmith.qa import gate_g33_glass_cutoff
    rows = [_g33_row(2.33, 2.47), dict(_g33_row(2.4, 0.0), name="bad")]
    g = gate_g33_glass_cutoff(rows, 2.0, "x")
    assert not g.passed and "bad: d_ref=0.0" in g.message
