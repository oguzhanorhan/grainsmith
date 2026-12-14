"""Regression tests for w10-c-leftovers (C1 winding, C2 resolved guard, C3 sentinel text).

C1: every FlatFace of TwinFlatTessellation (both piece_cells and cells, both a-side and
    b-side of every engine contact) winds counter-clockwise about its outward unit_normal,
    with Newell normal magnitude matching face.area.
C2: _commensurate_geometry_text never raises when config.twins.commensurate.resolved is
    None or missing keys, and stays byte-identical for a fully resolved bicrystal.
C3: twins_report.md and METHODS.md never print the internal -1 sentinel for
    min_mirror_separation when n_lamella_separations == 0, while staying byte-identical
    when separations are present.
"""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grainsmith.config.resolve import resolve_config
from grainsmith.io.common import Provenance
from grainsmith.io.methods import _Abbrevs, _commensurate_geometry_text, build_methods_md
from grainsmith.io.twins_report import write_twins_report_md
from grainsmith.pipeline import run
from grainsmith.tessellation.twins.builder import build_exact
from grainsmith.tessellation.twins.engine import TwinEngine
from grainsmith.tessellation.twins.params import Budget
from tests.test_twins_pipeline import raw_config
from tests.twins_common import make_flat, params
from tests.twins_commensurate_common import raw as comm_raw

_PROV = Provenance(
    version="1.1.1",
    timestamp_iso="2026-06-11T00:00:00Z",
    seed=20261130,
    config_sha256="a" * 64,
    provenance_sha256="b" * 64,
    title="c-leftovers test",
)


def _newell_normal(vertices: np.ndarray) -> np.ndarray:
    """Newell area-weighted normal N = 1/2 sum_k p_k x p_{k+1} (indices mod n)."""
    p = np.asarray(vertices, dtype=np.float64)
    return 0.5 * np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)


def _assert_all_faces_ccw(tess) -> None:
    """Every face in piece_cells and in cells winds CCW about unit_normal with |N| == area."""
    for label, cell_list in (("piece_cells", tess.piece_cells), ("cells", tess.cells)):
        assert len(cell_list) > 0, f"{label} is empty"
        total_faces = 0
        for cell in cell_list:
            for idx, face in enumerate(cell.faces):
                total_faces += 1
                n_vec = _newell_normal(face.vertices)
                dot = float(np.dot(n_vec, face.unit_normal))
                assert dot > 0.0, (
                    f"{label}[{cell.grain_id}].faces[{idx}] (nbr={face.neighbor_id}) "
                    f"winds CW: Newell·n = {dot:.6g} <= 0"
                )
                assert float(np.linalg.norm(n_vec)) == pytest.approx(face.area, rel=1e-9), (
                    f"{label}[{cell.grain_id}].faces[{idx}] area mismatch"
                )
                assert face.vertices.flags.c_contiguous
        assert total_faces > 0, f"{label} has no faces"


# ===========================================================================
# C1: TwinFlatTessellation face winding (CCW about outward unit_normal)
# ===========================================================================

@pytest.mark.parametrize("power", [False, True])
def test_c1_contact_polygons_wind_ccw_about_a_side_normal(power: bool):
    """Confirm the engine premise: c.poly winds CCW about c.n (and CW about -c.n)."""
    tess, q, _L, rng = make_flat(5, 70.0, 2 if not power else 3, power=power)
    res = build_exact(tess, q, params(f3_target=0.25, budget=Budget(max_candidates=200)), rng)
    assert isinstance(res.engine, TwinEngine)
    assert len(res.engine.contacts) > 0
    for cid, c in res.engine.contacts.items():
        n_a = _newell_normal(c.poly)
        assert float(np.dot(n_a, c.n)) > 0.0, f"contact {cid} a-side polygon is not CCW about c.n"
        assert float(np.linalg.norm(n_a)) == pytest.approx(c.area, rel=1e-9)
        n_b_unreversed = _newell_normal(c.poly - c.s[None, :])
        assert float(np.dot(n_b_unreversed, -c.n)) < 0.0
        n_b_reversed = _newell_normal((c.poly - c.s[None, :])[::-1])
        assert float(np.dot(n_b_reversed, -c.n)) > 0.0


@pytest.mark.parametrize("power", [False, True])
def test_c1_twin_tessellation_faces_wind_ccw_random_trd(power: bool):
    """Every face in piece_cells and cells of a random-TRD TwinFlatTessellation winds CCW."""
    tess, q, _L, rng = make_flat(5, 70.0, 2 if not power else 3, power=power)
    res = build_exact(tess, q, params(f3_target=0.25, budget=Budget(max_candidates=200)), rng)
    _assert_all_faces_ccw(res.tess)


def test_c1_twin_tessellation_faces_wind_ccw_commensurate(tmp_path: Path):
    """Every face in piece_cells and cells of a commensurate TwinFlatTessellation winds CCW."""
    comm = dict(
        kind="single_crystal",
        cells=[6, 6, 6],
        families=[dict(grain=0, variant="111", period_layers=6, thickness_layers=3, offset_layers=3)],
    )
    res = run(resolve_config(comm_raw(tmp_path, comm)))
    # Ensure perfect contacts are present so piece_cells and cells differ
    assert res.twins.report["identity_contacts"]["perfect"] > 0
    _assert_all_faces_ccw(res.tess)


def _assert_b_side_keeps_p0_and_reverses_tail(twin_res, tess) -> None:
    """Every b-side face keeps P[0] = c.poly[0] - c.s bitwise and reverses P[1:]."""
    eng = twin_res.engine
    assert isinstance(eng, TwinEngine)
    o2n = twin_res.old_to_new
    cursor = [0] * len(tess.piece_cells)
    checked = 0
    for cid in sorted(eng.contacts):
        c = eng.contacts[cid]
        a, b = o2n[c.a], o2n[c.b]
        fa = tess.piece_cells[a].faces[cursor[a]]
        cursor[a] += 1
        fb = tess.piece_cells[b].faces[cursor[b]]
        cursor[b] += 1
        assert fa.neighbor_id == b and np.array_equal(fa.unit_normal, c.n)
        assert fb.neighbor_id == a and np.array_equal(fb.unit_normal, -c.n)
        shifted = c.poly - c.s[None, :]
        assert np.array_equal(fb.vertices[0], c.poly[0] - c.s), (
            f"contact {cid} b-side vertices[0] drifted from c.poly[0] - c.s"
        )
        assert np.array_equal(fb.vertices[1:], shifted[:0:-1]), (
            f"contact {cid} b-side vertices[1:] is not the reversed tail"
        )
        checked += 1
    assert checked > 0
    assert all(
        cursor[g] == len(tess.piece_cells[g].faces) for g in range(len(tess.piece_cells))
    )


def test_c1_b_side_face_keeps_first_vertex_and_reverses_tail(tmp_path: Path):
    """b-side faces keep vertices[0] == c.poly[0] - c.s bitwise (bit-identical _plane_margin)."""
    # Random-TRD
    parent, q, _L, rng = make_flat(5, 70.0, 2, power=False)
    rand_res = build_exact(parent, q, params(f3_target=0.25, budget=Budget(max_candidates=200)), rng)
    _assert_b_side_keeps_p0_and_reverses_tail(rand_res, rand_res.tess)

    # Commensurate
    comm = dict(
        kind="single_crystal",
        cells=[6, 6, 6],
        families=[dict(grain=0, variant="111", period_layers=6, thickness_layers=3, offset_layers=3)],
    )
    comm_res = run(resolve_config(comm_raw(tmp_path, comm)))
    _assert_b_side_keeps_p0_and_reverses_tail(comm_res.twins, comm_res.tess)


# ===========================================================================
# C2: _commensurate_geometry_text survives missing / None resolved dict
# ===========================================================================

_PINNED_BICRYSTAL_GEOMETRY_TEXT = (
    "The periodic cell is COMMENSURATE with the crystal by construction (twins.mode "
    "'commensurate', kind 'bicrystal'): its box vectors, 57.1582 × 17.1475 × 18.0750 Å along "
    "x||[3 1 0] (boundary normal), y||[-1 3 0], z||[001] in the crystal frame of grain 1, are "
    "exact vectors of the face-centred cubic (FCC) lattice (a = 3.615 Å) and of the "
    "coincidence-site lattice of the two grains (symmetric tilt boundary (3 1 0)[001], Σ5; "
    "two boundaries, one of them through the periodic wrap; grain 2 is grain 1 rotated by 180° "
    "about the boundary normal and rigidly translated by scan 8^3 -> (0.000, 0.000, 0.000) of "
    "its conventional cell), so the lattice misfit across every periodic face is zero (the "
    "self-join defect of random orientations is absent by definition)."
)


@pytest.fixture(scope="module")
def bicrystal_run(tmp_path_factory: pytest.TempPathFactory):
    d = tmp_path_factory.mktemp("bicrystal_c")
    cfg = resolve_config(comm_raw(d, dict(kind="bicrystal", sigma=5, lateral_multiples=[3, 5])))
    return run(cfg)


@pytest.fixture(scope="module")
def film_run(tmp_path_factory: pytest.TempPathFactory):
    d = tmp_path_factory.mktemp("film_c")
    cfg = resolve_config(comm_raw(d, dict(kind="film", lateral_cells=[6, 4], layers=[6, 6, 6])))
    return run(cfg)


@pytest.fixture(scope="module")
def random_trd_run(tmp_path_factory: pytest.TempPathFactory):
    d = tmp_path_factory.mktemp("random_trd_c")
    cfg = resolve_config(raw_config(d, "flat", box=70.0, n=5))
    return run(cfg)


def test_c2_commensurate_geometry_text_full_resolved_is_byte_identical(bicrystal_run):
    """Fully resolved bicrystal text is pinned byte-for-byte against the pre-fix output."""
    text = _commensurate_geometry_text(bicrystal_run.config, bicrystal_run.twins, _Abbrevs())
    assert text == _PINNED_BICRYSTAL_GEOMETRY_TEXT


def test_c2_commensurate_geometry_text_survives_none_resolved(bicrystal_run):
    """resolved=None must return readable text with placeholders instead of raising."""
    cfg = bicrystal_run.config.model_copy(deep=True)
    cfg.twins.commensurate.resolved = None
    text = _commensurate_geometry_text(cfg, bicrystal_run.twins, _Abbrevs())
    assert "kind 'bicrystal'" in text
    assert "n/a" in text
    assert "None" not in text


@pytest.mark.parametrize(
    "resolved_dict",
    [
        {},
        {"axes": "x, y, z"},
        {"axes": "x, y, z", "boundary_plane": [3, 1, 0]},
        {"axes": "x, y, z", "sigma": 5},
        {"axes": "x, y, z", "boundary_plane": None, "sigma": None},
    ],
)
def test_c2_commensurate_geometry_text_survives_missing_keys(bicrystal_run, resolved_dict):
    """Missing or None boundary_plane / sigma keys must not raise KeyError or TypeError."""
    cfg = bicrystal_run.config.model_copy(deep=True)
    cfg.twins.commensurate.resolved = dict(resolved_dict)
    text = _commensurate_geometry_text(cfg, bicrystal_run.twins, _Abbrevs())
    assert "kind 'bicrystal'" in text
    assert "n/a" in text
    assert "None" not in text
    if resolved_dict.get("boundary_plane") == [3, 1, 0]:
        assert "(3 1 0)[001]" in text
    if resolved_dict.get("sigma") == 5:
        assert "Σ5" in text


# ===========================================================================
# C3: no "-1" sentinel printed when n_lamella_separations == 0
# ===========================================================================

_PINNED_FILM_G29_LINE = (
    "* G29 lamella separations: 2; minimum s = **6** (s_min = 3); below s_min: **0**; "
    "smallest domain thickness at creation (period-aware) 6.000 layers (m_min = 3), "
    "below m_min: **0**"
)

_PINNED_FILM_METHODS_SENTENCE = (
    "The finished model contains 3 pieces; 0 of 2 coherent contacts fail the re-measured "
    "three-dimensional registry test, the minimum mirror-layer separation is 6, and 7 "
    "same-orientation contacts are perfect continuations (0 inherited, 0 new-misfit)."
)

_PINNED_RANDOM_TRD_SEP_LINE = (
    "* lamella mirror-layer separations: 14; minimum s = **3** (s_min = 3); below s_min: **0**"
)

_PINNED_RANDOM_TRD_METHODS_SENTENCE = (
    "0 of 23 coherent contacts failed the re-measured registry test, the minimum mirror-layer "
    "separation was 3, and the self-join diagnostic of the untwinned tessellation was 'SEVERE'."
)


def test_c3_commensurate_zero_separations_report_hides_sentinel(bicrystal_run):
    """Plain bicrystal report hides the -1 sentinel while preserving the data contract."""
    rep = bicrystal_run.twins.report
    assert rep["n_lamella_separations"] == 0
    assert rep["min_mirror_separation"] == -1

    report_md = (Path(bicrystal_run.outdir) / "twins_report.md").read_text(encoding="utf-8")
    g29_line = next(s for s in report_md.splitlines() if s.startswith("* G29 lamella separations:"))
    assert "-1" not in g29_line
    assert "no separation" in g29_line.lower()


def test_c3_commensurate_zero_separations_methods_hides_sentinel(bicrystal_run):
    """Plain bicrystal METHODS paragraph hides the -1 sentinel."""
    methods_md = (Path(bicrystal_run.outdir) / "METHODS.md").read_text(encoding="utf-8")
    assert "separation is -1" not in methods_md
    assert "no lamella mirror-layer separations" in methods_md


def test_c3_commensurate_with_separations_is_byte_identical(film_run):
    """Commensurate run with separations keeps report and METHODS text unchanged."""
    assert film_run.twins.report["n_lamella_separations"] == 2
    assert film_run.twins.report["min_mirror_separation"] == 6

    report_md = (Path(film_run.outdir) / "twins_report.md").read_text(encoding="utf-8")
    g29_line = next(s for s in report_md.splitlines() if s.startswith("* G29 lamella separations:"))
    assert g29_line == _PINNED_FILM_G29_LINE

    methods_md = (Path(film_run.outdir) / "METHODS.md").read_text(encoding="utf-8")
    assert _PINNED_FILM_METHODS_SENTENCE in methods_md


def _zero_sep_random_trd_res(random_trd_run):
    rep = copy.deepcopy(random_trd_run.twins.report)
    rep["n_lamella_separations"] = 0
    rep["min_mirror_separation"] = -1
    rep["n_separation_below_smin"] = 0
    return SimpleNamespace(
        report=rep,
        twin_index=random_trd_run.twins.twin_index,
        n_pieces=random_trd_run.twins.n_pieces,
        molecule_id=random_trd_run.twins.molecule_id,
    )


def test_c3_random_trd_zero_separations_report_hides_sentinel(random_trd_run, tmp_path: Path):
    """Random-TRD report hides the -1 sentinel when n_lamella_separations == 0."""
    fake_res = _zero_sep_random_trd_res(random_trd_run)
    out_md = tmp_path / "twins_report_zero.md"
    write_twins_report_md(fake_res, random_trd_run.config.twins, out_md)
    report_md = out_md.read_text(encoding="utf-8")
    sep_line = next(
        s for s in report_md.splitlines() if s.startswith("* lamella mirror-layer separations:")
    )
    assert "-1" not in sep_line
    assert "no separation" in sep_line.lower()


def test_c3_random_trd_zero_separations_methods_hides_sentinel(random_trd_run):
    """Random-TRD METHODS paragraph hides the -1 sentinel when n_lamella_separations == 0."""
    from grainsmith import pipeline as P

    fake_res = _zero_sep_random_trd_res(random_trd_run)
    crystals = [P._stage_crystal(random_trd_run.config)]
    methods_md = build_methods_md(
        config=random_trd_run.config,
        provenance=_PROV,
        crystals=crystals,
        phase_names=None,
        tess=random_trd_run.tess,
        msd=5.0,
        cutoff=None,
        n_deleted=0,
        twin_res=fake_res,
    )
    assert "separation was -1" not in methods_md
    assert "no lamella mirror-layer separations" in methods_md


def test_c3_random_trd_with_separations_is_byte_identical(random_trd_run):
    """Random-TRD run with separations keeps report and METHODS text unchanged."""
    assert random_trd_run.twins.report["n_lamella_separations"] == 14
    assert random_trd_run.twins.report["min_mirror_separation"] == 3

    report_md = (Path(random_trd_run.outdir) / "twins_report.md").read_text(encoding="utf-8")
    sep_line = next(
        s for s in report_md.splitlines() if s.startswith("* lamella mirror-layer separations:")
    )
    assert sep_line == _PINNED_RANDOM_TRD_SEP_LINE

    methods_md = (Path(random_trd_run.outdir) / "METHODS.md").read_text(encoding="utf-8")
    assert _PINNED_RANDOM_TRD_METHODS_SENTENCE in methods_md
