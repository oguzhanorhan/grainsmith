"""Review-3 WP-8: microstructure.json carries every CSV column (Y-9/O9), the forced
twinned-fraction splits honour the wedge rule (Y-3), wedge slivers are a union (O-3) and the
existing side of a new coherent contact is wedge-checked (YO-9).

Geometry used by the O-3 tests (all analytic, no engine): the contact plane is z = 0, the
contact polygon is the square [0,10]^2, side A lies in z < 0 (inward normal -z) and side B in
z > 0 (inward normal +z).  A cap face through (0, 0, -+h) tilted by ``tan a`` gives the chord
along the inward normal  c(x) = h - x tan a  (positive everywhere on the polygon, as it must
be for a polygon that lies on the boundary of the piece); with ``lam`` the chord is thin
(< lam) for x > (h - lam)/tan a (tan a > 0) or x < (lam - h)/|tan a| (tan a < 0).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grainsmith.tessellation.twins import wedge
from grainsmith.tessellation.twins.polytope import Face

D_INT = 0.01              # tiny internal exemption band: it never matters below


def _square(x0=0.0, x1=10.0, y0=0.0, y1=10.0, z=0.0):
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=float)


def _cap(sign_z: int, h: float, tan_a: float) -> Face:
    """Cap face with chord c(x) = h - x*tan_a from z = 0 along the inward normal
    (-z for sign_z = -1, +z for sign_z = +1)."""
    t = float(np.hypot(1.0, tan_a))
    n = np.array([tan_a / t, 0.0, sign_z / t])
    p0 = np.array([0.0, 0.0, sign_z * h])
    return Face(n, float(n @ p0), _square(z=sign_z * h))


# --------------------------------------------------------------------------
# O-3: sliver areas are the area of a UNION, never a sum
# --------------------------------------------------------------------------

def _roof(h=3.0, tan_a=0.5):
    """Two cap faces meeting in a ridge above x = 5: chords h + (5-x) tan a and
    h + (x-5) tan a."""
    t = float(np.hypot(1.0, tan_a))
    f1 = Face(np.array([tan_a, 0.0, 1.0]) / t, (5.0 * tan_a + h) / t, _square(z=h))
    f2 = Face(np.array([-tan_a, 0.0, 1.0]) / t, (-5.0 * tan_a + h) / t, _square(z=h))
    return [f1, f2]


def test_o3_overlapping_cap_slivers_never_exceed_the_contact_area():
    """Roof-shaped piece (ridge height 3 above a 10 x 10 contact, slope 0.5) with
    lam = 3.5: face 1 is closer than lam for x > 4 (60 A^2), face 2 for x < 6
    (60 A^2); together they cover the whole 100 A^2 polygon.  HEAD sums to 120."""
    r = wedge.side_areas(_square(), _roof(), [], np.array([0.0, 0.0, 1.0]), 3.5,
                         0.0, D_INT)
    assert r["A"] == pytest.approx(100.0)
    assert r["sliver"] <= r["A"] + 1e-9
    assert r["sliver"] == pytest.approx(100.0, abs=1e-3)


def test_o3_sliver_is_not_bigger_than_the_thin_area():
    """sliver is the thin area that is not exempt: sliver <= thin for every side."""
    r = wedge.side_areas(_square(), _roof(), [], np.array([0.0, 0.0, 1.0]), 3.5,
                         0.0, D_INT)
    assert r["sliver"] <= r["thin"] + 1e-6


def _two_sided(s_x: float, cap_a: Face, cap_b: Face, lam: float):
    """contact_sides on a hand-built contact (x_a = y_b + s)."""
    c = SimpleNamespace(poly=_square(), s=np.array([s_x, 0.0, 0.0]),
                        n=np.array([0.0, 0.0, 1.0]))
    pa = SimpleNamespace(trd=0, faces=[cap_a])
    pb = SimpleNamespace(trd=1, faces=[cap_b])
    eng = SimpleNamespace(envs={0: SimpleNamespace(faces=[]), 1: SimpleNamespace(faces=[])})
    return wedge.contact_sides(eng, c, pa, pb, lam, 0.0, D_INT)


def test_o3_two_sided_overlap_is_the_union_not_the_sum():
    """lam = 5.  Side A (h = 6.5, tan a = +0.5) is thin for x > 3 (70 A^2); side B
    (h = 1.5, tan a = -0.5) for x < 7 (70 A^2).  Same frame (s = 0).  Together they
    cover the 100 A^2 contact; HEAD reports 140."""
    r = _two_sided(0.0, _cap(-1, 6.5, 0.5), _cap(+1, 1.5, -0.5), 5.0)
    assert r["sliver_a"] == pytest.approx(70.0, abs=1e-3)
    assert r["sliver_b"] == pytest.approx(70.0, abs=1e-3)
    assert r["sliver_union"] == pytest.approx(100.0, abs=1e-3)
    assert r["sliver_union"] <= r["A"] + 1e-9


def test_o3_two_sided_nested_slivers():
    """Side B's thin set (x > 4: 60 A^2) contains side A's (x > 6: 40 A^2): the
    union is 60, HEAD reports 100."""
    r = _two_sided(0.0, _cap(-1, 8.0, 0.5), _cap(+1, 7.0, 0.5), 5.0)
    assert r["sliver_a"] == pytest.approx(40.0, abs=1e-3)
    assert r["sliver_b"] == pytest.approx(60.0, abs=1e-3)
    assert r["sliver_union"] == pytest.approx(60.0, abs=1e-3)


def test_o3_two_sided_disjoint_union_respects_the_frame_shift():
    """x_a = y_b + s with s = (2,0,0).  Side A (h = 8) is thin for x_a > 6 (40 A^2);
    side B (h = 3.5, tan a = -0.5) is thin for y_b < 3, i.e. x_a < 5 (50 A^2).  The
    sets are disjoint: the union is the sum, 90.  Ignoring the shift would place
    B's set at x_a < 3 and give 70."""
    r = _two_sided(2.0, _cap(-1, 8.0, 0.5), _cap(+1, 3.5, -0.5), 5.0)
    assert r["sliver_a"] == pytest.approx(40.0, abs=1e-3)
    assert r["sliver_b"] == pytest.approx(50.0, abs=1e-3)
    assert r["sliver_union"] == pytest.approx(90.0, abs=1e-3)


def test_o3_union_helper_is_exact_on_overlapping_convex_polygons():
    a = _square(0, 6, 0, 10)
    b = _square(4, 10, 0, 10)
    c = _square(2, 8, 3, 7)                     # inside a U b
    assert wedge.union_area([a, b, c]) == pytest.approx(100.0)
    assert wedge.union_area([a, b]) == pytest.approx(100.0)
    assert wedge.union_area([a]) == pytest.approx(60.0)
    assert wedge.union_area([]) == 0.0
    d = _square(20, 22, 0, 2)                   # disjoint
    assert wedge.union_area([a, d]) == pytest.approx(64.0)
    # coplanar polygon in an oblique plane (not axis aligned)
    R = np.array([[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]])
    assert wedge.union_area([a @ R.T, b @ R.T]) == pytest.approx(100.0)


def test_o3_union_area_matches_a_raster_estimate_on_random_convex_polygons():
    """Independent check of ``union_area``: grid-count the union of random convex polygons
    (random point sets' hulls, in an oblique plane) with the point-in-polygon definition."""
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(5)
    e1 = np.array([1.0, 2.0, 2.0]) / 3.0
    e2 = np.cross(e1, np.array([0.0, 0.0, 1.0]))
    e2 /= np.linalg.norm(e2)
    for trial in range(6):
        polys2 = []
        for _ in range(int(rng.integers(2, 6))):
            pts = rng.random((7, 2)) * 6.0 + rng.random(2) * 4.0
            polys2.append(pts[ConvexHull(pts).vertices])          # counter-clockwise
        xs = np.linspace(-1.0, 11.0, 481)
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        inside = np.zeros(gx.shape, dtype=bool)
        for P in polys2:
            ok = np.ones(gx.shape, dtype=bool)
            for i in range(len(P)):
                a, b = P[i], P[(i + 1) % len(P)]
                ok &= ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) >= 0.0
            inside |= ok
        raster = float(inside.sum()) * (xs[1] - xs[0]) ** 2
        polys3 = [P[:, :1] * e1 + P[:, 1:] * e2 + 0.7 for P in polys2]
        assert wedge.union_area(polys3) == pytest.approx(raster, rel=0.02), trial


def _sliver_mask(pts, faces, env_faces, n_in, lam, delta, d_int):
    """The sliver definition of the module docstring, evaluated POINT BY POINT (no clipping,
    no union): thin against some cap face (chord < lam), not within delta of the envelope
    surface, and (cap face = internal twin plane) not within d_int of that plane."""
    inside = np.ones(len(pts), dtype=bool)
    for e in env_faces:
        inside &= pts @ e.n <= e.b - delta
    hit = np.zeros(len(pts), dtype=bool)
    for f in faces:
        dn = float(f.n @ n_in)
        if dn <= 1e-9:
            continue
        chord = (f.b - pts @ f.n) / dn
        ok = chord < lam - wedge.LAM_TOL
        if not wedge._is_env_face(f, env_faces):
            ok &= pts @ f.n <= f.b - d_int
        hit |= ok
    return inside & hit


def _sample_polygon(P, n, rng):
    cr = np.cross(P[1:-1] - P[0], P[2:] - P[0])
    w = 0.5 * np.linalg.norm(cr, axis=1)
    k = rng.choice(len(w), size=n, p=w / w.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1.0
    u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
    return P[0] + u[:, None] * (P[1:-1][k] - P[0]) + v[:, None] * (P[2:][k] - P[0])


def test_o3_real_run_sliver_area_equals_the_monte_carlo_union():
    """Real 6-grain 80 A coherent-twin microstructure: the total sliver area of all coherent
    contacts (union of both sides, in A^2) equals a point-sampled estimate of the pointwise
    definition.  HEAD's per-face / per-side sums overstate it by ~10 %."""
    from tests.test_twins_engine import build

    eng = build(seed=1, n=6, box=80.0, f3_target=0.30).engine
    lam, delta, d_int, _ = wedge.rule_numbers(eng)
    rng = np.random.default_rng(0)
    exact = mc = 0.0
    n_pts = 4000
    n_overlap_contacts = 0
    for c in eng.contacts.values():
        if not c.coh:
            continue
        pa, pb = eng.pieces[c.a], eng.pieces[c.b]
        envA, envB = eng.envs[pa.trd].faces, eng.envs[pb.trd].faces
        r = wedge.contact_sides(eng, c, pa, pb, lam, delta, d_int)
        pts = _sample_polygon(c.poly, n_pts, rng)
        hit = (_sliver_mask(pts, pa.faces, envA, -c.n, lam, delta, d_int)
               | _sliver_mask(pts - c.s[None, :], pb.faces, envB, +c.n, lam, delta, d_int))
        exact += r["sliver_union"]
        mc += r["A"] * float(hit.mean())
        n_overlap_contacts += int(r["sliver_a"] + r["sliver_b"] > r["sliver_union"] + 1e-6)
    assert exact == pytest.approx(mc, rel=0.03)
    assert n_overlap_contacts >= 1      # the case under test occurs in this run


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_o3_contact_sliver_invariants_on_real_microstructures(seed):
    """max(side) <= union <= side A + side B, union <= thin <= area, for every coherent contact
    of a real build, and the reported share is in [0, 1]."""
    from tests.test_twins_engine import build

    eng = build(seed=seed, n=6, box=80.0, f3_target=0.30).engine
    lam, delta, d_int, _ = wedge.rule_numbers(eng)
    n = 0
    for c in eng.contacts.values():
        if not c.coh:
            continue
        n += 1
        r = wedge.contact_sides(eng, c, eng.pieces[c.a], eng.pieces[c.b], lam, delta, d_int)
        tol = 1e-6
        assert max(r["sliver_a"], r["sliver_b"]) <= r["sliver_union"] + tol
        assert r["sliver_union"] <= r["sliver_a"] + r["sliver_b"] + tol
        assert r["sliver_a"] <= r["thin_a"] + tol and r["sliver_b"] <= r["thin_b"] + tol
        assert r["sliver_union"] <= r["thin_union"] + tol
        assert r["thin_union"] <= r["A"] + tol
    assert n > 0
    tt = wedge.thin_tip_report(eng)
    assert 0.0 <= tt["sliver_share"] <= tt["thin_tip_share"] <= 1.0


# --------------------------------------------------------------------------
# Y-3: the forced lamellae of twinned_fraction < 1 honour the wedge rule
# --------------------------------------------------------------------------

def _build(seed=0, n=6, box=80.0, **kw):
    from tests.test_twins_engine import build
    return build(seed=seed, n=n, box=box, f3_target=0.30, **kw)


def test_y3_forced_splits_ask_the_wedge_rule_and_a_rejected_plan_is_a_failed_try(monkeypatch):
    """With the rule ON every forced plan goes through ``wedge_ok``; when it rejects all of
    them no forced lamella is committed, each eligible TRD counts one failed forced
    placement and the (also all-rejected) main loop commits nothing either.  HEAD committed
    the forced plans unchecked (n_forced = n_twinned_target, wedge_ok never called)."""
    from grainsmith.tessellation.twins.engine import TwinEngine
    from grainsmith.tessellation.twins.params import Budget, WedgeRule

    calls = []

    def reject(self, plan):
        calls.append(plan.parent)
        return False

    monkeypatch.setattr(TwinEngine, "wedge_ok", reject)
    res = _build(seed=0, twinned_fraction=0.5, wedge=WedgeRule(enabled=True),
                 budget=Budget(forced_tries=7, max_candidates=300))
    rep = res.report
    assert rep["build_n_twinned_target"] == 3
    assert rep["build_n_forced"] == 0 and rep["build_n_forced_fail"] == 3
    assert rep["build_n_splits"] == 0 and res.n_pieces == 6          # nothing was committed
    assert len(calls) >= 3                    # at least the forced placements asked the rule
    assert rep["build_rejects"]["sliver"] == len(calls)       # every rejection is tallied


def test_y3_wedge_rule_off_never_consults_wedge_ok(monkeypatch):
    """Rule OFF (default): ``wedge_ok`` is not called by the forced loop; the build is the
    unchanged one."""
    from grainsmith.tessellation.twins.engine import TwinEngine

    def boom(self, plan):                            # pragma: no cover - must not run
        raise AssertionError("wedge_ok consulted with the rule off")

    monkeypatch.setattr(TwinEngine, "wedge_ok", boom)
    res = _build(seed=0, twinned_fraction=0.5)
    assert res.report["build_n_forced"] == 3


def test_y3_a_check_that_accepts_everything_changes_neither_the_stream_nor_the_build(monkeypatch):
    """The wedge check draws nothing: with the rule ON but ``wedge_ok`` accepting every plan
    the forced loop commits the same plans in the same order as with the rule OFF (same
    geometry hash, same candidate count)."""
    from grainsmith.tessellation.twins.engine import TwinEngine
    from grainsmith.tessellation.twins.params import WedgeRule

    off = _build(seed=3, twinned_fraction=0.5).report
    monkeypatch.setattr(TwinEngine, "wedge_ok", lambda self, plan: True)
    on = _build(seed=3, twinned_fraction=0.5, wedge=WedgeRule(enabled=True)).report
    for k in ("geometry_sha256_16", "build_n_candidates", "build_n_splits", "build_n_forced",
              "build_n_forced_fail", "f3_coherent"):
        assert on[k] == off[k], k


@pytest.mark.parametrize("seed", [0, 1])
def test_y3_wedge_rule_limits_the_sliver_with_a_twinned_fraction_below_one(seed):
    """End to end: with R1 ON, EVERY coherent contact side of the finished microstructure
    stays within the R1 tolerance.  HEAD: the unchecked forced lamellae leave contact sides
    of 84 - 440 A^2 against the 5.66 A^2 tolerance."""
    from grainsmith.tessellation.twins.params import WedgeRule

    res = _build(seed=seed, twinned_fraction=0.5, wedge=WedgeRule(enabled=True))
    tt = wedge.thin_tip_report(res.engine)
    assert tt["n_coherent_contacts"] > 0
    assert tt["max_side_sliver_A2"] <= tt["a_tol"] + 1e-6


# --------------------------------------------------------------------------
# Y-9 / O9: microstructure.json carries the twin and amorphous columns of the CSVs
# --------------------------------------------------------------------------

def _csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        rows = list(rdr)
        return list(rdr.fieldnames), rows


def _as_csv_text(v) -> str:
    """The text a JSON value has in the CSV: null <-> nan, shortest-repr floats."""
    from grainsmith.io.common import fmt

    if v is None:
        return "nan"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return fmt(v)
    return str(v)


def _assert_json_matches_csv(json_path, csv_path, key):
    """Same columns, same order, same values (null <-> nan) as the CSV, record by record."""
    recs = json.loads(Path(json_path).read_text(encoding="utf-8"))[key]
    cols, rows = _csv_rows(csv_path)
    assert len(recs) == len(rows)
    assert list(recs[0]) == cols, (
        f"{key}: columns of {Path(csv_path).name} missing from {Path(json_path).name}: "
        f"{[c for c in cols if c not in recs[0]]}")
    for rec, row in zip(recs, rows, strict=True):
        for c in cols:
            assert _as_csv_text(rec[c]) == row[c], (key, c, rec[c], row[c])


@pytest.fixture(scope="module")
def twin_run(tmp_path_factory):
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    from tests.test_twins_pipeline import raw_config

    return run(resolve_config(raw_config(tmp_path_factory.mktemp("wp8_twin"))))


@pytest.fixture(scope="module")
def amorphous_run(tmp_path_factory):
    pytest.importorskip("ase")
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    from tests.test_amorphous_mode import _raw

    return run(resolve_config(_raw(tmp_path_factory.mktemp("wp8_am"))))


def _write_json(res, path, grains_extra=None, boundaries_extra=None):
    """The pipeline's call of the writer (single-phase, no curvature columns in these runs),
    with the extra columns the pipeline hands to the CSV writers."""
    from grainsmith.io.publication import write_microstructure_json

    write_microstructure_json(
        path, res.config, res.provenance, res.gates, res.grain_reports,
        res.boundary_reports, res.statistics,
        grains_extra=grains_extra, boundaries_extra=boundaries_extra)
    return path


def test_y9_writer_carries_the_twin_columns_of_the_csvs(twin_run, tmp_path):
    """The extra dicts the pipeline gives the CSV writers (io.twins_report) reproduce the
    13 + 4 twin columns in microstructure.json: names, order, values."""
    from grainsmith.io.twins_report import (
        BOUNDARIES_COLUMNS_TWINS,
        GRAINS_COLUMNS_TWINS,
        boundaries_extra,
        grains_extra,
    )

    res = twin_run
    out = _write_json(res, tmp_path / "ms.json",
                      grains_extra=grains_extra(res.twins),
                      boundaries_extra=boundaries_extra(res.twins, res.boundary_reports))
    for key, name in (("grains", "grains.csv"), ("boundaries", "boundaries.csv")):
        _assert_json_matches_csv(out, Path(res.outdir) / name, key)
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert len(GRAINS_COLUMNS_TWINS) == 13 and len(BOUNDARIES_COLUMNS_TWINS) == 4
    assert set(GRAINS_COLUMNS_TWINS) <= set(doc["grains"][0])
    assert set(BOUNDARIES_COLUMNS_TWINS) <= set(doc["boundaries"][0])
    g = doc["grains"][0]
    assert isinstance(g["generation"], int) and isinstance(g["twin_role"], str)
    assert isinstance(g["twin_plane_nx"], float)
    assert isinstance(doc["boundaries"][0]["coherent"], bool)


def test_y9_writer_carries_the_glass_columns_of_the_csv(amorphous_run, tmp_path):
    res = amorphous_run
    cols, rows = _csv_rows(Path(res.outdir) / "grains.csv")
    glass = [c for c in cols if c.startswith("glass_")]
    assert len(glass) == 7
    out = _write_json(res, tmp_path / "ms.json",
                      grains_extra={c: [float(r[c]) for r in rows] for c in glass})
    _assert_json_matches_csv(out, Path(res.outdir) / "grains.csv", "grains")
    _assert_json_matches_csv(out, Path(res.outdir) / "boundaries.csv", "boundaries")


def test_y9_nan_of_an_extra_column_is_null_and_the_json_stays_strict(twin_run, tmp_path):
    res = twin_run
    n = len(res.grain_reports)
    extra = {"x_nan": [float("nan")] + [1.5] * (n - 1), "x_np": list(np.arange(n))}
    out = _write_json(res, tmp_path / "ms.json", grains_extra=extra)
    text = out.read_text(encoding="utf-8")
    assert "NaN" not in text
    g = json.loads(text)["grains"]
    assert g[0]["x_nan"] is None and g[1]["x_nan"] == 1.5 and g[2]["x_np"] == 2


def test_y9_without_extras_the_records_are_the_pinned_column_sets(twin_run, tmp_path):
    """No extras (every non-twin, non-amorphous run): exactly the pinned columns, and
    ``None`` / ``{}`` give the same bytes."""
    from grainsmith.io.reports import BOUNDARIES_COLUMNS, GRAINS_COLUMNS

    res = twin_run
    a = _write_json(res, tmp_path / "a.json")
    b = _write_json(res, tmp_path / "b.json", grains_extra={}, boundaries_extra={})
    assert a.read_bytes() == b.read_bytes()
    doc = json.loads(a.read_text(encoding="utf-8"))
    assert list(doc["grains"][0]) == GRAINS_COLUMNS
    assert list(doc["boundaries"][0]) == BOUNDARIES_COLUMNS


def test_y9_extra_columns_are_validated(twin_run, tmp_path):
    res = twin_run
    n = len(res.grain_reports)
    with pytest.raises(ValueError, match="one value per"):
        _write_json(res, tmp_path / "s.json", grains_extra={"short": [1] * (n - 1)})
    with pytest.raises(ValueError, match="repeat pinned columns"):
        _write_json(res, tmp_path / "c.json", grains_extra={"grain_id": [0] * n})


def test_y9_twin_run_microstructure_json_has_every_grains_and_boundaries_column(twin_run):
    """End to end.  HEAD: the 13 per-grain twin columns and the 4 per-boundary twin columns
    of the CSVs are missing from microstructure.json."""
    ms = Path(twin_run.outdir) / "microstructure.json"
    _assert_json_matches_csv(ms, Path(twin_run.outdir) / "grains.csv", "grains")
    _assert_json_matches_csv(ms, Path(twin_run.outdir) / "boundaries.csv", "boundaries")


def test_y9_amorphous_run_microstructure_json_has_every_grains_column(amorphous_run):
    """End to end.  HEAD: the 7 glass_shift_* / glass_q_* columns are missing."""
    ms = Path(amorphous_run.outdir) / "microstructure.json"
    _assert_json_matches_csv(ms, Path(amorphous_run.outdir) / "grains.csv", "grains")
    _assert_json_matches_csv(ms, Path(amorphous_run.outdir) / "boundaries.csv", "boundaries")


# --------------------------------------------------------------------------
# YO-9: the EXISTING side of a new coherent contact is wedge-checked
# --------------------------------------------------------------------------

def _plan_state(existing_is_a: bool, existing_cap: Face, new_cap: Face):
    """A split plan with ONE added coherent contact between the new piece N and the existing
    piece b (a formerly incoherent (X, b) contact that the split turned coherent).  Contact
    plane z = 0, polygon [0,10]^2, n from a to b = +z."""
    from grainsmith.tessellation.twins import crystallography as xtal
    from grainsmith.tessellation.twins.params import TwinParams, WedgeRule

    new_p = SimpleNamespace(pid=10, trd=0, faces=[new_cap])
    old_p = SimpleNamespace(pid=3, trd=1, faces=[existing_cap])
    a, b = (old_p, new_p) if existing_is_a else (new_p, old_p)
    c = SimpleNamespace(a=a.pid, b=b.pid, s=np.zeros(3), poly=_square(),
                        n=np.array([0.0, 0.0, 1.0]), coh=True)
    eng = SimpleNamespace(
        P=TwinParams(a=3.615, wedge=WedgeRule(enabled=True)),
        fcc=xtal.Fcc(3.615), pieces={old_p.pid: old_p},
        envs={0: SimpleNamespace(faces=[]), 1: SimpleNamespace(faces=[])})
    plan = SimpleNamespace(pieces=[new_p], added=[c])
    return eng, plan


@pytest.mark.parametrize("existing_is_a", [True, False])
def test_yo9_a_thin_existing_side_of_a_new_coherent_contact_rejects_the_plan(existing_is_a):
    """lam = 3 d111 = 6.26 A, tolerance one {111} atom = 5.66 A^2.  The new piece is thick
    (chord 50 A) but the existing piece tapers (chord 8 - x/2: thin for x > 3.5, ~65 A^2) at
    the new contact.  HEAD checked only the side of the NEW piece and accepted the plan."""
    sz_old = -1 if existing_is_a else +1           # existing piece lies on side A (-z) or B (+z)
    sz_new = -sz_old
    eng, plan = _plan_state(existing_is_a, _cap(sz_old, 8.0, 0.5), _cap(sz_new, 50.0, 0.0))
    assert wedge.plan_sliver(eng, plan) == pytest.approx(65.0, abs=1.0)
    assert not wedge.wedge_ok(eng, plan)


@pytest.mark.parametrize("existing_is_a", [True, False])
def test_yo9_a_thick_existing_side_keeps_the_plan_acceptable(existing_is_a):
    """The same state with a thick existing piece (chord 50 A): nothing to reject (the
    check is not made stricter where the existing side is fine)."""
    sz_old = -1 if existing_is_a else +1
    eng, plan = _plan_state(existing_is_a, _cap(sz_old, 50.0, 0.0), _cap(-sz_old, 50.0, 0.0))
    assert wedge.plan_sliver(eng, plan) == 0.0
    assert wedge.wedge_ok(eng, plan)


@pytest.mark.parametrize("existing_is_a", [True, False])
def test_yo9_a_thin_new_side_is_still_rejected(existing_is_a):
    sz_old = -1 if existing_is_a else +1
    eng, plan = _plan_state(existing_is_a, _cap(sz_old, 50.0, 0.0), _cap(-sz_old, 8.0, 0.5))
    assert wedge.plan_sliver(eng, plan) == pytest.approx(65.0, abs=1.0)
    assert not wedge.wedge_ok(eng, plan)


def test_yo9_natural_state_newly_coherent_contact_with_a_thin_existing_piece():
    """A real engine state (6 TRDs, 80 A, seed 10, p_multi 1, 3 generations; proposals from
    ``default_rng(0)``): the first candidate split whose NEW piece forms a newly coherent
    contact (formerly incoherent (X, b) contact) with an existing piece b whose own side is
    thin there.  Judged on that one contact: new side 0 A^2, existing side ~8.5 A^2 > 5.66 A^2.
    HEAD examined only the new side (0.0, accepted)."""
    from grainsmith.tessellation.twins import control

    eng = _build(seed=10, p_multi=1.0, max_generation=3).engine
    lam, delta, d_int, a_tol = wedge.rule_numbers(eng)
    rng = np.random.default_rng(0)
    for _ in range(60):
        plan, _why = control.propose(eng, rng, None)
        if plan is None:
            continue
        new = {p.pid: p for p in plan.pieces}
        old = [eng.contacts[cid] for cid in plan.removed]
        for c in plan.added:
            if not c.coh or (c.a in new) == (c.b in new):
                continue
            b = c.b if c.a in new else c.a
            if any(o.coh and {o.a, o.b} == {plan.parent, b} for o in old):
                continue                                  # continues a coherent contact of X
            r = wedge.contact_sides(eng, c, new.get(c.a) or eng.pieces[c.a],
                                    new.get(c.b) or eng.pieces[c.b], lam, delta, d_int)
            existing, fresh = ((r["sliver_b"], r["sliver_a"]) if c.a in new
                               else (r["sliver_a"], r["sliver_b"]))
            if existing > a_tol >= fresh:
                one = SimpleNamespace(pieces=plan.pieces, added=[c])
                assert wedge.plan_sliver(eng, one) == pytest.approx(existing)
                assert not wedge.wedge_ok(eng, one)
                return
    pytest.skip("no such candidate in the first 60 proposals (RNG stream of this platform)")


# --------------------------------------------------------------------------
# B10 / S5: a degenerate polygon covers nothing (union_pieces); winding independence;
# union_area against an independent exact reference
# --------------------------------------------------------------------------

EPS = 1.0e-9              # polytope.EPS_GEOM


def _plane_frame(rng):
    """A random tilted plane: points are ``c + u e1 + v e2``."""
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return rng.normal(size=3) * 3.0, e1, np.cross(n, e1)


def _embed(frame, P2):
    c, e1, e2 = frame
    return c + P2[:, :1] * e1 + P2[:, 1:] * e2


_SQ2 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])      # 100 A^2


def _exact_union_area_2d(polys2) -> float:
    """Exact area of a union of convex 2-D polygons, by vertical-slab integration (NOT the
    module's half-space subtraction): between two consecutive critical abscissae (vertices and
    pairwise edge crossings) the union's cross-section length is linear in x, so the integral
    is the slab width times the length at the mid-abscissa."""
    import itertools

    polys2 = [np.asarray(P, dtype=float) for P in polys2 if len(P) >= 3]
    edges = [(P[i], P[(i + 1) % len(P)]) for P in polys2 for i in range(len(P))]
    xs = {float(p[0]) for P in polys2 for p in P}
    for (a, b), (c, d) in itertools.combinations(edges, 2):
        r, s = b - a, d - c
        den = r[0] * s[1] - r[1] * s[0]
        if abs(den) < 1e-300:
            continue
        t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
        u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            xs.add(float(a[0] + t * r[0]))
    xs = np.array(sorted(xs))
    total = 0.0
    for x0, x1 in zip(xs[:-1], xs[1:], strict=True):
        if x1 <= x0:
            continue
        xm = 0.5 * (x0 + x1)
        ivs = []
        for P in polys2:
            ys = []
            for i in range(len(P)):
                a, b = P[i], P[(i + 1) % len(P)]
                if (a[0] - xm) * (b[0] - xm) < 0.0:
                    ys.append(a[1] + (xm - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
            if len(ys) == 2:
                ivs.append((min(ys), max(ys)))
        ivs.sort()
        length, hi = 0.0, -np.inf
        for lo_, hi_ in ivs:
            if lo_ > hi:
                length += hi_ - lo_
                hi = hi_
            elif hi_ > hi:
                length += hi_ - hi
                hi = hi_
        total += (x1 - x0) * length
    return total


def test_b10_exact_reference_itself_is_right():
    """The independent reference reproduces hand-computable unions."""
    a, b = _SQ2, _SQ2 + [4.0, 0.0]
    assert _exact_union_area_2d([a, b]) == pytest.approx(140.0, abs=1e-9)
    tri = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    tri2 = np.array([[10.0, 10.0], [0.0, 10.0], [10.0, 0.0]])
    assert _exact_union_area_2d([tri, tri2]) == pytest.approx(100.0, abs=1e-9)   # they tile
    assert _exact_union_area_2d([tri, _SQ2]) == pytest.approx(100.0, abs=1e-9)   # nested
    line = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    assert _exact_union_area_2d([line, tri]) == pytest.approx(50.0, abs=1e-9)    # area 0


def _collinear_cases(n=50, seed=12):
    """``n`` (square, collinear polygon) pairs on random tilted planes: the polygon is a
    triangle or quadrilateral whose vertices are collinear (zero area, but its cross-product
    'normal' is round-off noise, ~1e-15)."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        fr = _plane_frame(rng)
        d = rng.normal(size=2)
        d /= np.linalg.norm(d)
        k = 3 + int(rng.integers(0, 2))
        ts = np.sort(rng.uniform(0.0, 1.0, size=k))
        ts[0], ts[-1] = 0.0, 1.0
        pts = np.array([5.0, 5.0]) + (ts * rng.uniform(1.0, 4.0))[:, None] * d
        yield _embed(fr, _SQ2), _embed(fr, pts)


def test_b10_collinear_polygon_on_a_tilted_plane_covers_nothing():
    """A zero-area polygon must not erase area from its neighbours, whatever the order.
    HEAD: ``ns == 0.0`` is False for round-off ns ~ 1e-15, the 'normal' points anywhere, the
    centroid sits on the line so the side of every half-space is a coin flip: 10 of these 50
    cases lose a random part of the 100 A^2."""
    bad = []
    for k, (Q, C) in enumerate(_collinear_cases()):
        ua, ub = wedge.union_area([Q, C]), wedge.union_area([C, Q])
        if not (abs(ua - 100.0) < 1e-9 and abs(ub - 100.0) < 1e-9):
            bad.append((k, ua, ub))
    assert not bad, f"{len(bad)}/50 collinear polygons changed the union: {bad[:4]}"


def test_b10_collinear_polygon_has_no_halfspaces():
    for _Q, C in _collinear_cases(n=20):
        assert wedge._edge_halfspaces(C) == []


def _tiny_polys(z=0.0):
    """Two polygons of size ~1e-9 around (5, 5) in the plane z: ``one`` has exactly ONE edge
    longer than EPS_GEOM (1.5e-9; the other two are 0.96e-9), ``two`` has exactly two."""
    one = np.array([[5.0, 5.0, z], [5.0 + 1.5e-9, 5.0, z], [5.0 + 0.75e-9, 5.0 + 0.6e-9, z]])
    two = np.array([[5.0, 5.0, z], [5.0 + 1.5e-9, 5.0, z], [5.0 + 1.5e-9, 5.0 + 0.9e-9, z]])
    return one, two


def test_b10_short_edges_leave_no_unbounded_halfspace():
    """Edges <= EPS_GEOM are skipped; with one or two edges left the 'polygon' would be a
    half-plane or a wedge.  HEAD: union_area([P_one, Q]) = 50.0 and [P_two, Q] = 92.5 for these
    two (the audit's tiny polygons gave 1.5e-19 and 73.3)."""
    Q = _square()
    one, two = _tiny_polys()
    for P in (one, two):
        assert wedge._edge_halfspaces(P) == []
        assert wedge.union_area([P, Q]) == pytest.approx(100.0, abs=1e-9)
        assert wedge.union_area([Q, P]) == pytest.approx(100.0, abs=1e-9)
        assert wedge.union_area([P[::-1], Q]) == pytest.approx(100.0, abs=1e-9)


def test_b10_short_edge_polygons_on_a_tilted_plane():
    rng = np.random.default_rng(7)
    for _ in range(10):
        fr = _plane_frame(rng)
        # polygons and square in the same frame; (5, 5) is a point of the square
        one, two = (_embed(fr, P[:, :2]) for P in _tiny_polys())
        Q = _embed(fr, _SQ2)
        for P in (one, two):
            assert wedge.union_area([P, Q]) == pytest.approx(100.0, abs=1e-9)
            assert wedge.union_area([Q, P]) == pytest.approx(100.0, abs=1e-9)


def test_b10_tiny_polygons_after_a_frame_shift_cover_nothing():
    """The contact's sliver set is ``union_area(A polys + [q + c.s for q in B polys])``: a
    1e-9 needle that is shifted by a large ``c.s`` has edge lengths that flicker around
    EPS_GEOM (round-off 1e-14 on a 1e-9 edge), so 0, 1, 2 or 3 of its edges survive.  The
    union with the 100 A^2 square must not depend on it.  HEAD: 34 of these 120 unions lose
    area (1 surviving edge: half the square; 2: a wedge)."""
    rng = np.random.default_rng(3)
    Q = _square()
    bad = []
    for k in range(60):
        pts = rng.uniform(0.0, 1.6e-9, size=(3, 2))
        s = np.array([rng.uniform(-300, 300), rng.uniform(-300, 300), 0.0])
        Tb = np.c_[5.0 + pts[:, 0], 5.0 + pts[:, 1], np.zeros(3)] - s     # stored in B's frame
        T = Tb + s                                                        # what union_area sees
        for order in ((Q, T), (T, Q)):
            u = wedge.union_area(list(order))
            if abs(u - 100.0) > 1e-9:
                bad.append((k, u))
    assert not bad, f"{len(bad)} of 120 unions lost area to a tiny polygon: {bad[:4]}"


def test_b10_a_polygon_with_one_chamfered_corner_keeps_its_exact_halfspaces():
    """A polygon with one or two sub-EPS chamfer edges still has >= 3 long edges: its
    half-spaces are kept, bound a region that contains P and exceeds it by far less than
    EPS * perimeter (here: the chamfer triangle)."""
    P = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [6.0, 4.0 - 0.6e-9, 0.0],
                  [6.0 - 0.6e-9, 4.0, 0.0], [0.0, 4.0, 0.0]])        # chamfer edge 0.85e-9 < EPS
    hs = wedge._edge_halfspaces(P)
    assert len(hs) == 4
    big = _square(-50.0, 60.0, -50.0, 60.0)
    R = wedge._clip(big, hs)
    for v in P:
        assert all(float(t @ v) <= q + 1e-9 for t, q in hs)
    excess = wedge.poly_area(R) - wedge.poly_area(P)
    assert -1e-9 <= excess <= 1e-9          # R contains P and exceeds it by ~the chamfer (1e-19)
    Q = _square(1.0, 5.0, 1.0, 3.0)
    assert wedge.union_area([P, Q]) == pytest.approx(wedge.poly_area(P), abs=1e-9)


def _chamfer(P, idx, rng):
    """Cut the corners ``idx`` of a convex 2-D polygon by a chamfer edge of 0.2 - 0.95 EPS."""
    out = []
    for i in range(len(P)):
        a, b = P[i - 1] - P[i], P[(i + 1) % len(P)] - P[i]
        ua, ub = a / np.linalg.norm(a), b / np.linalg.norm(b)
        sh = np.sin(0.5 * np.arccos(np.clip(ua @ ub, -1.0, 1.0)))
        r = rng.uniform(0.2, 0.95) * EPS / (2.0 * sh) if sh > 1e-12 else np.inf
        if i in idx and r < 0.4 * min(np.linalg.norm(a), np.linalg.norm(b)):
            out += [P[i] + r * ua, P[i] + r * ub]
        else:
            out.append(P[i])
    return np.array(out)


def test_b10_three_long_edges_bound_a_region_within_eps_of_the_polygon():
    """``len(hs) >= 3`` is enough: with one to three corners of random (also very thin) convex
    polygons cut by sub-EPS chamfers the surviving half-spaces still contain P and exceed it
    by far less than EPS_GEOM x perimeter (measured max 0.09); the worst adversarial case, a
    trapezoid whose legs are almost parallel (short edge 0.05 - 0.999 EPS opposite an edge of
    1.0001 - 3 EPS), exceeds it by less than EPS_GEOM x the 400 A extent of the clip box."""
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(31)
    box = np.array([[-400.0, -400.0, 0.0], [400.0, -400.0, 0.0], [400.0, 400.0, 0.0],
                    [-400.0, 400.0, 0.0]])
    rot = np.array([[0.6, -0.8], [0.8, 0.6]])
    n_cut = 0
    for _ in range(300):
        asp = 10.0 ** rng.uniform(0.0, 5.0)
        pts = rng.random((int(rng.integers(5, 12)), 2)) * [20.0, 20.0 / asp]
        try:
            P2 = pts[ConvexHull(pts).vertices]
        except Exception:                                           # pragma: no cover
            continue
        idx = set(rng.choice(len(P2), size=int(rng.integers(1, 4)), replace=False).tolist())
        Pc = _chamfer(P2, idx, rng) @ rot.T
        P3 = np.c_[Pc, np.zeros(len(Pc))]
        hs = wedge._edge_halfspaces(P3)
        if not hs:
            continue
        n_cut += 1
        assert all(float((P3 @ t - q).max()) <= 1e-9 for t, q in hs)
        perim = sum(float(np.linalg.norm(P3[i] - P3[i - 1])) for i in range(len(P3)))
        R = wedge._clip(box + np.append(P3[0, :2], 0.0), hs)
        assert wedge.poly_area(R) - wedge.poly_area(P3) <= EPS * perim
    assert n_cut > 200
    worst = 0.0
    for _ in range(300):
        H, a, b = 10.0 ** rng.uniform(-1.0, 2.3), rng.uniform(0.05, 0.999), rng.uniform(1.0001, 3.0)
        u = rng.uniform(0.0, 1.0) * b * EPS
        P3 = np.array([[0.0, 0.0, 0.0], [H, -u, 0.0], [H, b * EPS - u, 0.0], [0.0, a * EPS, 0.0]])
        hs = wedge._edge_halfspaces(P3)
        if hs:
            worst = max(worst, wedge.poly_area(wedge._clip(box, hs)) - wedge.poly_area(P3))
    assert worst <= EPS * 400.0


def _rand_convex2(rng, k=7, scale=6.0, off=None):
    from scipy.spatial import ConvexHull

    pts = rng.random((k, 2)) * scale + (rng.random(2) * 4.0 if off is None else off)
    return pts[ConvexHull(pts).vertices]                            # counter-clockwise


def _rand_winding(rng, P):
    """Random cyclic start and random orientation of a vertex list."""
    P = np.roll(P, int(rng.integers(0, len(P))), axis=0)
    return P[::-1].copy() if rng.random() < 0.5 else P


def test_s5_edge_halfspaces_do_not_depend_on_the_winding():
    rng = np.random.default_rng(11)
    for _ in range(25):
        fr = _plane_frame(rng)
        P = _embed(fr, _rand_convex2(rng, k=int(rng.integers(5, 10))))
        ref = wedge._edge_halfspaces(P)
        assert len(ref) == len(P)
        for Pv in (P[::-1], np.roll(P, 2, axis=0), np.roll(P[::-1], 1, axis=0),
                   _rand_winding(rng, P)):
            got = wedge._edge_halfspaces(Pv)
            assert len(got) == len(ref)
            for t, q in ref:
                assert any(np.allclose(t, t2, atol=1e-9) and abs(q - q2) < 1e-9
                           for t2, q2 in got)
        for t, q in ref:                                           # each one supports an edge
            d = P @ t - q
            assert d.max() <= 1e-9 and int((np.abs(d) <= 1e-9).sum()) == 2


def test_s5_union_area_is_independent_of_winding_and_order():
    """Clockwise and mixed CW/CCW vertex lists, any starting vertex, any polygon order."""
    rng = np.random.default_rng(12)
    for _ in range(20):
        fr = _plane_frame(rng)
        polys2 = [_rand_convex2(rng) for _ in range(int(rng.integers(2, 6)))]
        ref = _exact_union_area_2d(polys2)
        for _rep in range(3):
            P3 = [_embed(fr, _rand_winding(rng, P)) for P in polys2]
            for j in rng.permutation(len(P3)).tolist(), list(range(len(P3)))[::-1]:
                assert wedge.union_area([P3[i] for i in j]) == pytest.approx(ref, rel=1e-9)
        cw = [_embed(fr, P[::-1]) for P in polys2]
        assert wedge.union_area(cw) == pytest.approx(ref, rel=1e-9)


def _degenerate_member(rng, kind):
    """A 2-D polygon that union_area must treat as 'covers nothing'."""
    base = rng.random(2) * 6.0 + 2.0
    d = rng.normal(size=2)
    d /= np.linalg.norm(d)
    if kind == "collinear":
        t = np.sort(rng.random(int(rng.integers(3, 5))))
        return base + (t * rng.uniform(1.0, 4.0))[:, None] * d
    if kind == "tiny":
        return base + rng.uniform(0.0, 1.6e-9, size=(3, 2))
    perp = np.array([-d[1], d[0]])                                  # needle, width < EPS_GEOM
    L, w = rng.uniform(1.0, 4.0), rng.uniform(0.1e-9, 0.6e-9)
    return np.array([base, base + L * d, base + L * d + w * perp, base + w * perp])


@pytest.mark.parametrize("seed", range(6))
def test_b10_union_area_matches_the_exact_reference_with_degenerate_members(seed):
    """Random coplanar convex sets on tilted planes, random winding and order, with
    collinear / tiny / needle members mixed in: ``union_area`` equals the independent exact
    area of the union.  HEAD: a collinear member erases a random part of the others."""
    rng = np.random.default_rng(100 + seed)
    for _ in range(6):
        fr = _plane_frame(rng)
        good = [_rand_convex2(rng) for _ in range(int(rng.integers(1, 4)))]
        kinds = ["collinear", "tiny", "needle"]
        bad = [_degenerate_member(rng, kinds[int(rng.integers(0, 3))])
               for _ in range(int(rng.integers(1, 4)))]
        ref = _exact_union_area_2d(good + bad)
        allp = [_embed(fr, _rand_winding(rng, P)) for P in good + bad]
        for order in (rng.permutation(len(allp)), np.arange(len(allp)), np.arange(len(allp))[::-1]):
            got = wedge.union_area([allp[i] for i in order])
            assert got == pytest.approx(ref, abs=2e-6, rel=1e-9), (list(order), got, ref)


def _random_side(rng, P, n_in, n_env):
    """A random side: cap faces (n.n_in > 0 plus one that is ignored), optional envelope faces
    (one coincides with a cap face, so it is the envelope cap)."""
    p0 = P.mean(axis=0)
    caps = []
    for _ in range(int(rng.integers(1, 4))):
        while True:
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            if v @ n_in > 0.15:
                break
        caps.append(Face(v, float(v @ p0 + rng.uniform(1.0, 12.0) * (v @ n_in)), P))
    caps.append(Face(-n_in, float(-n_in @ p0), P))                       # n.n_in < 0: ignored
    env = []
    if n_env:
        env.append(Face(caps[0].n.copy(), caps[0].b, P))
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        env.append(Face(v, float((P @ v).max() + rng.uniform(0.5, 3.0)), P))
    return caps, env


@pytest.mark.parametrize("seed", range(8))
def test_b10_side_and_contact_invariants_on_random_inputs(seed):
    """sliver <= thin <= area for every side, and for the contact
    max(sliver_a, sliver_b) <= sliver_union <= thin_union <= area, on random tilted contact
    planes, caps, envelope faces and frame shifts."""
    rng = np.random.default_rng(500 + seed)
    for _ in range(10):
        fr = _plane_frame(rng)
        n = np.cross(fr[1], fr[2])
        poly = _embed(fr, _rand_convex2(rng, k=8, scale=9.0))
        s = rng.normal(size=3) * 5.0
        lam, delta, d_int = rng.uniform(2.0, 8.0), rng.uniform(0.0, 1.5), rng.uniform(0.01, 1.0)
        n_env = bool(rng.integers(0, 2))
        capsA, envA = _random_side(rng, poly, -n, n_env)
        capsB, envB = _random_side(rng, poly - s, +n, n_env)
        c = SimpleNamespace(poly=poly, s=s, n=n)
        eng = SimpleNamespace(envs={0: SimpleNamespace(faces=envA),
                                    1: SimpleNamespace(faces=envB)})
        r = wedge.contact_sides(eng, c, SimpleNamespace(trd=0, faces=capsA),
                                SimpleNamespace(trd=1, faces=capsB), lam, delta, d_int)
        tol = 1e-6
        A = r["A"]
        assert 0.0 <= r["sliver_a"] <= r["thin_a"] + tol <= A + 2 * tol
        assert 0.0 <= r["sliver_b"] <= r["thin_b"] + tol <= A + 2 * tol
        assert max(r["sliver_a"], r["sliver_b"]) <= r["sliver_union"] + tol
        assert r["sliver_union"] <= r["sliver_a"] + r["sliver_b"] + tol
        assert r["sliver_union"] <= r["thin_union"] + tol
        assert max(r["thin_a"], r["thin_b"]) <= r["thin_union"] + tol
        assert r["thin_union"] <= A + tol


@pytest.mark.parametrize("seed", range(4))
def test_b10_side_sliver_equals_the_pointwise_definition_on_random_inputs(seed):
    """``side_areas`` sliver (union of the clipped cap polygons) against the point-sampled
    pointwise definition of the module docstring, on random tilted contacts."""
    rng = np.random.default_rng(900 + seed)
    for _ in range(4):
        fr = _plane_frame(rng)
        n = np.cross(fr[1], fr[2])
        poly = _embed(fr, _rand_convex2(rng, k=8, scale=9.0))
        lam, delta, d_int = rng.uniform(3.0, 8.0), rng.uniform(0.0, 1.0), rng.uniform(0.1, 1.0)
        caps, env = _random_side(rng, poly, n, True)
        r = wedge.side_areas(poly, caps, env, n, lam, delta, d_int)
        N = 40000
        pts = _sample_polygon(poly, N, rng)
        p = float(_sliver_mask(pts, caps, env, n, lam, delta, d_int).mean())
        sigma = r["A"] * np.sqrt(max(p * (1 - p), 1e-4) / N)
        assert r["sliver"] == pytest.approx(r["A"] * p, abs=5.0 * sigma + 1e-3)


# --------------------------------------------------------------------------
# S5: plan_sliver with a frame shift and with contacts the plan leaves unchanged
# --------------------------------------------------------------------------

def _plan_eng(*old):
    from grainsmith.tessellation.twins import crystallography as xtal
    from grainsmith.tessellation.twins.params import TwinParams, WedgeRule

    return SimpleNamespace(
        P=TwinParams(a=3.615, wedge=WedgeRule(enabled=True)), fcc=xtal.Fcc(3.615),
        pieces={p.pid: p for p in old},
        envs={i: SimpleNamespace(faces=[]) for i in range(8)})


def _piece(pid, trd, cap):
    return SimpleNamespace(pid=pid, trd=trd, faces=[cap])


def _contact(a, b, s=(0.0, 0.0, 0.0), coh=True):
    """Contact on the plane z = 0 (n from a to b = +z), polygon [0,10]^2 in the frame of a."""
    return SimpleNamespace(a=a.pid, b=b.pid, s=np.array(s, dtype=float), poly=_square(),
                           n=np.array([0.0, 0.0, 1.0]), coh=coh)


THICK = (50.0, 0.0)           # (h, tan a): chord 50 A everywhere
TAPER = (8.0, 0.5)            # chord 8 - x/2: thin (< lam = 3 d111 = 6.26 A) for x > 3.48


def test_s5_plan_sliver_side_b_is_judged_in_its_own_frame_shifted_by_c_s():
    """x_a = y_b + s with s = (2, 0, 0): side B's polygon is [-2, 8] x [0, 10] in the frame of
    its faces, so its taper (thin for y_b > x0, x0 = 2 (8 - lam')) covers 10 (8 - x0) A^2, not
    the 10 (10 - x0) of an unshifted contact; side A's polygon stays [0, 10]^2."""
    lam = wedge.rule_numbers(_plan_eng())[0] - wedge.LAM_TOL
    x0 = 2.0 * (8.0 - lam)
    a_shifted, a_plain = 10.0 * (8.0 - x0), 10.0 * (10.0 - x0)
    assert a_shifted == pytest.approx(45.23, abs=0.01) and a_plain == pytest.approx(65.23, abs=0.01)

    new = _piece(10, 0, _cap(-1, *THICK))
    old = _piece(3, 1, _cap(+1, *TAPER))                       # the EXISTING side is B
    for s, want in (((2.0, 0.0, 0.0), a_shifted), ((0.0, 0.0, 0.0), a_plain)):
        plan = SimpleNamespace(pieces=[new], added=[_contact(new, old, s)])
        assert wedge.plan_sliver(_plan_eng(old), plan) == pytest.approx(want, abs=1e-6)

    # a thin NEW side B, existing side A thick: same polygon, same value
    new_b = _piece(10, 1, _cap(+1, *TAPER))
    old_a = _piece(3, 0, _cap(-1, *THICK))
    plan = SimpleNamespace(pieces=[new_b], added=[_contact(old_a, new_b, (2.0, 0.0, 0.0))])
    assert wedge.plan_sliver(_plan_eng(old_a), plan) == pytest.approx(a_shifted, abs=1e-6)

    # a thin existing side A is not shifted: 65.23 whatever s is
    old_a2 = _piece(3, 0, _cap(-1, *TAPER))
    new_b2 = _piece(10, 1, _cap(+1, *THICK))
    plan = SimpleNamespace(pieces=[new_b2], added=[_contact(old_a2, new_b2, (2.0, 0.0, 0.0))])
    assert wedge.plan_sliver(_plan_eng(old_a2), plan) == pytest.approx(a_plain, abs=1e-6)


def test_s5_plan_sliver_is_the_max_over_contacts_not_their_sum():
    lam = wedge.rule_numbers(_plan_eng())[0] - wedge.LAM_TOL
    big, small = 10.0 * (10.0 - 2.0 * (8.0 - lam)), 10.0 * (8.0 - 2.0 * (8.0 - lam))
    new = _piece(10, 0, _cap(-1, *THICK))
    o1, o2 = _piece(3, 1, _cap(+1, *TAPER)), _piece(4, 2, _cap(+1, *TAPER))
    plan = SimpleNamespace(pieces=[new], added=[_contact(new, o1, (2.0, 0.0, 0.0)),
                                                _contact(new, o2)])
    got = wedge.plan_sliver(_plan_eng(o1, o2), plan)
    assert got == pytest.approx(big, abs=1e-6) and got != pytest.approx(big + small, abs=1.0)


def test_s5_contacts_the_plan_does_not_touch_are_skipped(monkeypatch):
    """A coherent contact between two EXISTING pieces (the plan leaves it as it was) and an
    incoherent contact of the new piece are never examined, however thin their sides are; the
    decision is that of the one real new coherent contact."""
    new = _piece(10, 0, _cap(-1, *THICK))
    o1, o2, o3 = (_piece(3, 1, _cap(-1, *TAPER)), _piece(4, 2, _cap(+1, *TAPER)),
                  _piece(5, 3, _cap(+1, *THICK)))
    eng = _plan_eng(o1, o2, o3)
    untouched = _contact(o1, o2)                                  # both pieces exist already
    incoherent = _contact(new, o2, coh=False)
    fresh = _contact(new, o3)
    lam, delta, d_int, a_tol = wedge.rule_numbers(eng)
    # were the untouched contact examined, the plan would fail the rule
    r = wedge.contact_sides(eng, untouched, o1, o2, lam, delta, d_int)
    assert max(r["sliver_a"], r["sliver_b"]) > 10 * a_tol
    plan = SimpleNamespace(pieces=[new], added=[untouched, incoherent, fresh])
    seen = []
    real = wedge.contact_sides
    monkeypatch.setattr(wedge, "contact_sides",
                        lambda e, c, *a, **k: (seen.append(c), real(e, c, *a, **k))[1])
    assert wedge.plan_sliver(eng, plan) == 0.0
    assert wedge.wedge_ok(eng, plan)
    assert [c is fresh for c in seen] == [True, True]            # once per call, only the new one
    # no contact added at all: nothing to judge
    assert wedge.plan_sliver(eng, SimpleNamespace(pieces=[new], added=[])) == 0.0


# --------------------------------------------------------------------------
# S5: crystal + amorphous multiphase end to end: microstructure.json, verify
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    """Cu (70 %) + A3 glass (30 %) in a 40 A box, 100 grains (~9 s)."""
    pytest.importorskip("ase")
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run
    from tests.test_amorphous_mode import _raw

    return run(resolve_config(_raw(tmp_path_factory.mktemp("wp8_mixed") / "o", phases=True)))


def _strict_load(path):
    """json.load that rejects the non-RFC-8259 literals NaN / Infinity / -Infinity."""
    def bad(name):                                              # pragma: no cover - must not run
        raise AssertionError(f"non-strict JSON constant {name} in {path}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=bad)


def test_s5_mixed_run_microstructure_json_is_strict_and_matches_the_csvs(mixed_run):
    from grainsmith.io.reports import BOUNDARIES_COLUMNS_PHASES, GRAINS_COLUMNS_PHASES

    out = Path(mixed_run.outdir)
    doc = _strict_load(out / "microstructure.json")
    assert doc["schema"] == "grainsmith/microstructure/v1"
    for key, name in (("grains", "grains.csv"), ("boundaries", "boundaries.csv")):
        _assert_json_matches_csv(out / "microstructure.json", out / name, key)
    gcols, bcols = list(doc["grains"][0]), list(doc["boundaries"][0])
    assert gcols[:len(GRAINS_COLUMNS_PHASES)] == GRAINS_COLUMNS_PHASES
    assert bcols[:len(BOUNDARIES_COLUMNS_PHASES)] == BOUNDARIES_COLUMNS_PHASES
    assert [c for c in gcols if c.startswith("glass_")] == gcols[len(GRAINS_COLUMNS_PHASES):]
    assert len([c for c in gcols if c.startswith("glass_")]) == 7
    # both phases are there; the glass columns are null for the crystal and set for the glass
    by_phase = {}
    for g in doc["grains"]:
        by_phase.setdefault(g["phase"], []).append(g)
    assert set(by_phase) == {"cu", "glass"}
    assert all(g["glass_shift_a"] is None and g["glass_q_w"] is None for g in by_phase["cu"])
    assert all(isinstance(g["glass_shift_a"], float) for g in by_phase["glass"])
    # NaN of the CSV is null in the JSON (interphase misorientation is undefined)
    inter = [b for b in doc["boundaries"] if b["phase_i"] != b["phase_j"]]
    assert inter and all(b["misorientation_deg"] is None for b in inter)
    assert any(b["character"] == "interphase" for b in inter)
    csv_inter = [r for r in _csv_rows(out / "boundaries.csv")[1] if r["phase_i"] != r["phase_j"]]
    assert len(csv_inter) == len(inter) and all(r["misorientation_deg"] == "nan" for r in csv_inter)


def test_s5_nan_and_inf_of_an_extra_column_are_null_in_a_multiphase_json(mixed_run, tmp_path):
    """The writer's strict-JSON promise for the multiphase layout: NaN, +inf, -inf -> null."""
    from grainsmith.io.publication import write_microstructure_json

    res = mixed_run
    n = len(res.grain_reports)
    vals = [float("nan"), float("inf"), float("-inf"), 2.5] + [0.0] * (n - 4)
    path = tmp_path / "ms.json"
    write_microstructure_json(path, res.config, res.provenance, res.gates, res.grain_reports,
                              res.boundary_reports, res.statistics, multiphase=True,
                              grains_extra={"x": vals})
    g = _strict_load(path)["grains"]
    assert [g[i]["x"] for i in range(4)] == [None, None, None, 2.5]
    assert "NaN" not in path.read_text(encoding="utf-8")
    assert "Infinity" not in path.read_text(encoding="utf-8")


def test_s5_mixed_run_output_directory_verifies_and_covers_the_json(mixed_run, tmp_path):
    """`grainsmith verify` on the output directory of the mixed run passes with
    microstructure.json in the manifest; a changed byte of it is caught."""
    import shutil

    from grainsmith.verify import verify_outdir

    out = Path(mixed_run.outdir)
    report = verify_outdir(out)
    assert report.exit_code == 0 and report.n_fail == 0
    assert all(c.status in ("OK", "SKIP") for c in report.checks)
    assert "microstructure.json" in (out / "MANIFEST.txt").read_text(encoding="utf-8")
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    with (copy / "microstructure.json").open("ab") as fh:
        fh.write(b" ")
    assert verify_outdir(copy).exit_code == 1
