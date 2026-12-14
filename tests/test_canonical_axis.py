"""Canonical disorientation axis (orientation/misorientation.py).

The minimum-angle candidate of the two-sided orbit is a tie among
symmetry-equivalent representatives; the old ``argmin`` broke it with
last-bit noise, so boundaries.csv could report [-4 -12 -1] on one platform
and [-4 12 1] on another for the same boundary.  The axis is now the
lexicographically maximal tied axis (cubic: u >= v >= w >= 0).
"""
from __future__ import annotations

import csv
import math
import shutil

import numpy as np
import pytest

from grainsmith.config.resolve import resolve_config
from grainsmith.constants import CSL_TABLE
from grainsmith.crystal.cell import cell_matrix
from grainsmith.crystal.pointgroup import proper_rotation_quaternions
from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops
from grainsmith.orientation.descriptors import direction_miller
from grainsmith.orientation.misorientation import (
    Disorientation,
    disorientation,
)
from grainsmith.orientation.quaternion import (
    axis_angle_to_quat,
    quat_inv,
    quat_mul,
    quat_to_axis_angle,
)
from grainsmith.orientation.samplers import random_uniform

# (space group number, cell, label) -> one per crystal system / point-group order
_GROUPS = {
    "cubic m-3m (24)": (225, (3.6, 3.6, 3.6, 90, 90, 90)),
    "hexagonal 6/mmm (12)": (194, (3.0, 3.0, 5.0, 90, 90, 120)),
    "trigonal -3m (6)": (166, (3.0, 3.0, 10.0, 90, 90, 120)),
    "tetragonal 4/mmm (8)": (139, (3.0, 3.0, 5.0, 90, 90, 90)),
    "orthorhombic mmm (4)": (62, (3.0, 4.0, 5.0, 90, 90, 90)),
    "monoclinic 2/m (2)": (14, (3.0, 4.0, 5.0, 90, 100, 90)),
    "triclinic -1 (1)": (2, (3.0, 4.0, 5.0, 80, 85, 95)),
}
_AX_TOL = 1e-7        # axes are compared as unit vectors, noise ~1e-15


def _sym(num, cell):
    A = cell_matrix(*cell)
    rots, _ = symmetry_ops(hall_from_international(num))
    return A, proper_rotation_quaternions(A, rots)


def _legacy_disorientation(q_i, q_j, sym_quats) -> Disorientation:
    """The pre-canonicalisation algorithm (main@23dc588): first argmin."""
    from grainsmith.orientation.quaternion import quat_mul_batch
    sym = np.asarray(sym_quats, dtype=np.float64)
    m = quat_mul(quat_inv(q_i), q_j)
    bases = np.stack([m, quat_inv(m)])
    left = quat_mul_batch(sym[None, :, :], bases[:, None, :])
    cand = quat_mul_batch(left[:, None, :, :], sym[None, :, None, :])
    ws = np.clip(np.abs(cand[..., 0]), 0.0, 1.0)
    angles = 2.0 * np.degrees(np.arccos(ws))
    idx = np.unravel_index(int(np.argmin(angles)), angles.shape)
    axis, angle = quat_to_axis_angle(cand[idx])
    return Disorientation(angle_deg=angle, axis_crystal=axis)


# ---------------------------------------------------------------------------
# (a) invariance under symmetry operators and grain exchange
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", list(_GROUPS))
def test_axis_invariant_under_symmetry_ops_and_grain_swap(label):
    num, cell = _GROUPS[label]
    _, S = _sym(num, cell)
    rng = np.random.default_rng(20260101)
    qi = random_uniform(60, rng)
    qj = random_uniform(60, rng)
    for k in range(60):
        ref = disorientation(qi[k], qj[k], S)
        # crystal-side symmetry operators act from the right on an orientation
        for _ in range(4):
            sa = S[rng.integers(len(S))]
            sb = S[rng.integers(len(S))]
            d = disorientation(quat_mul(qi[k], sa), quat_mul(qj[k], sb), S)
            assert d.angle_deg == pytest.approx(ref.angle_deg, abs=1e-9)
            np.testing.assert_allclose(d.axis_crystal, ref.axis_crystal,
                                       atol=_AX_TOL)
        # swapping the grains (disorientation is symmetric in i <-> j)
        d = disorientation(qj[k], qi[k], S)
        assert d.angle_deg == pytest.approx(ref.angle_deg, abs=1e-9)
        np.testing.assert_allclose(d.axis_crystal, ref.axis_crystal,
                                   atol=_AX_TOL)


@pytest.mark.parametrize("label", list(_GROUPS))
def test_axis_is_unit_and_angle_is_the_old_minimum(label):
    """The ANGLE must be bit-identical to the pre-change algorithm, and the
    new axis must be a symmetry-equivalent representative of the old one:
    same rotation class, so the rotation built from (new axis, angle) is
    equivalent to the old (axis, angle) up to the point group."""
    num, cell = _GROUPS[label]
    _, S = _sym(num, cell)
    rng = np.random.default_rng(7)
    qi = random_uniform(80, rng)
    qj = random_uniform(80, rng)
    from grainsmith.analysis.boundaries import _misorientation_class_deviation
    for k in range(80):
        old = _legacy_disorientation(qi[k], qj[k], S)
        new = disorientation(qi[k], qj[k], S)
        assert new.angle_deg == old.angle_deg           # bit-identical
        assert np.linalg.norm(new.axis_crystal) == pytest.approx(1.0, abs=1e-12)
        q_old = axis_angle_to_quat(old.axis_crystal, old.angle_deg)
        q_new = axis_angle_to_quat(new.axis_crystal, new.angle_deg)
        # arccos of a w ~ 1 quaternion limits the deviation to ~sqrt(eps) rad
        assert _misorientation_class_deviation(q_old, q_new, S) < 1e-4


def test_cubic_axis_is_in_the_standard_triangle_and_matches_sorted_abs():
    _, S = _sym(*_GROUPS["cubic m-3m (24)"])
    rng = np.random.default_rng(3)
    qi = random_uniform(400, rng)
    qj = random_uniform(400, rng)
    for k in range(400):
        ax = disorientation(qi[k], qj[k], S).axis_crystal
        assert ax[0] >= ax[1] - 1e-9 and ax[1] >= ax[2] - 1e-9 and ax[2] >= -1e-9
        # u >= v >= w >= 0 AND the descending |.| of the OLD (arbitrary
        # representative) axis -- the canonical axis is a pure function of
        # the equivalence class.
        old = _legacy_disorientation(qi[k], qj[k], S).axis_crystal
        np.testing.assert_allclose(ax, np.sort(np.abs(old))[::-1], atol=1e-9)


def test_axis_invariant_under_all_48_images_of_the_axis():
    """Rotating the axis by every proper cubic operator (and negating it,
    which is the grain-exchange inverse) is the same boundary and must give
    the same canonical axis."""
    _, S = _sym(*_GROUPS["cubic m-3m (24)"])
    theta, axis = 41.3, np.array([5.0, 2.0, 1.0]) / math.sqrt(30.0)
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    ref = disorientation(ident, axis_angle_to_quat(axis, theta), S)
    from grainsmith.orientation.quaternion import quat_to_matrix
    for s in S:
        image = quat_to_matrix(s) @ axis
        for sign in (1.0, -1.0):
            d = disorientation(ident, axis_angle_to_quat(sign * image, theta), S)
            assert d.angle_deg == pytest.approx(ref.angle_deg, abs=1e-9)
            np.testing.assert_allclose(d.axis_crystal, ref.axis_crystal,
                                       atol=_AX_TOL)


# ---------------------------------------------------------------------------
# (b) known cases from the CSL table in constants.py
# ---------------------------------------------------------------------------


def test_sigma3_and_sigma5_known_axes():
    _, S = _sym(*_GROUPS["cubic m-3m (24)"])
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    for label, axis, angle in [("3", [1, 1, 1], 60.0), ("5", [1, 0, 0], 36.87)]:
        assert CSL_TABLE[label] == (angle, axis)            # taken from the table
        d = disorientation(ident, axis_angle_to_quat(np.array(axis, float), angle), S)
        np.testing.assert_allclose(
            d.axis_crystal, np.array(axis) / np.linalg.norm(axis), atol=1e-9)
        assert d.angle_deg == pytest.approx(angle, abs=1e-9)


@pytest.mark.parametrize("label", list(CSL_TABLE))
def test_every_csl_table_entry_canonical_axis_is_the_table_axis(label):
    """Every Σ of the table (all stored in the standard triangle) comes back
    as its table axis, however the pair is presented (random symmetry
    operators on both grains, grains swapped).

    The table angles are the exact angles rounded to 0.01°.  For Σ17b the
    exact disorientation lies ON the boundary of the cubic fundamental zone
    (Rodrigues sum |x|+|y|+|z| = 1; 2·atan(3/5) = 61.9275° vs the table's
    61.93°), so the rounded rotation falls just outside it and its
    minimum-angle representative is a slightly smaller angle (61.9253°) about
    an axis a few hundredths of a degree away.  It is the only such class of
    the 21 (checked for every entry, including the Σ23 = 40.46° correction and
    the appended Σ29b = 46.40°[221]: both are interior points, and the table
    rotation of every other class is its own disorientation).  Hence angle to
    0.01° and axis to 0.5°, plus the exact integer [uvw]; Σ3/Σ5 above are
    pinned to 1e-9.
    """
    _, S = _sym(*_GROUPS["cubic m-3m (24)"])
    theta, axis = CSL_TABLE[label]
    axis = np.array(axis, dtype=float)
    unit = axis / np.linalg.norm(axis)
    assert unit[0] >= unit[1] >= unit[2] >= 0.0           # table is canonical
    qi0 = np.array([1.0, 0.0, 0.0, 0.0])
    qj0 = axis_angle_to_quat(axis, theta)
    rng = np.random.default_rng(11)
    first = None
    for _ in range(10):
        sa, sb = S[rng.integers(24)], S[rng.integers(24)]
        qi, qj = quat_mul(qi0, sa), quat_mul(qj0, sb)
        for a, b in ((qi, qj), (qj, qi)):
            d = disorientation(a, b, S)
            assert d.angle_deg == pytest.approx(theta, abs=0.01)
            cosang = float(np.clip(d.axis_crystal @ unit, -1.0, 1.0))
            assert math.degrees(math.acos(cosang)) < 0.5
            uvw, dev = direction_miller(d.axis_crystal, np.eye(3) * 3.6)
            assert uvw == [int(v) for v in axis] and dev < 0.5
            # and the representative is the same whichever way it is presented
            if first is None:
                first = d.axis_crystal
            np.testing.assert_allclose(d.axis_crystal, first, atol=1e-7)


def test_degenerate_identity_pair_has_the_z_axis_convention():
    _, S = _sym(*_GROUPS["cubic m-3m (24)"])
    q = random_uniform(1, np.random.default_rng(0))[0]
    d = disorientation(q, q, S)
    assert d.angle_deg == 0.0
    np.testing.assert_array_equal(d.axis_crystal, [0.0, 0.0, 1.0])


def test_low_symmetry_rule_is_lexicographic_maximum():
    """Documented non-cubic rule: among the tied axes (orbit of the axis
    under the group and n -> -n) the lexicographically maximal (x, y, z) one.
    Triclinic: the only freedom is the sign, so the first non-zero... x >= 0."""
    A, S = _sym(*_GROUPS["triclinic -1 (1)"])
    rng = np.random.default_rng(5)
    qi = random_uniform(50, rng)
    qj = random_uniform(50, rng)
    for k in range(50):
        ax = disorientation(qi[k], qj[k], S).axis_crystal
        assert ax[0] >= 0.0
    A, S = _sym(*_GROUPS["hexagonal 6/mmm (12)"])
    for k in range(50):
        ax = disorientation(qi[k], qj[k], S).axis_crystal
        from grainsmith.orientation.quaternion import quat_to_matrix
        orbit = [sg * (quat_to_matrix(s) @ ax) for s in S for sg in (1, -1)]
        best = max(orbit, key=lambda v: tuple(np.round(v, 9)))
        np.testing.assert_allclose(ax, best, atol=1e-8)


# ---------------------------------------------------------------------------
# (c) what the canonical axis may and may not change in an actual run
# ---------------------------------------------------------------------------


def _run_config(outdir):
    return resolve_config({
        "meta": {"title": "canonical axis e2e", "verbose": 0},
        "seed": {"mode": "fixed", "value": 20260102},
        "box": {"lengths": [48.0, 48.0, 48.0]},
        "grains": {"number": 14},
        "crystal": {
            "space_group": {"number": 225},
            "lattice": {"a": 3.615},
            "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}],
        },
        "orientation": {"scheme": "random_uniform"},
        "analysis": {"csl": True, "gb_character": True},
        "output": {"directory": str(outdir)},
    })


def _read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def test_run_only_axis_columns_change_and_psi_sigma_mtex_do_not(
        tmp_path, monkeypatch):
    """Run the same config with the legacy argmin axis and with the
    canonical axis: psi (character_angle_deg), character, csl_sigma, the
    misorientation angle, boundary-plane indices, grains.csv, the MTEX
    export and the LAMMPS data must be BYTE-identical; axis_u/v/w must be the
    same direction up to the cubic group (|.| sorted descending) and
    axis_dev_deg equal to float noise."""
    import grainsmith.analysis.boundaries as bnd
    from grainsmith.pipeline import run

    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    out = tmp_path / "out"
    with monkeypatch.context() as m:
        m.setattr(bnd, "disorientation", _legacy_disorientation)
        run(_run_config(out))
    shutil.move(out, tmp_path / "legacy")
    run(_run_config(out))
    shutil.move(out, tmp_path / "canonical")

    for name in ("grains.csv", "odf_mtex.txt", "polycrystal.data",
                 "statistics.csv", "vertices.csv", "seeds.dat"):
        p_old, p_new = tmp_path / "legacy" / name, tmp_path / "canonical" / name
        if p_old.exists():
            assert p_old.read_bytes() == p_new.read_bytes(), name
    assert (tmp_path / "canonical" / "odf_mtex.txt").exists()

    old = _read_csv(tmp_path / "legacy" / "boundaries.csv")
    new = _read_csv(tmp_path / "canonical" / "boundaries.csv")
    assert len(old) == len(new) > 10
    n_changed = 0
    for ro, rn in zip(old, new, strict=True):
        for col in ro:
            if col in ("axis_u", "axis_v", "axis_w", "axis_dev_deg"):
                continue
            assert ro[col] == rn[col], col        # psi, sigma, angle, planes, ...
        uo = [abs(int(ro[c])) for c in ("axis_u", "axis_v", "axis_w")]
        un = [int(rn[c]) for c in ("axis_u", "axis_v", "axis_w")]
        assert sorted(uo, reverse=True) == un     # same direction up to Oh
        assert un[0] >= un[1] >= un[2] >= 0       # canonical triangle
        assert float(ro["axis_dev_deg"]) == pytest.approx(
            float(rn["axis_dev_deg"]), abs=1e-6)
        n_changed += [int(ro[c]) for c in ("axis_u", "axis_v", "axis_w")] != un
    # the example really exercised non-canonical legacy axes
    assert n_changed > 0
