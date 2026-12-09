"""Review-3 WP-3b: one Brandon CSL rule in both code paths (K-5) and the boundary
mean normal of antiparallel periodic sheets (YO-1).

K-5.  Two code paths label a boundary with the cubic table ``constants.CSL_TABLE``
under the Brandon criterion  dtheta <= CSL_BRANDON_FACTOR * Sigma**-0.5:

* ``analysis.boundaries._csl_match``  -> ``boundaries.csv`` column ``csl_sigma``;
* ``tessellation.twins.crystallography.Classifier.classify(exact=False)`` ->
  twin-report junction statistics.

Binding author decision: BOTH use the same selection rule (smallest Sigma integer,
then, among equal Sigma, the smallest angular deviation) implemented once in
``crystallography.select_brandon_class``, with the deviation measured against the
EXACT CSL rotation.  Over the 21 table classes exactly 8 Brandon balls overlap (all
coaxial), no exact CSL rotation lies inside another class's ball, and no two classes
of equal Sigma overlap -- so the rule never relabels an exact CSL and the equal-Sigma
tie is purely defensive (proved below, not assumed).  ``classify(exact=True)`` (strict
tolerance, classes never overlap) is untouched.

YO-1.  ``_mean_normal_and_spread`` took the VECTOR area-weighted mean of the pair's
normals, so a pair that meets through two opposite periodic sheets cancelled, and a
small asymmetry left a residual of arbitrary direction.  YO-1 has two parts:

* part 1 (axial statistics for a pair that meets through opposite periodic sheets) is DEFERRED by
  author decision 2026-12-09 (``xfail(strict=True)`` below): it would contradict
  ``tests/test_analysis.py::test_undefined_mean_normal_antiparallel_sheets`` (exactly antiparallel
  equal sheets -> ``undefined``, plane (0 0 0)).  The limitation is documented in
  ``docs/outputs.md``;
* part 2 (a degenerate normal no longer erases ``interphase`` / ``amorphous``) is ACTIVE.  It had been
  held back because ``tests/test_amorphous_mode.py::test_multiphase_character_and_outputs`` requires
  every ``interphase`` row to carry its habit plane, and the ~100 zero-area cu/glass pairs of that run
  have none: they were not boundaries at all but GHOST pairs of the flat adjacency (WP-3c,
  ``tests/test_review3_wp3c_adjacency.py``), which no longer exist.

The tests below that are NOT marked pin behaviour that is unchanged by either part.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grainsmith.analysis import analyze_boundaries
from grainsmith.analysis.boundaries import (
    _csl_match,
    _mean_normal_and_spread,
    _MIN_RESULTANT,
    _pair_report_fields,
)
from grainsmith.constants import CSL_BRANDON_FACTOR, CSL_TABLE
from grainsmith.crystal.cell import cell_matrix
from grainsmith.crystal.pointgroup import proper_rotation_quaternions
from grainsmith.crystal.spacegroup import hall_from_international, symmetry_ops
from grainsmith.orientation.misorientation import disorientation
from grainsmith.orientation.quaternion import (
    axis_angle_to_quat,
    matrix_to_quat,
    quat_to_matrix,
)
from grainsmith.orientation.samplers import random_uniform
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.twins import crystallography as xtal

Q_ID = np.array([1.0, 0.0, 0.0, 0.0])

OLD_KEYS = ["3", "5", "7", "9", "11", "13a", "13b", "15", "17a", "17b", "19a", "19b",
            "21a", "21b", "23", "25a", "25b", "27a", "27b", "29a"]
"""The 20 table keys BEFORE WP-3b, in order.  ``crystallography.KEYS`` indices are the
integer classifier codes, so the new class must be appended after them."""

OVERLAPPING_PAIRS = {("5", "17a"), ("5", "29a"), ("7", "19b"), ("9", "27a"),
                     ("13a", "17a"), ("13a", "25a"), ("13b", "21a"), ("19a", "27a")}
"""The author's evidence: the only Brandon-overlapping class pairs, all coaxial."""


# --------------------------------------------------------------------------------------
# fixtures and helpers
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cubic():
    A = cell_matrix(3.615, 3.615, 3.615, 90.0, 90.0, 90.0)
    rots, _ = symmetry_ops(hall_from_international(221))
    sym = proper_rotation_quaternions(A, rots)
    assert len(sym) == 24
    return A, sym


def _rng(seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def _tol(key: str) -> float:
    return CSL_BRANDON_FACTOR / math.sqrt(int("".join(c for c in key if c.isdigit())))


def _sig(key: str) -> int:
    return int("".join(c for c in key if c.isdigit()))


def _rot(axis, deg):
    ax = np.asarray(axis, float)
    return Rotation.from_rotvec(ax / np.linalg.norm(ax) * math.radians(deg)).as_matrix()


def _exact_Q(key: str) -> np.ndarray:
    """Independent construction of the exact CSL rotation of ``key`` (Euler-Rodrigues
    quaternion (M, N h, N k, N l)): the (M, N) of the right Sigma nearest the table angle."""
    ang, hkl = CSL_TABLE[key]
    h2 = sum(x * x for x in hkl)
    sig = _sig(key)
    best = None
    for M in range(1, 40):
        for N in range(1, 40):
            if math.gcd(M, N) != 1:
                continue
            s = M * M + N * N * h2
            while s % 2 == 0:
                s //= 2
            if s != sig:
                continue
            th = 2.0 * math.degrees(math.atan2(N * math.sqrt(h2), M))
            if best is None or abs(th - ang) < abs(best - ang):
                best = th
    assert best is not None and abs(best - ang) < 0.02
    return _rot(hkl, best)


_O = xtal.CUBIC_O


def _images(Q: np.ndarray) -> np.ndarray:
    """(576, 9) the 576 symmetry images S Q T of a rotation, flattened."""
    return np.einsum("iab,bc,jcd->ijad", _O, Q, _O).reshape(-1, 9)


def _dev_to(Q: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Class deviation (deg) of rotation matrices ``D`` (N,3,3) to the class of ``Q``:
    min over the 576 images of angle(D, image).  Independent of both code paths."""
    tr = _images(Q) @ D.reshape(-1, 9).T                      # (576, N) = tr(image^T D)
    cos = np.clip((tr.max(axis=0) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _oracle_labels(D: np.ndarray) -> list[str]:
    """The SPECIFIED rule, written independently of the production helper: among the
    classes with dev <= B(Sigma) take the smallest Sigma, then the smallest deviation,
    then table order."""
    keys = list(CSL_TABLE)
    dev = np.stack([_dev_to(_exact_Q(k), D) for k in keys], axis=1)
    out = []
    for row in dev:
        ok = [(_sig(k), float(d), j) for j, (k, d) in enumerate(zip(keys, row, strict=True))
              if d <= _tol(k)]
        out.append(keys[min(ok)[2]] if ok else "")
    return out


def _labels_boundaries(Ri: np.ndarray, Rj: np.ndarray, sym: np.ndarray) -> list[str]:
    """Path 1: ``analysis.boundaries._csl_match`` fed exactly as _pair_report_fields does."""
    out = []
    for a, b in zip(Ri, Rj, strict=True):
        d = disorientation(matrix_to_quat(a), matrix_to_quat(b), sym)
        out.append(_csl_match(d.angle_deg, d.axis_crystal, sym))
    return out


def _labels_twins(Ri: np.ndarray, Rj: np.ndarray) -> list[str]:
    """Path 2: ``Classifier.classify(exact=False)``."""
    code, _ = xtal.classifier().classify(Ri, Rj, exact=False)
    return [xtal.KEYS[c] if c >= 0 else "" for c in code]


def _pair_from_misorientation(D: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Orientation pair (Ri, Rj) with Ri^T Rj = S D T for random cubic S, T."""
    n = len(D)
    Ri = Rotation.random(n, random_state=rng).as_matrix()
    S = _O[rng.integers(24, size=n)]
    T = _O[rng.integers(24, size=n)]
    return Ri, Ri @ (S @ D @ T)


def _misorientation_on_axis(key: str, deg: float) -> np.ndarray:
    return _rot(CSL_TABLE[key][1], deg)


# --------------------------------------------------------------------------------------
# (iii) table entries
# --------------------------------------------------------------------------------------
def test_table_gains_sigma29b_appended_and_corrects_sigma23():
    assert CSL_TABLE["29b"] == (46.40, [2, 2, 1])
    assert CSL_TABLE["23"][0] == 40.46 and CSL_TABLE["23"][1] == [3, 1, 1]
    assert len(CSL_TABLE) == 21
    # APPENDED: the classifier's integer codes are indices into KEYS, so every old
    # index keeps its meaning.
    assert list(CSL_TABLE)[:20] == OLD_KEYS and list(CSL_TABLE)[-1] == "29b"
    assert xtal.KEYS[:20] == OLD_KEYS and xtal.KEYS[20] == "29b"
    assert len(xtal.SIG) == 21 and int(xtal.SIG[20]) == 29


def test_table_angles_are_the_exact_angles_rounded_to_two_decimals():
    """Sigma29b = 2*atan2(3, 7) = 46.397181 deg (M=7, N=1, |[221]|=3); Sigma23 =
    2*atan2(sqrt(11), 9) = 40.459083 deg (M=9, N=1).  Every entry is round(exact, 2)."""
    assert xtal.exact_csl_angle("29b") == pytest.approx(46.397181, abs=1e-6)
    assert xtal.exact_csl_angle("29b") == pytest.approx(
        2 * math.degrees(math.atan2(3, 7)), abs=1e-12)
    assert xtal.exact_csl_angle("23") == pytest.approx(40.459083, abs=1e-6)
    for key, (angle, _hkl) in CSL_TABLE.items():
        assert angle == round(xtal.exact_csl_angle(key), 2), key


def test_exact_csl_rotations_lie_in_the_fundamental_zone_so_the_angle_prefilter_is_valid():
    """The cheap angle prefilter of the boundaries path is a LOWER BOUND of the class
    deviation only if the reference angle is the DISORIENTATION angle of the class
    (the disorientation angle is 1-Lipschitz in the class metric).  For the exact
    rotations of the table it equals the exact CSL angle."""
    for key in CSL_TABLE:
        dis = float(min(xtal.rotation_angle_deg(xtal.csl_matrix(key) @ g) for g in _O))
        assert dis == pytest.approx(xtal.exact_csl_angle(key), abs=1e-9), key


def test_only_sigma17b_table_rotation_falls_outside_the_fundamental_zone():
    """tests/test_canonical_axis.py: the 0.01-deg rounded rotation of a class whose exact
    rotation lies ON the zone boundary falls just outside it.  Of the 21 entries that is
    Sigma17b only (61.93 vs 61.9275 deg); the corrected Sigma23 = 40.46 and the appended
    Sigma29b = 46.40 are interior points whose rounded rotation is its own disorientation."""
    outside = []
    for key, (angle, hkl) in CSL_TABLE.items():
        dis = min(float(xtal.rotation_angle_deg(_rot(hkl, angle) @ g)) for g in _O)
        if abs(dis - angle) > 1e-6:
            outside.append(key)
    assert outside == ["17b"]


# --------------------------------------------------------------------------------------
# evidence: the overlap structure of the 21 classes
# --------------------------------------------------------------------------------------
def test_exactly_eight_brandon_balls_overlap_all_coaxial_and_no_exact_csl_inside_another():
    keys = list(CSL_TABLE)
    Q = {k: _exact_Q(k) for k in keys}
    d = {}
    for a, b in itertools.combinations(keys, 2):
        d[(a, b)] = float(_dev_to(Q[a], Q[b][None])[0])
    overlapping = {p for p, dist in d.items() if dist < _tol(p[0]) + _tol(p[1])}
    assert overlapping == OVERLAPPING_PAIRS
    for a, b in overlapping:                                  # all coaxial
        assert CSL_TABLE[a][1] == CSL_TABLE[b][1]
    # Sigma5 <-> Sigma29a: d = 6.733 deg vs B1 + B2 = 9.494 deg
    assert d[("5", "29a")] == pytest.approx(6.7329, abs=2e-4)
    assert _tol("5") + _tol("29a") == pytest.approx(9.4936, abs=2e-4)
    # no exact CSL rotation lies inside ANOTHER class's ball; tightest is
    # Sigma5 <-> Sigma29a: 6.733 > B(Sigma5) = 6.708 -> the smallest-Sigma rule never
    # relabels an exact high-Sigma CSL
    margins = {}
    for (a, b), dist in d.items():
        margins[(a, b)] = dist - _tol(b)       # exact a inside ball b?
        margins[(b, a)] = dist - _tol(a)
    assert min(margins.values()) > 0.0
    assert min(margins, key=margins.get) == ("29a", "5")
    assert margins[("29a", "5")] == pytest.approx(0.0247, abs=5e-4)


def test_equal_sigma_variants_never_overlap_so_the_tie_rule_is_defensive_only():
    """No misorientation matches BOTH variants of one Sigma: every same-Sigma pair of
    classes is farther apart than twice the Brandon tolerance (the closest, 27a/27b, is
    11.2 deg apart vs 2 B = 5.8 deg)."""
    keys = list(CSL_TABLE)
    pairs = [(a, b) for a, b in itertools.combinations(keys, 2) if _sig(a) == _sig(b)]
    assert {p[0][:-1] for p in pairs} == {"13", "17", "19", "21", "25", "27", "29"}
    for a, b in pairs:
        dist = float(_dev_to(_exact_Q(a), _exact_Q(b)[None])[0])
        assert dist > _tol(a) + _tol(b) + 3.0, (a, b, dist)


# --------------------------------------------------------------------------------------
# the shared selection helper
# --------------------------------------------------------------------------------------
def test_select_brandon_class_smallest_sigma_then_smallest_deviation():
    sel = xtal.select_brandon_class
    # Sigma first: Sigma5 qualifies (B = 6.708) although Sigma29a is much closer
    assert sel(np.array([[6.5, 0.1]]), ["5", "29a"]).tolist() == [0]
    assert sel(np.array([[0.1, 6.5]]), ["29a", "5"]).tolist() == [1]      # key order irrelevant
    # a smaller Sigma that does NOT qualify is skipped
    assert sel(np.array([[7.0, 0.1]]), ["5", "29a"]).tolist() == [1]
    # nothing qualifies
    assert sel(np.array([[7.0, 3.0]]), ["5", "29a"]).tolist() == [-1]
    # equal Sigma (13a/13b, B = 4.160): the smaller deviation wins, whatever the order
    dev = np.array([[3.0, 1.0], [1.0, 3.0], [2.0, 2.0], [5.0, 6.0], [0.0, 4.0], [4.0, 0.0]])
    assert sel(dev, ["13a", "13b"]).tolist() == [1, 0, 0, -1, 0, 1]
    # a deviation above the tolerance of one variant leaves the other
    assert sel(np.array([[4.5, 4.0]]), ["13a", "13b"]).tolist() == [1]
    # default key set = the whole table
    dev_all = np.full((1, len(xtal.KEYS)), np.inf)
    dev_all[0, xtal.KEYS.index("29b")] = 0.0
    assert xtal.KEYS[int(sel(dev_all)[0])] == "29b"


def test_both_paths_call_the_single_shared_selection_helper(monkeypatch, cubic):
    _A, sym = cubic
    calls = []
    real = xtal.select_brandon_class

    def spy(dev, keys=None):
        calls.append(np.shape(dev))
        return real(dev, keys)

    monkeypatch.setattr(xtal, "select_brandon_class", spy)
    d = disorientation(Q_ID, axis_angle_to_quat([1.0, 0.0, 0.0], 36.87), sym)
    assert _csl_match(d.angle_deg, d.axis_crystal, sym) == "5"
    assert len(calls) == 1
    Ri = np.eye(3)[None]
    Rj = _rot([1, 0, 0], 36.87)[None]
    assert _labels_twins(Ri, Rj) == ["5"]
    assert len(calls) == 2


# --------------------------------------------------------------------------------------
# (i) the cross-path disagreement
# --------------------------------------------------------------------------------------
def test_43p55_deg_100_is_sigma5_in_both_paths(cubic):
    """Known divergence of the old rules: 43.55 deg/[100] lies inside the Sigma5 ball
    (6.68 deg <= 6.708) AND 0.05 deg from Sigma29a.  boundaries said '5' (smallest
    Sigma), the twin classifier '29a' (smallest dev/tol).  One rule now: '5'."""
    _A, sym = cubic
    D = _rot([1, 0, 0], 43.55)[None]
    Ri, Rj = np.eye(3)[None], D
    assert _labels_boundaries(Ri, Rj, sym) == ["5"]
    assert _labels_twins(Ri, Rj) == ["5"]


def test_sigma9_sigma27a_overlap_misorientation_is_sigma9_in_both_paths(cubic):
    """34.2 deg/[110]: 4.74 deg from Sigma9 (B = 5.0) and 2.61 deg from Sigma27a
    (B = 2.887).  Old: boundaries '9', twins '27a' (0.904 < 0.948).  Now '9' in both."""
    _A, sym = cubic
    D = _rot([1, 1, 0], 34.2)[None]
    Ri, Rj = np.eye(3)[None], D
    assert _labels_boundaries(Ri, Rj, sym) == ["9"]
    assert _labels_twins(Ri, Rj) == ["9"]


def test_analyze_boundaries_end_to_end_43p55(cubic):
    """The same through the public entry point (boundaries.csv ``csl_sigma``)."""
    A, sym = cubic
    L = np.array([20.0, 20.0, 30.0])
    per = [True, True, False]
    tess = FlatTessellation(np.array([[10.0, 10.0, 7.5], [10.0, 10.0, 22.5]]), L, per)
    quats = np.array([Q_ID, axis_angle_to_quat([1.0, 0.0, 0.0], 43.55)])
    reps = analyze_boundaries(tess, quats, sym, A, L, per, csl=True)
    assert reps[0].csl_sigma == "5"


@pytest.mark.parametrize("pair", sorted(OVERLAPPING_PAIRS))
def test_every_overlapping_pair_resolves_to_the_smaller_sigma_in_both_paths(pair, cubic):
    """For each of the 8 overlap regions probe the point of the overlap closest to the
    HIGHER-Sigma class: both paths must still report the lower Sigma (and agree with
    the independent oracle)."""
    _A, sym = cubic
    lo, hi = sorted(pair, key=_sig)
    t_lo, t_hi = xtal.exact_csl_angle(lo), xtal.exact_csl_angle(hi)
    a = max(t_lo - _tol(lo), t_hi - _tol(hi)) + 0.01
    b = min(t_lo + _tol(lo), t_hi + _tol(hi)) - 0.01
    assert a < b
    probe = min(max(t_hi, a), b)
    D = _misorientation_on_axis(lo, probe)[None]
    Ri, Rj = np.eye(3)[None], D
    assert _oracle_labels(D) == [lo]
    assert _labels_boundaries(Ri, Rj, sym) == [lo]
    assert _labels_twins(Ri, Rj) == [lo]


# --------------------------------------------------------------------------------------
# (iv) property test: identical labels over random misorientations
# --------------------------------------------------------------------------------------
def test_both_paths_and_the_oracle_agree_on_haar_random_misorientations(cubic):
    _A, sym = cubic
    n = 4000
    q = random_uniform(2 * n, _rng(20261209))
    Ri = np.array([quat_to_matrix(x) for x in q[:n]])
    Rj = np.array([quat_to_matrix(x) for x in q[n:]])
    p1 = _labels_boundaries(Ri, Rj, sym)
    p2 = _labels_twins(Ri, Rj)
    D = np.swapaxes(Ri, -1, -2) @ Rj
    ref = _oracle_labels(D)
    assert sum(1 for x in ref if x) > 200               # the test does exercise matches
    bad = [(i, p1[i], p2[i], ref[i]) for i in range(n) if not p1[i] == p2[i] == ref[i]]
    assert not bad, bad[:5]


def test_both_paths_and_the_oracle_agree_around_every_class_including_the_overlaps(cubic):
    """Haar sampling rarely lands in the (tiny) overlap regions; sample every class
    ball (radius 1.4 B, random axis, random symmetry presentation) as well."""
    _A, sym = cubic
    rng = _rng(31337)
    D = []
    for key in CSL_TABLE:
        Q = _exact_Q(key)
        for _ in range(120):
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            r = 1.4 * _tol(key) * rng.random() ** 0.5
            D.append(Rotation.from_rotvec(ax * math.radians(r)).as_matrix() @ Q)
    D = np.array(D)
    Ri, Rj = _pair_from_misorientation(D, rng)
    p1 = _labels_boundaries(Ri, Rj, sym)
    p2 = _labels_twins(Ri, Rj)
    ref = _oracle_labels(np.swapaxes(Ri, -1, -2) @ Rj)
    assert sum(1 for x in ref if x) > 1000
    bad = [(i, p1[i], p2[i], ref[i]) for i in range(len(D)) if not p1[i] == p2[i] == ref[i]]
    assert not bad, bad[:5]


# --------------------------------------------------------------------------------------
# (v) every exact CSL rotation is labelled as its own class
# --------------------------------------------------------------------------------------
def test_every_exact_csl_rotation_is_its_own_class_in_both_paths(cubic):
    _A, sym = cubic
    rng = _rng(5)
    keys = list(CSL_TABLE)
    D = np.array([_exact_Q(k) for k in keys])
    Ri, Rj = _pair_from_misorientation(D, rng)
    assert _labels_boundaries(Ri, Rj, sym) == keys
    assert _labels_twins(Ri, Rj) == keys
    # and with the grains exchanged
    assert _labels_boundaries(Rj, Ri, sym) == keys
    assert _labels_twins(Rj, Ri) == keys


def test_sigma29b_and_sigma23_boundaries_through_the_public_entry_point(cubic):
    A, sym = cubic
    L = np.array([20.0, 20.0, 30.0])
    per = [True, True, False]
    tess = FlatTessellation(np.array([[10.0, 10.0, 7.5], [10.0, 10.0, 22.5]]), L, per)
    for key, expect in (("29b", "29b"), ("23", "23"), ("29a", "29a"), ("3", "3")):
        ang, hkl = CSL_TABLE[key]
        quats = np.array([Q_ID, axis_angle_to_quat(np.array(hkl, float), ang)])
        assert analyze_boundaries(tess, quats, sym, A, L, per,
                                  csl=True)[0].csl_sigma == expect


# --------------------------------------------------------------------------------------
# (vi) exact=True is bit-identical to the pre-WP-3b classifier
# --------------------------------------------------------------------------------------
def _pinned_pairs():
    rng = np.random.default_rng(424242)

    def randR(n):
        q = rng.normal(size=(n, 4))
        q /= np.linalg.norm(q, axis=1)[:, None]
        return Rotation.from_quat(q).as_matrix()

    Ra, Rb = [], []
    for key in ("3", "5", "9", "27a", "27b", "13b", "29a"):
        for pert in (0.0, 5e-7, 4e-6):
            R = randR(1)[0]
            S1, S2 = _O[rng.integers(24)], _O[rng.integers(24)]
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax)
            P = Rotation.from_rotvec(ax * math.radians(pert)).as_matrix()
            Ra.append(R)
            Rb.append(R @ (S1 @ P @ xtal.csl_matrix(key, True) @ S2))
    for _ in range(2):
        R = randR(1)[0]
        Ra.append(R)
        Rb.append(R @ _O[rng.integers(24)])
    return np.array(Ra), np.array(Rb), randR(300), randR(300)


# (name over all keys, disorientation, name over FAMILY, disorientation) captured from the
# classifier BEFORE WP-3b (git HEAD ef08da5 plus the review-3 work packages committed before WP-3).
_PINNED_EXACT = [
    ("3", 59.99999999999999, "3"), ("3", 59.999999504422405, "3"),
    ("", 59.999997288911416, ""),
    ("5", 36.86989764584402, ""), ("5", 36.86989757420681, ""),
    ("", 36.869895656063534, ""),
    ("9", 38.9424412689814, "9"), ("9", 38.942440886268166, "9"),
    ("", 38.94244323371689, ""),
    ("27a", 31.586338096527925, "27a"), ("27a", 31.586337966550907, "27a"),
    ("", 31.58633603338831, ""),
    ("27b", 35.4309446873358, "27b"), ("27b", 35.43094485766452, "27b"),
    ("", 35.43094865191608, ""),
    ("13b", 27.79577249602798, ""), ("13b", 27.795772657207863, ""),
    ("", 27.795769462738793, ""),
    ("29a", 43.60281897270364, ""), ("29a", 43.60281865947756, ""),
    ("", 43.602817122656326, ""),
    ("identity", 1.6392203624658512e-15, "identity"),
    ("identity", 1.558147213721181e-14, "identity"),
]


def test_exact_true_classification_is_unchanged_from_the_captured_pre_wp3b_values():
    Ra, Rb, Rah, Rbh = _pinned_pairs()
    c = xtal.classifier()
    code, dis = c.classify(Ra, Rb, exact=True)
    cf, df = c.classify(Ra, Rb, keys=xtal.FAMILY, exact=True)

    def name(x):
        return "identity" if x == -2 else (xtal.KEYS[x] if x >= 0 else "")

    assert len(code) == len(_PINNED_EXACT)
    for i, (n_all, d_all, n_fam) in enumerate(_PINNED_EXACT):
        assert name(code[i]) == n_all, i
        assert name(cf[i]) == n_fam, i
        assert dis[i] == pytest.approx(d_all, rel=1e-12, abs=1e-12), i
        assert df[i] == dis[i]
    codeh, dish = c.classify(Rah, Rbh, exact=True)
    assert (codeh == -1).all()
    assert float(dish.sum()) == pytest.approx(12393.07222239228, rel=1e-12)
    assert float(dish.min()) == pytest.approx(12.33985999063414, rel=1e-12)


def test_exact_true_selection_is_still_the_minimum_ratio_rule_and_classes_never_overlap():
    """Re-implementation of the pre-WP-3b exact=True selection (minimum dev/STRICT_DEG
    ratio among the keys, <= 1) must reproduce ``classify(exact=True)`` bit for bit; and
    at strict tolerance no two classes ever qualify together (so the rule choice is
    moot there and the code was left alone)."""
    c = xtal.classifier()
    Ra, Rb, Rah, Rbh = _pinned_pairs()
    Ra = np.concatenate([Ra, Rah])
    Rb = np.concatenate([Rb, Rbh])
    # plus every exact class (all 21) in a random presentation
    rng = _rng(77)
    Dq = np.array([_exact_Q(k) for k in CSL_TABLE])
    Rx, Ry = _pair_from_misorientation(Dq, rng)
    Ra, Rb = np.concatenate([Ra, Rx]), np.concatenate([Rb, Ry])
    for keys in (None, list(xtal.FAMILY)):
        ks = xtal.KEYS if keys is None else keys
        m = c.misorientation(Ra, Rb)
        dis = c.dis_deg(m)
        ratio = np.stack([c.dev_deg(m, k, True) / xtal.STRICT_DEG for k in ks], axis=1)
        best = ratio.argmin(1)
        ref = np.where(ratio.min(1) <= 1.0, np.array([xtal.KEYS.index(k) for k in ks])[best], -1)
        ref = np.where(dis < xtal.STRICT_DEG, -2, ref)
        code, dis2 = c.classify(Ra, Rb, keys=keys, exact=True)
        assert np.array_equal(code, ref)
        assert np.array_equal(dis2, dis)
        assert int(((ratio <= 1.0).sum(1)).max()) <= 1          # classes never overlap
    code, _ = c.classify(Rx, Ry, exact=True)
    assert [xtal.KEYS[x] for x in code] == list(CSL_TABLE)


# --------------------------------------------------------------------------------------
# YO-1 part 2: a degenerate normal does not erase interphase / amorphous character
# --------------------------------------------------------------------------------------
_NO_NORMAL = (np.empty((0, 3)), np.empty(0))


def _character(cubic, same_phase, amorph_i=False, amorph_j=False, character=True,
               normals=_NO_NORMAL):
    A, sym = cubic
    f = _pair_report_fields(normals[0], normals[1], Q_ID,
                            axis_angle_to_quat([0.0, 0.0, 1.0], 20.0), sym, A, A,
                            same_phase, False, character,
                            amorph_i=amorph_i, amorph_j=amorph_j)
    return f[10]


@pytest.mark.parametrize("character", [True, False])
def test_degenerate_normal_of_an_interphase_pair_is_interphase(cubic, character):
    assert _character(cubic, same_phase=False, character=character) == "interphase"


@pytest.mark.parametrize("character", [True, False])
def test_degenerate_normal_of_a_crystalline_amorphous_pair_is_interphase(cubic, character):
    assert _character(cubic, same_phase=False, amorph_i=True, character=character) == "interphase"
    assert _character(cubic, same_phase=False, amorph_j=True, character=character) == "interphase"


@pytest.mark.parametrize("character", [True, False])
def test_degenerate_normal_of_an_amorphous_pair_is_amorphous(cubic, character):
    assert _character(cubic, same_phase=True, amorph_i=True, amorph_j=True,
                      character=character) == "amorphous"
    assert _character(cubic, same_phase=False, amorph_i=True, amorph_j=True,
                      character=character) == "amorphous"


@pytest.mark.parametrize("character", [True, False])
def test_degenerate_normal_of_a_same_phase_crystalline_pair_stays_undefined(cubic, character):
    assert _character(cubic, same_phase=True, character=character) == "undefined"


def test_degenerate_normal_sentinels_are_unchanged(cubic):
    A, sym = cubic
    f = _pair_report_fields(*_NO_NORMAL, Q_ID, axis_angle_to_quat([0, 0, 1.0], 20.0),
                            sym, A, A, False, False, True)
    (mis, axis_uvw, _axdev, area, mean_n, spread, hkl_i, dev_i, hkl_j, dev_j,
     char, psi, sigma, axis_crystal) = f
    assert math.isnan(mis) and axis_uvw == [0, 0, 0] and axis_crystal is None
    assert area == 0.0 and spread == 90.0 and not mean_n.any()
    assert hkl_i == [0, 0, 0] and hkl_j == [0, 0, 0]
    assert math.isnan(dev_i) and math.isnan(dev_j) and math.isnan(psi) and sigma == ""
    assert char == "interphase"


def test_interphase_pair_with_a_degenerate_normal_is_interphase_end_to_end(cubic, monkeypatch):
    """Two-phase two-grain box (the geometry of test_analysis' antiparallel-sheets fixture)
    with the mean normal forced degenerate (n_hat None, whatever the normal statistic is):
    the row said 'undefined'; it is an interphase boundary."""
    import grainsmith.analysis.boundaries as bmod
    monkeypatch.setattr(bmod, "_mean_normal_and_spread", lambda n, a: (None, 90.0))
    A, sym = cubic
    L = np.array([20.0, 20.0, 20.0])
    per = [True, True, True]
    tess = FlatTessellation(np.array([[5.0, 10.0, 10.0], [15.0, 10.0, 10.0]]), L, per)
    quats = np.array([Q_ID, axis_angle_to_quat([1.0, 0.0, 0.0], 36.87)])
    reps = analyze_boundaries(
        tess, quats, sym, A, L, per, phase_of=np.array([0, 1]),
        phase_names=["alpha", "beta"], sym_quats_list=[sym, sym], A_list=[A, A])
    r = reps[0]
    assert r.area_A2 == pytest.approx(800.0)
    assert r.character == "interphase" and (r.phase_i, r.phase_j) == ("alpha", "beta")
    assert r.plane_i_hkl == "(0 0 0)" and np.isnan(r.character_angle_deg)


# --------------------------------------------------------------------------------------
# YO-1 part 1: mean normal of antiparallel sheets (HELD BACK, see xfail reason)
# --------------------------------------------------------------------------------------
def _old_mean_normal(normals, areas):
    """Verbatim copy of the pre-WP-3b ``_mean_normal_and_spread``."""
    w_total = float(np.sum(areas))
    if w_total <= 0.0 or len(normals) == 0:
        return None, 90.0
    resultant = (areas[:, None] * normals).sum(axis=0) / w_total
    r_len = float(np.linalg.norm(resultant))
    if r_len < _MIN_RESULTANT:
        return None, 90.0
    n_hat = resultant / r_len
    cosines = np.clip(normals @ n_hat, -1.0, 1.0)
    theta = np.degrees(np.arccos(cosines))
    return n_hat, float(np.sqrt(np.sum(areas * theta**2) / w_total))


def test_single_sheet_pairs_are_bit_identical_to_the_old_vector_mean():
    """Every ordinary pair (all normals within 45 deg of one direction, hence on one side
    of the principal axis of the orientation tensor: a flat face, a curved boundary,
    several coplanar images) keeps the plain vector-mean computation."""
    rng = _rng(2)
    for _ in range(300):
        m = int(rng.integers(1, 40))
        centre = rng.normal(size=3)
        centre /= np.linalg.norm(centre)
        n = centre + rng.normal(scale=float(rng.choice([0.0, 0.05, 0.2])), size=(m, 3))
        n /= np.linalg.norm(n, axis=1)[:, None]
        a = rng.random(m) + 0.1
        got = _mean_normal_and_spread(n, a)
        want = _old_mean_normal(n, a)
        assert (got[0] is None) == (want[0] is None)
        if want[0] is not None:
            assert np.array_equal(got[0], want[0]) and got[1] == want[1]


_HOLD = pytest.mark.xfail(
    strict=True,
    reason="YO-1 part 1 (mean normal of a pair meeting through opposite periodic sheets) deferred "
           "by author decision 2026-12-09.  The axial mean would contradict tests/test_analysis.py::"
           "test_undefined_mean_normal_antiparallel_sheets ('undefined', plane (0 0 0)); the "
           "limitation is documented in docs/outputs.md (mean_normal_* / normal_spread_deg).")


@_HOLD
def test_antiparallel_sheets_with_unequal_areas_have_the_plane_normal_not_a_residual():
    """Bicrystal slab, pure twist about z: the sheet at z = L/2 has normal +z (area 400),
    the one at z = 0 = L has -z (area 380) and is tilted by 3 deg (the periodic images of
    a general seed pair are never exactly antiparallel).  The vector mean is dominated
    by the in-plane residual; the axial mean is the plane normal."""
    t = math.radians(5.0)
    normals = np.array([[0.0, 0.0, 1.0], [0.0, -math.sin(t), -math.cos(t)]])
    areas = np.array([400.0, 390.0])
    n_old, _ = _old_mean_normal(normals, areas)
    assert abs(n_old[2]) < 0.35                               # the bug: ~70 deg away from z
    n_hat, spread = _mean_normal_and_spread(normals, areas)
    assert n_hat is not None and n_hat[2] > 0                 # larger-area sheet is positive
    assert math.degrees(math.acos(n_hat[2])) < 3.0 and spread < 3.0


@_HOLD
def test_twist_bicrystal_slab_with_tilted_periodic_sheets_is_twist(cubic):
    """End to end on a FULLY periodic two-grain box whose seeds differ by (0.8, 0, 10):
    two sheets with normals (0.08, 0, 1) and (0.08, 0, -1) -- a pure twist about z."""
    A, sym = cubic
    L = np.array([20.0, 20.0, 20.0])
    per = [True, True, True]
    tess = FlatTessellation(np.array([[10.0, 10.0, 5.0], [10.8, 10.0, 15.0]]), L, per)
    quats = np.array([Q_ID, axis_angle_to_quat([0.0, 0.0, 1.0], 7.0)])
    r = analyze_boundaries(tess, quats, sym, A, L, per)[0]
    assert r.character == "twist" and r.character_angle_deg < 10.0
    n = np.array([r.mean_normal_x, r.mean_normal_y, r.mean_normal_z])
    assert abs(n[2]) > 0.99


@_HOLD
def test_exactly_antiparallel_equal_sheets_get_a_deterministic_plane():
    """Tie-break: with equal areas on both sides the principal axis is oriented so that
    its largest-magnitude component is positive."""
    normals = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    areas = np.array([400.0, 400.0])
    n_hat, spread = _mean_normal_and_spread(normals, areas)
    assert n_hat is not None and np.allclose(n_hat, [1.0, 0.0, 0.0]) and spread == 0.0
    n2, _ = _mean_normal_and_spread(normals[::-1], areas)
    assert np.array_equal(n_hat, n2)
