"""Crystallography of the FCC coherent twin (all lengths in Angstrom, angles in degrees).

Why this module exists (intent).  A coherent {111} twin of a cubic crystal is the
mirror image of the parent lattice through a close-packed layer.  FCC is
centrosymmetric, so "mirror through the layer plane" and "rotation by 180 degrees about
the layer normal" generate the same lattice: the twin of a crystal with orientation R
and lattice origin c across a plane with crystal-frame normal v is

    R_twin = R @ Rot180(v),            c_twin = c + 2 m d111 n        (n = R v),

where the layer index m selects the mirror layer ``n.x = n.c + m d111``.  Everything in
this file is a pure function of the lattice parameter ``a`` (explicit, never a global),
so a model built for Cu (a = 3.615 A) and one built for Al (a = 4.05 A) go through the
same code.

Conventions
-----------
* orientation ``R`` (3x3) is the ACTIVE rotation of grainsmith's quaternion ``q``:
  atom position = c + R @ (a * (T + f))  (``atoms.fill.fill_grain``);
* the four <111> variants are expressed in the CRYSTAL frame; a lab-frame plane normal
  is ``n = +-R @ v_k``;
* strict CSL = disorientation within ``STRICT_DEG`` of the EXACT rotation (not the
  two-decimal ``CSL_TABLE`` angle); Brandon CSL uses ``CSL_BRANDON_FACTOR`` and the same
  EXACT rotation, with ONE selection rule shared with ``analysis/boundaries.py``
  (:func:`select_brandon_class`: smallest Sigma, then smallest deviation).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import cache
from math import gcd

import numpy as np

from grainsmith.constants import CSL_BRANDON_FACTOR, CSL_TABLE

STRICT_DEG: float = 1.0e-6
"""Disorientation tolerance (deg) for 'exactly Sigma' / 'identical orientation'.
Orientations here are products of 180-degree rotations and cubic symmetries, so the
true deviation is ~1e-13 deg; 1e-6 deg is ~7 orders above round-off and ~4 orders
below any physical tolerance."""

COHERENT_TOL_DEG: float = 1.0e-6
"""A twin contact is on {111} of a crystal if its plane normal deviates < this."""

VARIANTS = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]],
                    dtype=np.float64) / math.sqrt(3.0)
"""The four {111} plane-normal variants (crystal frame, unit vectors)."""

BASIS_FCC = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])


def cubic_rotations() -> np.ndarray:
    """The 24 proper rotations of the cube (signed permutation matrices, det=+1)."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, sg, strict=True)):
                m[r, c] = s
            if np.linalg.det(m) > 0:
                mats.append(m)
    out = np.array(mats)
    assert out.shape == (24, 3, 3)
    return out


CUBIC_O = cubic_rotations()


@dataclass(frozen=True)
class Fcc:
    """FCC lattice geometry derived from the cubic lattice parameter ``a`` (Angstrom)."""

    a: float

    @property
    def d111(self) -> float:
        """{111} interplanar spacing a/sqrt(3)."""
        return self.a / math.sqrt(3.0)

    @property
    def d_nn(self) -> float:
        """Nearest-neighbour distance a/sqrt(2)."""
        return self.a / math.sqrt(2.0)

    @property
    def atom_area_111(self) -> float:
        """Area per atom of a close-packed layer, sqrt(3)/2 d_nn^2."""
        return math.sqrt(3.0) / 2.0 * self.d_nn ** 2


def rot180(v: np.ndarray) -> np.ndarray:
    """Rotation by 180 degrees about the unit vector ``v`` (crystal frame)."""
    v = np.asarray(v, dtype=np.float64)
    return 2.0 * np.outer(v, v) - np.eye(3)


def rotation_angle(M: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) of rotation matrices, accurate near 0 (atan2 of
    skew-part norm over trace; ``arccos`` loses ~1e-6 deg near the identity)."""
    s = 0.5 * np.sqrt((M[..., 2, 1] - M[..., 1, 2]) ** 2
                      + (M[..., 0, 2] - M[..., 2, 0]) ** 2
                      + (M[..., 1, 0] - M[..., 0, 1]) ** 2)
    c = 0.5 * (np.trace(M, axis1=-2, axis2=-1) - 1.0)
    return np.arctan2(s, c)


def rotation_angle_deg(M: np.ndarray) -> np.ndarray:
    return np.rad2deg(rotation_angle(M))


# --------------------------------------------------------------------------
# FCC lattice vectors
# --------------------------------------------------------------------------
def nearest_fcc(u: np.ndarray) -> np.ndarray:
    """Nearest vector of D3 = {integer triples with even sum} (units a/2) to ``u``
    (Conway & Sloane: round all coordinates; if the sum is odd, re-round the
    coordinate with the largest rounding error the other way)."""
    u = np.asarray(u, dtype=np.float64)
    f = np.round(u)
    odd = (f.sum(-1) % 2) != 0
    err = u - f
    k = np.abs(err).argmax(-1)
    idx = np.indices(k.shape)
    g = f.copy()
    sel = tuple(list(idx) + [k])
    step = np.where(err[sel] >= 0, 1.0, -1.0)
    g[sel] = np.where(odd, f[sel] + step, f[sel])
    return g


def is_fcc_vector(t_over_a: np.ndarray, tol: float = 1e-6) -> bool:
    """``t`` (crystal frame, units of a) is an FCC lattice vector (2t integer, even sum)."""
    t2 = 2.0 * np.asarray(t_over_a, dtype=np.float64)
    r = np.round(t2)
    return bool(np.all(np.abs(t2 - r) < tol) and int(round(float(r.sum()))) % 2 == 0)


def offset_in_lattice(R: np.ndarray, d: np.ndarray, a: float, tol: float = 1e-6) -> bool:
    """Lab-frame vector ``d`` is a lattice vector of the crystal with orientation ``R``."""
    return is_fcc_vector(np.asarray(R).T @ np.asarray(d, dtype=np.float64) / a, tol)


def misfit_vector_lab(R: np.ndarray, s: np.ndarray, a: float) -> np.ndarray:
    """Self-join misfit of translation ``s`` (lab frame) for a crystal of orientation R:
    ``eps = s - (nearest lattice vector)``, |eps| <= a/2.  Independent of the origin c."""
    u = (np.asarray(R).T @ np.asarray(s, dtype=np.float64)) / (a / 2.0)
    e = (u - nearest_fcc(u)) * (a / 2.0)
    return np.asarray(R) @ e


# --------------------------------------------------------------------------
# exact CSL rotations and pair classification
# --------------------------------------------------------------------------
@cache
def sigma_int(key: str) -> int:
    return int("".join(ch for ch in key if ch.isdigit()))


def _reduce_odd(n: int) -> int:
    while n % 2 == 0:
        n //= 2
    return n


@cache
def exact_csl_angle(key: str) -> float:
    """Exact CSL angle (deg) of ``CSL_TABLE[key]``.

    The table angle is rounded to 0.01 deg (e.g. Sigma9: 38.94 vs the exact
    arccos(7/9) = 38.9424 deg), which is 4 orders of magnitude coarser than the
    strict tolerance.  The exact rotation about [hkl] has quaternion proportional to
    (M, N h, N k, N l) with Sigma = (M^2 + N^2 (h^2+k^2+l^2)) / 2^j; the (M, N) giving
    the key's Sigma whose angle is nearest the table value is used (asserted within
    0.02 deg).  Angles come from atan2, not arccos.
    """
    ang, hkl = CSL_TABLE[key]
    sig = sigma_int(key)
    h2 = sum(x * x for x in hkl)
    best = None
    for M in range(1, 60):
        for N in range(1, 60):
            if gcd(M, N) != 1 or _reduce_odd(M * M + N * N * h2) != sig:
                continue
            th = 2.0 * math.degrees(math.atan2(N * math.sqrt(h2), M))
            if best is None or abs(th - ang) < abs(best - ang):
                best = th
    if best is None or abs(best - ang) >= 0.02:
        raise ValueError(f"no exact CSL angle near the table value for {key}")
    return best


def csl_matrix(key: str, exact: bool = True) -> np.ndarray:
    """CSL rotation matrix (crystal frame) of ``CSL_TABLE[key]`` (exact or table angle)."""
    ang, hkl = CSL_TABLE[key]
    th = math.radians(exact_csl_angle(key) if exact else ang)
    ax = np.asarray(hkl, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


@cache
def brandon_tol_deg(key: str) -> float:
    """Brandon tolerance ``CSL_BRANDON_FACTOR * Sigma**-0.5`` (deg) of ``CSL_TABLE[key]``."""
    return CSL_BRANDON_FACTOR / math.sqrt(sigma_int(key))


@cache
def class_disorientation_deg(key: str) -> float:
    """Disorientation angle (deg) of the EXACT rotation of ``CSL_TABLE[key]``: the smallest
    rotation angle in its cubic double coset (24 candidates, atan2 form).

    The disorientation angle is 1-Lipschitz in the misorientation-class metric
    (``|omega(a) - omega(b)| <= d_class(a, b)``), hence ``|omega(m) - class_disorientation_deg(key)|``
    is a valid LOWER BOUND of the deviation of ``m`` from the class ``key``: a pair whose
    disorientation angle is farther than the Brandon tolerance from this value cannot match.
    (It equals the exact CSL angle for every table entry, which are all inside the
    fundamental zone; computed rather than assumed.)"""
    return float(rotation_angle_deg(csl_matrix(key) @ CUBIC_O).min())


FAMILY = ("3", "9", "27a", "27b")
"""The Sigma3^n family: keys of CSL_TABLE reported as f3, f9, f27a, f27b."""

_QP3 = CUBIC_O @ csl_matrix("3").T            # (24,3,3)  O_j Q3^T
_QP9 = CUBIC_O @ csl_matrix("9").T


def pair_flags(Ra: np.ndarray, Rb: np.ndarray):
    """(strict Sigma3, strict Sigma9, identity) for orientation pairs ``(N,3,3)``.

    ``Delta = Ra^T Rb``; the 24x24 cubic-symmetry minimum is found by trace
    screening (max trace = min angle) and the angle of the best pair is then evaluated
    exactly with atan2.
    """
    Ra = np.asarray(Ra)
    Rb = np.asarray(Rb)
    D = np.swapaxes(Ra, -1, -2) @ Rb
    T = CUBIC_O[None] @ D[:, None]                    # (N,24,3,3)
    n = len(D)
    rows = np.arange(n)
    tr_id = np.trace(T, axis1=-2, axis2=-1)
    ident = rotation_angle_deg(T[rows, tr_id.argmax(1)]) < STRICT_DEG
    out = []
    for QP in (_QP3, _QP9):
        tr = np.einsum("niab,jba->nij", T, QP).reshape(n, -1)
        b = tr.argmax(1)
        M = T[rows, b // 24] @ QP[b % 24]
        out.append(rotation_angle_deg(M) <= STRICT_DEG)
    return out[0], out[1], ident


def plane_dev_from_111_deg(R: np.ndarray, n_lab: np.ndarray) -> np.ndarray:
    """Angle (deg) between lab plane normal(s) and the nearest {111} of a crystal of
    orientation(s) ``R`` (atan2 form, accurate at 1e-6 deg)."""
    u = np.einsum("...ji,...j->...i", R, n_lab)             # R^T n
    cr = np.cross(u[..., None, :], VARIANTS)
    sn = np.linalg.norm(cr, axis=-1)
    cs = np.abs(np.einsum("...i,ki->...k", u, VARIANTS))
    return np.rad2deg(np.arctan2(sn, cs)).min(axis=-1)


# --------------------------------------------------------------------------
# quaternion-based Sigma classifier (Brandon and strict), full CSL_TABLE
# --------------------------------------------------------------------------
def _qmul(p, q):
    pw, pv = p[..., :1], p[..., 1:]
    qw, qv = q[..., :1], q[..., 1:]
    return np.concatenate([pw * qw - np.sum(pv * qv, -1, keepdims=True),
                           pw * qv + qw * pv + np.cross(pv, qv)], -1)


def _qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _canon(q):
    q = np.asarray(q, dtype=np.float64).copy()
    idx = (np.abs(q) > 1e-9).argmax(-1)
    first = np.take_along_axis(q, idx[..., None], -1)[..., 0]
    return q * np.where(first < 0, -1.0, 1.0)[..., None]


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """(...,3,3) rotation matrices -> scalar-first unit quaternions (Shepperd)."""
    from scipy.spatial.transform import Rotation
    R = np.asarray(R, dtype=np.float64)
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()      # x, y, z, w
    q = np.concatenate([q[:, 3:], q[:, :3]], axis=1)
    return q.reshape(R.shape[:-2] + (4,))


def _csl_quat(key: str, exact: bool) -> np.ndarray:
    ang, hkl = CSL_TABLE[key]
    th = math.radians(exact_csl_angle(key) if exact else ang)
    ax = np.asarray(hkl, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    return np.concatenate([[math.cos(th / 2)], math.sin(th / 2) * ax])


KEYS = list(CSL_TABLE)
SIG = np.array([sigma_int(k) for k in KEYS])


def select_brandon_class(dev_deg, keys=None) -> np.ndarray:
    """THE Brandon selection rule, shared by every consumer of the CSL table.

    ``dev_deg`` (N, K): angular deviation (deg) of N misorientations from the K classes
    ``keys`` (default :data:`KEYS`), measured against the EXACT CSL rotations (``inf``/NaN =
    class not evaluated).  A class qualifies if its deviation is <= its Brandon tolerance
    ``CSL_BRANDON_FACTOR * Sigma**-0.5``.  Returns, per row, the index into ``keys`` of

    1. the qualifying class with the SMALLEST Sigma integer (``sigma_int``), and
    2. among classes of equal Sigma (a/b variants) the one with the SMALLEST deviation
       (exact ties: the first in ``keys`` order),

    or -1 if none qualifies.  Of the 21 table classes exactly 8 Brandon balls overlap (all
    coaxial) and no exact CSL rotation lies inside another class's ball, so rule 1 never
    relabels an exact CSL; no two classes of equal Sigma overlap at all, so rule 2 is a
    defensive tie-break (see tests/test_review3_wp3_csl.py).

    Used by ``Classifier.classify(exact=False)`` (twin reports / junction statistics) and
    by ``analysis.boundaries._csl_match`` (boundaries.csv): one implementation, so the two
    labellings cannot drift."""
    keys = KEYS if keys is None else list(keys)
    dev = np.atleast_2d(np.asarray(dev_deg, dtype=np.float64))
    if dev.shape[1] != len(keys):
        raise ValueError(f"select_brandon_class: {dev.shape[1]} deviation columns for "
                         f"{len(keys)} classes")
    sigma = np.array([sigma_int(k) for k in keys], dtype=np.float64)
    tol = np.array([brandon_tol_deg(k) for k in keys])
    ok = dev <= tol                                   # NaN -> False
    s_min = np.where(ok, sigma, np.inf).min(axis=1)
    cand = ok & (sigma == s_min[:, None])
    pick = np.where(cand, dev, np.inf).argmin(axis=1)
    return np.where(np.isfinite(s_min), pick, -1).astype(int)


class Classifier:
    """Brandon (tolerance ``CSL_BRANDON_FACTOR/sqrt(Sigma)`` about the EXACT rotation,
    smallest-Sigma rule of :func:`select_brandon_class`) and strict (<= ``STRICT_DEG`` from
    the exact rotation) classification of orientation pairs via quaternion products.

    ``dev(m, Q) = min_ij angle(S_i m S_j, Q)`` equals the angle between ``m`` and the
    closest of the 576 symmetry images of ``Q`` (rotation invariance of the angle).
    """

    def __init__(self) -> None:
        self.G = matrix_to_quat(CUBIC_O)
        self.E = {(k, ex): self._equiv(_csl_quat(k, ex))
                  for ex in (False, True) for k in KEYS}

    def _equiv(self, Q: np.ndarray) -> np.ndarray:
        Gi = _qconj(self.G)
        left = _qmul(Gi[:, None], Q[None, None])
        full = _qmul(left, Gi[None]).reshape(-1, 4)
        return np.unique(np.round(_canon(full), 12), axis=0)

    @staticmethod
    def misorientation(Ra, Rb):
        return _qmul(_qconj(matrix_to_quat(Ra)), matrix_to_quat(Rb))

    @staticmethod
    def _min_angle_deg(m, E):
        kb = np.abs(m @ E.T).argmax(1)
        p = _qmul(m, _qconj(E[kb]))
        return 2.0 * np.degrees(np.arctan2(np.linalg.norm(p[:, 1:], axis=1),
                                           np.abs(p[:, 0])))

    def dev_deg(self, m, key, exact):
        return self._min_angle_deg(m, self.E[(key, exact)])

    def dis_deg(self, m):
        return self._min_angle_deg(m, self.G)

    def classify(self, Ra, Rb, keys=None, exact=False):
        """-> (code, dis_deg).  code = index into KEYS of the matched class among ``keys``,
        -1 none, -2 identity (disorientation < STRICT_DEG).

        ``exact=True`` (strict CSL): deviation from the EXACT rotation <= STRICT_DEG; the
        classes never overlap at this tolerance, the match is the minimum dev/tolerance.

        ``exact=False`` (Brandon CSL): deviation Delta-theta from the EXACT rotation
        <= ``CSL_BRANDON_FACTOR * Sigma**-0.5``; among the matching classes the smallest
        Sigma wins and, among equal Sigma (a/b variants), the smallest deviation --
        :func:`select_brandon_class`, the same rule ``analysis.boundaries`` applies to
        ``boundaries.csv``'s ``csl_sigma``."""
        keys = KEYS if keys is None else list(keys)
        m = self.misorientation(Ra, Rb)
        dis = self.dis_deg(m)
        if exact:
            ratio = np.empty((len(m), len(keys)))
            for j, k in enumerate(keys):
                d = self.dev_deg(m, k, exact)
                ratio[:, j] = d / STRICT_DEG
            best = ratio.argmin(1)
            code = np.where(ratio.min(1) <= 1.0,
                            np.array([KEYS.index(k) for k in keys])[best], -1)
        else:
            dev = np.empty((len(m), len(keys)))
            for j, k in enumerate(keys):
                dev[:, j] = self.dev_deg(m, k, True)
            pick = select_brandon_class(dev, keys)
            code = np.where(pick >= 0,
                            np.array([KEYS.index(k) for k in keys])[np.maximum(pick, 0)], -1)
        code = np.where(dis < STRICT_DEG, -2, code)
        return code.astype(int), dis


_CLS: Classifier | None = None


def classifier() -> Classifier:
    global _CLS
    if _CLS is None:
        _CLS = Classifier()
    return _CLS


def sigma_of_code(code) -> np.ndarray:
    """Sigma integer of classifier codes (identity -> 1, no CSL -> 0)."""
    code = np.asarray(code)
    out = np.where(code >= 0, SIG[np.clip(code, 0, len(SIG) - 1)], 0)
    return np.where(code == -2, 1, out)


def product_rule_ok(s) -> bool:
    """CSL product rule at a triple junction with Sigma values (a, b, c):
    a*b = m^2 c for an integer m (tested for all three role assignments)."""
    a, b, c = s

    def sq(x, y, z):
        if (x * y) % z:
            return False
        r = (x * y) // z
        q = int(round(math.sqrt(r)))
        return q * q == r
    return sq(a, b, c) and sq(a, c, b) and sq(b, c, a)


def sigma_exact_label(code_strict: int) -> str:
    """'3', '9', '27a', ... label of a strict classifier code ('' if none/identity)."""
    return KEYS[code_strict] if code_strict >= 0 else ""
