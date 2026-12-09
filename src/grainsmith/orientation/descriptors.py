"""Crystallographic descriptors: Bunge Euler, Miller rationalization (§6.10).

Miller rationalization algorithm (index-space / isotropic metric):
    Normalize so max|component| = 1.
    Scan denominators 1..max_index.
    Score by angular deviation from exact.
    Tie-break by smallest ‖candidate‖∞.
    Reduce by gcd. Report deviation (never present as exact).

Lattice metric
--------------
The cell matrix ``A`` has the lattice vectors as COLUMNS (``X_cart = A @ frac``,
crystal/cell.py).  The Cartesian direction of an index triple is therefore
``A @ [uvw]`` for a direction and ``A^{-T} @ (hkl)`` for a plane normal
(``G`` and ``G* = G^{-1}`` metrics).  Index-space Euclidean angles equal the
physical angles only when ``AᵀA ∝ I`` (cubic); for every other lattice
``rationalize`` is given the index→Cartesian map and scores/reports the
CARTESIAN angle.  When the metric is isotropic the original index-space code
path runs unchanged (bit-identical deviation floats, golden-pinned CSVs).

Candidates for a non-isotropic metric
-------------------------------------
The physically nearest lattice vector is not in general the componentwise
round of ``v·d`` (misses of 1.5–4° for HCP / monoclinic / triclinic cells and
~10° for c/a = 10 were measured), so the non-isotropic branch does not reuse
the round scan:

* ``max_index <= 12``: EXHAUSTIVE scan of every primitive integer triple in
  ``[-max_index, max_index]^3`` with ± identified (the angle uses |cos|: an
  axis) — 6337 candidates for ``max_index = 12``.  The integer array is cached
  per ``max_index`` and the unit Cartesian candidate matrix per
  (metric, ``max_index``) in a bounded LRU, so a query is one matrix–vector
  product.
* ``max_index > 12``: for each denominator d the floor/ceil corners of
  ``v·d`` (one component of the L∞-normalised v is exactly ±1, so at most 4
  distinct corners per d) plus the old round candidate.

Selection rule (both): minimum physical angle; candidates within
``MILLER_TIE_DEG`` of the minimum are tied and the smallest ‖cand‖∞ wins; the
final order among equal ‖cand‖∞ is the array order — exhaustive scan: sorted by
(‖·‖∞, u, v, w) of the sign-canonical triple (so the lexicographically
smallest), corner scan: by denominator, then corner pattern.  The returned
triple carries the sign of the input direction (positive Cartesian dot).  The
deviation is ``atan2(|a×b|, |a·b|)`` (exact lattice vectors give 0 to rounding;
``arccos`` leaves ~1.5e-6° of noise there).
"""
from __future__ import annotations

import functools
import itertools
import math

import numpy as np

from grainsmith.constants import ZERO_VECTOR_TOL
from grainsmith.orientation.quaternion import quat_to_bunge, quat_to_matrix


# Relative tolerance below which AᵀA is taken as a multiple of the identity.
# Cubic cells built from lattice parameters carry cos(90°) ≈ 6e-17 noise, i.e.
# ~1e-16 relative metric error; 1e-10 keeps the induced angle error (~6e-9°)
# below the 1e-8° tie-break scale of the scan, so such cells are rationalized
# by the original (bit-identical) index-space path.
ISOTROPIC_METRIC_RTOL = 1e-10

# Smallest singular value / largest singular value below which an index→
# Cartesian map is a degenerate (flat) cell.  Real cells have condition numbers
# of 1–1e3; 1e-12 leaves rounding noise of an exactly singular matrix (~1e-16)
# four orders below the threshold.
SINGULAR_METRIC_RTOL = 1e-12

MILLER_TIE_DEG = 1e-8
"""Angle window (deg) inside which two Miller candidates are tied and the one
with the smaller ‖cand‖∞ wins.  Same value as the original index-space scan."""

EXHAUSTIVE_MAX_INDEX = 12
"""Largest ``max_index`` for which the non-isotropic branch scans every
primitive triple (6337 axes at 12); beyond it the floor/ceil corners are used."""

_METRIC_CACHE_SIZE = 32
"""LRU bound of the per-metric caches (one entry ≈ 150 kB at max_index 12)."""

_COS_SHORTLIST_MARGIN = 1e-9
"""Extra cosine margin (on top of the tie window) of the |U·v| shortlist whose
angles are then evaluated by atan2.  cos θ cannot resolve angles below ~1e-6°,
so the dot product only SHORTLISTS; the winner is picked on atan2 angles.  The
margin covers rounding (~1e-15) with six orders to spare."""


def _check_metric(metric) -> np.ndarray:
    """Return *metric* as a finite, non-singular (3, 3) float64 array or raise
    ``ValueError`` (a degenerate cell has no Miller indices)."""
    M = np.asarray(metric, dtype=np.float64)
    if M.shape != (3, 3):
        raise ValueError(f"metric must be a (3, 3) matrix, got shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError("metric must be finite (got NaN/inf entries)")
    s = np.linalg.svd(M, compute_uv=False)
    if not (s[0] > 0.0 and s[-1] > SINGULAR_METRIC_RTOL * s[0]):
        raise ValueError(
            "metric is singular (degenerate cell): smallest/largest singular "
            f"value = {s[-1] / s[0] if s[0] > 0 else 0.0:.3g}; Miller indices "
            "are undefined")
    return M


def _metric_is_isotropic(M: np.ndarray) -> bool:
    """True when MᵀM is a multiple of the identity (index space is Euclidean
    up to scale, so index-space and Cartesian angles coincide).

    The test is scale-free (M is normalised by its largest entry first) and a
    non-finite or singular M raises ``ValueError`` — the all-zero matrix used
    to pass as "isotropic"."""
    M = _check_metric(M)
    M = M / float(np.max(np.abs(M)))
    G = M.T @ M
    g = float(np.trace(G)) / 3.0
    return bool(np.max(np.abs(G - g * np.eye(3))) <= ISOTROPIC_METRIC_RTOL * g)


@functools.lru_cache(maxsize=_METRIC_CACHE_SIZE)
def _is_isotropic_cached(m_bytes: bytes) -> bool:
    """:func:`_metric_is_isotropic` memoised on the metric's bytes (the same A
    is queried for every grain / boundary of a run); raises are not cached."""
    return _metric_is_isotropic(np.frombuffer(m_bytes, dtype=np.float64).reshape(3, 3))


@functools.lru_cache(maxsize=EXHAUSTIVE_MAX_INDEX)
def _primitive_axes(max_index: int) -> np.ndarray:
    """All primitive integer triples in ``[-max_index, max_index]^3``, ±
    identified (first non-zero component positive): (K, 3) int64, K = 6337 for
    ``max_index = 12``.  Sorted by (‖·‖∞, u, v, w) — the deterministic final
    order of the selection rule.  Read-only; cached per ``max_index``."""
    r = np.arange(-max_index, max_index + 1)
    X, Y, Z = np.meshgrid(r, r, r, indexing="ij")
    T = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    first = np.where(T[:, 0] != 0, T[:, 0], np.where(T[:, 1] != 0, T[:, 1], T[:, 2]))
    T = T[(first > 0) & (np.gcd.reduce(np.abs(T), axis=1) == 1)]
    order = np.lexsort((T[:, 2], T[:, 1], T[:, 0], np.max(np.abs(T), axis=1)))
    out = np.ascontiguousarray(T[order])
    out.flags.writeable = False
    return out


@functools.lru_cache(maxsize=_METRIC_CACHE_SIZE)
def _unit_candidates(m_bytes: bytes, max_index: int) -> np.ndarray:
    """Unit Cartesian vectors ``normalize(cand @ Mᵀ)`` of every
    :func:`_primitive_axes` triple for the metric given as ``M.tobytes()``
    (C-order float64).  Bounded LRU keyed by (metric, max_index); read-only."""
    M = np.frombuffer(m_bytes, dtype=np.float64).reshape(3, 3)
    C = _primitive_axes(max_index).astype(np.float64) @ M.T
    U = C / np.linalg.norm(C, axis=1, keepdims=True)
    U.flags.writeable = False
    return U


def _corner_candidates(v: np.ndarray, max_index: int) -> np.ndarray:
    """Floor/ceil corners of ``v·d`` for d = 1..max_index, plus ``round(v·d)``
    (always one of the corners; kept explicit).  *v* is L∞-normalised, so one
    component of ``v·d`` is exactly ±d (floor = ceil): ≤ 4 distinct corners per
    d.  (D·9, 3) int64, all-zero rows dropped; order: d, then corner pattern."""
    d = np.arange(1, max_index + 1, dtype=np.float64)
    x = v[None, :] * d[:, None]                                       # (D, 3)
    pick_hi = np.array(list(itertools.product((False, True), repeat=3)))   # (8, 3)
    corners = np.where(pick_hi[None, :, :], np.ceil(x)[:, None, :],
                       np.floor(x)[:, None, :])                       # (D, 8, 3)
    cand = np.concatenate([corners, np.round(x)[:, None, :]], axis=1)  # (D, 9, 3)
    cand = cand.reshape(-1, 3).astype(np.int64)
    return cand[np.any(cand != 0, axis=1)]


def _select_physical(
    cand_i: np.ndarray,
    U: np.ndarray,
    v_unit: np.ndarray,
) -> tuple[list[int], float]:
    """Pick the candidate nearest to the unit Cartesian *v_unit* (module
    docstring: selection rule).  *U* are the unit Cartesian vectors of the
    integer rows *cand_i*."""
    dots = U @ v_unit
    adots = np.abs(dots)
    margin = math.radians(MILLER_TIE_DEG) + _COS_SHORTLIST_MARGIN
    short = np.flatnonzero(adots >= adots.max() - margin)      # ascending = array order
    u = U[short]
    cx = u[:, 1] * v_unit[2] - u[:, 2] * v_unit[1]
    cy = u[:, 2] * v_unit[0] - u[:, 0] * v_unit[2]
    cz = u[:, 0] * v_unit[1] - u[:, 1] * v_unit[0]
    ang = np.degrees(np.arctan2(np.sqrt(cx * cx + cy * cy + cz * cz), adots[short]))
    tied = np.flatnonzero(ang <= ang.min() + MILLER_TIE_DEG)   # inside the tie window
    maxabs = np.max(np.abs(cand_i[short[tied]]), axis=1)
    p = int(tied[maxabs == maxabs.min()][0])    # smallest ‖·‖∞, then array order
    k = int(short[p])
    sign = -1 if dots[k] < 0.0 else 1                          # follow the input direction
    return (sign * cand_i[k]).tolist(), float(ang[p])


def _rationalize_physical(
    v: np.ndarray,
    max_index: int,
    M: np.ndarray,
) -> tuple[list[int], float]:
    """Non-isotropic branch of :func:`rationalize`: *v* is the L∞-normalised
    index-space vector, *M* the validated index→Cartesian map."""
    if max_index < 1:
        raise ValueError(f"max_index must be >= 1, got {max_index}")
    v_cart = M @ v
    v_unit = v_cart / float(np.linalg.norm(v_cart))
    if max_index <= EXHAUSTIVE_MAX_INDEX:
        cand_i = _primitive_axes(max_index)
        U = _unit_candidates(M.tobytes(), max_index)
    else:
        cand_i = _corner_candidates(v, max_index)
        C = cand_i.astype(np.float64) @ M.T
        U = C / np.linalg.norm(C, axis=1, keepdims=True)
    best_ints, best_dev = _select_physical(cand_i, U, v_unit)
    # gcd reduction: a no-op for the primitive exhaustive set, needed for the
    # corner scan (d·primitive); kept for both.
    g = math.gcd(*[abs(x) for x in best_ints if x != 0])
    if g > 1:
        best_ints = [x // g for x in best_ints]
    return best_ints, best_dev


def rationalize(
    v: np.ndarray,
    max_index: int = 12,
    metric: np.ndarray | None = None,
) -> tuple[list[int], float]:
    """
    Rationalize a real-valued direction into integer Miller indices.

    Parameters
    ----------
    v : (3,) float
        Direction vector in INDEX space (need not be unit).
    max_index : int
        Maximum absolute integer index to scan.
    metric : (3, 3) float, optional
        Index→Cartesian map ``M`` (``cart = M @ index``): ``A`` for a
        direction [uvw], ``A^{-T}`` for a plane normal (hkl).  When given and
        ``MᵀM`` is not isotropic, candidates are scored — and the deviation
        is reported — by the angle between the CARTESIAN vectors ``M @ cand``
        and ``M @ v`` (the physical angle) over an exhaustive set of primitive
        triples (``max_index <= 12``) or the floor/ceil corners of ``v·d``
        (module docstring: "Candidates for a non-isotropic metric").  ``None``
        (default) or an isotropic metric (cubic): original index-space round
        scan, unchanged (bit-identical).

    Returns
    -------
    (ints, deviation_deg)
        ints : [h, k, l] integer Miller indices (reduced by gcd).
        deviation_deg : angular deviation of the rationalized direction from v
        (the physical Cartesian angle for a non-isotropic ``metric``).

    Raises
    ------
    ValueError
        *metric* is not a finite, non-singular (3, 3) matrix (a degenerate
        cell has no Miller indices); or, for a non-isotropic *metric*, *v* is
        not finite or ``max_index < 1``.
    """
    M = None
    if metric is not None:
        M = np.asarray(metric, dtype=np.float64)
        if M.shape != (3, 3):
            raise ValueError(f"metric must be a (3, 3) matrix, got shape {M.shape}")
        # Validates (finite, non-singular: ValueError) once per distinct metric.
        if _is_isotropic_cached(M.tobytes()):
            M = None                    # cubic: original index-space scan below
    v = np.asarray(v, dtype=np.float64)
    m = float(np.max(np.abs(v)))
    if M is not None and not math.isfinite(m):
        raise ValueError("direction must be finite (got NaN/inf entries)")
    if m < 1e-15:
        return [0, 0, 0], 0.0
    v = v / m
    if M is not None:
        # Non-cubic lattice: physical (Cartesian) angle over a candidate set
        # that contains the physically nearest lattice vector.
        return _rationalize_physical(v, max_index, M)
    # Unit-L2 copy for angle computation; L∞-normalised v drives the scan so
    # that denom == max_index reaches the high-index corner exactly.
    v_unit = v / float(np.linalg.norm(v))

    # Vectorise the denominator scan: build all max_index candidates at
    # once instead of looping with ~6 numpy dispatches per denominator.  The
    # reductions are chosen to be BIT-IDENTICAL to the old per-row scalar ones
    # (verified): np.linalg.norm(...,axis=1) == per-row norm, and
    # (cand·v_unit).sum(axis=1) == per-row np.dot — so the deviation float that
    # lands in the golden-pinned CSVs is unchanged.  The tie-break stays a cheap
    # scalar loop over the ≤max_index candidates to preserve exact selection.
    # (In this index-space scan maxabs is non-decreasing in d, so the tie-break
    # branch cannot fire; it is live in the non-isotropic scan above.)
    denoms = np.arange(1, max_index + 1, dtype=np.float64)          # (D,)
    cand_i = np.round(v[None, :] * denoms[:, None]).astype(int)     # (D, 3)
    cand_f = cand_i.astype(np.float64)                             # (D, 3)
    cand_norm = np.linalg.norm(cand_f, axis=1)                     # (D,)
    valid = (~np.all(cand_i == 0, axis=1)) & (cand_norm >= ZERO_VECTOR_TOL)
    dots = np.abs((cand_f * v_unit[None, :]).sum(axis=1))           # (D,)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dots / cand_norm, 0.0, 1.0)
    dev = np.degrees(np.arccos(cos))                              # (D,) nan if invalid
    maxabs = np.max(np.abs(cand_i), axis=1)                        # (D,)

    best_ints: list[int] = [1, 0, 0]
    best_dev = np.inf
    best_maxabs = 1
    for d in range(max_index):
        if not valid[d]:
            continue
        dv = float(dev[d])
        if (dv < best_dev or
                (abs(dv - best_dev) < 1e-8 and int(maxabs[d]) < best_maxabs)):
            best_dev = dv
            best_ints = cand_i[d].tolist()
            best_maxabs = int(maxabs[d])

    # Reduce by gcd
    g = math.gcd(*[abs(x) for x in best_ints if x != 0])
    if g > 1:
        best_ints = [x // g for x in best_ints]

    return best_ints, best_dev


def plane_miller(n_cart: np.ndarray, A: np.ndarray, max_index: int = 12) -> tuple[list[int], float]:
    """
    Convert Cartesian boundary-plane normal to Miller (hkl).

    m ∝ A^T @ n_cart  (reciprocal space), then rationalize.  The deviation is
    the physical angle between the plane normals: Cartesian normal of (hkl)
    is ∝ A^{-T} @ hkl (identical to the index-space angle for cubic).
    """
    m = A.T @ n_cart
    return rationalize(m, max_index, metric=np.linalg.inv(A).T)


def direction_miller(d_cart: np.ndarray, A: np.ndarray, max_index: int = 12) -> tuple[list[int], float]:
    """
    Convert Cartesian direction to Miller [uvw].

    u ∝ A^{-1} @ d_cart, then rationalize.  The deviation is the physical
    angle between the directions: Cartesian direction of [uvw] is ∝ A @ uvw
    (identical to the index-space angle for cubic).
    """
    Ainv = np.linalg.inv(A)
    u = Ainv @ d_cart
    return rationalize(u, max_index, metric=A)


def grain_descriptors(q: np.ndarray, A: np.ndarray, max_index: int = 12) -> dict:
    """
    Compute per-grain crystallographic descriptors (§6.10, grains.csv columns).

    Returns dict with:
        q_w, q_x, q_y, q_z, euler_phi1_deg, euler_Phi_deg, euler_phi2_deg,
        axis_x, axis_y, axis_z, angle_deg,
        z_plane_hkl (str), z_plane_dev_deg,
        x_dir_uvw (str), x_dir_dev_deg
    """
    from grainsmith.orientation.quaternion import quat_to_axis_angle
    R = quat_to_matrix(q)
    phi1, Phi, phi2 = quat_to_bunge(q)
    ax, ang = quat_to_axis_angle(q)

    # Crystal plane facing lab +z: lab z in crystal frame = R.T @ [0,0,1] = R[2, :]
    z_lab = np.array([0.0, 0.0, 1.0])
    n_cryst = R.T @ z_lab          # plane normal in crystal Cartesian
    hkl, z_dev = plane_miller(n_cryst, A, max_index)

    # Crystal direction along lab +x
    x_lab = np.array([1.0, 0.0, 0.0])
    d_cryst = R.T @ x_lab
    uvw, x_dev = direction_miller(d_cryst, A, max_index)

    return {
        "q_w": float(q[0]), "q_x": float(q[1]), "q_y": float(q[2]), "q_z": float(q[3]),
        "euler_phi1_deg": phi1, "euler_Phi_deg": Phi, "euler_phi2_deg": phi2,
        "axis_x": float(ax[0]), "axis_y": float(ax[1]), "axis_z": float(ax[2]),
        "angle_deg": float(ang),
        "z_plane_hkl": "(" + " ".join(str(v) for v in hkl) + ")",
        "z_plane_dev_deg": z_dev,
        "x_dir_uvw": "[" + " ".join(str(v) for v in uvw) + "]",
        "x_dir_dev_deg": x_dev,
    }
