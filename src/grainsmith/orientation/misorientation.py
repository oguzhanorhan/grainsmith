"""Misorientation and disorientation calculations (§6.10).

Convention:
    Δq_ij = q_i^{-1} ⊗ q_j  (crystal frame of grain i).
    Disorientation = symmetry-reduced minimum angle.

Canonical disorientation axis
-----------------------------
The minimum angle of the two-sided orbit {S_a ⊗ m^{±1} ⊗ S_b} is attained by
SEVERAL symmetry-equivalent candidates (their axes are the orbit of the
physical axis under the point group and the grain-exchange inversion
n → −n; 48 axes for a generic cubic boundary).  Which one an ``argmin``
returns is decided by last-bit rounding noise, so the same boundary could be
reported as [-4 -12 -1] on one platform and [-4 12 1] on another.  The axis
is therefore canonicalised: among all candidates whose |w| is within
``AXIS_CANON_TOL`` of the maximum, take the LEXICOGRAPHICALLY MAXIMAL axis
(x, then y, then z of the unit axis in the crystal Cartesian frame, each
compared to within ``AXIS_CANON_TOL``).  For the cubic point group this is
exactly the standard stereographic triangle, u ≥ v ≥ w ≥ 0 (the orbit
contains every signed permutation, and the lexicographic maximum of a signed
permutation orbit is the descending list of absolute values).  For any other
point group it is a deterministic, documented representative of the same
orbit.  The candidate set is closed under grain exchange, so the result is
also invariant under swapping the grains and under applying any symmetry
operator to either grain.  The ANGLE is unaffected (it is still the minimum).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grainsmith.constants import AXIS_CANON_TOL
from grainsmith.orientation.quaternion import (
    NEAR_IDENTITY_W,
    UNIT_NORM_TOL,
    quat_inv,
    quat_mul,
    quat_mul_batch,
    quat_to_axis_angle,
)


def disorientation_angles(
    q_i: np.ndarray,
    q_j: np.ndarray,
    sym_quats: np.ndarray,
) -> np.ndarray:
    """Symmetry-reduced misorientation ANGLES for M grain pairs at once.

    Parameters
    ----------
    q_i, q_j : (M, 4) float64
        Scalar-first unit quaternions of the pair members.
    sym_quats : (Nsym, 4) float64
        Proper-rotation symmetry quaternions of the point group.

    Returns
    -------
    (M,) float64 disorientation angles in degrees.

    The rotation ANGLE is conjugation-invariant, so the two-sided orbit
    S_a ⊗ m ⊗ S_b collapses to the one-sided orbit {m ⊗ S} for angle
    purposes (S_a m S_b is conjugate to m S_b S_a; see
    analysis/boundaries.py), and the grain-exchange branch m⁻¹ shares the
    angle of m.  Hence Nsym candidates per pair instead of 2·Nsym² — this
    matters because this is the annealing inner loop, where only angles
    enter the MDF histogram.  Axes are NOT defined by this reduction; use
    :func:`disorientation` when the axis is needed.

    Angles below 1e-3 rad use the well-conditioned ``2·atan2(‖v‖, |w|)``
    (``2·arccos(|w|)`` is rounding noise of up to ~3.4e-6° there, e.g. for
    two orientations related by a symmetry operation); all other angles are
    the original arccos expression, bit-identical to earlier releases.

    The result is scale-invariant in the inputs: a relative rotation ``m``
    whose norm differs from 1 by more than ``UNIT_NORM_TOL`` (unnormalised
    q_i / q_j) is rescaled to unit length first — ``clip(|w|, 0, 1)`` below is
    a rounding guard only.  Unit inputs are untouched (bit-identical).
    """
    q_i = np.asarray(q_i, dtype=np.float64).reshape(-1, 4)
    q_j = np.asarray(q_j, dtype=np.float64).reshape(-1, 4)
    sym = np.asarray(sym_quats, dtype=np.float64)
    # m = q_i^{-1} ⊗ q_j, vectorized (conjugate of unit quats = inverse)
    inv_i = q_i * np.array([1.0, -1.0, -1.0, -1.0])
    m = quat_mul_batch(inv_i, q_j)                          # (M, 4)
    nm = np.linalg.norm(m, axis=1)
    off = (np.abs(nm - 1.0) > UNIT_NORM_TOL) & (nm > 0.0) & np.isfinite(nm)
    if np.any(off):
        m[off] /= nm[off, None]
    cand = quat_mul_batch(m[:, None, :], sym[None, :, :])   # (M, Nsym, 4)
    w_max = np.max(np.abs(cand[..., 0]), axis=1)
    ang = 2.0 * np.degrees(np.arccos(np.clip(w_max, 0.0, 1.0)))
    # Near-identity rows (angle < 1e-3 rad): arccos(1 − ε) is rounding noise
    # (identical lattices come out at up to ~3.4e-6° instead of ~1e-14°), so
    # take the angle from the winning candidate's vector part via atan2.
    # Every other row keeps the expression above — bit-identical.
    near = w_max > NEAR_IDENTITY_W
    if np.any(near):
        c = cand[near]                                         # (K, Nsym, 4)
        best = c[np.arange(len(c)), np.argmax(np.abs(c[..., 0]), axis=1)]
        ang[near] = 2.0 * np.degrees(np.arctan2(
            np.linalg.norm(best[:, 1:], axis=1), np.abs(best[:, 0])))
    return ang


NEAR_IDENTITY_DEG: float = 1.0e-4
"""Disorientation angles below this (deg) are the identity: ~2 orders below the
smallest physical misorientation grainsmith resolves (LAGB threshold is degrees).
The threshold was set ~4 orders above the rounding noise of the old
2·arccos(|w|) near w = 1 (~3e-6 deg); the near-identity angle is now computed
by atan2 (NEAR_IDENTITY_W in quaternion.py), so it is a resolution limit, not a
noise guard."""


@dataclass
class Disorientation:
    """Result of disorientation computation between two grains."""
    angle_deg: float
    axis_crystal: np.ndarray  # (3,) unit vector in crystal frame of grain i
    axis_uvw: list[int] | None = None  # rationalized Miller indices (set by descriptors)
    axis_dev_deg: float = 0.0          # deviation of rationalized axis


def disorientation(
    q_i: np.ndarray,
    q_j: np.ndarray,
    sym_quats: np.ndarray,
) -> Disorientation:
    """
    Compute disorientation between grain i and grain j.

    Parameters
    ----------
    q_i, q_j : (4,) float64
        Unit quaternions (scalar-first) for grains i and j.
    sym_quats : (Nsym, 4) float64
        Proper-rotation symmetry quaternions of the point group (§6.3).

    Returns
    -------
    Disorientation
        Minimum-angle disorientation, axis in crystal frame of grain i.

    Algorithm (§6.10):
        m = q_i^{-1} ⊗ q_j
        Minimize angle over all S_a ⊗ m ⊗ S_b and m^{-1} (grain exchange).
        Fully vectorized over the 2 × Nsym × Nsym candidate array.  The
        ANGLE is the minimum (taken from the first argmin candidate); the
        AXIS is the canonical representative of the tied minimum-angle
        candidates (module docstring: lexicographically maximal axis, i.e.
        the standard stereographic triangle u ≥ v ≥ w ≥ 0 for cubic).
    """
    sym = np.asarray(sym_quats, dtype=np.float64)
    m = quat_mul(quat_inv(q_i), q_j)
    nm = float(np.linalg.norm(m))
    if nm > 0.0 and np.isfinite(nm) and abs(nm - 1.0) > UNIT_NORM_TOL:
        m = m / nm                       # scale-invariant for unnormalised q_i, q_j
    bases = np.stack([m, quat_inv(m)])                     # (2, 4)

    # left[base, a] = S_a ⊗ base
    left = quat_mul_batch(sym[None, :, :], bases[:, None, :])
    # cand[base, b, a] = (S_a ⊗ base) ⊗ S_b
    cand = quat_mul_batch(left[:, None, :, :], sym[None, :, None, :])

    ws = np.clip(np.abs(cand[..., 0]), 0.0, 1.0)
    angles = 2.0 * np.degrees(np.arccos(ws))
    idx = np.unravel_index(int(np.argmin(angles)), angles.shape)
    best_q = cand[idx]

    # The ANGLE is taken from the argmin candidate by quat_to_axis_angle:
    # bit-identical to earlier releases for angles >= 1e-3 rad (arccos); below
    # that it is the atan2 form (NEAR_IDENTITY_W in quaternion.py).
    axis, angle = quat_to_axis_angle(best_q)
    if angle < NEAR_IDENTITY_DEG:          # identity: no axis (z-hat by convention)
        # Two orientations that differ by a symmetry operation (identical lattices,
        # e.g. the twin of a twin of a twin about the same {111}) multiply to
        # an identity quaternion only up to ~1e-16 in w, i.e. an angle of
        # ~1e-14 deg (atan2; ~1e-6 deg of arccos noise in earlier releases),
        # not exactly 0: without this threshold such a pair reached
        # _canonical_axis with zero-length candidate axes (NaN).
        return Disorientation(angle_deg=0.0, axis_crystal=np.array([0.0, 0.0, 1.0]))

    return Disorientation(
        angle_deg=angle,
        axis_crystal=_canonical_axis(cand.reshape(-1, 4), ws.reshape(-1)),
    )


def _canonical_axis(cand: np.ndarray, ws: np.ndarray) -> np.ndarray:
    """Canonical axis of the minimum-angle candidate set (see module docstring).

    *cand* (K, 4) are all two-sided candidates, *ws* (K,) their |w|.  The
    candidates with |w| ≥ max|w| − AXIS_CANON_TOL are the symmetry-equivalent
    representatives of the disorientation; their unit axes (sign fixed by
    w ≥ 0, so the rotation angle lies in [0, 180°]) are reduced by a
    lexicographic maximum with tolerance: keep the candidates whose x is
    within tol of the largest x, among them those with y within tol of the
    largest y, and so on.  The first survivor (candidate order is fixed by
    the (base, S_b, S_a) loop order) is returned; survivors agree to tol, so
    which one is returned is a last-bit matter only.
    """
    sel = np.flatnonzero(ws >= ws.max() - AXIS_CANON_TOL)
    q = cand[sel]
    vec = q[:, 1:] * np.where(q[:, :1] < 0.0, -1.0, 1.0)
    axes = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    keep = np.arange(len(axes))
    for c in range(3):
        top = axes[keep, c].max()
        keep = keep[axes[keep, c] >= top - AXIS_CANON_TOL]
    return axes[keep[0]]
