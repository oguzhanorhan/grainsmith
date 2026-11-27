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
    """
    q_i = np.asarray(q_i, dtype=np.float64).reshape(-1, 4)
    q_j = np.asarray(q_j, dtype=np.float64).reshape(-1, 4)
    sym = np.asarray(sym_quats, dtype=np.float64)
    # m = q_i^{-1} ⊗ q_j, vectorized (conjugate of unit quats = inverse)
    inv_i = q_i * np.array([1.0, -1.0, -1.0, -1.0])
    m = quat_mul_batch(inv_i, q_j)                          # (M, 4)
    cand = quat_mul_batch(m[:, None, :], sym[None, :, :])   # (M, Nsym, 4)
    w_max = np.max(np.abs(cand[..., 0]), axis=1)
    return 2.0 * np.degrees(np.arccos(np.clip(w_max, 0.0, 1.0)))
NEAR_IDENTITY_DEG: float = 1.0e-4
"""Disorientation angles below this (deg) are the identity: ~4 orders above the rounding
noise of arccos near w = 1 (~3e-6 deg) and ~2 orders below the smallest physical
misorientation grainsmith resolves (LAGB threshold is degrees)."""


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
    bases = np.stack([m, quat_inv(m)])                     # (2, 4)

    # left[base, a] = S_a ⊗ base
    left = quat_mul_batch(sym[None, :, :], bases[:, None, :])
    # cand[base, b, a] = (S_a ⊗ base) ⊗ S_b
    cand = quat_mul_batch(left[:, None, :, :], sym[None, :, None, :])

    ws = np.clip(np.abs(cand[..., 0]), 0.0, 1.0)
    angles = 2.0 * np.degrees(np.arccos(ws))
    idx = np.unravel_index(int(np.argmin(angles)), angles.shape)
    best_q = cand[idx]

    # The ANGLE is taken from the argmin candidate exactly as before, so it
    # is bit-identical to every earlier release.
    axis, angle = quat_to_axis_angle(best_q)
    if angle < NEAR_IDENTITY_DEG:          # identity: no axis (z-hat by convention)
        # Two orientations that differ by a symmetry operation (identical lattices,
        # e.g. the twin of a twin of a twin about the same {111}) multiply to
        # an identity quaternion only up to ~1e-16 in w, i.e. a rounded angle of
        # ~1e-6 deg, not 0: without this threshold such a pair reached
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
