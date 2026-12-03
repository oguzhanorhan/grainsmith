"""Per-atom twin identification: (parent grain number P, twin index k) <-> one integer.

Why a code: the twin run makes every twin piece its own grain (``grain_id`` = piece id), which
loses the parent / twin relation in the per-atom files.  The relation is carried by one integer
because LAMMPS molecule ids are integers::

    molecule id = P * TWIN_ID_BASE + k          (P = parent_envelope_id + 1, k = twin index)

* ``k = 0``  for every piece whose lattice orientation equals the PARENT (twin-related domain,
  TRD) orientation -- the untouched TRD, the near / far pieces of a lamella and a piece
  reflected twice (the lattice is the parent's again).  The decision is made on the
  orientation (disorientation modulo the cubic point group below
  ``TWIN_PARENT_ORIENTATION_TOL_DEG``), not on the role label.
* ``k = 1, 2, ...`` for the twin-orientation pieces of that parent, numbered separately per
  parent in ascending piece id.  All parent-orientation pieces of parent 1 therefore share
  molecule id 1000, its twin pieces are 1001, 1002, ...

The label string is ``"P_k"``.  Twin-free runs do not use any of this.
"""
from __future__ import annotations

import numpy as np

from grainsmith.constants import (
    MOLECULE_ID_MAX,
    TWIN_ID_BASE,
    TWIN_PARENT_ORIENTATION_TOL_DEG,
)
from grainsmith.errors import ConfigError
from grainsmith.tessellation.twins import crystallography as xtal


def parent_disorientation_deg(R: np.ndarray, R_parent_of_piece: np.ndarray) -> np.ndarray:
    """Disorientation (deg, modulo the cubic point group) of every piece lattice ``R`` (M,3,3)
    from the lattice of its parent TRD ``R_parent_of_piece`` (M,3,3)."""
    cls = xtal.classifier()
    m = cls.misorientation(np.asarray(R_parent_of_piece), np.asarray(R))
    return cls.dis_deg(m)


def assign_twin_index(trd_of: np.ndarray, dis_deg: np.ndarray,
                      tol_deg: float = TWIN_PARENT_ORIENTATION_TOL_DEG) -> np.ndarray:
    """Twin index k per piece: 0 for ``dis_deg < tol_deg`` (parent orientation), else 1, 2, ...
    within the parent, in ascending piece id (array order)."""
    trd_of = np.asarray(trd_of, dtype=np.int64)
    k = np.zeros(len(trd_of), dtype=np.int64)
    count: dict[int, int] = {}
    for i in range(len(trd_of)):
        if dis_deg[i] >= tol_deg:
            t = int(trd_of[i])
            count[t] = count.get(t, 0) + 1
            k[i] = count[t]
    return k


def encode(parent_number: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``P * TWIN_ID_BASE + k`` (int64)."""
    return np.asarray(parent_number, dtype=np.int64) * TWIN_ID_BASE + np.asarray(k, dtype=np.int64)


def decode(code) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`encode`: ``code -> (P, k)``."""
    p, k = np.divmod(np.asarray(code, dtype=np.int64), TWIN_ID_BASE)
    return p, k


def labels(parent_number: np.ndarray, k: np.ndarray) -> list[str]:
    """``"P_k"`` label strings."""
    return [f"{int(p)}_{int(j)}" for p, j in zip(parent_number, k, strict=True)]


def check_capacity(trd_of: np.ndarray, k: np.ndarray) -> None:
    """Hard errors: a parent needing k >= TWIN_ID_BASE, or a code beyond the 32-bit molecule id."""
    if len(k) == 0:
        return
    kmax = int(k.max())
    if kmax >= TWIN_ID_BASE:
        i = int(np.argmax(k))
        raise ConfigError(
            f"twin identification: parent grain {int(trd_of[i]) + 1} (parent_envelope_id "
            f"{int(trd_of[i])}) has {kmax} twin-orientation pieces, but the one-integer code "
            f"'parent*{TWIN_ID_BASE} + twin index' needs the twin index below TWIN_ID_BASE = "
            f"{TWIN_ID_BASE} (constants.TWIN_ID_BASE). Reduce the twin density of this parent "
            "(larger twins.thickness.median_layers, smaller max_generation) or raise "
            "TWIN_ID_BASE.")
    top = (int(np.max(trd_of)) + 1) * TWIN_ID_BASE + kmax
    if top > MOLECULE_ID_MAX:
        raise ConfigError(
            f"twin identification: the largest code {top} exceeds the 32-bit LAMMPS molecule id "
            f"range ({MOLECULE_ID_MAX}); fewer than {MOLECULE_ID_MAX // TWIN_ID_BASE} parent "
            "grains are supported.")
