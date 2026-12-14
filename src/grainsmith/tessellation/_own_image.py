"""Distance to the second-nearest periodic image of one seed.

A grain whose cell reaches around a periodic axis meets its own periodic image.
The atom fill (``Tessellation.owns``) cuts the grain there: the compact home cell
is the set where the identity replica beats every replica, the grain's own
other images included.  Unless the rotated lattice is commensurate with the
box, the two sides then carry the same orientation with a non-lattice
translation, which is a planar defect of the atomic model.  ``margin``, the
distance to the boundary of the home cell, therefore has to see this interface
as well as the interfaces with other grains.  Flat, power, single-crystal and
imported grids already do; the curved distance backends need the distance to the
grain's own second-nearest image, provided here.

For a distance that is Euclidean up to a per-grain constant (additive weights,
the perturbed distance, whose field term is the same for every replica of one
grain at one point), the first and second nearest images are the Euclidean ones,
and in an orthogonal box the second one has a closed form.  Let ``dr`` be the
minimum-image vector from the seed (``|dr_a| <= L_a/2`` on periodic axes).  Any
other image is ``dr + n*L`` with ``n != 0`` on the periodic axes, and
``(dr_a + n_a L_a)^2 >= dr_a^2``, with ``>= (L_a - |dr_a|)^2`` on an axis where
``n_a != 0``.  So the second-nearest image changes exactly one axis:
``d2^2 = |dr|^2 + min_a L_a (L_a - 2|dr_a|)`` over the periodic axes.
"""
from __future__ import annotations

import numpy as np


def second_image_distance(X: np.ndarray, seed: np.ndarray, L: np.ndarray,
                          periodic) -> np.ndarray:
    """Euclidean distance from each point of ``X`` (``(n, 3)``) to the second-nearest periodic
    image of ``seed``; ``+inf`` for every point when no axis is periodic (one image only).

    Exact for an orthogonal box (module docstring).  A point equidistant from two images (on
    the bisector of the seed and its image) gets the nearest distance itself."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    per = np.asarray(periodic, dtype=bool)
    if not per.any():
        return np.full(len(X), np.inf)
    L = np.asarray(L, dtype=np.float64)
    dr = X - np.asarray(seed, dtype=np.float64)[None, :]
    for ax in range(3):
        if per[ax]:
            dr[:, ax] -= np.round(dr[:, ax] / L[ax]) * L[ax]
    Lp = L[per]
    gain = np.min(Lp[None, :] * (Lp[None, :] - 2.0 * np.abs(dr[:, per])), axis=1)
    # rounding can leave |dr_a| a hair above L_a/2, i.e. a gain of -0.0: the
    # nearest and second-nearest images then coincide (the point is on the bisector)
    return np.sqrt(np.sum(dr * dr, axis=1) + np.maximum(gain, 0.0))
