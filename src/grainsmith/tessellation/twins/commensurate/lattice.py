"""Exact rational lattice algebra for commensurate coherent-twin boxes.

Why exact rationals.  Whether a periodic box is *commensurate* with a crystal (every box
vector is a lattice vector, misfit exactly 0) is a statement about integers, not about
floating point: ``a/2``-units turn the FCC lattice into ``D3 = {v in Z^3 : sum(v) even}``
and the {111} mirror ``M = I - (2/3) w w^T`` (``w = (+-1, +-1, +-1)``) into a rational
matrix.  Membership tests are therefore decided with :class:`fractions.Fraction`, never
with a tolerance.

Derived results used by the construction (all verified by brute force in
``tests/test_twins_commensurate_lattice.py``):

* Sigma3 coincidence lattice:  ``M v in D3  <=>  3 | (w . v)``  for ``v in D3``; hence
  ``L  intersect  M L = {v in L : 3 | w.v}`` has index 3 in ``L``.
* The offset between two domains of the SAME orientation separated by a lamella of
  mirror-layer separation ``s`` is ``2 s d111 n``; the only lattice vectors parallel to
  ``n`` are multiples of ``3 d111``, so the two domains are one continuous crystal iff
  ``3 | s`` (the mod-3 rule).  See docs/physics.md, commensurate subsection.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as Fr

import numpy as np

VARIANTS_INT: list[tuple[int, int, int]] = [(1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)]
"""The four {111} plane normals, integer form (crystal frame; |w|^2 = 3)."""

_DEFAULT_VARIANTS: range = range(4)

Matrix = np.ndarray  # object array of Fractions, shape (3, 3)


def identity3() -> Matrix:
    return np.array([[Fr(int(i == j)) for j in range(3)] for i in range(3)], dtype=object)


def transpose(M: Matrix) -> Matrix:
    return np.array([[M[j, i] for j in range(3)] for i in range(3)], dtype=object)


def mirror_matrix(w) -> Matrix:
    """Rational matrix of the mirror in the plane with normal ``w`` (|w|^2 = 3)."""
    M = np.empty((3, 3), dtype=object)
    for i in range(3):
        for j in range(3):
            M[i, j] = Fr(int(i == j)) - Fr(2, 3) * int(w[i]) * int(w[j])
    return M


MIRRORS: list[Matrix] = [mirror_matrix(w) for w in VARIANTS_INT]


def matvec(M: Matrix, v) -> list[Fr]:
    return [sum(M[i, j] * v[j] for j in range(3)) for i in range(3)]


def in_d3(v) -> bool:
    """True if every component is an integer and the sum is even (v in the FCC lattice,
    units a/2)."""
    if any(Fr(x).denominator != 1 for x in v):
        return False
    return sum(int(x) for x in v) % 2 == 0


def sequences(G: int, variants=_DEFAULT_VARIANTS) -> list[tuple[int, ...]]:
    """All mirror sequences ``(k_1..k_g)``, ``1 <= g <= G``, consecutive indices
    different (a repeated mirror is the identity)."""
    out = []
    for g in range(1, G + 1):
        for s in itertools.product(list(variants), repeat=g):
            if all(s[i] != s[i + 1] for i in range(g - 1)):
                out.append(s)
    return out


def seq_matrix(seq) -> Matrix:
    """``Q = M_{k_1} ... M_{k_g}``: orientation of the generation-g domain in the crystal frame of the
    parent.  Every twin operation is about a variant of the crystal frame of the domain it cuts (as in the
    engine, ``R_child = R rot180(v_k)``), so the operations multiply in the order they are applied.  ``M_k`` is
    the mirror: it differs from the 180-degree rotation by the inversion, a symmetry of the lattice.  The reverse
    of a sequence is a sequence, so the SET of matrices over all sequences does not depend on the order."""
    Q = identity3()
    for k in seq:
        Q = Q.dot(MIRRORS[k])
    return Q


def lcm_frac(xs) -> Fr:
    xs = [Fr(x) for x in xs]
    num = 1
    for x in xs:
        num = math.lcm(num, x.numerator)
    den = 0
    for x in xs:
        den = math.gcd(den, x.denominator)
    return Fr(num, den)


def min_multiple_along(E, inverse_maps) -> Fr:
    """Smallest rational ``lambda > 0`` such that ``lambda * E`` lies in ``Q D3`` for every
    ``Q`` whose inverse is given in ``inverse_maps`` (``E`` integer, units a/2, in the
    parent crystal frame).  For a plain bicrystal the maps are ``[I, Q2^-1]`` and the result
    is the lateral period of the coincidence-site lattice along ``E``."""
    lam = []
    for Qinv in inverse_maps:
        w = matvec(Qinv, E)
        if all(x == 0 for x in w):
            raise ValueError("zero vector")
        den = 1
        for x in w:
            den = math.lcm(den, Fr(x).denominator)
        ints = [int(Fr(x) * den) for x in w]
        g = 0
        for v in ints:
            g = math.gcd(g, abs(v))
        u = [x // g for x in ints]                  # primitive integer direction
        r = Fr(g, den)                              # w = r u
        m = 1 if sum(u) % 2 == 0 else 2             # smallest multiple of u inside D3
        lam.append(Fr(m) / r)
    return lcm_frac(lam)


def image_period_layers(n_lab: np.ndarray, box_vectors, d111: float, tol: float = 1e-5):
    """Period (in {111} layers of spacing ``d111``) of the set ``{n . t}`` over the group
    generated by the periodic box vectors ``t``: ``gcd`` of the integer layer projections.

    Returns 0 when the plane contains every box vector (no periodic images at all) and
    ``None`` when some projection is not an integer number of layers (the plane images
    would not fall on atomic layers: the plane cannot be made periodic)."""
    ints = []
    for t in box_vectors:
        p = float(np.dot(n_lab, t)) / d111
        r = round(p)
        if abs(p - r) > tol:
            return None
        ints.append(abs(int(r)))
    g = 0
    for v in ints:
        g = math.gcd(g, v)
    return g
