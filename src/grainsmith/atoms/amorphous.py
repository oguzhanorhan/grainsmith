"""Amorphous (glass) phases: cell metrics, grain windows, and the two checks
that only exist because the phase has no crystal symmetry (Rule 30a-30g,
gates G33-G35).

Why this module exists (the intent, in one place)
-------------------------------------------------
grainsmith builds a grain as a rotated copy of a periodic cell, clipped to the
grain's Voronoi cell.  For a CRYSTAL that is the physical picture: one nucleus,
one lattice, growth until impingement.  For a GLASS the same construction is
still the cheapest way to obtain a locally correct amorphous structure (every
atom of a grain has exactly the short-range order of the input glass), but
three things that are free for a crystal must be handled explicitly:

1. **No orientation.**  A glass has no point group, so a "grain orientation",
   a disorientation and a CSL are undefined.  What is random is *which window of
   the periodic glass* a grain shows: the cell's periodic images are translated
   by a uniform random vector and (optionally) rotated by a Haar-uniform SO(3)
   rotation before the grain's cell clips them (:func:`sample_windows`).  The
   rotation is statistically a no-op for an isotropic glass but breaks the
   registry between the images of different grains.
2. **Length scale.**  ``d_nn`` (the shortest pair of the cell) sets the overlap
   cutoff for a crystal because there it IS the bond length.  In a finite glass
   cell it is an extreme-value statistic (the 640-atom amorphous Cu test cell,
   tests/data/glass_Cu_P1_A3_640atoms.cif: 94 % of the first-peak position).
   The scale of a glass is the first peak ``r1`` of g(r)
   (:func:`glass_cell_info`); the expression ``0.85*d_nn`` therefore resolves
   to ``0.85*d_ref`` with ``d_ref = r1`` (or the user's value) for an amorphous
   phase.
3. **Artificial periodicity.**  A grain larger than the glass cell contains
   exact replicas of the cell (a Bragg-like artificial order; the periodicity
   study on the 640-atom amorphous Cu test cell,
   tests/data/glass_Cu_P1_A3_640atoms.cif, is local validation tooling, not
   published with this repository).  :func:`grain_extents` / :func:`shortest_lattice_vector` back
   the hard gate G34 that refuses such a model.

No random number is drawn anywhere except in :func:`sample_windows`, which takes
the dedicated ``amorphous`` RNG stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from grainsmith.constants import (
    AMORPHOUS_GR_ATOMS_MIN,
    AMORPHOUS_GR_BIN_A,
    AMORPHOUS_GR_DIAG_BIN_A,
    AMORPHOUS_GR_DIAG_RANGE_R1,
    AMORPHOUS_GR_RMAX_FRACTION,
)
from grainsmith.errors import ConfigError

# ---------------------------------------------------------------------------
# Lattice geometry of the glass cell
# ---------------------------------------------------------------------------


def shortest_lattice_vector(A: np.ndarray) -> float:
    """Length (A) of the shortest NONZERO lattice vector of the cell ``A``
    (columns = cell vectors).

    The cell is Niggli-reduced first (the shortest lattice vector of a reduced
    basis is a basis vector, but the search below also scans the +/-2 shell so
    it does not rely on that), so a skewed input basis gives the true minimum.
    """
    from grainsmith.atoms.fill import _search_lattice

    B = _search_lattice(np.asarray(A, dtype=np.float64))
    best = np.inf
    for idx in np.ndindex(5, 5, 5):
        n = np.asarray(idx, dtype=np.float64) - 2.0
        if not n.any():
            continue
        best = min(best, float(np.linalg.norm(B @ n)))
    return best


def min_perpendicular_width(A: np.ndarray) -> float:
    """Smallest distance between opposite faces of the cell (A): 1/|row_k(A^-1)|
    minimised over k.  Pair distances up to half of it are unambiguous under the
    minimum-image convention."""
    Ainv = np.linalg.inv(np.asarray(A, dtype=np.float64))
    return float(np.min(1.0 / np.linalg.norm(Ainv, axis=1)))


# ---------------------------------------------------------------------------
# g(r) of the periodic glass cell
# ---------------------------------------------------------------------------

_IMAGE_SHIFTS = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64)


def _shell_volumes(edges: np.ndarray) -> np.ndarray:
    return 4.0 * np.pi / 3.0 * (edges[1:] ** 3 - edges[:-1] ** 3)


def radial_distribution(
    cart: np.ndarray, A: np.ndarray, r_max: float, bin_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Total pair distribution function g(r) of a periodic cell.

    ``g_k = n_k / (N * rho * V_shell,k)`` where ``n_k`` counts ORDERED pairs
    (i, j != i) with ``r_k <= |r_ij| < r_k+1`` over all periodic images (this is
    the definition of the reference analysis of the 640-atom amorphous Cu test
    cell, ``2 n_unordered / (N rho 4 pi r^2 dr)``, with the exact
    shell volume), ``rho = N / V``.  Valid for ``r_max <= W_min / 2`` (see
    :func:`min_perpendicular_width`): the 3x3x3 block of images then contains
    every neighbour within ``r_max`` of every atom of the central cell.

    Returns ``(bin_centres, g)``.
    """
    A = np.asarray(A, dtype=np.float64)
    cart = np.asarray(cart, dtype=np.float64)
    n = len(cart)
    if r_max > min_perpendicular_width(A) / 2.0 * (1.0 + 1e-12):
        raise ValueError("radial_distribution: r_max exceeds half the smallest "
                         "perpendicular width of the cell")
    frac = (np.linalg.inv(A) @ cart.T).T
    frac -= np.floor(frac)
    central = (A @ frac.T).T
    images = (central[None, :, :]
              + (A @ _IMAGE_SHIFTS.T).T[:, None, :]).reshape(-1, 3)
    n_bins = int(np.floor(r_max / bin_width + 1e-9))
    edges = np.arange(n_bins + 1, dtype=np.float64) * bin_width
    tree_c = cKDTree(central)
    tree_i = cKDTree(images)
    cum = tree_c.count_neighbors(tree_i, edges).astype(np.float64)
    # edges[0] == 0: the cumulative count there is the N self pairs; the shell
    # counts are the differences, so the self pairs drop out exactly.
    shell = np.diff(cum)
    rho = n / abs(float(np.linalg.det(A)))
    g = shell / (n * rho * _shell_volumes(edges))
    return 0.5 * (edges[1:] + edges[:-1]), g


def first_peak_position(r: np.ndarray, g: np.ndarray) -> float:
    """Position of the first peak of g(r): the CENTRE of the highest bin.

    In a dense disordered packing the first peak is the global maximum of g(r)
    (the 640-atom amorphous Cu test cell: g(r1) = 8.4, the second peak is below 2).  Resolution = one bin width
    (:data:`~grainsmith.constants.AMORPHOUS_GR_BIN_A`)."""
    # bin centres are (k + 1/2) * bin_width: round away the binary-float noise
    # so the recorded value reads 2.47, not 2.4699999999999998
    return round(float(r[int(np.argmax(g))]), 9)


@dataclass
class GlassCell:
    """Everything the pipeline needs to know about one amorphous phase's cell."""
    n_atoms: int
    volume_A3: float
    rho_per_A3: float
    d_min_A: float           # the cell's OWN shortest pair, all PBC images (== CrystalData.d_nn)
    r1_A: float              # g(r) first peak (nan when not computed: user d_ref given and N too small)
    d_ref_A: float           # the length the cutoff expression ``f*d_nn`` resolves to
    d_ref_source: str        # "g(r) first peak" | "user (crystal.amorphous.d_ref)"
    l_min_A: float           # shortest nonzero lattice vector of the cell
    w_min_A: float           # smallest perpendicular width of the cell
    gr_rmax_A: float
    gr_bin_A: float
    random_rotation: bool
    diag_edges: np.ndarray | None = field(repr=False, default=None)    # G35 reference bins
    diag_g: np.ndarray | None = field(repr=False, default=None)        # G35 reference g(r) (input cell)


def glass_cell_info(
    cart: np.ndarray, A: np.ndarray, d_min: float, *,
    d_ref_user: float | None, random_rotation: bool, label: str,
) -> GlassCell:
    """Cell metrics of an amorphous phase (item 3/4 of the amorphous mode).

    ``d_min`` is the cell's own shortest pair (the value ``_compute_d_nn``
    returns, over all periodic images).  ``d_ref`` is the user's
    ``crystal.amorphous.d_ref`` when given, else the g(r) first peak.  The
    g(r) is computed whenever the cell is large enough (also when the user
    value overrides it, so r1 is always reported next to the value used).
    """
    A = np.asarray(A, dtype=np.float64)
    n = len(cart)
    vol = abs(float(np.linalg.det(A)))
    w_min = min_perpendicular_width(A)
    r_max = AMORPHOUS_GR_RMAX_FRACTION * w_min
    r1 = float("nan")
    if n >= AMORPHOUS_GR_ATOMS_MIN:
        r, g = radial_distribution(cart, A, r_max, AMORPHOUS_GR_BIN_A)
        r1 = first_peak_position(r, g)
    if d_ref_user is not None:
        d_ref, src = float(d_ref_user), "user (crystal.amorphous.d_ref)"
    else:
        if not np.isfinite(r1):
            raise ConfigError(
                f"{label}: the amorphous cell has only {n} atoms (fewer than "
                f"constants.AMORPHOUS_GR_ATOMS_MIN = {AMORPHOUS_GR_ATOMS_MIN}), "
                "too few for a g(r) first-peak estimate; give the length scale "
                "explicitly as crystal.amorphous.d_ref (A).")
        d_ref, src = r1, "g(r) first peak"
    # reference g(r) for the diagnostic gate G35, in its own (coarser) bins
    rng_hi = min(AMORPHOUS_GR_DIAG_RANGE_R1 * d_ref, r_max)
    diag_edges = diag_g = None
    if n >= AMORPHOUS_GR_ATOMS_MIN and rng_hi > d_min:
        rc, gg = radial_distribution(cart, A, rng_hi, AMORPHOUS_GR_DIAG_BIN_A)
        diag_edges = np.arange(len(rc) + 1) * AMORPHOUS_GR_DIAG_BIN_A
        diag_g = gg
    return GlassCell(
        n_atoms=n, volume_A3=vol, rho_per_A3=n / vol, d_min_A=float(d_min),
        r1_A=r1, d_ref_A=d_ref, d_ref_source=src,
        l_min_A=shortest_lattice_vector(A), w_min_A=w_min,
        gr_rmax_A=r_max, gr_bin_A=AMORPHOUS_GR_BIN_A,
        random_rotation=random_rotation, diag_edges=diag_edges, diag_g=diag_g,
    )


# ---------------------------------------------------------------------------
# Grain windows (the only stochastic step)
# ---------------------------------------------------------------------------


def sample_windows(
    n_grains: int, rng: np.random.Generator, rotate: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-grain window of the periodic glass: ``(shift_frac (n,3), quats (n,4))``.

    The grain's atoms are ``R(q) A (T + f + t) + c_i`` for the glass basis
    ``f`` and every lattice translation ``T`` (``c_i`` = grain seed): ``t`` is
    the random translation of the glass cell in FRACTIONAL cell coordinates,
    uniform in [0, 1)^3 (a translation by a lattice vector changes nothing, so
    this is the whole translation space), and ``q`` the Haar-uniform rotation
    (identity quaternion when ``rotate`` is False).  Draw order on the
    ``amorphous`` stream: all translations first (``rng.random((n, 3))``), then
    all rotations (``scipy`` ``Rotation.random(n)``, as ``random_uniform``);
    ``n_grains`` is the number of AMORPHOUS grains, in ascending grain id.
    """
    from grainsmith.orientation import random_uniform

    shift = rng.random((n_grains, 3))
    if rotate:
        quats = random_uniform(n_grains, rng)
    else:
        quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n_grains, 1))
    return shift, quats


# ---------------------------------------------------------------------------
# Gate helpers
# ---------------------------------------------------------------------------


def grain_extents(tess, grain_ids) -> np.ndarray:
    """Diameter D_i (A): the largest distance between two points of grain i.

    Exact for a polyhedral cell (largest vertex-vertex distance of its convex
    hull); for a backend without explicit cells (curved geometry) the bound
    ``2 * bounding_radius`` is used, which can only OVER-estimate D and so can
    only make gate G34 stricter."""
    out = np.empty(len(grain_ids), dtype=np.float64)
    for k, i in enumerate(grain_ids):
        V = tess.cell_vertices_rel(int(i))
        if V is not None and len(V) > 1:
            V = np.asarray(V, dtype=np.float64)
            d = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
            out[k] = float(d.max())
        else:
            out[k] = 2.0 * float(tess.bounding_radius(int(i)))
    return out


def _free_wall_distance(tess, pos: np.ndarray) -> np.ndarray | None:
    """Distance (A) of every row of *pos* to the nearest FREE (non-periodic) box wall.

    ``None`` when no axis is free.  ``tess.margin`` is the distance to the grain's boundary with
    other grains (or, for a single grain, to its self-image at the periodic faces); a free wall
    is neither, so it is not in the margin -- yet no atom lies beyond it.  Every backend that can
    carry an amorphous phase stores ``_periodic`` and either ``_L`` (orthogonal box) or, for the
    single-crystal tessellation, the box matrix ``_H`` with its perpendicular face heights.
    """
    periodic = tess._periodic
    free = [ax for ax in range(3) if not periodic[ax]]
    if not free:
        return None
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    if hasattr(tess, "_H"):                                   # SingleCrystalTessellation
        frac = (tess._Hinv @ pos.T).T
        d = np.minimum(frac, 1.0 - frac) * tess._face_height
    else:
        d = np.minimum(pos, np.asarray(tess._L, dtype=np.float64) - pos)
    return d[:, free].min(axis=1)


def gr_interior_histogram(
    atoms_pos: np.ndarray, atoms_grain: np.ndarray, tess, grain_ids,
    edges: np.ndarray, shell_width: float,
) -> tuple[np.ndarray, int, int]:
    """Pooled pair histogram of the INTERIOR atoms of the given grains.

    An atom is interior when its boundary margin is at least ``shell_width``
    (G35 passes the compared range ``r_hi``) AND, on every non-periodic axis, it is
    at least ``shell_width`` from both box walls: every neighbour within ``r_hi``
    of it then lies inside the grain's own cell and inside the box.  (The margin does
    not see a free wall -- it is not a grain boundary -- so without the wall distance
    an atom at a free surface would count as interior while its neighbours beyond
    the surface are missing: a g(r) deficit at large r.)  The one thing that can
    still be missing is a neighbour that overlap removal deleted within the cutoff of the
    boundary -- an undercount confined to the largest bins (pairs of about r_hi
    pointing straight at the boundary), small compared with the threshold of the
    relative L2 statistic.  Neighbours are searched among the SAME grain's atoms
    at their unwrapped (compact) coordinates.  Returns
    ``(ordered_pair_counts_per_shell, n_centres, n_grains_used)``.
    """
    n_bins = len(edges) - 1
    total = np.zeros(n_bins, dtype=np.float64)
    n_c = 0
    n_used = 0
    for i in grain_ids:
        sel = np.flatnonzero(atoms_grain == i)
        if len(sel) == 0:
            continue
        pos = atoms_pos[sel]
        margin = tess.margin(pos, int(i))
        interior = margin >= shell_width
        wall = _free_wall_distance(tess, pos)
        if wall is not None:
            interior &= wall >= shell_width
        core = pos[interior]
        if len(core) == 0:
            continue
        cum = cKDTree(core).count_neighbors(cKDTree(pos), edges)
        total += np.diff(cum.astype(np.float64))
        n_c += len(core)
        n_used += 1
    return total, n_c, n_used


def gr_l2_distance(g_out: np.ndarray, g_in: np.ndarray, edges: np.ndarray,
                   r_lo: float) -> float:
    """Relative L2 distance sqrt(sum (g_out-g_in)^2)/sqrt(sum (g_in-1)^2) over
    the bins whose upper edge exceeds ``r_lo`` (below the glass' own shortest
    pair both g are 0 and carry no information).

    ``nan`` when the reference carries no information to normalise by (``den == 0``: no bin
    above ``r_lo`` -- ``d_min < r_hi < ceil(d_min / dr) * dr`` -- or ``g_in == 1`` on all of
    them).  G35 turns a non-finite value into a WARN instead of an ``ok``; it never aborts the run."""
    mask = edges[1:] > r_lo
    num = float(np.sum((g_out[mask] - g_in[mask]) ** 2))
    den = float(np.sum((g_in[mask] - 1.0) ** 2))
    if den == 0.0:
        return float("nan")
    return float(np.sqrt(num / den))
