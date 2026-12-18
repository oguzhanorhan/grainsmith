"""Weighted (additive and anisotropic) tessellation backends (§6.6, method M3/M4).

additive_weights: grain_of(x) = argmin_i (d_per(x, c_i) - w_i)  (Johnson-Mehl/Apollonius)
anisotropic:      grain_of(x) = argmin_i (x-c_i)^T M_i (x-c_i)  (GBPD family)

Both implement the full membership API (§3.3, §5):
- grain_of : torus membership (min-image), images folded onto home ids;
- owns     : compact home-cell membership over explicit periodic replicas
             (exact tiling for the atom fill, see Tessellation.owns);
- margin   : SIGNED, grain-specific boundary distance (positive inside
             grain i, negative outside);
- adjacency: measured on the actual curved diagram via the voxel grid
             (a flat-Voronoi proxy can mis-report curved adjacency).

Bounding radii are provable covers derived from the flat-Voronoi radii:
  additive : R_i ≤ max_j R_flat_j + (w_i − w_min)
             (x in cell i ⇒ d(x,c_i) ≤ d(x,c_j*) + w_i − w_j* with j* the
              flat owner of x, and d(x,c_j*) ≤ R_flat_j*),
  anisotropic: R_i ≤ (s_max,i / s_min,global) · max_j R_flat_j
             (sandwich |dr|/s_max ≤ √qf ≤ |dr|/s_min applied to both sides).

Numba acceleration of owns()
-----------------------------------------------------
``fill_grain`` (atoms/fill.py) has no ``cell_vertices_rel`` hook for either
backend here, so it enumerates a SPHERE-bounded candidate grid (§6.8) --
orders of magnitude more candidates than kept atoms for curved geometries
(measured: ~114:1 for anisotropic, ~6:1 for flat, on the Fig. 2 validation
system of the accompanying paper, at reduced scale) -- and pays the
full numpy ``owns()`` (a dense (C, B*N) distance matrix + ``argmin``) on
EVERY candidate. The dense evaluation is wasted work: rejection only
needs ONE replica that beats home, not all of them.

``_owns_kernel_aniso``/``_owns_kernel_additive`` below are optional numba
kernels expressing that short-circuit directly, exactly reproducing
``_WeightedBase.owns()``'s semantics (first-minimum ``argmin`` over
explicit replicas == home_idx) with two transformations that provably do
not change the result:

1. Short-circuit rejection: a point is rejected the instant ANY replica k
   beats home under the first-minimum tie rule (k < home_idx with
   d_k <= d_home, or k > home_idx with d_k < d_home) -- this is an exact
   restatement of "argmin != home_idx", not an approximation. Acceptance
   (the minority outcome -- see the candidate:kept ratios above) still
   requires the full scan, same asymptotic cost as before. Scan ORDER
   (``_build_scan_orders``: home first, then nearest-seed-first) affects
   only how quickly a rejection is found, never the outcome -- the
   accept/reject test at each step keys off the replica's fixed GLOBAL
   index vs. home_idx, not its position in the scan.
2. BOTH kernels compare in sqrt space, exactly like the numpy reference.
   A squared-space comparison for the anisotropic backend would be exact
   in REAL arithmetic (every M_i is SPD, sqrt is monotone) but is NOT
   exact in float64: IEEE-754 sqrt is a rounding map, and two quadratic
   forms one ulp apart frequently (~47% of adjacent-double pairs) round
   to the SAME double under sqrt. At such a pair the numpy path sees a
   TIE (first-minimum rule -> lowest replica index wins) while the
   squared-space path sees a strict inequality -- a genuine, engineered-
   counterexample-verified ownership flip on the exact tie surface
   (tests/test_owns_kernel.py::test_sqrt_rounding_collision_tie).
   ``_owns_kernel_aniso`` therefore takes ``np.sqrt`` of each quadratic
   form before comparing; the extra sqrt per candidate-replica pair is
   negligible next to the short-circuit's savings. The additive
   (Apollonius) backend's distance is (euclid - weight), where sqrt is
   structurally unavoidable, and ``_owns_kernel_additive`` has always
   computed it. Residual last-ulp difference in the quadratic-form
   SUMMATION order (einsum vs manual expansion) remains possible in
   principle exactly AT ownership ties; across 415,925,024 candidates from
   the Fig. 2 validation system it produced zero mask differences.

Numba is a SOFT dependency (see ``_HAVE_NUMBA``/``_USE_NUMBA`` below): if
unavailable, or if ``GRAINSMITH_NO_NUMBA`` is set, ``owns()`` falls back
to the exact numpy path in ``_WeightedBase.owns()`` -- kept verbatim as
the proven-correct reference implementation, so a numba-free environment
is always covered. ``grain_of()`` and
``margin()`` of the additive backend are numpy only: both need actual
distance VALUES (not just an argmin identity), so the short-circuit here
does not apply to them.  The anisotropic backend's ``grain_of()`` /
``margin()`` take the metric minimum image over the same replica set as
``owns()`` (``AnisotropicTessellation._home_dists``); its numba kernel
``_home_refine_aniso`` only prunes images that provably cannot be nearer
(a Euclidean lower bound), and the numpy reference evaluates them all.

Exactness of the finite replica set (anisotropic)
-----------------------------------------------------
The {-1,0,1}^3 replicas are exact only while no replica beyond them can be
nearer in the metric; a replica at Euclidean distance |r| is at metric
distance >= |r| / s_max, so it matters only within ``s_max * d`` of a point
whose best distance is ``d``.  ``AnisotropicTessellation`` certifies that per
point (``_first_shell_suffices``) -- in boxes where the grains are resolved
every point passes and nothing changes -- and re-decides the points that do not
over every image the bound allows, in NumPy for BOTH dispatch paths: ``owns()``
for accepted rows only (a rejection by the shared implementation is always a
genuine replica beating the home image, hence final), ``_home_dists`` for the
distance columns.  The numba kernels themselves are untouched.

Exactness has been validated against the numpy reference -- random point
batteries, engineered tie cases, and a full replay of the Fig. 2
validation system's curved fill candidate grids -- see
tests/test_weighted.py / tests/test_owns_kernel.py's numba-vs-numpy
equality cases for the measured outcome (415,925,024 candidates checked
against a reduced-scale Cu curved-boundary validation tessellation,
0 mismatches; byte-identical polycrystal.data against
GRAINSMITH_NO_NUMBA=1 and across --jobs). The exactness argument above
depends on the short-circuit and the numpy reference agreeing at every
tie, so any mismatch a future change to this kernel introduces means that
argument no longer holds for the changed code; tests/test_owns_kernel.py's
opt-in fig2_validation marker (GRAINSMITH_RUN_FIG2_VALIDATION=1) re-runs
the full-system check above.
"""
from __future__ import annotations

import math
import os
from itertools import product as iproduct
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import KDTree

from grainsmith.errors import ConfigError
from grainsmith.seeding import wigner_seitz_radius
from grainsmith.tessellation._own_image import second_image_distance
from grainsmith.tessellation._shell_knn import SHELL_KNN_K as _SHELL_KNN_K
from grainsmith.tessellation._shell_knn import certified_knn_shell_mask
from grainsmith.tessellation.base import Tessellation

if TYPE_CHECKING:
    from grainsmith.tessellation.voxel import VoxelGrid

_CHUNK = 50_000

try:
    import numba
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover - environment without numba
    _HAVE_NUMBA = False


def _numba_disabled_by_env() -> bool:
    """``GRAINSMITH_NO_NUMBA=1`` (or ``true``/``yes``/``on``, case-
    insensitive) forces the numpy owns() path -- the explicit escape
    hatch for A/B validation and for CI environments without numba. Read
    once at import time into :data:`_USE_NUMBA`; nothing else in this
    module re-reads the environment."""
    return os.environ.get("GRAINSMITH_NO_NUMBA", "").strip().lower() in (
        "1", "true", "yes", "on")


_USE_NUMBA: bool = _HAVE_NUMBA and not _numba_disabled_by_env()
"""Module-level dispatch flag (mirrors tessellation/_local_owns.py's
_USE_NUMBA contract exactly): equality tests monkeypatch this directly to
force either path for a direct A/B comparison. Nothing in the engine
mutates it after import except the environment read above."""


if _HAVE_NUMBA:

    @numba.njit(nogil=True, cache=True)
    def _owns_kernel_aniso(X, rep_seeds, rep_metric_id, M, home_idx, scan_order):
        """Exact short-circuit ownership kernel, AnisotropicTessellation.

        Reproduces ``np.argmin(_wdist_replicas(X), axis=1) == home_idx``
        (this module's numpy reference): same per-replica metric
        (``rep_metric_id``), same first-minimum tie rule, and -- critically
        -- compared in SQRT space (``np.sqrt`` of the quadratic form, the
        same correctly-rounded IEEE sqrt numpy applies), NOT on raw squared
        forms. Squared-space comparison is NOT exact: two quadratic forms
        1 ulp apart can round to the SAME double under sqrt (~47% of
        adjacent-double pairs do), in which case numpy's sqrt-space argmin
        ties (first-minimum -> lowest replica index) while a squared-space
        comparison sees a strict inequality and can pick the other replica
        (regression-tested with an engineered collision pair in
        test_owns_kernel.py). The only remaining route difference is the
        summation ORDER inside the quadratic form (einsum vs this manual
        expansion), which can differ in the last ulp and matters only at
        exact ownership ties -- empirically zero mask mismatches across
        415,925,024 candidates from the Fig. 2 validation system.
        ``scan_order`` (home first, then
        nearest-seed-first,
        precomputed once per grain by :func:`_build_scan_orders`) is a
        pure speed heuristic -- the accept/reject test below keys off
        each replica's fixed global index ``k`` vs. ``home_idx``, never
        its position in the scan, so permuting ``scan_order`` can only
        change how fast a rejection is found, never the returned mask.

        Parameters
        ----------
        X : (C, 3) float64 query points (candidate lattice sites).
        rep_seeds : (B*N, 3) float64 all periodic replica seed positions.
        rep_metric_id : (B*N,) int64 grain id owning each replica's metric.
        M : (N, 3, 3) float64 stacked per-grain anisotropic metrics.
        home_idx : int64 global replica index of grain i's home (identity)
            block.
        scan_order : (B*N,) int64 replica visiting order (element 0 must
            be ``home_idx``'s row position -- see ``_build_scan_orders``).

        Returns
        -------
        (C,) bool -- True where grain i's home replica owns the point.
        """
        n_pts = X.shape[0]
        n_rep = rep_seeds.shape[0]
        out = np.empty(n_pts, dtype=np.bool_)
        home_k = scan_order[0]
        for r in range(n_pts):
            dx = X[r, 0] - rep_seeds[home_k, 0]
            dy = X[r, 1] - rep_seeds[home_k, 1]
            dz = X[r, 2] - rep_seeds[home_k, 2]
            mid = rep_metric_id[home_k]
            v0 = M[mid, 0, 0] * dx + M[mid, 0, 1] * dy + M[mid, 0, 2] * dz
            v1 = M[mid, 1, 0] * dx + M[mid, 1, 1] * dy + M[mid, 1, 2] * dz
            v2 = M[mid, 2, 0] * dx + M[mid, 2, 1] * dy + M[mid, 2, 2] * dz
            d_home = np.sqrt(v0 * dx + v1 * dy + v2 * dz)
            accept = True
            for si in range(1, n_rep):
                k = scan_order[si]
                dxk = X[r, 0] - rep_seeds[k, 0]
                dyk = X[r, 1] - rep_seeds[k, 1]
                dzk = X[r, 2] - rep_seeds[k, 2]
                mk = rep_metric_id[k]
                w0 = M[mk, 0, 0] * dxk + M[mk, 0, 1] * dyk + M[mk, 0, 2] * dzk
                w1 = M[mk, 1, 0] * dxk + M[mk, 1, 1] * dyk + M[mk, 1, 2] * dzk
                w2 = M[mk, 2, 0] * dxk + M[mk, 2, 1] * dyk + M[mk, 2, 2] * dzk
                d_k = np.sqrt(w0 * dxk + w1 * dyk + w2 * dzk)
                if k < home_idx:
                    if d_k <= d_home:
                        accept = False
                        break
                else:
                    if d_k < d_home:
                        accept = False
                        break
            out[r] = accept
        return out

    @numba.njit(nogil=True, cache=True)
    def _owns_kernel_additive(X, rep_seeds, rep_weights, home_idx, scan_order):
        """Exact short-circuit ownership kernel, WeightedTessellation
        (additive/Apollonius). Reproduces
        ``np.argmin(_wdist_replicas(X), axis=1) == home_idx`` exactly.
        Distances here are (euclid - weight): NOT squared-comparable (the
        per-replica additive weight breaks sqrt-monotonicity), so this
        kernel computes the true ``sqrt`` per replica -- only the
        short-circuit (see :func:`_owns_kernel_aniso`'s docstring) is
        exploited, not a squared-distance shortcut.

        Parameters
        ----------
        X : (C, 3) float64 query points.
        rep_seeds : (B*N, 3) float64 all periodic replica seed positions.
        rep_weights : (B*N,) float64 per-replica additive weight (tiled
            per-grain weight, same convention as ``self._rep_weights``).
        home_idx : int64 global replica index of grain i's home block.
        scan_order : (B*N,) int64 replica visiting order, home first.

        Returns
        -------
        (C,) bool -- True where grain i's home replica owns the point.
        """
        n_pts = X.shape[0]
        n_rep = rep_seeds.shape[0]
        out = np.empty(n_pts, dtype=np.bool_)
        home_k = scan_order[0]
        for r in range(n_pts):
            dx = X[r, 0] - rep_seeds[home_k, 0]
            dy = X[r, 1] - rep_seeds[home_k, 1]
            dz = X[r, 2] - rep_seeds[home_k, 2]
            d_home = math.sqrt(dx * dx + dy * dy + dz * dz) - rep_weights[home_k]
            accept = True
            for si in range(1, n_rep):
                k = scan_order[si]
                dxk = X[r, 0] - rep_seeds[k, 0]
                dyk = X[r, 1] - rep_seeds[k, 1]
                dzk = X[r, 2] - rep_seeds[k, 2]
                d_k = math.sqrt(dxk * dxk + dyk * dyk + dzk * dzk) - rep_weights[k]
                if k < home_idx:
                    if d_k <= d_home:
                        accept = False
                        break
                else:
                    if d_k < d_home:
                        accept = False
                        break
            out[r] = accept
        return out
    @numba.njit(nogil=True, cache=True)
    def _home_refine_aniso(Xw, reps, M, lam_min, d, per_seed, n_seeds):
        """Metric minimum image for ``AnisotropicTessellation._home_dists``.

        ``d`` (C, N) arrives holding, per point and grain, the distance to
        the Euclidean-nearest image of the seed (the cheap upper bound) and
        is lowered in place wherever another periodic image of that seed is
        nearer in the grain's own metric.  ``reps`` (B*N, 3) are the
        explicit replica seeds, block-major (replica k = block*N + grain),
        the set ``owns`` takes its argmin over; ``Xw`` is wrapped into the
        home cell.

        Exact pruning, never an approximation: for the SPD metric
        ``M = R^T diag(1/s^2) R`` the quadratic form of a displacement r
        obeys ``r^T M r >= lam_min |r|^2`` with ``lam_min = 1/s_max^2``,
        so an image whose Euclidean lower bound ``lam_min |r|^2`` already
        exceeds the current bound squared cannot be nearer and is skipped
        before the 3x3 form is evaluated.  The bound is the grain's own
        current distance (``per_seed``: every column ends exact, as
        ``margin`` needs) or the smallest distance over all grains (an
        argmin, as ``grain_of`` needs: columns of grains that cannot win
        keep their upper bound, which is >= their true distance and
        > the winner's).  The 1e-9 slack on the bound only keeps the test
        conservative against rounding; an image replaces the Euclidean
        one only when it is nearer by more than a relative 1e-12, so the
        bits of every distance that the Euclidean image already gives are
        left as they were.
        """
        n_pts = Xw.shape[0]
        n_rep = reps.shape[0]
        n_blocks = n_rep // n_seeds
        for r in range(n_pts):
            best = d[r, 0]
            for j in range(1, n_seeds):
                if d[r, j] < best:
                    best = d[r, j]
            for j in range(n_seeds):
                dj = d[r, j]
                for b in range(n_blocks):
                    k = b * n_seeds + j
                    dx = Xw[r, 0] - reps[k, 0]
                    dy = Xw[r, 1] - reps[k, 1]
                    dz = Xw[r, 2] - reps[k, 2]
                    bound = dj if per_seed else best
                    if lam_min[j] * (dx * dx + dy * dy + dz * dz) > bound * bound * (1.0 + 1e-9):
                        continue
                    v0 = M[j, 0, 0] * dx + M[j, 0, 1] * dy + M[j, 0, 2] * dz
                    v1 = M[j, 1, 0] * dx + M[j, 1, 1] * dy + M[j, 1, 2] * dz
                    v2 = M[j, 2, 0] * dx + M[j, 2, 1] * dy + M[j, 2, 2] * dz
                    dt = np.sqrt(v0 * dx + v1 * dy + v2 * dz)
                    if dt < dj * (1.0 - 1e-12):
                        dj = dt
                        d[r, j] = dt
                        if dt < best:
                            best = dt
else:  # pragma: no cover - environment without numba
    _owns_kernel_aniso = None
    _owns_kernel_additive = None
    _home_refine_aniso = None


def _build_scan_orders(
    seeds: np.ndarray, rep_seeds: np.ndarray, identity_block: int, n: int
) -> np.ndarray:
    """(n, B*N) int64 scan-order table for the numba owns() kernels.

    Row i visits grain i's own home replica FIRST, then every other
    replica in ascending seed-to-seed distance from ``seeds[i]`` (ties --
    e.g. a symmetric seed layout -- broken by ascending global replica
    index, via ``argsort``'s stable sort over the natural 0..B*N-1
    order). Pure speed heuristic: a competing seed geometrically close to
    seed i is the one most likely to reject a candidate near grain i's
    own cell boundary, so visiting close competitors first maximizes the
    short-circuit hit rate. Provably CANNOT change either kernel's
    returned mask (see their docstrings -- the accept/reject test keys
    off each replica's fixed global index, not scan position).

    Computed once per grain at tessellation construction (O(n) argsorts
    of B*N elements each -- negligible next to field synthesis / the G5
    connectivity check), reused by every subsequent owns() call and every
    fill chunk for that grain.
    """
    n_rep = len(rep_seeds)
    orders = np.empty((n, n_rep), dtype=np.int64)
    for i in range(n):
        home_idx = identity_block * n + i
        d = np.linalg.norm(rep_seeds - seeds[i][None, :], axis=1)
        d[home_idx] = -1.0  # force home to sort first
        orders[i] = np.argsort(d, kind="stable")
    return orders


def _periodic_translations(
    L: np.ndarray, periodic: list[bool]
) -> tuple[np.ndarray, int]:
    """All {-1,0,1}-shift translation vectors on periodic axes (free axes
    get only 0).  Returns (offsets (B,3), identity_block_index)."""
    opts = [([-1.0, 0.0, 1.0] if periodic[ax] else [0.0]) for ax in range(3)]
    blocks = list(iproduct(*opts))
    identity_block = blocks.index((0.0, 0.0, 0.0))
    offsets = np.array(blocks, dtype=np.float64) * L[None, :]
    return offsets, identity_block


class _WeightedBase(Tessellation):
    """Shared scaffolding for the two function-based curved backends."""

    _seeds: np.ndarray
    _L: np.ndarray
    _periodic: list[bool]
    _n: int

    def _init_common(
        self,
        seeds: np.ndarray,
        box_lengths: np.ndarray,
        periodic: list[bool],
    ) -> None:
        self._seeds = np.asarray(seeds, dtype=np.float64)
        self._L = np.asarray(box_lengths, dtype=np.float64)
        self._periodic = list(periodic)
        self._n = len(self._seeds)
        self._r_ws = wigner_seitz_radius(float(np.prod(self._L)), self._n)

        offsets, identity_block = _periodic_translations(self._L, self._periodic)
        # Replica layout: index = block·N + gid  (same convention as flat.py)
        self._rep_seeds = (self._seeds[None, :, :] + offsets[:, None, :]
                           ).reshape(-1, 3)
        self._identity_block = identity_block
        self._adj: list[tuple[int, int]] | None = None
        self._voxel: VoxelGrid | None = None

        # Per-grain scan-order table for the numba owns() kernels (module
        # docstring's "Numba acceleration" section) — cheap (O(n) argsorts
        # of B·N elements), computed unconditionally so toggling
        # GRAINSMITH_NO_NUMBA / _USE_NUMBA at RUNTIME (as the equality
        # tests do) never needs a rebuild of the tessellation.
        self._scan_orders = _build_scan_orders(
            self._seeds, self._rep_seeds, identity_block, self._n)

    def _flat_radii(self) -> np.ndarray:
        """Per-grain flat-Voronoi circumradii (basis for the curved bounds)."""
        from grainsmith.tessellation.flat import FlatTessellation
        ft = FlatTessellation(self._seeds, self._L, self._periodic)
        return np.array([ft.bounding_radius(i) for i in range(self._n)],
                        dtype=np.float64)

    def _min_image(self, diff: np.ndarray) -> np.ndarray:
        """Min-image reduction of (..., 3) difference vectors (periodic axes)."""
        for ax in range(3):
            if self._periodic[ax]:
                diff[..., ax] -= np.round(diff[..., ax] / self._L[ax]) * self._L[ax]
        return diff

    # --- distance kernels supplied by subclasses --------------------------

    def _wdist_home(self, X: np.ndarray) -> np.ndarray:
        """(C, N) generalized distances to the home seeds under min-image."""
        raise NotImplementedError

    def _wdist_replicas(self, X: np.ndarray) -> np.ndarray:
        """(C, B·N) generalized distances to all explicit replicas (no
        min-image — replicas are explicit)."""
        raise NotImplementedError

    # --- shared API implementations ---------------------------------------

    def grain_of(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        result = np.empty(len(X), dtype=np.int32)
        for start in range(0, len(X), _CHUNK):
            d = self._wdist_home(X[start:start + _CHUNK])
            # np.argmin takes the first minimum → lowest grain id on ties
            result[start:start + _CHUNK] = np.argmin(d, axis=1).astype(np.int32)
        return result

    # --- optional numba fast path (module docstring's "Numba
    # acceleration" section) — subclasses that ship a kernel override
    # this; the base implementation (None) means "no fast path, always
    # use the numpy _wdist_replicas/argmin reference below". ---------

    def _owns_numba(self, X: np.ndarray, home_idx: int,
                    scan_order: np.ndarray) -> np.ndarray | None:
        """Return the numba-computed owns() mask for chunk *X*, or None
        if this backend has no kernel / numba is unavailable / the numpy
        path was explicitly requested. Base implementation always
        returns None; :class:`AnisotropicTessellation` and
        :class:`WeightedTessellation` override it."""
        return None

    def owns(self, X: np.ndarray, i: int) -> np.ndarray:
        """Compact home-cell ownership over explicit replicas (§6.8).

        Exact for the same reason as FlatTessellation.owns: the per-replica
        generalized distance is the Euclidean distance (shifted or scaled by
        shift-independent grain quantities), so beyond the {-1,0,1} shells
        it grows monotonically per axis and the replica set always contains
        the global minimizer on the owns-candidate region.  np.argmin's
        first-minimum rule gives the deterministic lowest-replica tie-break.

        Dispatches to a numba short-circuit kernel when available (module
        docstring's "Numba acceleration" section) — same exact semantics,
        proven never to change the returned mask; falls back to the numpy
        reference below when numba is unavailable, disabled
        (``GRAINSMITH_NO_NUMBA``), or the subclass has no kernel.
        """
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        home_idx = self._identity_block * self._n + i
        if _USE_NUMBA:
            scan_order = self._scan_orders[i]
            fast = self._owns_numba(X, home_idx, scan_order)
            if fast is not None:
                return fast
        out = np.empty(len(X), dtype=bool)
        for start in range(0, len(X), _CHUNK):
            d = self._wdist_replicas(X[start:start + _CHUNK])
            out[start:start + _CHUNK] = (np.argmin(d, axis=1) == home_idx)
        return out

    def margin(self, X: np.ndarray, i: int) -> np.ndarray:
        """Signed boundary distance for grain i (Å-scaled, §5).

        margin = (min(min_{j≠i} d_j, d_i^(2)) − d_i) / 2 : positive iff x
        lies in grain i, zero on its boundary, negative outside.  ``d_j`` is
        the distance to the nearest image of grain j and ``d_i^(2)`` the
        distance to the SECOND-nearest image of grain i itself
        (:meth:`_own_image_wdist`): the atom fill cuts a grain against its
        own periodic image (``owns`` lets the identity replica beat every
        replica, the own images included), so that interface is a boundary
        of the home cell like any other.  A value the own image
        does not undercut keeps its bits.  For the additive backend this is
        exactly half the weighted-distance deficit (the weight of the two
        images cancels); for the anisotropic backend distances are
        √(quadratic form) so the value stays Å-scaled."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        out = np.empty(len(X), dtype=np.float64)
        for start in range(0, len(X), _CHUNK):
            Xc = X[start:start + _CHUNK]
            d = self._wdist_home(Xc)
            d_i = d[:, i].copy()
            d[:, i] = np.inf
            d_other = d.min(axis=1)
            d_own = self._own_image_wdist(Xc, i, d_i, d_other)
            out[start:start + _CHUNK] = (np.minimum(d_other, d_own) - d_i) / 2.0
        return out

    def _own_image_wdist(self, X: np.ndarray, i: int, d_i: np.ndarray,
                         d_other: np.ndarray) -> np.ndarray:
        """Generalized distance to the second-nearest periodic image of grain i's own seed,
        wherever it can be below ``d_other`` (elsewhere any value ``>= d_other``); ``d_i`` is the
        distance to the nearest image.  Implemented by each backend."""
        raise NotImplementedError

    def voxel_grid(self):
        """Lazily-built voxel grid of this curved diagram (shared by the
        G5 connectivity check and adjacency)."""
        if self._voxel is None:
            from grainsmith.tessellation.voxel import build_voxel_grid
            self._voxel = build_voxel_grid(self, self._L, "auto",
                                           r_ws=self._r_ws)
        return self._voxel

    def adjacency(self) -> list[tuple[int, int]]:
        """Adjacency measured on the actual curved diagram (voxel grid)."""
        if self._adj is None:
            self._adj = self.voxel_grid().adjacency(self._periodic)
        return list(self._adj)

    @property
    def seeds(self) -> np.ndarray:
        return self._seeds.copy()

    @property
    def n_grains(self) -> int:
        return self._n


class WeightedTessellation(_WeightedBase):
    """Additively-weighted (Johnson-Mehl / Apollonius) tessellation.

    grain_of(x) = argmin_i ( d_per(x, c_i) - w_i )
    where d_per is the periodic Euclidean distance (plain distance, NOT
    squared — squared-minus-weight would be a Laguerre diagram with flat
    faces).  Grain weights w_i ~ N(0, sigma_w²).

    Empty-cell guard: sigma_w ≤ min_seed_distance/6 (§6.6); defaults to
    r_ws/6 when no min_seed_distance is supplied.
    """

    def __init__(
        self,
        seeds: np.ndarray,
        box_lengths: np.ndarray,
        periodic: list[bool],
        weights: np.ndarray | None = None,
        sigma_w: float = 0.0,
        rng: np.random.Generator | None = None,
        min_seed_distance: float | None = None,
        connectivity_check: bool = True,
        *,
        memory_limit_bytes: float | None = None,
        memory_limit_source: str = "config",
    ) -> None:
        # §13: stamp the per-run memory budget FIRST, before the
        # connectivity_check below can build a voxel grid at construction
        # time (see tessellation/base.py's Tessellation.memory_limit_bytes
        # docstring). Only overwrite the class default when the caller
        # actually passed one, so direct construction (tests,
        # analysis/grains.py) keeps the 16 GB class default.
        if memory_limit_bytes is not None:
            self.memory_limit_bytes = memory_limit_bytes
        self.memory_limit_source = memory_limit_source

        self._init_common(seeds, box_lengths, periodic)
        n = self._n

        if weights is not None:
            self._weights = np.asarray(weights, dtype=np.float64)
        elif sigma_w > 0.0:
            limit = (min_seed_distance if min_seed_distance is not None
                     else self._r_ws) / 6.0
            if sigma_w > limit:
                raise ConfigError(
                    f"weight_sigma={sigma_w:.4g} Å > min_seed_distance/6 = "
                    f"{limit:.4g} Å. Reduce weight_sigma to avoid empty cells."
                )
            if rng is None:
                raise ConfigError("rng required when sigma_w > 0")
            self._weights = rng.normal(0.0, sigma_w, size=n)
        else:
            self._weights = np.zeros(n)

        n_blocks = len(self._rep_seeds) // n
        self._rep_weights = np.tile(self._weights, n_blocks)
        self._shell_tree: KDTree | None = None

        flat_r = self._flat_radii()
        w_min = float(np.min(self._weights))
        self._bound_radii = float(np.max(flat_r)) + np.maximum(
            self._weights - w_min, 0.0
        )

        # Gate G5 (§6.6): connectivity + empty-cell guard on the actual
        # weighted diagram.
        if connectivity_check:
            self.voxel_grid().check_connectivity(self._periodic)

    def _wdist_home(self, X: np.ndarray) -> np.ndarray:
        diff = X[:, None, :] - self._seeds[None, :, :]
        diff = self._min_image(diff)
        return np.sqrt(np.sum(diff**2, axis=2)) - self._weights[None, :]

    def _wdist_replicas(self, X: np.ndarray) -> np.ndarray:
        diff = X[:, None, :] - self._rep_seeds[None, :, :]
        return np.sqrt(np.sum(diff**2, axis=2)) - self._rep_weights[None, :]

    def _own_image_wdist(self, X: np.ndarray, i: int, d_i: np.ndarray,
                         d_other: np.ndarray) -> np.ndarray:
        """``d - w_i`` at the second-nearest Euclidean image of seed i: the images of one seed
        carry one weight, so the nearest two in the weighted distance are the Euclidean ones
        (exact closed form, :func:`~grainsmith.tessellation._own_image.second_image_distance`)."""
        return (second_image_distance(X, self._seeds[i], self._L, self._periodic)
                - self._weights[i])

    def _owns_numba(self, X: np.ndarray, home_idx: int,
                    scan_order: np.ndarray) -> np.ndarray | None:
        if _owns_kernel_additive is None:
            return None
        return np.asarray(
            _owns_kernel_additive(X, self._rep_seeds, self._rep_weights,
                                  home_idx, scan_order),
            dtype=bool)

    def _shell_replica_tree(self) -> KDTree:
        """Lazily-built plain (non-periodic) cKDTree over ALL ``B*N``
        periodic replica seeds (``self._rep_seeds``), used only by
        :meth:`gb_shell_lower_bound`'s k-NN certificate.  Built once (the
        replica seed positions never change after construction) and cached
        on the instance."""
        if self._shell_tree is None:
            self._shell_tree = KDTree(self._rep_seeds)
        return self._shell_tree

    def gb_shell_lower_bound(
        self, pos: np.ndarray, grain: np.ndarray, cutoff: float,
        workers: int = 1,
    ) -> np.ndarray:
        """Certified GB-shell lower bound, additive (Johnson-Mehl /
        Apollonius) diagram (see ``Tessellation.gb_shell_lower_bound`` and
        ``tessellation._shell_knn`` for the shared k-NN certificate this
        delegates to).

        Evaluating the replica-aware margin DENSELY over every replica
        costs O(N · B·N) (measured 36.8 s single-threaded at 7.3M atoms x
        140 seeds -- MORE than the overlap round it would accelerate); the
        shared k-NN certificate in ``_shell_knn`` is what makes this cheap.

        ``grain`` is accepted for interface parity with the abstract
        method but UNUSED here: home ownership is determined by the
        queried generalized-distance argmin over replicas, not by each
        atom's recorded grain id.
        """
        return certified_knn_shell_mask(
            pos, self._shell_replica_tree(), self._rep_weights, cutoff,
            workers, k=_SHELL_KNN_K)

    def bounding_radius(self, i: int) -> float:
        return float(self._bound_radii[i])

    def frozen_pair_phi(
        self,
        i: int,
        j: int,
        centres: np.ndarray,
        offsets: np.ndarray,
        *,
        _fields: str = "c2",
    ) -> np.ndarray:
        r"""Smooth frozen-pair level set ``phi(X) = D_j^{r_j}(X) - D_i^{r_i}(X)`` on stencils.

        Equation & sign convention
        --------------------------
        For each sample centre ``p = centres[m]`` (Å), selects periodic shifts
        ``r_i, r_j in {-1, 0, 1}^3 * L`` (0 on free axes) independently minimising

            D_k^r(X) = ||X - s_k - r||_2 - w_k   (Å),

        at ``X = p``, then evaluates ``phi(p + offset) = D_j^{r_j}(p + offset) -
        D_i^{r_i}(p + offset)`` (Å) across all ``K`` stencil ``offsets`` ``(K, 3)``
        (Å), returning ``(M, K)`` float64 with ``phi > 0`` inside grain ``i``.
        Field-free backend: ``_fields="c2"`` and ``_fields="trilinear"`` are
        identical.

        Source: R. Goldman, Comput. Aided Geom. Des. 22(7), 632-658 (2005),
        DOI: 10.1016/j.cagd.2005.06.005.
        """
        if _fields not in ("c2", "trilinear"):
            raise ValueError(f"Unsupported _fields mode {_fields!r}")
        pts = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
        offs = np.asarray(offsets, dtype=np.float64).reshape(-1, 3)
        m, n_st = len(pts), len(offs)
        if m == 0 or n_st == 0:
            return np.empty((m, n_st), dtype=np.float64)

        shifts, _ = _periodic_translations(self._L, self._periodic)
        wi = float(self._weights[i])
        wj = float(self._weights[j])
        di_c = (
            np.linalg.norm(
                pts[:, None, :] - (self._seeds[i][None, :] + shifts)[None, :, :],
                axis=2,
            )
            - wi
        )
        dj_c = (
            np.linalg.norm(
                pts[:, None, :] - (self._seeds[j][None, :] + shifts)[None, :, :],
                axis=2,
            )
            - wj
        )
        ri_rep = np.repeat(shifts[np.argmin(di_c, axis=1)], n_st, axis=0)
        rj_rep = np.repeat(shifts[np.argmin(dj_c, axis=1)], n_st, axis=0)

        X_flat = (pts[:, None, :] + offs[None, :, :]).reshape(-1, 3)
        di = np.linalg.norm(X_flat - (self._seeds[i][None, :] + ri_rep), axis=1) - wi
        dj = np.linalg.norm(X_flat - (self._seeds[j][None, :] + rj_rep), axis=1) - wj
        return (dj - di).reshape(m, n_st)

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()


class AnisotropicTessellation(_WeightedBase):
    """Anisotropic (GBPD) tessellation (§6.6, method M4).

    grain_of(x) = argmin_i (x-c_i)^T M_i (x-c_i)
    M_i = R_i^T diag(1/s_x², 1/s_y², 1/s_z²) R_i
    with independent random shape rotations R_i and per-grain semi-axis
    scalings s ∈ aspect_ratio_range.  Distances used in margin/owns are
    √(quadratic form) so that all reported quantities stay Å-scaled.
    """

    def __init__(
        self,
        seeds: np.ndarray,
        box_lengths: np.ndarray,
        periodic: list[bool],
        metrics: list[np.ndarray] | None = None,
        aspect_ratio_range: tuple[float, float] = (1.0, 2.0),
        rng: np.random.Generator | None = None,
        connectivity_check: bool = True,
        *,
        memory_limit_bytes: float | None = None,
        memory_limit_source: str = "config",
    ) -> None:
        # §13: stamp the per-run memory budget FIRST, before the
        # connectivity_check below can build a voxel grid at construction
        # time (see tessellation/base.py's Tessellation.memory_limit_bytes
        # docstring). Only overwrite the class default when the caller
        # actually passed one, so direct construction (tests,
        # analysis/grains.py) keeps the 16 GB class default.
        if memory_limit_bytes is not None:
            self.memory_limit_bytes = memory_limit_bytes
        self.memory_limit_source = memory_limit_source

        self._init_common(seeds, box_lengths, periodic)
        n = self._n

        if metrics is not None:
            self._M = [np.asarray(m, dtype=np.float64) for m in metrics]
        else:
            if rng is None:
                raise ConfigError("rng required for random anisotropic metrics")
            self._M = self._random_metrics(n, aspect_ratio_range, rng)

        # Stacked (n, 3, 3) metric array + per-replica metric-owner id, for
        # the numba owns() kernel (module docstring's "Numba acceleration"
        # section) — same self._M list, just laid out contiguously for
        # njit consumption. Built unconditionally (cheap: n 3x3 blocks);
        # unused when numba is unavailable/disabled.
        self._M_stack = np.stack(self._M, axis=0)
        n_blocks = len(self._rep_seeds) // n
        self._rep_metric_id = np.tile(np.arange(n, dtype=np.int64), n_blocks)

        # Semi-axis scalings from the metric spectra: eig(M) = 1/s².
        eigs = np.array([np.linalg.eigvalsh(M) for M in self._M])  # (n, 3) asc
        s_max_i = 1.0 / np.sqrt(eigs[:, 0])       # largest semi-axis per grain
        # smallest eigenvalue of M_j = 1/s_max^2: r^T M r >= lam_min |r|^2
        # (exact lower bound used to prune images in _home_refine_aniso)
        self._lam_min = np.ascontiguousarray(eigs[:, 0])
        s_min_global = float(np.min(1.0 / np.sqrt(eigs[:, 2])))

        flat_r = self._flat_radii()
        self._bound_radii = (s_max_i / s_min_global) * float(np.max(flat_r))

        # Provable replica reach (see ``_first_shell_suffices``): the largest
        # semi-axis scaling bounds how far, in Euclidean length, a replica
        # that beats a given metric distance can lie (|r| <= s_max * d), and
        # the seed extent bounds the offset between a point of the home cell
        # and any seed along an axis.
        self._s_max_global = float(np.max(s_max_i))
        self._s_max_col = np.ascontiguousarray(s_max_i)     # per grain (N,)
        lo = self._seeds.min(axis=0)
        hi = self._seeds.max(axis=0)
        # slack for floating-point wrapping (a wrapped coordinate may land
        # 1 ulp outside [0, L))
        self._img_span = np.maximum(self._L - lo, hi) + 1e-9 * self._L
        self._img_hi2 = lo + 2.0 * self._L      # lowest t = +2 image, per axis
        self._img_lo2 = hi - 2.0 * self._L      # highest t = -2 image, per axis
        self._image_sets: dict[tuple[int, int, int], np.ndarray] = {}

        # Gate G5 (§6.6): connectivity + empty-cell guard.
        if connectivity_check:
            self.voxel_grid().check_connectivity(self._periodic)

    @staticmethod
    def _random_metrics(
        n: int,
        aspect_ratio_range: tuple[float, float],
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        from scipy.spatial.transform import Rotation
        metrics = []
        lo, hi = aspect_ratio_range
        for _ in range(n):
            s = rng.uniform(lo, hi, size=3)
            R = Rotation.random(random_state=rng).as_matrix()
            D = np.diag(1.0 / s**2)
            metrics.append(R.T @ D @ R)
        return metrics

    def _metric_dists(self, X: np.ndarray, seeds: np.ndarray,
                      metric_ids: np.ndarray, min_image: bool) -> np.ndarray:
        """(C, len(seeds)) anisotropic distances √((x−c)ᵀ M (x−c))."""
        d = np.empty((len(X), len(seeds)), dtype=np.float64)
        for j in range(len(seeds)):
            dr = X - seeds[j][None, :]
            if min_image:
                dr = self._min_image(dr)
            Mj = self._M[int(metric_ids[j])]
            d[:, j] = np.einsum('ni,ij,nj->n', dr, Mj, dr)
        return np.sqrt(d)

    def _home_dists(self, X: np.ndarray, per_seed: bool) -> np.ndarray:
        """(C, N) metric distance of every point to every grain, taken as
        the minimum over that grain's periodic images — the same replica
        set ``owns`` takes its argmin over.

        Why not the Euclidean minimum image alone (what the additive
        backend uses): there the generalised distance is the Euclidean one
        shifted by a per-grain constant, so the Euclidean-nearest image is
        the nearest in the metric too.  Here every grain has its own
        quadratic form ``M_j = R_j^T diag(1/s^2) R_j`` (``s`` in
        ``aspect_ratio_range``): for an elongated, rotated ellipsoid the
        Euclidean-nearest image of the seed is not always the metric-
        nearest one, so ``d_j`` was overestimated and ``grain_of`` /
        ``margin`` (hence voxel labels, boundary areas, curvature and the
        delete_shallower comparison) could name a different grain from the
        one ``owns`` assigns the atom to.  A point belongs to the grain
        whose image is nearest over *all* periodic images of all seeds,
        each image in its own metric; the per-grain minimum over images
        used here is that same argmin, grouped by grain.

        Replica set and why it suffices: the point is wrapped into the
        home cell (``grain_of`` stays periodic-invariant, as the old
        minimum-image reduction was) and each grain contributes its
        images ``c_j + t*L`` (t in {-1,0,1}^3 on periodic axes), exactly
        ``_rep_seeds``, which ``_wdist_replicas`` and ``owns`` use.  That
        this finite set contains the global minimiser (it equals the set of
        the 27 images around the Euclidean minimum image, and 125 and 343
        images give the same grain) is CERTIFIED per point, not assumed:
        a replica with some ``|t_ax| >= 2`` lies more than ``s_max * d``
        away from the wrapped point unless the point sits within ``s_max * d``
        of the box face, with ``d`` the distance it is compared with and
        ``s_max`` the largest semi-axis scaling (the bound
        ``|r| <= s_max * sqrt(r^T M r)``); see :meth:`_first_shell_suffices`.
        For ``grain_of`` (``per_seed=False``) ``d`` is the best distance over
        all grains and ``s_max`` the global one: only the global minimum has
        to be exact.  For ``margin`` (``per_seed=True``) every column has to
        be exact, so column ``j`` is certified with its OWN distance
        ``d_j`` and its OWN ``s_max_j`` (:meth:`_complete_columns`).
        Entries that fail the certificate (a box thinner than one elongated
        grain, e.g. 20 A beside semi-axes of 10) are completed over every
        image the bound allows (:meth:`_complete_images`), so ``grain_of`` /
        ``margin`` are exact there too and agree with :meth:`owns`, which is
        exact by the same argument.  Certified entries -- all but a few in
        10^3 in boxes where the grains are resolved -- keep the bits of the
        27-image evaluation.  Exact ties go to the lowest grain id.

        Cost: the Euclidean minimum image is evaluated first, exactly as
        before (same operations, so a distance for which it is already
        the nearest image keeps its bits); the other images are then
        tried only where their Euclidean lower bound ``|r|/s_max`` still
        allows them to be nearer (``_home_refine_aniso``).  With
        ``per_seed=True`` every column is exact (``margin``); with
        ``False`` only the winning grain's column is guaranteed exact
        (``grain_of`` is an argmin); the other columns are then upper bounds
        that never undercut the winner.
        """
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        d = self._metric_dists(X, self._seeds, np.arange(self._n), min_image=True)
        Xw = X.copy()
        for ax in range(3):
            if self._periodic[ax]:
                Xw[:, ax] -= np.floor(Xw[:, ax] / self._L[ax]) * self._L[ax]
                # rounding can leave a value of exactly L (e.g. -1e-17)
                Xw[Xw[:, ax] >= self._L[ax], ax] = 0.0
        n = self._n
        if _USE_NUMBA and _home_refine_aniso is not None:
            _home_refine_aniso(Xw, self._rep_seeds, self._M_stack, self._lam_min,
                               d, per_seed, n)
            self._complete_images(Xw, d, per_seed)
            return d
        # numpy reference: every image of every seed (27 per grain)
        n_blocks = len(self._rep_seeds) // n
        reps = self._rep_seeds.reshape(n_blocks, n, 3)
        for j in range(n):
            dr = Xw[:, None, :] - reps[None, :, j, :]              # (C, B, 3)
            q = np.einsum('cbi,ij,cbj->cb', dr, self._M[j], dr)
            dt = np.sqrt(q.min(axis=1))
            better = dt < d[:, j] * (1.0 - 1e-12)
            d[better, j] = dt[better]
        self._complete_images(Xw, d, per_seed)
        return d

    # ------------------------------------------------------------------
    # Provable replica reach
    # ------------------------------------------------------------------
    #
    # Let d be a metric distance a point already has (to some replica).  A
    # replica c + t*L at Euclidean distance |r| from the point has metric
    # distance sqrt(r^T M r) >= |r| / s_max, so it can be at most d away only
    # if |r| <= s_max * d.  Everything below is that one inequality.
    #
    # Which d and which s_max depends on what has to come out exact.
    #  * argmin (``per_seed=False``, ``grain_of``; also ``owns``): only the
    #    global minimum matters.  d = the best distance held, s_max = the
    #    largest over all grains: a replica of ANY grain nearer than d lies
    #    within s_max * d.  The other columns stay upper bounds and cannot
    #    undercut the winner (a column's value is never below its exact
    #    minimum, which is never below the global one).
    #  * every column (``per_seed=True``, ``margin`` and the pair level set
    #    ``margin_i - margin_j`` of gb_mesh / curvature / boundary normals):
    #    column j is the minimum over the replicas of grain j ONLY, so it is
    #    exact iff no replica of grain j outside the evaluated set is nearer
    #    than the d_j held for it.  Such a replica has
    #    sqrt(r^T M_j r) >= |r| / s_max_j, hence |r| <= s_max_j * d_j with
    #    s_max_j = 1/sqrt(lam_min_j) of THAT grain.  The radius is per column
    #    and grows with d_j: certifying the second-best distance with the
    #    global s_max (the previous rule) covers the two nearest columns only,
    #    the columns of rank >= 2 can have a nearer replica beyond it.

    def _image_block(self, reach: tuple[int, int, int]) -> np.ndarray:
        """(B, N, 3) replica positions ``c_j + t*L`` for every integer shift
        ``t`` with ``|t_ax| <= reach[ax]`` on the periodic axes (``t_ax = 0`` on
        free axes), the blocks in lexicographic order of ``t`` -- the order of
        :func:`_periodic_translations` (so reach (1,1,1) IS ``_rep_seeds`` and
        the first-minimum tie rule keeps its meaning).  Cached per reach."""
        got = self._image_sets.get(reach)
        if got is None:
            opts = [list(range(-reach[ax], reach[ax] + 1)) if self._periodic[ax]
                    else [0] for ax in range(3)]
            t = np.array(list(iproduct(*opts)), dtype=np.float64)
            got = self._seeds[None, :, :] + (t * self._L[None, :])[:, None, :]
            self._image_sets[reach] = got
        return got

    def _first_shell_suffices(self, X: np.ndarray, rho: np.ndarray) -> np.ndarray:
        """True where no replica outside the {-1,0,1}^3 block lies within
        Euclidean distance ``rho`` of the point: the nearest replica with some
        ``t_ax >= 2`` is at least ``min_j c_j + 2L - x`` away along that axis
        (``t_ax <= -2``: ``x - (max_j c_j - 2L)``).  Non-finite ``rho`` (no
        distance to certify) counts as sufficient.  ``rho`` is ``(C,)`` (one
        radius per point) or ``(C, k)`` (k radii per point, e.g. one per grain
        column); the result has the shape of ``rho``."""
        ok = np.ones(rho.shape, dtype=bool)
        for ax in range(3):
            if self._periodic[ax]:
                x = X[:, ax].reshape((-1,) + (1,) * (rho.ndim - 1))
                ok &= ((x + rho < self._img_hi2[ax])
                       & (x - rho > self._img_lo2[ax]))
        return ok | ~np.isfinite(rho)

    def _needed_reach(self, rho: np.ndarray) -> np.ndarray:
        """(n, 3) int shift reach that contains every replica within ``rho`` of
        a wrapped point: ``|t_ax| L <= |x - c|_ax + rho <= span + rho``."""
        reach = np.zeros((len(rho), 3), dtype=np.int64)
        for ax in range(3):
            if self._periodic[ax]:
                reach[:, ax] = np.maximum(
                    1, np.floor((self._img_span[ax] + rho) / self._L[ax])
                ).astype(np.int64)
        return reach

    def _complete_images(self, Xw: np.ndarray, d: np.ndarray, per_seed: bool) -> None:
        """Lower, in place, the per-grain distances ``d`` of the entries whose
        {-1,0,1}^3 images are not certified sufficient (``_home_dists`` text).
        Certified entries -- the production regime -- are not touched.

        ``per_seed=False`` (argmin): rows are certified with the best distance
        and the global ``s_max``; an uncertified row is completed in all its
        columns.  ``per_seed=True`` (every column exact): see
        :meth:`_complete_columns`."""
        if not any(self._periodic):
            return
        if per_seed:
            self._complete_columns(Xw, d)
            return
        rho = self._s_max_global * d.min(axis=1) * (1.0 + 1e-9)
        unc = np.flatnonzero(~self._first_shell_suffices(Xw, rho))
        if unc.size == 0:
            return
        reach_rows = self._needed_reach(rho[unc])
        uniq, inv = np.unique(reach_rows, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        for g, reach in enumerate(uniq):
            rows = unc[inv == g]
            for j in range(self._n):
                self._lower_by_images(Xw, d, rows, j,
                                      (int(reach[0]), int(reach[1]), int(reach[2])))

    def _complete_columns(self, Xw: np.ndarray, d: np.ndarray) -> None:
        """Make EVERY column of ``d`` exact (``per_seed=True``).

        Proof.  Let ``d_j`` be the distance held for grain ``j`` at a wrapped
        point (the minimum over the images evaluated so far, hence the metric
        distance to a real replica of ``j``) and ``D_j <= d_j`` the exact
        minimum over all periodic images.  A replica of ``j`` at displacement
        ``r`` has ``sqrt(r^T M_j r) >= |r| sqrt(lam_min_j) = |r| / s_max_j``,
        so if it is nearer than ``d_j`` then ``|r| < s_max_j * d_j = rho_j``.
        (i) If no replica outside the {-1,0,1}^3 block lies within ``rho_j``
        (:meth:`_first_shell_suffices`), every replica nearer than ``d_j``
        is in that block, which ``d_j`` already covers: ``d_j = D_j`` and the
        entry is left alone.
        (ii) Otherwise every replica within ``rho_j`` lies in the image block
        of reach ``_needed_reach(rho_j)``, and the entry ends at
        ``min(d_j, minimum over that block)``; a replica outside the block
        has metric distance > ``d_j``, so this is ``D_j``.  Only these
        (point, grain) entries are evaluated.
        The radius is that of the entry's own column; it does not depend on
        how that column ranks among the N distances.
        """
        n = self._n
        scale = self._s_max_col * (1.0 + 1e-9)
        # columns per block: bounds the (C, block) float temporaries
        blk = max(1, 4_000_000 // max(1, len(Xw)))
        for j0 in range(0, n, blk):
            j1 = min(n, j0 + blk)
            rho = d[:, j0:j1] * scale[j0:j1]
            rr, cc = np.nonzero(~self._first_shell_suffices(Xw, rho))
            if rr.size == 0:
                continue
            key = np.column_stack([self._needed_reach(rho[rr, cc]), cc + j0])
            uniq, inv = np.unique(key, axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            order = np.argsort(inv, kind="stable")
            cuts = np.cumsum(np.bincount(inv, minlength=len(uniq)))[:-1]
            for k, sel in zip(uniq, np.split(order, cuts), strict=True):
                self._lower_by_images(Xw, d, rr[sel], int(k[3]),
                                      (int(k[0]), int(k[1]), int(k[2])))

    def _lower_by_images(self, Xw: np.ndarray, d: np.ndarray, rows: np.ndarray,
                         j: int, reach: tuple[int, int, int]) -> None:
        """Lower ``d[rows, j]`` in place to the metric minimum over the images
        of grain ``j`` with ``|t_ax| <= reach[ax]`` (only where nearer than the
        held value by more than a relative 1e-12, like every other image
        evaluation here)."""
        reps = self._image_block(reach)[:, j, :]                  # (B, 3)
        step = max(1, 2_000_000 // len(reps))
        for s in range(0, len(rows), step):
            r = rows[s:s + step]
            dr = Xw[r][:, None, :] - reps[None, :, :]
            q = np.einsum('cbi,ij,cbj->cb', dr, self._M[j], dr)
            dt = np.sqrt(q.min(axis=1))
            better = dt < d[r, j] * (1.0 - 1e-12)
            d[r[better], j] = dt[better]

    def _wdist_home(self, X: np.ndarray) -> np.ndarray:
        return self._home_dists(X, per_seed=True)

    def grain_of(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        result = np.empty(len(X), dtype=np.int32)
        for start in range(0, len(X), _CHUNK):
            d = self._home_dists(X[start:start + _CHUNK], per_seed=False)
            # np.argmin takes the first minimum -> lowest grain id on ties
            result[start:start + _CHUNK] = np.argmin(d, axis=1).astype(np.int32)
        return result

    def _wdist_replicas(self, X: np.ndarray) -> np.ndarray:
        n_blocks = len(self._rep_seeds) // self._n
        ids = np.tile(np.arange(self._n), n_blocks)
        return self._metric_dists(X, self._rep_seeds, ids, min_image=False)

    def _owns_numba(self, X: np.ndarray, home_idx: int,
                    scan_order: np.ndarray) -> np.ndarray | None:
        if _owns_kernel_aniso is None:
            return None
        return np.asarray(
            _owns_kernel_aniso(X, self._rep_seeds, self._rep_metric_id,
                              self._M_stack, home_idx, scan_order),
            dtype=bool)

    def owns(self, X: np.ndarray, i: int) -> np.ndarray:
        """Compact home-cell ownership, exact for any unwrapped query.

        The shared implementation (``_WeightedBase.owns``: argmin over the
        {-1,0,1}^3 images around the ORIGIN, numba or numpy) can only REJECT
        correctly in general: a replica of that set beating the home image is
        a genuine replica, so ``False`` is final.  An acceptance is exact only
        if no replica outside the set can be nearer, i.e. none lies within
        ``s_max * d_home`` of the query (the query lies several box lengths
        from the home cell when ``bounding_radius(i)`` is large, and under a
        rotated, elongated metric the true competitor can sit outside the
        block -- the same torus point was then owned by several (grain, image)
        pairs).  Accepted rows that are not certified by
        :meth:`_first_shell_suffices` are re-decided by :meth:`_owns_exact`;
        every other row keeps the shared implementation's answer bit-for-bit.
        """
        mask = super().owns(X, i)
        if not any(self._periodic) or not mask.any():
            return mask
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        acc = np.flatnonzero(mask)
        dr = X[acc] - self._seeds[i][None, :]
        d_home = np.sqrt(np.einsum('ni,ij,nj->n', dr, self._M[i], dr))
        rho = self._s_max_global * d_home * (1.0 + 1e-9)
        unc = ~self._first_shell_suffices(X[acc], rho)
        if unc.any():
            mask[acc[unc]] = self._owns_exact(X[acc[unc]], i, d_home[unc])
        return mask

    def _owns_exact(self, X: np.ndarray, i: int, d_home: np.ndarray) -> np.ndarray:
        """Exact ownership of the unwrapped rows ``X`` by the home image of
        grain ``i`` (``d_home`` = metric distance of each row to it): the row
        is wrapped by the integer shift ``k`` into the home cell, where the
        home image is ``(i, t = -k)``, and that image must be the first-minimum
        over every image the bound allows.  The first-minimum tie rule is the
        lowest replica index in the block-major order of :meth:`_image_block`,
        i.e. the order ``_WeightedBase.owns`` uses."""
        n = self._n
        L = self._L
        k = np.zeros((len(X), 3), dtype=np.int64)
        P = X.copy()
        for ax in range(3):
            if self._periodic[ax]:
                kk = np.floor(X[:, ax] / L[ax])
                p = X[:, ax] - kk * L[ax]
                over = p >= L[ax]                 # rounding at the upper edge
                p[over] -= L[ax]
                kk[over] += 1.0
                P[:, ax] = p
                k[:, ax] = kk.astype(np.int64)
        out = np.zeros(len(X), dtype=bool)

        # (a) cheap exact rejection against the first shell of the WRAPPED
        # point: any genuine replica strictly nearer than the home image
        # settles the row (and keeps the reach below bounded by the local
        # scale instead of by how far the query lies from the home cell).
        reps1 = self._image_block((int(self._periodic[0]), int(self._periodic[1]),
                                   int(self._periodic[2])))
        d_min = self._nearest_image_dist(P, reps1)
        cand = np.flatnonzero(d_min >= d_home * (1.0 - 1e-12))
        if cand.size == 0:
            return out

        # (b) rows still standing: argmin over every image within s_max * d_home
        rho = self._s_max_global * d_home[cand] * (1.0 + 1e-9)
        reach_rows = self._needed_reach(rho)
        reach_rows = np.maximum(reach_rows, np.abs(k[cand]))   # home image in set
        uniq, inv = np.unique(reach_rows, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        for g, reach in enumerate(uniq):
            sel = cand[inv == g]
            reps3 = self._image_block((int(reach[0]), int(reach[1]), int(reach[2])))
            n_blocks = len(reps3)
            block = np.zeros(len(sel), dtype=np.int64)
            for ax in range(3):
                size = 2 * int(reach[ax]) + 1 if self._periodic[ax] else 1
                block = block * size + (-k[sel, ax] + int(reach[ax]))
            home_idx = block * n + i
            step = max(1, 4_000_000 // (n_blocks * n))
            for s in range(0, len(sel), step):
                rows = sel[s:s + step]
                dist = np.empty((len(rows), n_blocks, n), dtype=np.float64)
                for j in range(n):
                    dr = P[rows][:, None, :] - reps3[None, :, j, :]
                    dist[:, :, j] = np.sqrt(
                        np.einsum('cbi,ij,cbj->cb', dr, self._M[j], dr))
                win = np.argmin(dist.reshape(len(rows), -1), axis=1)
                out[rows] = (win == home_idx[s:s + step])
        return out

    def _nearest_image_dist(self, P: np.ndarray, reps3: np.ndarray) -> np.ndarray:
        """Metric distance of each row of ``P`` to the nearest of the replicas
        ``reps3`` (B, N, 3), each in its own grain's metric."""
        out = np.full(len(P), np.inf)
        step = max(1, 2_000_000 // len(reps3))
        for s in range(0, len(P), step):
            blk = P[s:s + step]
            best = out[s:s + step]
            for j in range(self._n):
                dr = blk[:, None, :] - reps3[None, :, j, :]
                q = np.einsum('cbi,ij,cbj->cb', dr, self._M[j], dr)
                best = np.minimum(best, np.sqrt(q.min(axis=1)))
            out[s:s + step] = best
        return out

    def nearest_image_shift(self, X: np.ndarray, i: int) -> np.ndarray:
        """Integer image shifts ``s`` (``(n, 3)`` float64, 0 on free axes) such that ``Y = X + s * L``
        is the periodic image of ``X`` nearest to the seed of grain ``i`` **in grain i's own metric**.

        This is the image in which the compact home cell of grain ``i`` (:meth:`owns`) contains
        ``X``, whenever ``X`` is in the cell at all: the home cell is the set where the replica
        ``(i, t = 0)`` is the first minimum of ``sqrt((x - c)^T M (x - c))`` over every replica, so
        ``(i, 0)`` is in particular the nearest replica of grain ``i`` itself.  For a point OUTSIDE the
        cell it is the image next to the cell (the replica of ``i`` that comes nearest to winning),
        so it is continuous across a boundary of the cell.  The Euclidean minimum image about the
        seed is NOT that image once the metric is elongated and rotated (the home cell of a
        high-aspect-ratio grain reaches several box lengths from its seed), which is why
        ``TwinSampledTessellation`` asks this method instead of rounding ``(x - c) / L``.

        Exact, not heuristic: let ``d0`` be the metric distance to the Euclidean minimum image.  A
        replica nearer than ``d0`` lies within the Euclidean radius ``rho = s_max,i * d0`` (the bound
        ``|r| <= s_max * sqrt(r^T M r)`` of :meth:`_home_dists`), i.e. within ``|n_ax| <= (rho +
        |dr_ax|) / L`` image steps of it; the images of that block are searched and no other can be
        nearer.  A row whose block is empty (the common case: a mild anisotropy, a point near the
        seed) keeps the Euclidean image, and an image replaces it only when it is nearer by more than a
        relative 1e-12 (the rule of :meth:`_home_dists`), so a point for which the Euclidean image is
        the metric minimum returns ``-round((x - c) / L)`` bit for bit.  Ties between two other images
        go to the first in lexicographic order of the step ``n``."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        L = self._L
        per = np.asarray(self._periodic)
        c = self._seeds[i]
        Mi = self._M[i]
        s = np.where(per, -np.round((X - c) / L), 0.0)
        dr = (X + s * L) - c
        q0 = np.einsum('ni,ij,nj->n', dr, Mi, dr)
        d0 = np.sqrt(q0)
        rho = self._s_max_col[i] * d0 * (1.0 + 1e-9)
        reach = np.floor((rho[:, None] + np.abs(dr)) / L + 1e-9).astype(np.int64)
        reach[:, ~per] = 0
        todo = np.flatnonzero(reach.max(axis=1) > 0)
        if todo.size == 0:
            return s
        uniq, inv = np.unique(reach[todo], axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        for g, r in enumerate(uniq):
            rows = todo[inv == g]
            grid = np.array(np.meshgrid(*[np.arange(-int(r[ax]), int(r[ax]) + 1) for ax in range(3)],
                                        indexing="ij")).reshape(3, -1).T.astype(np.float64)
            step = max(1, 2_000_000 // len(grid))
            for a in range(0, len(rows), step):
                rr = rows[a:a + step]
                d = dr[rr][:, None, :] + grid[None, :, :] * L
                q = np.einsum('cbi,ij,cbj->cb', d, Mi, d)
                best = np.argmin(q, axis=1)
                dt = np.sqrt(q[np.arange(len(rr)), best])
                better = dt < d0[rr] * (1.0 - 1e-12)
                s[rr[better]] += grid[best[better]]
        return s

    def _own_image_wdist(self, X: np.ndarray, i: int, d_i: np.ndarray,
                         d_other: np.ndarray) -> np.ndarray:
        """Metric distance to the second-nearest periodic image of seed i, in grain i's own metric,
        exact wherever it is below ``d_other`` (``+inf`` where it provably is not).

        Bound: ``|r| <= s_max * sqrt(r^T M r)`` (:meth:`_home_dists`).  The nearest image ``r_1`` has
        ``|r_1| <= s_max * d_i``, and every other image ``r_1 + n L`` (``n != 0`` on the periodic
        axes) is at Euclidean length ``>= L_min - s_max * d_i``, hence at metric distance
        ``>= (L_min - s_max * d_i) / s_max``: where that is ``>= d_other`` the own image cannot undercut
        the other grains and ``+inf`` is returned (the margin keeps its bits).  Elsewhere every image
        nearer than ``D = min(d_other, D27)`` is searched, ``D27`` the second-smallest distance over the
        27 images about the Euclidean minimum image (an upper bound of the true second distance): an
        image within ``D`` lies within the Euclidean radius ``s_max * D``, i.e. within ``|n_ax| <=
        (s_max * D + |dr_ax|) / L_ax`` steps of the minimum image, and the second-smallest distance over
        that block is the true one whenever it is below ``D``."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(X), np.inf)
        per = np.asarray(self._periodic, dtype=bool)
        if not per.any() or len(X) == 0:
            return out
        L = self._L
        s_max = float(self._s_max_col[i])
        Mi = self._M[i]
        l_min = float(np.min(L[per]))
        lower = (l_min - s_max * np.asarray(d_i, dtype=np.float64)) / s_max
        todo = np.flatnonzero(lower < d_other)
        if todo.size == 0:
            return out
        dr = X[todo] - self._seeds[i][None, :]
        for ax in range(3):
            if per[ax]:
                dr[:, ax] -= np.round(dr[:, ax] / L[ax]) * L[ax]
        steps = [np.arange(-1, 2) if per[ax] else np.zeros(1) for ax in range(3)]
        g27 = np.array(np.meshgrid(*steps, indexing="ij")).reshape(3, -1).T.astype(np.float64)
        d27 = np.empty((len(todo), len(g27)))
        for a in range(0, len(todo), _CHUNK):
            r = dr[a:a + _CHUNK][:, None, :] + g27[None, :, :] * L
            d27[a:a + _CHUNK] = np.sqrt(np.einsum('cbi,ij,cbj->cb', r, Mi, r))
        d27.sort(axis=1)
        second = d27[:, 1]
        D = np.minimum(np.asarray(d_other, dtype=np.float64)[todo], second)
        reach = np.floor((s_max * D[:, None] * (1.0 + 1e-9) + np.abs(dr)) / L + 1e-9).astype(np.int64)
        reach[:, ~per] = 0
        reach[:, per] = np.maximum(reach[:, per], 1)
        far = np.flatnonzero(reach.max(axis=1) > 1)
        if far.size:
            uniq, inv = np.unique(reach[far], axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            for g, rch in enumerate(uniq):
                rows = far[inv == g]
                grid = np.array(np.meshgrid(*[np.arange(-int(rch[ax]), int(rch[ax]) + 1)
                                              for ax in range(3)], indexing="ij")
                                ).reshape(3, -1).T.astype(np.float64)
                step = max(1, 2_000_000 // len(grid))
                for a in range(0, len(rows), step):
                    rr = rows[a:a + step]
                    r = dr[rr][:, None, :] + grid[None, :, :] * L
                    q = np.sort(np.einsum('cbi,ij,cbj->cb', r, Mi, r), axis=1)
                    second[rr] = np.sqrt(q[:, 1])
        out[todo] = second
        return out

    def gb_shell_lower_bound(
        self, pos: np.ndarray, grain: np.ndarray, cutoff: float,
        workers: int = 1,
    ) -> None:
        """No certified GB-shell bound: the anisotropic generalized distance
        ``sqrt((x-c)^T M (x-c))`` has Lipschitz constant ``1/s_min``
        (``s_min`` the smallest semi-axis scaling across all grains, from
        the metric spectrum), which is ``> 1`` for any non-degenerate
        aspect ratio (see ``AnisotropicTessellation``'s docstring:
        ``aspect_ratio_range`` defaults to ``(1.0, 2.0)``). A Lipschitz-1
        margin filter applied to a Lipschitz-(1/s_min) distance can
        OVERESTIMATE the true Euclidean margin and silently drop atoms
        whose true pair partner lies outside the shell. Always returns
        ``None`` (unchanged full-N overlap behaviour)."""
        return None

    def bounding_radius(self, i: int) -> float:
        return float(self._bound_radii[i])

    def frozen_pair_phi(
        self,
        i: int,
        j: int,
        centres: np.ndarray,
        offsets: np.ndarray,
        *,
        _fields: str = "c2",
    ) -> np.ndarray:
        r"""Smooth frozen-pair level set ``phi(X) = D_j^{r_j}(X) - D_i^{r_i}(X)`` on stencils.

        Equation & sign convention
        --------------------------
        For each sample centre ``p = centres[m]`` (Å), selects periodic shifts
        ``r_i, r_j in {-1, 0, 1}^3 * L`` (0 on free axes) independently minimising

            D_k^r(X) = sqrt((X - s_k - r)^T M_k (X - s_k - r))   (Å),

        at ``X = p``, then evaluates ``phi(p + offset) = D_j^{r_j}(p + offset) -
        D_i^{r_i}(p + offset)`` (Å) across all ``K`` stencil ``offsets`` ``(K, 3)``
        (Å), returning ``(M, K)`` float64 with ``phi > 0`` inside grain ``i``.
        Field-free backend: ``_fields="c2"`` and ``_fields="trilinear"`` are
        identical.

        Sources: A. Alpers et al., J. Appl. Crystallogr. 48, 598-609 (2015),
        DOI: 10.1107/S1600576715002216; R. Goldman, Comput. Aided Geom. Des.
        22(7), 632-658 (2005), DOI: 10.1016/j.cagd.2005.06.005.
        """
        if _fields not in ("c2", "trilinear"):
            raise ValueError(f"Unsupported _fields mode {_fields!r}")
        pts = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
        offs = np.asarray(offsets, dtype=np.float64).reshape(-1, 3)
        m, n_st = len(pts), len(offs)
        if m == 0 or n_st == 0:
            return np.empty((m, n_st), dtype=np.float64)

        shifts, _ = _periodic_translations(self._L, self._periodic)
        mi = self._M[i]
        mj = self._M[j]
        dri_c = pts[:, None, :] - (self._seeds[i][None, :] + shifts)[None, :, :]
        drj_c = pts[:, None, :] - (self._seeds[j][None, :] + shifts)[None, :, :]
        di_c = np.sqrt(np.einsum("mbi,ij,mbj->mb", dri_c, mi, dri_c))
        dj_c = np.sqrt(np.einsum("mbi,ij,mbj->mb", drj_c, mj, drj_c))
        ri_rep = np.repeat(shifts[np.argmin(di_c, axis=1)], n_st, axis=0)
        rj_rep = np.repeat(shifts[np.argmin(dj_c, axis=1)], n_st, axis=0)

        X_flat = (pts[:, None, :] + offs[None, :, :]).reshape(-1, 3)
        dri = X_flat - (self._seeds[i][None, :] + ri_rep)
        drj = X_flat - (self._seeds[j][None, :] + rj_rep)
        di = np.sqrt(np.einsum("mi,ij,mj->m", dri, mi, dri))
        dj = np.sqrt(np.einsum("mi,ij,mj->m", drj, mj, drj))
        return (dj - di).reshape(m, n_st)
