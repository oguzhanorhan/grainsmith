"""Analysis-only C² cubic B-spline reconstruction of cell-centred 3D grid fields.

Used strictly by ``frozen_pair_phi`` during boundary-curvature evaluation
(``grainsmith.analysis.curvature``) so 19-point central-difference curvature
stencils do not differentiate across the C¹ grid-plane gradient kinks of the
trilinear field interpolants. Structure generation (``grain_of``, ``owns``,
``margin``, connectivity repair, and atomistic cuts) never reads this module
and remains purely trilinear.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter, spline_filter1d


class CubicBSplineField3D:
    r"""Interpolating C² cubic B-spline on a cell-centred 3D orthogonal grid.

    Equation & registration
    -----------------------
    Grid node ``j = (j_0, j_1, j_2)`` with ``j_a in {0, ..., N_a - 1}`` sits at
    the voxel centre ``x_a = (j_a + 0.5) * h_a`` where ``h_a = L_a / N_a``
    (identical registration to ``WarpTessellation._interpolate_u`` and
    ``perturbed._interpolate_scalar_field``). Mapping lab coordinate ``x_a`` (Å)
    to continuous index coordinate

        t_a(x_a) = (x_a / L_a) * N_a - 0.5

    places the grid samples at integer indices ``t_a = 0, ..., N_a - 1``. The
    B-spline expansion

        f(x) = sum_{k_0, k_1, k_2} c[k_0, k_1, k_2]
               * beta_3(t_0(x_0) - k_0)
               * beta_3(t_1(x_1) - k_1)
               * beta_3(t_2(x_2) - k_2),

    with ``beta_3`` the centred cubic B-spline basis function, reproduces every
    grid value ``f((j + 0.5) * h) = F[j]`` when ``c`` is precomputed by 1D cubic
    cardinal-spline filtering along each axis (``order=3``), yielding a globally
    ``C^2`` field with ``O(h^4)`` accuracy on smooth periodic data.

    Per-axis boundary conditions
    ----------------------------
    - Periodic axis (``periodic[a] == True``): ``mode="grid-wrap"`` enforces the
      true ``N_a``-sample period ``t_a + N_a ≡ t_a`` (unlike ``mode="wrap"``,
      which aliases sample ``N_a - 1`` onto sample ``0``), and ``t_a`` is reduced
      modulo ``N_a`` before evaluation.
    - Free axis (``periodic[a] == False``): ``mode="nearest"`` clamps the
      B-spline coefficients outside the grid (``c_k = c_0`` for ``k < 0`` and
      ``c_k = c_{N_a - 1}`` for ``k >= N_a``) with ``t_a`` left unclipped.
      Keeping ``t_a`` unclipped preserves ``C^2`` continuity across the outermost
      sample planes ``x_a = 0.5 * h_a`` (``t_a = 0``) and ``x_a = L_a - 0.5 * h_a``
      (``t_a = N_a - 1``). Inside the box ``[0, L_a]``, the ``C^2`` field differs
      from the trilinear edge-clamp only in the ``h_a / 2`` wall collars outside
      the outermost sample planes (``x_a in [0, 0.5 * h_a)`` and
      ``(L_a - 0.5 * h_a, L_a]``, part of the transition band ``t_a in (-1, 0)``
      and ``(N_a - 1, N_a)``), and becomes strictly constant (equal to ``c_0`` or
      ``c_{N_a - 1}``) for ``t_a <= -1`` (``x_a <= -0.5 * h_a``) and
      ``t_a >= N_a`` (``x_a >= L_a + 0.5 * h_a``).

    Because ``scipy.ndimage.spline_filter`` and ``map_coordinates`` accept only a
    single boundary-mode string across all three axes, mixed periodicity filters
    each axis separately via ``spline_filter1d`` and pads only the free axes of
    ``c`` with ``(2, 3)`` edge-replicated ghost slices so a single
    ``map_coordinates(..., mode="grid-wrap")`` call evaluates both periodic and
    clamped axes without touching the padded boundary on free axes.

    Units & assumptions
    -------------------
    ``X`` and ``box_lengths`` are in Å (``box_lengths > 0``); ``field`` and the
    returned values carry the field's native units (Å for warp displacement
    components ``u_alpha``, dimensionless unit-RMS for ``perturbed_distance``
    scalar fields ``eta_c``). Assumes an orthogonal box with ``field.ndim == 3``.

    Source
    ------
    M. Unser, "Splines: A Perfect Fit for Signal and Image Processing",
    IEEE Signal Process. Mag. 16(6), 22-38 (1999), DOI: 10.1109/79.799930.
    """

    def __init__(
        self,
        field: np.ndarray,
        box_lengths: np.ndarray,
        periodic: Sequence[bool],
    ) -> None:
        if field.ndim != 3:
            raise ValueError(f"CubicBSplineField3D expects a 3D array, got shape {field.shape!r}")
        if len(periodic) != 3:
            raise ValueError(f"periodic must have length 3, got {list(periodic)!r}")
        self._L = np.asarray(box_lengths, dtype=np.float64).copy()
        self._periodic: tuple[bool, bool, bool] = (
            bool(periodic[0]),
            bool(periodic[1]),
            bool(periodic[2]),
        )
        self._shape: tuple[int, int, int] = (
            int(field.shape[0]),
            int(field.shape[1]),
            int(field.shape[2]),
        )

        f64 = np.asarray(field, dtype=np.float64)
        if all(self._periodic):
            self._mode = "all_periodic"
            self._coeffs = spline_filter(
                f64,
                order=3,
                output=np.float64,
                mode="grid-wrap",
            )
        elif not any(self._periodic):
            self._mode = "all_free"
            self._coeffs = spline_filter(
                f64,
                order=3,
                output=np.float64,
                mode="nearest",
            )
        else:
            self._mode = "mixed"
            coeffs = f64.copy()
            for ax in range(3):
                ax_mode = "grid-wrap" if self._periodic[ax] else "nearest"
                coeffs = spline_filter1d(
                    coeffs,
                    order=3,
                    axis=ax,
                    output=np.float64,
                    mode=ax_mode,
                )
            pad_width = tuple(
                (0, 0) if self._periodic[ax] else (2, 3)
                for ax in range(3)
            )
            self._coeffs = np.pad(coeffs, pad_width, mode="edge")

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the C² cubic B-spline at lab positions ``X`` ``(M, 3)`` (Å)."""
        pts = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        n_pts = len(pts)
        if n_pts == 0:
            return np.empty(0, dtype=np.float64)

        coords = np.empty((3, n_pts), dtype=np.float64)
        if self._mode == "all_periodic":
            for ax in range(3):
                n_ax = self._shape[ax]
                coords[ax] = (pts[:, ax] / self._L[ax] * n_ax - 0.5) % n_ax
            return np.asarray(
                map_coordinates(
                    self._coeffs,
                    coords,
                    order=3,
                    mode="grid-wrap",
                    prefilter=False,
                ),
                dtype=np.float64,
            )

        if self._mode == "all_free":
            for ax in range(3):
                n_ax = self._shape[ax]
                coords[ax] = pts[:, ax] / self._L[ax] * n_ax - 0.5
            return np.asarray(
                map_coordinates(
                    self._coeffs,
                    coords,
                    order=3,
                    mode="nearest",
                    prefilter=False,
                ),
                dtype=np.float64,
            )

        for ax in range(3):
            n_ax = self._shape[ax]
            t = pts[:, ax] / self._L[ax] * n_ax - 0.5
            if self._periodic[ax]:
                coords[ax] = t % n_ax
            else:
                coords[ax] = np.clip(t, -1.0, float(n_ax)) + 2.0
        return np.asarray(
            map_coordinates(
                self._coeffs,
                coords,
                order=3,
                mode="grid-wrap",
                prefilter=False,
            ),
            dtype=np.float64,
        )
