"""Verification tests for frozen-pair boundary curvature and analysis-only C² fields (A1).

Covers:
1. Planar two-grain fixture at grids 32 and 64 (ridge elimination and O(h) max|H| decay);
2. Exact equality ``phi_min(p) = phi_pair(p)`` (both in Å) on brute-force mutual-competitor
   boundary samples (>= 95 % mutual) across additive, anisotropic, perturbed_distance, and
   warp over flat and power (plus direct ``frozen_pair_phi`` verification on field-free
   backends, and the O(1) gradient scale of the public flat-warp level set);
3. Periodic 40 Å bicrystal 2-torus Gauss-Bonnet zero target on warp (grid 64) and
   perturbed_distance self_affine (grid 96);
4. ``CubicBSplineField3D`` node reproduction, periodicity, 4th-order Fourier convergence,
   and free-axis coefficient clamping (``mode="nearest"``);
5. Bit-identity of ``grain_of``, ``owns``, and ``margin`` at 1000 probe points before and
   after ``analyze_curvature`` (``jobs=1`` and ``jobs=2``) on warp and perturbed runs;
6. ``summary.csv`` / ``global_curvature_rows`` reporting of ``curvature,estimator``
   (``exact``, ``frozen_pair_c2``, ``margin``) and ``curvature,g5_repaired_samples``;
7. Periodic anisotropic ``G21`` grid convergence between grids 32 and 64.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from grainsmith.analysis.curvature import (
    _STENCIL,
    analyze_curvature,
    global_curvature_rows,
    per_grain_gauss_bonnet,
)
from grainsmith.constants import MEMORY_HARD_LIMIT_BYTES
from grainsmith.rng import make_rng
from grainsmith.seeding import seed_grains, wigner_seitz_radius
from grainsmith.tessellation._c2_field import CubicBSplineField3D
from grainsmith.tessellation.base import Tessellation
from grainsmith.tessellation.flat import FlatTessellation
from grainsmith.tessellation.perturbed import PerturbedDistanceTessellation, _eta_at
from grainsmith.tessellation.power import PowerTessellation
from grainsmith.tessellation.single import SingleCrystalTessellation
from grainsmith.tessellation.voxel import build_voxel_grid
from grainsmith.tessellation.warp import WarpTessellation
from grainsmith.tessellation.weighted import AnisotropicTessellation, WeightedTessellation

FOUR_PI = 4.0 * math.pi
PER = [True, True, True]
_L_BOX = 40.0
_BOX = np.full(3, _L_BOX, dtype=np.float64)

# Same tilted two-grain planar geometry as tests/test_review3_wp9b_curvature_voxel.py.
_PLANAR_SEEDS = np.array([[12.0, 14.0, 17.0], [27.0, 25.0, 22.0]], dtype=np.float64)
_BICRYSTAL_SEEDS = np.array([[20.0, 20.0, 10.0], [20.0, 20.0, 30.0]], dtype=np.float64)
_SHIFTS_27 = (
    np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)), dtype=np.float64)
    * _BOX[None, :]
)


# ---------------------------------------------------------------------------
# 1. Planar two-grain fixture at grids 32 and 64
# ---------------------------------------------------------------------------


def test_planar_two_grain_curvature_vanishes_and_max_h_converges():
    tess = WeightedTessellation(
        _PLANAR_SEEDS,
        _BOX,
        PER,
        weights=np.zeros(2, dtype=np.float64),
        connectivity_check=False,
    )
    max_h: dict[int, float] = {}
    for n_grid in (32, 64):
        vg = build_voxel_grid(tess, _BOX, grid_size=n_grid)
        tess._adj = vg.adjacency(PER)
        res = analyze_curvature(tess, _BOX, PER, vg=vg)
        assert res.estimator == "frozen_pair_c2"
        pc = res.pairs[(0, 1)]
        w = pc.integration_weights
        assert float(np.max(np.abs(pc.K))) < 1e-3
        assert abs(float(np.sum(w * pc.K))) < 0.1 * FOUR_PI
        max_h[n_grid] = float(np.max(np.abs(pc.H)))

    assert max_h[64] <= 0.6 * max_h[32]


# ---------------------------------------------------------------------------
# 2. Frozen pair == library surface on brute-force mutual competitor branches
# ---------------------------------------------------------------------------


def _eval_replica_distances_27(
    tess: Tessellation,
    pts: np.ndarray,
) -> np.ndarray:
    """Return ``(M, n_grains, 27)`` trilinear per-replica distances ``D[m, g, s]``."""
    m = len(pts)
    n_grains = tess.n_grains
    n_shifts = len(_SHIFTS_27)
    D = np.empty((m, n_grains, n_shifts), dtype=np.float64)

    if isinstance(tess, PerturbedDistanceTessellation):
        for g in range(n_grains):
            eta_g = _eta_at(
                np.full(m, g, dtype=np.int64),
                pts,
                tess._color_of_grain,
                tess._fields,
                _BOX,
                PER,
                tess._grid_shape,
            )
            dr = pts[:, None, :] - (tess._seeds[g][None, :] + _SHIFTS_27)[None, :, :]
            D[:, g, :] = np.linalg.norm(dr, axis=2) - tess._amplitude * eta_g[:, None]
        return D

    if isinstance(tess, WarpTessellation):
        y = pts + tess._displacement(pts)
        base = tess._base
    else:
        y = pts
        base = tess

    for g in range(n_grains):
        dr = y[:, None, :] - (base.seeds[g][None, :] + _SHIFTS_27)[None, :, :]
        if isinstance(base, PowerTessellation):
            D[:, g, :] = np.einsum("mbi,mbi->mb", dr, dr) - float(base._weights[g])
        elif isinstance(base, FlatTessellation):
            D[:, g, :] = np.einsum("mbi,mbi->mb", dr, dr)
        elif isinstance(base, WeightedTessellation):
            D[:, g, :] = np.linalg.norm(dr, axis=2) - float(base._weights[g])
        elif isinstance(base, AnisotropicTessellation):
            D[:, g, :] = np.sqrt(np.einsum("mbi,ij,mbj->mb", dr, base._M[g], dr))
        else:
            raise TypeError(f"Unsupported backend in helper: {type(base).__name__}")
    return D


def _g5_touched_mask_bruteforce(
    tess: PerturbedDistanceTessellation,
    X: np.ndarray,
) -> np.ndarray:
    if tess._override_labels is None or len(X) == 0:
        return np.zeros(len(X), dtype=bool)
    assert tess._override_h is not None and tess._override_shape is not None
    Xw = tess._fold_periodic(X)[1]
    h = tess._override_h
    shape = tess._override_shape
    vidx = [
        np.clip(np.floor(Xw[:, ax] / h[ax]).astype(np.int64), 0, shape[ax] - 1)
        for ax in range(3)
    ]
    return np.asarray(tess._touched_mask[vidx[0], vidx[1], vidx[2]], dtype=bool)


# Axis-neighbour columns of the 19-point stencil (+e_a, -e_a), as in analysis.curvature.
_STENCIL_P = {0: 1, 1: 3, 2: 5}
_STENCIL_M = {0: 2, 1: 4, 2: 6}


def _check_frozen_pair_matches_margin(
    tess: Tessellation,
    *,
    check_public_c2_direct: bool = False,
    collect_public_grad: bool = False,
) -> tuple[float, float, float, np.ndarray]:
    """Return ``(mutual_fraction, max_rel_trilinear, max_rel_public_c2, grad_norms)``.

    ``grad_norms`` holds ``|grad phi|`` of the public ``frozen_pair_phi`` (central
    differences on the 19-point stencil, grid step ``vg.h_vec``) on the mutual samples
    when ``collect_public_grad`` is set, else it is empty.
    """
    vg = build_voxel_grid(tess, _BOX, grid_size=32)
    faces = vg.gb_face_samples(PER)
    offsets_19 = _STENCIL * np.asarray(vg.h_vec, dtype=np.float64)[None, :]
    zero_offset = np.zeros((1, 3), dtype=np.float64)
    n_grains = tess.n_grains
    n_shifts = len(_SHIFTS_27)

    is_plane_warp = isinstance(tess, WarpTessellation) and isinstance(
        tess._base, FlatTessellation
    )
    h_vec = np.asarray(vg.h_vec, dtype=np.float64)
    grad_norms: list[np.ndarray] = []
    rep_flat: np.ndarray | None = None
    if is_plane_warp:
        assert isinstance(tess, WarpTessellation)
        rep_flat = (tess._base.seeds[:, None, :] + _SHIFTS_27[None, :, :]).reshape(
            n_grains * n_shifts, 3
        )

    n_mutual = 0
    n_total = 0
    max_rel_lin = 0.0
    max_rel_pub = 0.0

    for (i, j), (pts, _areas) in faces.items():
        m = len(pts)
        if m == 0:
            continue
        n_total += m
        D = _eval_replica_distances_27(tess, pts)
        ri_idx = np.argmin(D[:, i, :], axis=1)
        rj_idx = np.argmin(D[:, j, :], axis=1)
        D_flat = D.reshape(m, n_grains * n_shifts)

        mutual = np.zeros(m, dtype=bool)
        for row_m in range(m):
            id_i = i * n_shifts + int(ri_idx[row_m])
            id_j = j * n_shifts + int(rj_idx[row_m])
            if rep_flat is not None:
                di_s = np.linalg.norm(rep_flat - rep_flat[id_i], axis=1)
                di_s[id_i] = 1.0
                mi_cand = (D_flat[row_m] - D_flat[row_m, id_i]) / (2.0 * di_s)
                mi_cand[id_i] = np.inf

                dj_s = np.linalg.norm(rep_flat - rep_flat[id_j], axis=1)
                dj_s[id_j] = 1.0
                mj_cand = (D_flat[row_m] - D_flat[row_m, id_j]) / (2.0 * dj_s)
                mj_cand[id_j] = np.inf

                comp_i = int(np.argmin(mi_cand))
                comp_j = int(np.argmin(mj_cand))
            else:
                ti = D_flat[row_m].copy()
                ti[id_i] = np.inf
                comp_i = int(np.argmin(ti))

                tj = D_flat[row_m].copy()
                tj[id_j] = np.inf
                comp_j = int(np.argmin(tj))
            mutual[row_m] = (comp_i == id_j) and (comp_j == id_i)

        if isinstance(tess, PerturbedDistanceTessellation):
            mutual &= ~_g5_touched_mask_bruteforce(tess, pts)

        nm = int(np.count_nonzero(mutual))
        n_mutual += nm
        if nm == 0:
            continue

        pts_m = pts[mutual]
        phi_min = tess.margin(pts_m, i) - tess.margin(pts_m, j)

        phi_pair_lin = tess.frozen_pair_phi(  # type: ignore[attr-defined]
            i, j, pts_m, zero_offset, _fields="trilinear"
        )[:, 0]

        scale = np.maximum(np.maximum(np.abs(phi_min), np.abs(phi_pair_lin)), 1e-30)
        rel_lin = float(np.max(np.abs(phi_min - phi_pair_lin) / scale))
        max_rel_lin = max(max_rel_lin, rel_lin)

        if check_public_c2_direct:
            phi_pair_pub = tess.frozen_pair_phi(  # type: ignore[attr-defined]
                i, j, pts_m, offsets_19
            )[:, 0]
            scale_pub = np.maximum(
                np.maximum(np.abs(phi_min), np.abs(phi_pair_pub)), 1e-30
            )
            rel_pub = float(np.max(np.abs(phi_min - phi_pair_pub) / scale_pub))
            max_rel_pub = max(max_rel_pub, rel_pub)

        if collect_public_grad:
            phi_st = tess.frozen_pair_phi(i, j, pts_m, offsets_19)  # type: ignore[attr-defined]
            grad = np.stack(
                [
                    (phi_st[:, _STENCIL_P[a]] - phi_st[:, _STENCIL_M[a]]) / (2.0 * h_vec[a])
                    for a in range(3)
                ],
                axis=1,
            )
            grad_norms.append(np.linalg.norm(grad, axis=1))

    assert n_total > 0
    grad_out = np.concatenate(grad_norms) if grad_norms else np.empty(0, dtype=np.float64)
    return n_mutual / n_total, max_rel_lin, max_rel_pub, grad_out


def _four_grain_seeds() -> tuple[np.ndarray, float]:
    rng = make_rng(7)
    msd = float(wigner_seitz_radius(float(np.prod(_BOX)), 4))
    seeds = seed_grains(4, _BOX, PER, rng.seeding, min_seed_distance=0.8 * msd)
    return seeds, msd


@pytest.mark.parametrize(
    "backend",
    ["additive", "anisotropic", "perturbed_distance", "warp_flat", "warp_power"],
)
def test_frozen_pair_matches_library_surface_on_mutual_branches(backend: str):
    seeds, msd = _four_grain_seeds()
    rng = make_rng(17)
    field_free = backend in ("additive", "anisotropic")

    if backend == "additive":
        tess: Tessellation = WeightedTessellation(
            seeds,
            _BOX,
            PER,
            sigma_w=msd / 10.0,
            rng=rng.sizes,
            min_seed_distance=msd,
            connectivity_check=True,
        )
    elif backend == "anisotropic":
        tess = AnisotropicTessellation(
            seeds,
            _BOX,
            PER,
            aspect_ratio_range=(1.0, 2.0),
            rng=rng.sizes,
            connectivity_check=True,
        )
    elif backend == "perturbed_distance":
        tess = PerturbedDistanceTessellation(
            seeds,
            _BOX,
            PER,
            amplitude=0.25,
            min_seed_distance=msd,
            rng=rng.fields,
            connectivity_check=True,
            spectrum="self_affine",
            hurst=0.9,
            l_min=5.0,
            l_max=13.0,
        )
    elif backend == "warp_flat":
        tess = WarpTessellation(
            FlatTessellation(seeds, _BOX, PER),
            _BOX,
            PER,
            amplitude=0.5,
            correlation_length=10.0,
            min_seed_distance=msd,
            rng=rng.fields,
            connectivity_check=True,
            spectrum="gaussian",
        )
    else:
        pow_base = PowerTessellation(
            seeds,
            _BOX,
            PER,
            weights=np.array([4.0, -3.0, 2.0, -3.0], dtype=np.float64),
        )
        tess = WarpTessellation(
            pow_base,
            _BOX,
            PER,
            amplitude=0.5,
            correlation_length=10.0,
            min_seed_distance=msd,
            rng=rng.fields,
            connectivity_check=True,
            spectrum="gaussian",
        )

    mutual_frac, max_rel_lin, max_rel_pub, grad_norms = _check_frozen_pair_matches_margin(
        tess,
        check_public_c2_direct=field_free,
        collect_public_grad=(backend == "warp_flat"),
    )
    assert mutual_frac >= 0.95
    assert max_rel_lin <= 1e-9
    if field_free:
        assert max_rel_pub <= 1e-9
    if backend == "warp_flat":
        # phi is in Å (O(1) margin-difference scale), not Å²: |grad phi| ~ 2.
        assert len(grad_norms) > 0
        assert 1.5 <= float(np.median(grad_norms)) <= 2.5


# ---------------------------------------------------------------------------
# 3. Periodic bicrystal 2-torus Gauss-Bonnet zero target
# ---------------------------------------------------------------------------


def _bicrystal_sheet_integrals(tess: Tessellation, n_grid: int) -> tuple[float, float]:
    vg = build_voxel_grid(tess, _BOX, grid_size=n_grid)
    if isinstance(tess, PerturbedDistanceTessellation):
        tess._adjacency = vg.adjacency(PER)
    res = analyze_curvature(tess, _BOX, PER, vg=vg)
    assert res.estimator == "frozen_pair_c2"
    pc = res.pairs[(0, 1)]
    w = pc.integration_weights
    z = pc.points[:, 2]
    mask_mid = (z >= 10.0) & (z < 30.0)
    assert np.any(mask_mid) and np.any(~mask_mid)
    s_mid = float(np.sum(w[mask_mid] * pc.K[mask_mid]))
    s_seam = float(np.sum(w[~mask_mid] * pc.K[~mask_mid]))
    return s_mid, s_seam


def test_periodic_bicrystal_warp_gauss_bonnet_vanishes():
    msd = float(wigner_seitz_radius(float(np.prod(_BOX)), 2))
    base = FlatTessellation(_BICRYSTAL_SEEDS, _BOX, PER)
    wt = WarpTessellation(
        base,
        _BOX,
        PER,
        amplitude=0.75,
        correlation_length=10.0,
        min_seed_distance=msd,
        rng=make_rng(1).fields,
        connectivity_check=True,
        spectrum="gaussian",
    )
    s_mid, s_seam = _bicrystal_sheet_integrals(wt, n_grid=64)
    assert abs(s_mid) < 0.01 * FOUR_PI
    assert abs(s_seam) < 0.01 * FOUR_PI


def test_periodic_bicrystal_perturbed_self_affine_gauss_bonnet_vanishes():
    msd = float(wigner_seitz_radius(float(np.prod(_BOX)), 2))
    pt = PerturbedDistanceTessellation(
        _BICRYSTAL_SEEDS,
        _BOX,
        PER,
        amplitude=0.25,
        min_seed_distance=msd,
        rng=make_rng(1).fields,
        connectivity_check=True,
        spectrum="self_affine",
        hurst=0.9,
        l_min=5.0,
        l_max=13.0,
    )
    s_mid, s_seam = _bicrystal_sheet_integrals(pt, n_grid=96)
    assert abs(s_mid) < 0.05 * FOUR_PI
    assert abs(s_seam) < 0.05 * FOUR_PI


# ---------------------------------------------------------------------------
# 4. C² cubic B-spline reconstruction
# ---------------------------------------------------------------------------


def test_c2_reconstruction_nodes_periodicity_fourier_and_free_axis_clamp():
    rng = make_rng(101).fields
    n_grid = 32
    f_rand = rng.standard_normal((n_grid, n_grid, n_grid))
    h = _BOX / n_grid
    axes_nodes = [(np.arange(n_grid) + 0.5) * h[ax] for ax in range(3)]
    xx, yy, zz = np.meshgrid(*axes_nodes, indexing="ij")
    node_pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    # (a) Reproduces grid values at the nodes to 1e-12 across periodic/free/mixed boxes.
    for per_cfg in ([True, True, True], [False, False, False], [True, False, True]):
        sp = CubicBSplineField3D(f_rand, _BOX, per_cfg)
        vals = sp(node_pts).reshape(f_rand.shape)
        assert float(np.max(np.abs(vals - f_rand))) <= 1e-12

    # (b) Exact periodicity on periodic axes (seam bit-identity + shift invariance).
    sp_per = CubicBSplineField3D(f_rand, _BOX, PER)
    seam_pts = rng.uniform(0.0, _L_BOX, size=(256, 3))
    for ax in range(3):
        p0 = seam_pts.copy()
        p0[:, ax] = 0.0
        p1 = seam_pts.copy()
        p1[:, ax] = _BOX[ax]
        np.testing.assert_array_equal(sp_per(p0), sp_per(p1))

    box_dyad = np.array([32.0, 32.0, 32.0], dtype=np.float64)
    sp_dyad = CubicBSplineField3D(f_rand, box_dyad, PER)
    pts_dyad = np.floor(rng.uniform(0.0, 32.0, size=(256, 3)) * 64.0) / 64.0
    np.testing.assert_array_equal(sp_dyad(pts_dyad), sp_dyad(pts_dyad + box_dyad))
    assert float(np.max(np.abs(sp_per(seam_pts) - sp_per(seam_pts + _BOX)))) <= 1e-12

    # Periodic axes of a mixed [True, False, True] box remain periodic.
    sp_mix = CubicBSplineField3D(f_rand, _BOX, [True, False, True])
    for ax in (0, 2):
        shift = np.zeros(3, dtype=np.float64)
        shift[ax] = _BOX[ax]
        assert float(np.max(np.abs(sp_mix(seam_pts) - sp_mix(seam_pts + shift)))) <= 1e-12

    # (c) Single-Fourier-mode L_inf error drops >= 12x from 32^3 to 64^3.
    probe = rng.uniform(0.0, _L_BOX, size=(2000, 3))

    def exact_fourier(X: np.ndarray) -> np.ndarray:
        return (
            np.sin(2.0 * math.pi * X[:, 0] / _L_BOX + 0.3)
            * np.cos(2.0 * math.pi * 2.0 * X[:, 1] / _L_BOX - 0.7)
            * np.sin(2.0 * math.pi * X[:, 2] / _L_BOX + 1.1)
        )

    y_exact = exact_fourier(probe)
    errs: dict[int, float] = {}
    for ng in (32, 64):
        hg = _L_BOX / ng
        xs = (np.arange(ng) + 0.5) * hg
        gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
        fg = exact_fourier(
            np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        ).reshape(ng, ng, ng)
        errs[ng] = float(np.max(np.abs(CubicBSplineField3D(fg, _BOX, PER)(probe) - y_exact)))
    assert errs[32] / errs[64] >= 12.0

    # (d) Free-axis coefficient clamping (mode="nearest", t unclipped):
    #     constant for t <= -1 (x <= -0.5*h) and t >= N (x >= L + 0.5*h),
    #     and C^2 across the outermost sample planes t = 0 and t = N - 1.
    for sp_free_y in (
        CubicBSplineField3D(f_rand, _BOX, [False, False, False]),
        sp_mix,
    ):
        hy = float(h[1])
        # Constant outside t <= -1 and t >= N along free axis y (ax=1)
        t_lo = np.array([-3.5, -2.0, -1.25, -1.0], dtype=np.float64)
        x_lo = (t_lo + 0.5) * hy
        pts_lo = np.column_stack([np.full(len(x_lo), 13.7), x_lo, np.full(len(x_lo), 21.3)])
        v_lo = sp_free_y(pts_lo)
        np.testing.assert_allclose(v_lo, v_lo[-1], rtol=0.0, atol=1e-13)

        t_hi = np.array([n_grid, n_grid + 0.25, n_grid + 1.5, n_grid + 4.0], dtype=np.float64)
        x_hi = (t_hi + 0.5) * hy
        pts_hi = np.column_stack([np.full(len(x_hi), 13.7), x_hi, np.full(len(x_hi), 21.3)])
        v_hi = sp_free_y(pts_hi)
        np.testing.assert_allclose(v_hi, v_hi[0], rtol=0.0, atol=1e-13)

        # C^2 continuity across outermost sample planes y = 0.5*h (t = 0) and y = L - 0.5*h (t = N - 1)
        eps = 1e-4 * hy
        for y_plane in (0.5 * hy, _L_BOX - 0.5 * hy):
            d2_vals = []
            for y0 in (y_plane - 2.0 * eps, y_plane, y_plane + 2.0 * eps):
                q = np.array(
                    [[13.7, y0 - eps, 21.3], [13.7, y0, 21.3], [13.7, y0 + eps, 21.3]],
                    dtype=np.float64,
                )
                vq = sp_free_y(q)
                d2_vals.append((vq[2] - 2.0 * vq[1] + vq[0]) / (eps * eps))
            np.testing.assert_allclose(d2_vals[0], d2_vals[1], rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(d2_vals[2], d2_vals[1], rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# 5. Structure untouched & jobs-invariance
# ---------------------------------------------------------------------------


def test_structure_queries_bit_identical_before_and_after_analyze_curvature():
    seeds, msd = _four_grain_seeds()
    probe_pts = make_rng(2026).seeding.uniform(-10.0, 50.0, size=(1000, 3))

    wt = WarpTessellation(
        FlatTessellation(seeds, _BOX, PER),
        _BOX,
        PER,
        amplitude=0.5,
        correlation_length=10.0,
        min_seed_distance=msd,
        rng=make_rng(31).fields,
        connectivity_check=True,
        spectrum="gaussian",
    )
    pt = PerturbedDistanceTessellation(
        seeds,
        _BOX,
        PER,
        amplitude=0.8,
        min_seed_distance=msd,
        rng=make_rng(32).fields,
        connectivity_check=True,
        spectrum="self_affine",
        hurst=0.9,
        l_min=5.0,
        l_max=13.0,
    )

    for tess in (wt, pt):
        g_before = tess.grain_of(probe_pts).tobytes()
        owns_before = [tess.owns(probe_pts, g).tobytes() for g in range(tess.n_grains)]
        margin_before = [tess.margin(probe_pts, g).tobytes() for g in range(tess.n_grains)]

        vg = tess.voxel_grid
        res1 = analyze_curvature(tess, _BOX, PER, vg=vg, jobs=1)
        res2 = analyze_curvature(tess, _BOX, PER, vg=vg, jobs=2)

        assert res1.estimator == res2.estimator == "frozen_pair_c2"
        assert res1.g5_repaired_samples == res2.g5_repaired_samples
        assert res1.n_raw == res2.n_raw
        assert res1.n_dropped == res2.n_dropped
        assert set(res1.pairs) == set(res2.pairs)
        for key, pc1 in res1.pairs.items():
            pc2 = res2.pairs[key]
            assert pc1.points.tobytes() == pc2.points.tobytes()
            assert pc1.areas.tobytes() == pc2.areas.tobytes()
            assert pc1.H.tobytes() == pc2.H.tobytes()
            assert pc1.K.tobytes() == pc2.K.tobytes()
            assert pc1.integration_weights.tobytes() == pc2.integration_weights.tobytes()

        assert tess.grain_of(probe_pts).tobytes() == g_before
        for g in range(tess.n_grains):
            assert tess.owns(probe_pts, g).tobytes() == owns_before[g]
            assert tess.margin(probe_pts, g).tobytes() == margin_before[g]


# ---------------------------------------------------------------------------
# 6. Estimator and G5 summary rows
# ---------------------------------------------------------------------------


class _SphereStubTess(Tessellation):
    """Minimal curved Tessellation subclass without ``frozen_pair_phi``."""

    memory_limit_bytes = MEMORY_HARD_LIMIT_BYTES

    def __init__(self, r: float = 12.0, box_l: float = 40.0) -> None:
        self._r = r
        self._center = np.full(3, box_l / 2.0, dtype=np.float64)
        self._seeds = np.array(
            [[box_l / 2.0, box_l / 2.0, box_l / 2.0], [2.0, 2.0, 2.0]],
            dtype=np.float64,
        )

    def _dist(self, X: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.asarray(X, dtype=np.float64).reshape(-1, 3) - self._center, axis=1)

    def grain_of(self, X: np.ndarray) -> np.ndarray:
        return np.where(self._dist(X) < self._r, 0, 1).astype(np.int32)

    def owns(self, X: np.ndarray, i: int) -> np.ndarray:
        d = self._dist(X)
        return (d < self._r) if i == 0 else (d >= self._r)

    def margin(self, X: np.ndarray, i: int) -> np.ndarray:
        d = self._dist(X)
        return (self._r - d) if i == 0 else (d - self._r)

    def adjacency(self) -> list[tuple[int, int]]:
        return [(0, 1)]

    def bounding_radius(self, i: int) -> float:
        return 40.0

    @property
    def seeds(self) -> np.ndarray:
        return self._seeds.copy()

    @property
    def n_grains(self) -> int:
        return 2


def test_estimator_and_g5_repaired_samples_rows():
    # (a) Perturbed run with genuine G5-repaired boundary samples -> frozen_pair_c2 + exact count.
    seeds, msd = _four_grain_seeds()
    pt = PerturbedDistanceTessellation(
        seeds,
        _BOX,
        PER,
        amplitude=1.25,
        min_seed_distance=msd,
        rng=make_rng(20260611).fields,
        connectivity_check=True,
        spectrum="self_affine",
        hurst=0.9,
        l_min=5.0,
        l_max=13.0,
    )
    assert pt.reassigned_fraction > 0.0
    vg_pt = pt.voxel_grid
    res_pt = analyze_curvature(pt, _BOX, PER, vg=vg_pt)
    brute_g5 = sum(
        int(np.count_nonzero(_g5_touched_mask_bruteforce(pt, pc.points)))
        for pc in res_pt.pairs.values()
        if len(pc.points)
    )
    assert brute_g5 > 0
    rows_pt = dict((k, v) for (_, k, v) in global_curvature_rows(res_pt))
    assert rows_pt["estimator"] == "frozen_pair_c2"
    assert rows_pt["g5_repaired_samples"] == brute_g5

    # (b) Stub tessellation without frozen_pair_phi -> margin, 0.
    stub = _SphereStubTess()
    vg_stub = build_voxel_grid(stub, _BOX, grid_size=24)
    res_stub = analyze_curvature(stub, _BOX, PER, vg=vg_stub)
    rows_stub = dict((k, v) for (_, k, v) in global_curvature_rows(res_stub))
    assert rows_stub["estimator"] == "margin"
    assert rows_stub["g5_repaired_samples"] == 0

    # (c) WarpTessellation wrapping an unsupported base -> NotImplementedError falls back to margin.
    wt_stub = WarpTessellation(
        stub,
        _BOX,
        PER,
        amplitude=0.3,
        correlation_length=10.0,
        min_seed_distance=10.0,
        rng=make_rng(5).fields,
        connectivity_check=False,
        spectrum="gaussian",
    )
    vg_wt_stub = build_voxel_grid(wt_stub, _BOX, grid_size=24)
    res_wt_stub = analyze_curvature(wt_stub, _BOX, PER, vg=vg_wt_stub)
    rows_wt_stub = dict((k, v) for (_, k, v) in global_curvature_rows(res_wt_stub))
    assert rows_wt_stub["estimator"] == "margin"
    assert rows_wt_stub["g5_repaired_samples"] == 0

    # (d) Sampled curved twin tessellation -> margin, 0.
    import importlib.util

    if importlib.util.find_spec("skimage") is not None:
        from scipy.spatial.transform import Rotation

        from grainsmith.orientation.quaternion import matrix_to_quat
        from grainsmith.tessellation.twins.params import CroftonParams, TwinParams
        from grainsmith.tessellation.twins.sampled import (
            TwinSampledTessellation,
            build_sampled,
        )

        rng_t = make_rng(42)
        parent_t = WarpTessellation(
            FlatTessellation(seeds, _BOX, PER),
            _BOX,
            PER,
            amplitude=0.4,
            correlation_length=10.0,
            min_seed_distance=msd,
            rng=rng_t.fields,
            connectivity_check=True,
            spectrum="gaussian",
        )
        rot_t = Rotation.random(len(seeds), random_state=rng_t.orientation).as_matrix()
        quats_t = np.array([matrix_to_quat(r) for r in rot_t], dtype=np.float64)
        twin_res = build_sampled(
            parent_t,
            quats_t,
            TwinParams(a=3.615, f3_target=0.2, crofton=CroftonParams(n_lines=1000)),
            rng_t.twins,
            _BOX,
        )
        twin_tess = twin_res.tess
        assert isinstance(twin_tess, TwinSampledTessellation)
        vg_t = build_voxel_grid(twin_tess, _BOX, grid_size=24)
        res_t = analyze_curvature(twin_tess, _BOX, PER, vg=vg_t)
        rows_t = dict((k, v) for (_, k, v) in global_curvature_rows(res_t))
        assert rows_t["estimator"] == "margin"
        assert rows_t["g5_repaired_samples"] == 0

    # (e) Flat and empty-adjacency paths -> exact, 0.
    flat = FlatTessellation(seeds, _BOX, PER)
    res_flat = analyze_curvature(flat, _BOX, PER, vg=None)
    rows_flat = dict((k, v) for (_, k, v) in global_curvature_rows(res_flat))
    assert rows_flat["estimator"] == "exact"
    assert rows_flat["g5_repaired_samples"] == 0

    single = SingleCrystalTessellation(_BOX, PER)
    res_single = analyze_curvature(single, _BOX, PER, vg=None)
    rows_single = dict((k, v) for (_, k, v) in global_curvature_rows(res_single))
    assert rows_single["estimator"] == "exact"
    assert rows_single["g5_repaired_samples"] == 0


# ---------------------------------------------------------------------------
# 7. Periodic anisotropic G21 convergence (aspect ratio <= 2.5)
# ---------------------------------------------------------------------------


def test_anisotropic_g21_converges_between_grids_32_and_64():
    rng = make_rng(11)
    msd = float(wigner_seitz_radius(float(np.prod(_BOX)), 6))
    seeds = seed_grains(6, _BOX, PER, rng.seeding, min_seed_distance=0.8 * msd)
    aniso = AnisotropicTessellation(
        seeds,
        _BOX,
        PER,
        aspect_ratio_range=(1.0, 2.0),
        rng=rng.sizes,
        connectivity_check=True,
    )
    g21_worst: dict[int, float] = {}
    for n_grid in (32, 64):
        vg = build_voxel_grid(aniso, _BOX, grid_size=n_grid)
        aniso._adj = vg.adjacency(PER)
        res = analyze_curvature(aniso, _BOX, PER, vg=vg)
        assert res.estimator == "frozen_pair_c2"
        g21_worst[n_grid] = float(np.max(np.abs(per_grain_gauss_bonnet(res, aniso.n_grains))))

    assert g21_worst[64] > 0.0
    assert abs(g21_worst[64] - g21_worst[32]) / g21_worst[64] < 0.05
