"""Voxel-path curvature at image/neighbour switches, and the imported-grid
window contracts of ``VoxelTessellation``.

* Level-set curvature next to a ridge of the pair field.  ``margin()`` is a
  minimum over competing seeds / periodic images, so φ = margin_i − margin_j
  has C⁰ ridges where the minimising competitor switches.  A 19-point stencil
  that straddles such a ridge differentiates across the kink: a planar
  boundary (exact H = K = 0) acquires O(1/h) – O(1/h²) curvature there, and
  the per-grain Gauss–Bonnet integral does not converge.  The stencils that
  stay on one branch are exact.  (The ridge defect itself is an open design
  question: an exact cure needs the pair-specific smooth level set from the
  tessellation classes, see the xfail below.)
* ``VoxelTessellation`` margin is the voxel-centre distance transform of a
  label staircase: it is not differentiable into a curvature.
* ``VoxelTessellation.owns`` windows carry the same ``SINGLE_WINDOW_TOL``
  band as ``SingleCrystalTessellation`` and ``fill_grain``: a commensurate
  atom plane sitting exactly on a periodic window edge or on a free wall is
  owned exactly once, not zero or two times.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from grainsmith.analysis.curvature import _STENCIL, analyze_curvature
from grainsmith.atoms.fill import fill_grain
from grainsmith.errors import GrainsmithError
from grainsmith.qa import free_wall_weighted_count, gate_g8_atom_count
from grainsmith.tessellation.voxel import build_voxel_grid
from grainsmith.tessellation.voxel_import import VoxelTessellation
from grainsmith.tessellation.weighted import WeightedTessellation

PER = [True, True, True]
_SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float64)

# two seeds at general positions: the periodic Voronoi cells are polyhedra, so
# every (0, 1) boundary face is planar (exact H = K = 0) and tilted against
# the voxel grid
_L_BOX = 40.0
_SEEDS = np.array([[12.0, 14.0, 17.0], [27.0, 25.0, 22.0]])


def _two_grain(weights):
    return WeightedTessellation(
        _SEEDS, np.full(3, _L_BOX), PER, weights=np.asarray(weights, float),
        connectivity_check=False)


def _branch_keys(X, i, weights):
    """Identity of the competitor that decides ``margin_i`` at each point:
    the nearest image of seed i, and the nearest other seed (with its image)
    or the second-nearest own image — brute force over 27 images."""
    n = len(_SEEDS)
    d = np.empty((len(X), n, 27))
    for k in range(n):
        for s, sh in enumerate(_SHIFTS):
            d[:, k, s] = (np.linalg.norm(X - _SEEDS[k] - sh * _L_BOX, axis=1)
                          - weights[k])
    rows = np.arange(len(X))
    own_img = np.argmin(d[:, i, :], axis=1)
    per_grain = d.min(axis=2)
    per_img = d.argmin(axis=2)
    per_grain[:, i] = np.inf
    other = np.argmin(per_grain, axis=1)
    d_other = per_grain[rows, other]
    second_own = np.sort(d[:, i, :], axis=1)[:, 1]
    own2_img = np.argsort(d[:, i, :], axis=1)[:, 1]
    key = np.where(second_own < d_other, 1000 + own2_img,
                   other * 27 + per_img[rows, other])
    return own_img * 100000 + key


def _curvature_samples(n_grid, weights):
    """(K, H, straddles) at every (0, 1) voxel-face sample; *straddles* marks
    the samples whose stencil crosses a switch of the minimising competitor
    of margin_0 or margin_1."""
    tess = _two_grain(weights)
    box = np.full(3, _L_BOX)
    vg = build_voxel_grid(tess, box, grid_size=n_grid)
    res = analyze_curvature(tess, box, PER, vg=vg)
    pc = res.pairs[(0, 1)]
    pts, _ = vg.gb_face_samples(PER)[(0, 1)]
    assert len(pts) == len(pc.K), "this fixture has no degenerate samples"
    X = (pts[:, None, :] + _STENCIL * vg.h_vec).reshape(-1, 3)
    straddles = np.zeros(len(pts), dtype=bool)
    for g in (0, 1):
        keys = _branch_keys(X, g, weights).reshape(len(pts), 19)
        straddles |= (keys != keys[:, :1]).any(axis=1)
    return pc, straddles


@pytest.mark.parametrize("n_grid", [32, 64])
def test_planar_boundary_curvature_vanishes_on_samples_that_stay_on_one_branch(
        n_grid):
    """Where the whole stencil lies on the branch of the two seeds that
    define the boundary, the planar face has H = K = 0 to roundoff (and the
    ridge-crossing samples are what carries the spurious curvature)."""
    pc, straddles = _curvature_samples(n_grid, [0.0, 0.0])
    assert straddles.any() and (~straddles).sum() > 1000
    assert np.abs(pc.K[~straddles]).max() < 1e-4
    assert np.abs(pc.H[~straddles]).max() < 1e-2
    # every unit of the (non-zero) total sits on a stencil that crosses a ridge
    w = pc.integration_weights
    assert abs(float(np.sum(w[~straddles] * pc.K[~straddles]))) < 1e-2
    assert abs(float(np.sum(w[straddles] * pc.K[straddles]))) > 4 * np.pi


@pytest.mark.xfail(strict=True, reason=(
    "open: the stencil differentiates across a ridge of margin_i - margin_j "
    "(competitor switch), so a planar boundary next to a triple line gets "
    "O(1/h) .. O(1/h^2) curvature; the exact cure needs a pair-specific "
    "smooth level set from the tessellation classes"))
@pytest.mark.parametrize("n_grid", [32, 64])
def test_planar_boundary_has_no_spurious_curvature_at_ridges(n_grid):
    pc, _ = _curvature_samples(n_grid, [0.0, 0.0])
    assert np.abs(pc.K).max() < 1e-3
    assert abs(float(np.sum(pc.integration_weights * pc.K))) < 0.1 * 4 * np.pi


# ---------------------------------------------------------------------------
# an imported label field has no differentiable margin
# ---------------------------------------------------------------------------


def _ball_labels(n, box_edge=60.0, radius=20.0):
    h = box_edge / n
    xs = (np.arange(n) + 0.5) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    r = np.sqrt((X - box_edge / 2) ** 2 + (Y - box_edge / 2) ** 2
                + (Z - box_edge / 2) ** 2)
    return (r > radius).astype(np.int32), np.full(3, box_edge)


def test_curvature_of_an_imported_label_field_is_refused():
    """K of a voxelised sphere came out ~1/h^2 too large (33x, 130x, 500x at
    32, 64, 128 voxels; exact 1/R^2): the margin is the distance transform of
    a staircase.  The config rejects the combination; the analysis API must
    not return those numbers either."""
    labels, box = _ball_labels(32)
    tess = VoxelTessellation(labels, box, PER)
    with pytest.raises(GrainsmithError, match="label"):
        analyze_curvature(tess, box, PER, vg=tess.voxel_grid)


# ---------------------------------------------------------------------------
# ownership windows of an imported field
# ---------------------------------------------------------------------------

_A_SC = 3.615
_M_CELLS = 4                      # box = 4 cells: commensurate with the lattice


def _single_grain_field(per, n_vox=12):
    box = np.full(3, _M_CELLS * _A_SC)
    return VoxelTessellation(np.zeros((n_vox,) * 3, dtype=np.int32), box, per), box


def _fill_sc(tess, box, per, grain=0):
    A = _A_SC * np.eye(3)
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    rng = np.random.Generator(np.random.PCG64(1))
    return fill_grain(grain, tess, np.zeros((1, 3)), ["Fe"], [None], A, q_id,
                      box, per, rng)


def test_free_wall_planes_of_a_commensurate_lattice_are_both_kept():
    """Simple-cubic lattice commensurate with a box that is free along every
    axis: both wall planes (0 and L) of each axis belong to the crystal,
    (m + 1)^3 atoms.  float64 rounding puts a plane at -9e-16 or L + 9e-16,
    which a strict 0 <= x <= L cut (outside fill's SINGLE_WINDOW_TOL band)
    dropped: the high planes vanished (64 of 125 atoms)."""
    per = [False, False, False]
    tess, box = _single_grain_field(per)
    atoms = _fill_sc(tess, box, per)
    assert len(atoms.pos) == (_M_CELLS + 1) ** 3
    x = atoms.pos[:, 0]
    assert np.sum(np.abs(x) < 1e-9) == (_M_CELLS + 1) ** 2
    assert np.sum(np.abs(x - box[0]) < 1e-9) == (_M_CELLS + 1) ** 2


def test_free_wall_gate_g8_sees_the_complete_slab():
    per = [False, False, False]
    tess, box = _single_grain_field(per)
    atoms = _fill_sc(tess, box, per)
    rho = 1.0 / _A_SC ** 3
    n_eff = free_wall_weighted_count(atoms.pos, box, per)
    gate = gate_g8_atom_count(len(atoms.pos), 0, rho, float(np.prod(box)),
                              n_eff=n_eff)
    assert gate.passed and gate.message.startswith("ok"), gate.message


def test_owns_free_axis_has_the_wall_tolerance_band_of_the_fill():
    """The ownership window of a free axis is the closed [-tol L, (1 + tol) L]
    that ``fill_grain`` and gate G8 use, not a strict [0, L]."""
    from grainsmith.constants import SINGLE_WINDOW_TOL

    tess, box = _single_grain_field([False, True, True])
    eps = 0.25 * SINGLE_WINDOW_TOL * box[0]
    yz = 0.5 * box[1:]
    pts = np.array([[-eps, *yz], [box[0] + eps, *yz],
                    [-4.0 * SINGLE_WINDOW_TOL * box[0], *yz],
                    [box[0] + 4.0 * SINGLE_WINDOW_TOL * box[0], *yz]])
    np.testing.assert_array_equal(tess.owns(pts, 0), [True, True, False, False])


@pytest.mark.parametrize("a_cell,m_cells", [(3.615, 4), (2.866, 6), (4.95, 4)])
def test_periodic_commensurate_lattice_is_owned_exactly_once(a_cell, m_cells):
    """A fully periodic single-crystal field with a commensurate simple-cubic
    lattice has exactly m^3 atoms.  The fundamental window of an imported
    grain has edges on the commensurate planes, and without a tolerance band
    float64 rounding put both lifts of a plane in (25 % too many atoms for
    a = 3.615, m = 4) or none."""
    box = np.full(3, m_cells * a_cell)
    tess = VoxelTessellation(np.zeros((12,) * 3, dtype=np.int32), box, PER)
    A = a_cell * np.eye(3)
    rng = np.random.Generator(np.random.PCG64(1))
    atoms = fill_grain(0, tess, np.zeros((1, 3)), ["Fe"], [None], A,
                       np.array([1.0, 0.0, 0.0, 0.0]), box, PER, rng)
    assert len(atoms.pos) == m_cells ** 3


def test_periodic_window_edge_plane_is_owned_by_exactly_one_lift():
    """The two float lifts of an atom plane that sits on the window edge
    (c -+ L/2) are owned once in total, as for ``SingleCrystalTessellation``
    (the lifts are formed the way the fill forms them: T * a + c)."""
    tess, box = _single_grain_field(PER)
    c = tess.seeds[0]
    half = _M_CELLS // 2
    yz = box[1:] / 2.0
    lo = np.array([[-half * _A_SC + c[0], *yz]])
    hi = np.array([[+half * _A_SC + c[0], *yz]])
    assert int(tess.owns(lo, 0)[0]) + int(tess.owns(hi, 0)[0]) == 1


def test_owns_tiling_with_points_pinned_to_window_edges():
    """Every torus point has exactly one owned lift among the 27 images, also
    when the point is a hair either side of a window edge."""
    tess, box = _single_grain_field(PER)
    c = tess.seeds[0]
    rng = np.random.Generator(np.random.PCG64(3))
    base = rng.uniform(0.0, 1.0, size=(60, 3)) * box
    edge = np.array([c[0] - 0.5 * box[0], c[1] - 0.5 * box[1], c[2] + 0.5 * box[2]])
    nudges = np.array([-3e-15, 0.0, 3e-15]) * box[0]
    pinned = np.array([edge + np.array(d)
                       for d in itertools.product(nudges, repeat=3)])
    pts = np.concatenate([base, pinned])
    total = np.zeros(len(pts))
    for shift in _SHIFTS:
        total += tess.owns(pts + shift * box, 0)
    np.testing.assert_array_equal(total, 1.0)


def test_e2e_commensurate_imported_crystal_with_a_free_axis_passes_the_count_gate(
        tmp_path):
    """A simple-cubic crystal commensurate with an imported single-grain box
    that is free along x and periodic along y, z: 5 x 4 x 4 = 80 atoms.  The
    strict free-wall cut lost the high wall plane and the unbanded periodic
    window doubled the y / z seam planes (100 atoms, 36 of them overlap-
    deleted), so the run died on gate G8."""
    from grainsmith.config.resolve import resolve_config
    from grainsmith.pipeline import run

    labels = tmp_path / "one_grain.npy"
    np.save(labels, np.zeros((12, 12, 12), dtype=np.int32))
    edge = _M_CELLS * _A_SC
    raw = {
        "seed": {"mode": "fixed", "value": 7},
        "box": {"lengths": [edge, edge, edge],
                "periodic": [False, True, True], "vacuum": 0.0},
        "grains": {},
        "crystal": {"space_group": {"number": 221}, "lattice": {"a": _A_SC},
                    "wyckoff_sites": [{"element": "Fe", "coords": [0.0, 0.0, 0.0]}]},
        "orientation": {"scheme": "fixed", "fixed": {"euler_bunge_deg": [0, 0, 0]}},
        "boundaries": {"geometry": "voxel_import",
                       "voxel_import": {"file": str(labels)}},
        "analysis": {"gb_character": False, "csl": False},
        "output": {"directory": str(tmp_path / "out"),
                   "lammps": {"atom_style": "atomic"}},
    }
    result = run(resolve_config(raw), jobs=1)
    assert len(result.atoms) == (_M_CELLS + 1) * _M_CELLS ** 2
    g8 = [g for g in result.gates.results() if g.gate == "G8"]
    assert g8 and g8[0].passed
