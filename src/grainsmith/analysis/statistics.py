"""Microstructure statistics for the publication outputs.

``compute_statistics`` assembles the statistics.csv content as
an ordered ``{section: {key: value}}`` dict (serialized by
io/publication.py and embedded into microstructure.json and
RunResult.statistics).  Everything is RE-MEASURED from the final
tessellation/reports — never taken from an optimizer's claim.

Estimator honesty (echoed per-section in an ``estimator`` key):

equivalent diameters / log-normal fit
    d_eq = (6V/π)^(1/3) from the per-grain volumes (exact for flat/power
    cells and the single crystal; voxel-counted for curved backends).
    The fit is the mean / unbiased-sample-std (ddof=1) plug-in for LogN on ln d
    (μ̂ = mean, σ̂ = std with ddof=1) — close to, but not exactly, the MLE,
    whose σ̂ uses ddof=0;
    the KS statistic/p-value are computed against the FITTED distribution,
    so the p-value is optimistic (the classical Lilliefors caveat) — it is
    a descriptive goodness-of-fit number, not a calibrated test.

sphericity Ψ = π^(1/3)·(6V)^(2/3) / A
    The Wadell sphericity is defined for a BODY.  A grain that touches its own
    periodic image (a winding vector w ≠ 0 in π1(T³) = Z³) is, in the
    universal cover, an infinite slab / column / network: Ψ is undefined for
    it and both naive answers are wrong — the voxel face count ignores the
    self-image contacts (a periodic bicrystal would get Ψ = 1.52 > 1, which
    the isoperimetric inequality forbids), the flat face sum counts the
    artificial self-image cut faces (a number that depends on the box size).
    Such a *percolating* grain gets Ψ = NaN on every path, is left out of the
    sphericity statistics (per phase likewise) and is counted in an
    ``n_percolating`` row of that section — only when it is non-zero, so runs
    without a percolating grain are unchanged byte for byte.  It is not an
    ``n_unresolved`` grain (see below) and is never counted in both.
    Detection: flat/power — the cell has a positive-area face whose neighbour
    is the grain itself; voxel (curved/imported) — a winding-number search on
    the 6-neighbour graph restricted to the periodic axes (a voxel reached
    with two different winding vectors ⇔ self contact; the cheap test
    ``labels[0] == labels[-1]`` would also flag a compact grain cut by the
    wall); single crystal — at least one periodic axis (an all-free box, a
    nanocube, is a body and keeps its exact parallelepiped value).  The voxel
    test sees only self contacts wider than a voxel face.
    flat/power: exact polyhedral face areas.  curved/import: voxel-face
    (staircase) areas, whose area/true ratio equals ‖n̂‖₁ for a face with
    unit normal n̂ — exactly 1 for an axis-aligned face, √2 for a single-axis
    45° tilt e.g. (110), and a maximum of √3 ≈ 1.732 at the body-diagonal
    (111) orientation (NOT a single 45° tilt).  This
    OVERESTIMATES oblique boundaries and hence UNDERESTIMATES Ψ — the bias is
    systematic and documented, not corrected.  Single crystal: the box
    surface (the grain IS the box).

unresolved grains (voxel estimator)
    A grain thinner than one analysis voxel (a thin twin lamella, a tiny
    twin piece) can be missed by the voxel counter: its volume is then 0 in
    grains.csv although it owns atoms, and its voxel surface area is 0 too.
    Such a grain has no defined d_eq (d = 0 would enter the mean/min and
    voids the log-normal fit) and no defined Ψ (0/0).  Grains with an
    estimated volume ≤ 0 are therefore left out of the grain-size section,
    and grains with an estimated volume or surface area ≤ 0 out of the
    sphericity section (per phase likewise); the excluded count is
    reported as an ``n_unresolved`` row of that section — only when it is
    non-zero, so runs without such grains are unchanged byte for byte.
    ``n_grains`` is the number of RESOLVED grains of the (phase's)
    tessellation, i.e. the number the statistics are over (the total is
    ``n_grains + n_unresolved``; without unresolved grains ``n_grains`` is the
    total, as before).  grains.csv
    keeps the estimated 0 (it is the measurement, not a statistic).  S_V and
    L_V divide by the total volume only (the zero adds nothing) and need no
    exclusion.

S_V (GB area per volume)
    Σ of the per-pair boundary areas over the box volume; same geometry
    sources as boundaries.csv.  Same-grain periodic self-image sheets are
    not inter-grain boundaries and are excluded (they are the G14 story
    for single crystals).  Multiphase runs split S_V into same-phase GB
    and interphase area.

topology (faces per grain)
    F is the number of positive-area grain–grain FACES of the grain: a
    neighbour met through two periodic images (a periodic bicrystal: z = Lz/2
    and z = 0 ≡ Lz) contributes two faces; faces with the grain's own
    periodic image and box-wall (free-surface) faces are not grain faces.
    flat/power: exact, from the cell faces.  curved/import: the voxel grid
    cannot separate image-distinct patches robustly, so the number of
    DISTINCT neighbour grains (``grains.csv`` ``n_neighbors``) stands in for
    F — an estimator that approximates F from below.

L_V (triple-junction line length per volume)
    flat/power: EXACT — cell-face edges are deduplicated on a quantized
    wrapped-coordinate key (the two wrapped end points AND the wrapped
    midpoint: on a small torus two different edges can join the same two
    wrapped nodes on opposite sides of the box) and an edge counts when ≥ 3
    distinct grains meet there.  Twin tessellations carry the physical
    length of the triple lines of their crystal domains
    (``triple_line_length_A``, set by the commensurate twin builder); it is
    used when present (the piece-level cell-face edges would add ghost lines
    wherever a periodic box face cuts one crystal into pieces).
    curved/import: voxel-edge estimator (a grid edge counts
    when its 4 surrounding voxels carry ≥ 3 distinct labels), which
    overestimates oblique lines exactly like the face-count area
    estimator.  Junction lines of ≥ 4 grains count as triple lines
    (they are junction lines); in very small periodic systems a junction
    formed by < 3 DISTINCT grains (periodic self-images) is not counted.
"""
from __future__ import annotations

import numpy as np

from grainsmith.constants import (
    EULER_TOL,
    LAGB_MAX_DEG,
    LOGNORMAL_SIGMA_MIN,
)
from grainsmith.tessellation.base import Tessellation

__all__ = [
    "compute_statistics",
    "equivalent_diameters",
    "grain_face_counts_flat",
    "grain_surface_areas_flat",
    "grain_surface_areas_voxel",
    "lognormal_fit",
    "percolating_grains_flat",
    "percolating_grains_voxel",
    "sphericity",
    "triple_line_length_flat",
    "triple_line_length_voxel",
]


# ---------------------------------------------------------------------------
# Grain size
# ---------------------------------------------------------------------------


def equivalent_diameters(volumes: np.ndarray) -> np.ndarray:
    """Equivalent-sphere diameters d = (6V/π)^(1/3) in Å."""
    v = np.asarray(volumes, dtype=np.float64)
    return np.cbrt(6.0 * v / np.pi)


def lognormal_fit(diameters: np.ndarray) -> dict[str, float]:
    """Log-normal plug-in fit of the diameters + KS goodness-of-fit.

    Returns ``{mu_hat, sigma_hat, ks_statistic, ks_p}``; μ̂/σ̂ are the
    mean/unbiased-std (ddof=1) of ln(d/Å) — the near-MLE plug-in (the exact
    MLE σ̂ uses ddof=0).  The KS pair is NaN when the fit is
    degenerate (n < 2 or σ̂ < LOGNORMAL_SIGMA_MIN, e.g. equal-volume
    targets) — see the module docstring for the fitted-parameter
    (Lilliefors) caveat.
    """
    d = np.asarray(diameters, dtype=np.float64)
    n = len(d)
    if n == 0 or np.any(d <= 0.0):
        return {"mu_hat": float("nan"), "sigma_hat": float("nan"),
                "ks_statistic": float("nan"), "ks_p": float("nan")}
    ln_d = np.log(d)
    mu = float(np.mean(ln_d))
    sigma = float(np.std(ln_d, ddof=1)) if n >= 2 else float("nan")
    ks_stat = ks_p = float("nan")
    if n >= 2 and np.isfinite(sigma) and sigma > LOGNORMAL_SIGMA_MIN:
        from scipy import stats
        res = stats.kstest(d, "lognorm", args=(sigma, 0.0, float(np.exp(mu))))
        ks_stat = float(res.statistic)
        ks_p = float(res.pvalue)
    return {"mu_hat": mu, "sigma_hat": sigma,
            "ks_statistic": ks_stat, "ks_p": ks_p}


# ---------------------------------------------------------------------------
# Sphericity
# ---------------------------------------------------------------------------


def sphericity(volumes: np.ndarray, surface_areas: np.ndarray) -> np.ndarray:
    """Wadell sphericity Ψ = π^(1/3)·(6V)^(2/3) / A per grain (Ψ = 1 for a
    sphere, (π/6)^(1/3) ≈ 0.806 for a cube).  NaN (no warning) for a grain
    with V ≤ 0 or A ≤ 0 — unresolved by the voxel estimator."""
    v = np.asarray(volumes, dtype=np.float64)
    a = np.asarray(surface_areas, dtype=np.float64)
    # A grain the voxel estimator did not resolve has V = 0 and A = 0 (0/0);
    # it gets NaN instead of an invalid-value warning, and the caller
    # (compute_statistics) excludes it.  Resolved grains take the unchanged
    # vectorised formula, element for element.
    ok = ~((v <= 0.0) | (a <= 0.0))      # NaN inputs are not 'unresolved'
    if ok.all():
        return np.pi ** (1.0 / 3.0) * np.cbrt((6.0 * v) ** 2) / a
    psi = np.full(v.shape, np.nan, dtype=np.float64)
    psi[ok] = np.pi ** (1.0 / 3.0) * np.cbrt((6.0 * v[ok]) ** 2) / a[ok]
    return psi


def grain_surface_areas_flat(tess) -> np.ndarray:
    """Exact per-grain surface areas (Å²) from the polyhedral cell faces
    (GB faces, periodic self-image faces AND box-wall free surfaces — the
    grain's total surface, as sphericity requires)."""
    return np.array(
        [sum(f.area for f in cell.faces) for cell in tess.cells],
        dtype=np.float64)


def grain_surface_areas_voxel(vg, periodic: list[bool]) -> np.ndarray:
    """Voxel-face per-grain surface areas (Å²): label-change faces plus
    free-axis box-wall faces.  Overestimates oblique boundaries by up to
    √3 (§6.7) — documented, not corrected."""
    lab = vg.labels
    vox_vol = float(np.prod(vg.h_vec))
    areas = np.zeros(vg.n_grains, dtype=np.float64)
    for ax in range(3):
        face_area = vox_vol / float(vg.h_vec[ax])
        nb = np.roll(lab, -1, axis=ax)
        diff = lab != nb
        if not periodic[ax]:
            # The roll's wrap pair is not a physical contact; the two box
            # walls are free surfaces of the touching grains instead.
            sl = [slice(None)] * 3
            sl[ax] = slice(-1, None)
            diff[tuple(sl)] = False
            lo = [slice(None)] * 3
            lo[ax] = slice(0, 1)
            hi = [slice(None)] * 3
            hi[ax] = slice(-1, None)
            for wall in (lo, hi):
                counts = np.bincount(lab[tuple(wall)].ravel(),
                                     minlength=vg.n_grains)
                areas += counts[:vg.n_grains] * face_area
        counts_i = np.bincount(lab[diff].ravel(), minlength=vg.n_grains)
        counts_j = np.bincount(nb[diff].ravel(), minlength=vg.n_grains)
        areas += (counts_i[:vg.n_grains]
                  + counts_j[:vg.n_grains]) * face_area
    return areas


# ---------------------------------------------------------------------------
# Percolating grains (touching their own periodic image) and face counts
# ---------------------------------------------------------------------------


def percolating_grains_flat(tess) -> np.ndarray:
    """(N,) bool: the grain touches its own periodic image — its cell has a
    positive-area face whose neighbour is the grain itself (``neighbor_id ==
    grain_id``; box-wall faces, ``-1``, are free surfaces, not contacts).
    No area tolerance beyond ``area > 0`` exists for cell faces (a collapsed
    Qhull ridge cannot pass the G4 Euler check), so none is introduced."""
    return np.array(
        [any(f.neighbor_id == cell.grain_id and f.area > 0.0
             for f in cell.faces) for cell in tess.cells], dtype=bool)


def grain_face_counts_flat(tess) -> np.ndarray:
    """(N,) int: F per grain — the positive-area grain–grain faces of the
    cell.  A neighbour met through two periodic images counts twice (one cell
    face per image); self-image faces and box-wall faces do not count."""
    return np.array(
        [sum(1 for f in cell.faces
             if f.neighbor_id >= 0 and f.neighbor_id != cell.grain_id
             and f.area > 0.0) for cell in tess.cells], dtype=np.int64)


_BBOX_CHUNK_VOXELS: int = 1 << 24
"""Voxels per slab of the one-pass bounding-box scan (a 64 MB int32 temporary)."""


def _label_bounding_boxes(lab: np.ndarray, n_lab: int) -> tuple[np.ndarray, np.ndarray]:
    """Non-wrapped bounding boxes of every label: ``lo, hi`` (n_lab, 3) int
    with ``hi`` exclusive; an absent label has ``lo = hi = 0``.  One C pass
    (``scipy.ndimage.find_objects``) over slabs of axis 0, so the shifted
    copy it needs is a slab, not the whole grid."""
    from scipy.ndimage import find_objects

    lo = np.full((n_lab, 3), np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.zeros((n_lab, 3), dtype=np.int64)
    step = max(1, _BBOX_CHUNK_VOXELS // max(1, lab[0].size))
    for z0 in range(0, lab.shape[0], step):
        slab = lab[z0:z0 + step]
        for g, box in enumerate(find_objects(slab + 1, max_label=n_lab)):
            if box is None:
                continue
            for ax in range(3):
                off = z0 if ax == 0 else 0
                lo[g, ax] = min(lo[g, ax], box[ax].start + off)
                hi[g, ax] = max(hi[g, ax], box[ax].stop + off)
    lo[hi[:, 0] == 0] = 0                       # absent labels
    return lo, hi


def percolating_grains_voxel(vg, periodic: list[bool]) -> np.ndarray:
    """(n_grains,) bool: the grain touches its own periodic image, by an
    exact winding-number search on the 6-neighbour voxel graph.

    A grain reaches a voxel through two different integer winding vectors
    (the number of times the path crosses each periodic wall, signed) iff it
    contains a closed path with non-zero winding in π1(T³) = Z³ — it meets
    its own image in the universal cover.  Only wall-crossings on the
    PERIODIC axes carry a winding (a free axis has no image).

    One grain at a time, inside its non-wrapped bounding box:
    (1) only grains that show their label on both faces of some periodic
    axis can percolate (a wrap pair, face 0 ↔ face n−1); (2) the 6-connected
    components of the grain's mask inside its bounding box
    (``scipy.ndimage.label``) are the pieces the grain has WITHOUT the wrap;
    (3) the wrap pairs, read off the first and last plane of the box along
    each periodic axis (the box spans the whole axis exactly where a wrap
    pair exists), are the edges of a small component graph, edge ``a → b``
    along axis ``ax`` carrying the shift ``+e_ax`` (b lies one box length
    further); (4) a depth-first walk assigns winding vectors, a component
    reached with a different winding — or a component wrapping onto itself —
    marks the grain.  Peak extra memory: the mask (1 byte) and the component
    labels (4 bytes) of the largest bounding box — a grain cut by the walls
    can span the box on the cut axes — never the whole grid's graph."""
    from scipy.ndimage import label

    lab = np.asarray(vg.labels)
    n_lab = max(int(vg.n_grains), int(lab.max()) + 1 if lab.size else 0)
    out = np.zeros(n_lab, dtype=bool)
    if lab.size == 0:
        return out[:vg.n_grains]

    cand_axes: dict[int, list[int]] = {}         # label -> periodic axes with a wrap pair
    for ax in range(3):
        if not periodic[ax]:
            continue
        lo_face = np.take(lab, 0, axis=ax)
        same = lo_face == np.take(lab, lab.shape[ax] - 1, axis=ax)
        for g in np.unique(lo_face[same]).tolist():
            cand_axes.setdefault(g, []).append(ax)
    if not cand_axes:
        return out[:vg.n_grains]

    lo, hi = _label_bounding_boxes(lab, n_lab)
    for g, axes in cand_axes.items():
        box = tuple(slice(int(lo[g, a]), int(hi[g, a])) for a in range(3))
        comp, n_comp = label(lab[box] == g)      # 6-connectivity (default structure)
        adj: dict[int, list[tuple[int, int, int]]] = {}
        for ax in axes:
            first = np.take(comp, 0, axis=ax)
            last = np.take(comp, comp.shape[ax] - 1, axis=ax)
            both = (first > 0) & (last > 0)
            pairs = np.unique(last[both].astype(np.int64) * (n_comp + 1) + first[both])
            for code in pairs.tolist():
                a_i, b_i = divmod(code, n_comp + 1)
                adj.setdefault(a_i, []).append((b_i, ax, +1))
                adj.setdefault(b_i, []).append((a_i, ax, -1))
        del comp
        out[g] = _winding_conflict(adj)
    return out[:vg.n_grains]


def _winding_conflict(adj: dict[int, list[tuple[int, int, int]]]) -> bool:
    """True iff the component graph *adj* (node → [(neighbour, axis, ±1)],
    each undirected edge listed from both ends) has a cycle with a non-zero
    total shift: assign winding vectors by a depth-first walk and look for a
    node reached with two different ones (a self-loop is such a cycle)."""
    winding: dict[int, tuple[int, ...]] = {}
    for root in adj:
        if root in winding:
            continue
        winding[root] = (0, 0, 0)
        stack = [root]
        while stack:
            a_i = stack.pop()
            w = winding[a_i]
            for b_i, ax, sgn in adj[a_i]:
                wb = w[:ax] + (w[ax] + sgn,) + w[ax + 1:]
                known = winding.get(b_i)
                if known is None:
                    winding[b_i] = wb
                    stack.append(b_i)
                elif known != wb:
                    return True
    return False


# ---------------------------------------------------------------------------
# Triple-junction line length
# ---------------------------------------------------------------------------


def triple_line_length_flat(tess, box_lengths: np.ndarray,
                            periodic: list[bool]) -> float:
    """EXACT total triple-junction line length (Å) of a flat/power
    tessellation: cell-face edges where ≥ 3 distinct grains meet.

    Edges are deduplicated on a quantized key of their wrapped endpoint
    coordinates (quantum EULER_TOL × max L — the G4 vertex tolerance) AND
    their wrapped midpoint: on a small torus two different edges can join
    the same two wrapped nodes on opposite sides of the box (e.g. [0, L/2]
    and [L/2, L ≡ 0]) and the endpoint pair alone merged them (half of L_V
    was lost for a periodic 2×2×2 arrangement).  Edges with the same
    endpoint key are the same edge when their midpoints agree within the
    same tolerance under the minimum image — copies of one physical edge,
    seen from different cells in different periodic frames, agree to ~1e-12 Å,
    distinct edges differ by a macroscopic fraction of the box.
    Every cell touching an edge contributes its full grain triple {i, j, k}
    through its two faces at the edge, so each unique edge accumulates the
    complete set of distinct grains.  Wall faces (free surfaces) define no
    grain-boundary edges; an edge where two GB faces meet a wall has only
    2 distinct grains and correctly does not count.
    """
    L = np.asarray(box_lengths, dtype=np.float64)
    tol = EULER_TOL * float(np.max(L))
    n_quant = [max(1, int(round(L[ax] / tol))) for ax in range(3)]

    def key(v: np.ndarray) -> tuple[int, int, int]:
        out = []
        for ax in range(3):
            if periodic[ax]:
                q = int(round((v[ax] % L[ax]) / tol)) % n_quant[ax]
            else:
                q = int(round(v[ax] / tol))
            out.append(q)
        return (out[0], out[1], out[2])

    per_axis = np.array(periodic, dtype=bool)

    def same_midpoint(m1: np.ndarray, m2: np.ndarray) -> bool:
        d = m2 - m1
        d = np.where(per_axis, d - np.round(d / L) * L, d)
        return bool(np.max(np.abs(d)) <= tol)

    # endpoint key -> [[midpoint, length, grains], ...] (one entry per distinct edge)
    edges: dict[tuple, list[list]] = {}
    for cell in tess.cells:
        gid = cell.grain_id
        for face in cell.faces:
            if face.neighbor_id < 0:        # box wall — no GB edge
                continue
            verts = face.vertices
            m = len(verts)
            for k in range(m):
                v_a = verts[k]
                v_b = verts[(k + 1) % m]
                length = float(np.linalg.norm(v_b - v_a))
                if length < tol:            # degenerate sliver edge
                    continue
                ka, kb = key(v_a), key(v_b)
                ekey = (ka, kb) if ka <= kb else (kb, ka)
                mid = 0.5 * (v_a + v_b)
                group = edges.setdefault(ekey, [])
                for rec in group:
                    if same_midpoint(rec[0], mid):
                        break
                else:
                    rec = [mid, length, set()]
                    group.append(rec)
                rec[2].add(gid)
                rec[2].add(int(face.neighbor_id))
    return float(sum(length for group in edges.values()
                     for _, length, grains in group if len(grains) >= 3))


def triple_line_length_voxel(vg, periodic: list[bool]) -> float:
    """Voxel-edge estimator of the triple-junction line length (Å): a grid
    edge counts (with its axis spacing) when the 4 voxels around it carry
    ≥ 3 distinct labels.  Distinctness via the pair-equality count of the
    4 values: ≥ 3 distinct ⇔ at most one of the 6 pairs is equal."""
    lab = vg.labels
    total = 0.0
    for ax in range(3):
        p1, p2 = [k for k in range(3) if k != ax]
        a = lab
        b = np.roll(lab, -1, axis=p1)
        c = np.roll(lab, -1, axis=p2)
        d = np.roll(b, -1, axis=p2)
        eq = ((a == b).astype(np.uint8) + (a == c) + (a == d)
              + (b == c) + (b == d) + (c == d))
        valid = eq <= 1
        # The roll wrap rows are physical edges only on periodic axes.
        if not periodic[p1]:
            sl = [slice(None)] * 3
            sl[p1] = slice(-1, None)
            valid[tuple(sl)] = False
        if not periodic[p2]:
            sl = [slice(None)] * 3
            sl[p2] = slice(-1, None)
            valid[tuple(sl)] = False
        total += float(np.count_nonzero(valid)) * float(vg.h_vec[ax])
    return total


# ---------------------------------------------------------------------------
# Section assembly
# ---------------------------------------------------------------------------


def _size_section(d: np.ndarray, n_unresolved: int = 0) -> dict[str, object]:
    """Grain-size section from the RESOLVED diameters *d*; *n_unresolved*
    grains (estimated volume ≤ 0) were left out and are reported as an
    ``n_unresolved`` row when non-zero; ``n_grains`` counts the resolved
    grains only (the ones in *d*)."""
    fit = lognormal_fit(d)
    n = len(d)                      # resolved grains: all statistics
    sec = {
        "n_grains": int(n),
        "d_eq_mean_A": float(np.mean(d)) if n else float("nan"),
        "d_eq_std_A": float(np.std(d, ddof=1)) if n >= 2 else float("nan"),
        "d_eq_min_A": float(np.min(d)) if n else float("nan"),
        "d_eq_max_A": float(np.max(d)) if n else float("nan"),
        "lognormal_mu_hat": fit["mu_hat"],
        "lognormal_sigma_hat": fit["sigma_hat"],
        "lognormal_ks_statistic": fit["ks_statistic"],
        "lognormal_ks_p": fit["ks_p"],
    }
    if n_unresolved:
        sec["n_unresolved"] = int(n_unresolved)
    return sec


def _spread_section(psi: np.ndarray, estimator: str,
                    n_unresolved: int = 0,
                    n_percolating: int = 0) -> dict[str, object]:
    """Sphericity section from the RESOLVED values *psi*; see
    ``_size_section`` for *n_unresolved*.  *n_percolating* grains (touching
    their own periodic image, Ψ undefined) were left out as well and are
    reported as an ``n_percolating`` row when non-zero; with every grain
    excluded the scalars are NaN (no warning)."""
    n = len(psi)
    sec = {
        "estimator": estimator,
        "mean": float(np.mean(psi)) if n else float("nan"),
        "std": float(np.std(psi, ddof=1)) if n >= 2 else float("nan"),
        "min": float(np.min(psi)) if n else float("nan"),
        "max": float(np.max(psi)) if n else float("nan"),
    }
    if n_unresolved:
        sec["n_unresolved"] = int(n_unresolved)
    if n_percolating:
        sec["n_percolating"] = int(n_percolating)
    return sec


def _mdf_section(reports: list) -> dict[str, object]:
    """Area-weighted misorientation scalars over SAME-PHASE boundaries."""
    ang = np.array([r.misorientation_deg for r in reports
                    if np.isfinite(r.misorientation_deg)],
                   dtype=np.float64)
    ar = np.array([r.area_A2 for r in reports
                   if np.isfinite(r.misorientation_deg)], dtype=np.float64)
    a_tot = float(np.sum(ar))
    if len(ang) == 0 or a_tot <= 0.0:
        return {"n_boundaries": int(len(ang)),
                "mean_misorientation_deg": float("nan"),
                "lagb_area_fraction": float("nan")}
    return {
        "n_boundaries": int(len(ang)),
        "mean_misorientation_deg": float(np.sum(ar * ang) / a_tot),
        "lagb_area_fraction": float(np.sum(ar[ang < LAGB_MAX_DEG]) / a_tot),
    }


def compute_statistics(
    tess: Tessellation,
    volumes: np.ndarray,
    grain_reports: list,
    boundary_reports: list,
    box_lengths: np.ndarray,
    periodic: list[bool],
    voxel_grid=None,
    phase_of: np.ndarray | None = None,
    phase_names: list[str] | None = None,
    character: bool = True,
    csl: bool = False,
    hurst_target: float | None = None,
    hurst_estimated: float | None = None,
    amorphous_phases: list[bool] | None = None,
) -> dict[str, dict[str, object]]:
    """Assemble the statistics.csv sections — phase-aware.

    *voxel_grid* is required for curved/imported backends (the voxel
    estimators); flat/power and single-crystal runs are exact without it.
    When phases are active the grain-size and sphericity sections
    repeat per phase and S_V splits into same-phase GB vs interphase area.
    *amorphous_phases* (per-phase flags, ``None`` for every crystalline run):
    the gb_character section gains an ``area_fraction_amorphous`` row and no
    ``mdf`` scalars are reported for an amorphous phase (its misorientation is
    undefined, Rule 30).
    """
    from grainsmith.tessellation.flat import FlatTessellation
    from grainsmith.tessellation.single import SingleCrystalTessellation

    L = np.asarray(box_lengths, dtype=np.float64)
    volumes = np.asarray(volumes, dtype=np.float64)
    v_total = float(np.sum(volumes))
    multiphase = phase_of is not None
    stats: dict[str, dict[str, object]] = {}

    # --- grain size (per phase when active) ---
    # A grain with estimated volume <= 0 (thinner than a voxel) has no
    # equivalent diameter: it is excluded and counted (n_unresolved).
    res_v = ~(volumes <= 0.0)             # NaN is not 'unresolved'
    d = equivalent_diameters(volumes[res_v])
    stats["grain_size"] = _size_section(d, int(np.count_nonzero(~res_v)))
    if multiphase:
        assert phase_names is not None
        for p, name in enumerate(phase_names):
            sel = phase_of == p
            stats[f"grain_size:{name}"] = _size_section(
                equivalent_diameters(volumes[sel & res_v]),
                int(np.count_nonzero(sel & ~res_v)))

    # --- sphericity ---
    if isinstance(tess, SingleCrystalTessellation):
        # General parallelepiped surface area 2*(|a×b| + |b×c| + |a×c|) —
        # reduces exactly to 2*(Lx*Ly + Ly*Lz + Lx*Lz) when the box matrix
        # is diagonal (orthogonal box); the triclinic (box.cells) box uses
        # its own tilted cell matrix.
        H = tess.cell_matrix
        a, b, c = H[:, 0], H[:, 1], H[:, 2]
        surf = np.array([2.0 * (
            float(np.linalg.norm(np.cross(a, b)))
            + float(np.linalg.norm(np.cross(b, c)))
            + float(np.linalg.norm(np.cross(a, c)))
        )])
        estimator = "exact"
        # the box is its own periodic image on every periodic axis
        perc = np.array([any(periodic)], dtype=bool)
    elif isinstance(tess, FlatTessellation):
        surf = grain_surface_areas_flat(tess)
        estimator = "exact"
        perc = percolating_grains_flat(tess)
    else:
        assert voxel_grid is not None, \
            "curved/imported backends need the analysis voxel grid"
        surf = grain_surface_areas_voxel(voxel_grid, periodic)
        estimator = "voxel"
        perc = percolating_grains_voxel(voxel_grid, periodic)
    psi = sphericity(volumes, surf)
    # A percolating grain has no sphericity (K-3): NaN, excluded, counted in
    # n_percolating.  A grain without volume cannot percolate (it owns no
    # voxel): it stays n_unresolved, and no grain is counted in both rows.
    perc = perc & ~(volumes <= 0.0)
    unres = ~perc & ((volumes <= 0.0) | (surf <= 0.0))
    res_psi = ~(perc | unres)
    psi = np.where(perc, np.nan, psi)
    stats["sphericity"] = _spread_section(
        psi[res_psi], estimator, int(np.count_nonzero(unres)),
        int(np.count_nonzero(perc)))
    if multiphase:
        assert phase_names is not None
        for p, name in enumerate(phase_names):
            sel = phase_of == p
            stats[f"sphericity:{name}"] = _spread_section(
                psi[sel & res_psi], estimator,
                int(np.count_nonzero(sel & unres)),
                int(np.count_nonzero(sel & perc)))

    # --- topology: faces per grain ---
    # flat/power: F = positive-area grain-grain faces, exact from the cells
    # (a neighbour through two periodic images counts twice; self-image and
    # wall faces do not count).  curved/import/single: the distinct-neighbour
    # count of grains.csv (n_neighbors) — an estimator, F from below.
    if isinstance(tess, FlatTessellation):
        faces = grain_face_counts_flat(tess)
    else:
        faces = np.array([r.n_neighbors for r in grain_reports],
                         dtype=np.int64)
    topo: dict[str, object] = {
        "faces_per_grain_mean": float(np.mean(faces)) if len(faces)
                                else float("nan"),
        "faces_per_grain_min": int(np.min(faces)) if len(faces) else 0,
        "faces_per_grain_max": int(np.max(faces)) if len(faces) else 0,
    }
    for k in np.unique(faces):
        topo[f"n_grains_with_{int(k)}_faces"] = int(np.sum(faces == k))
    stats["topology"] = topo

    # --- boundary area / S_V ---
    areas = np.array([r.area_A2 for r in boundary_reports], dtype=np.float64)
    a_total = float(np.sum(areas))
    bsec: dict[str, object] = {
        "n_boundaries": int(len(boundary_reports)),
        "estimator": estimator,
        "gb_area_total_A2": a_total,
        "S_V_per_A": a_total / v_total,
    }
    if multiphase:
        same = np.array([r.phase_i == r.phase_j for r in boundary_reports],
                        dtype=bool)
        a_same = float(np.sum(areas[same]))
        a_inter = float(np.sum(areas[~same]))
        bsec["gb_same_phase_area_A2"] = a_same
        bsec["gb_interphase_area_A2"] = a_inter
        bsec["S_V_same_phase_per_A"] = a_same / v_total
        bsec["S_V_interphase_per_A"] = a_inter / v_total
    stats["boundaries"] = bsec

    # --- triple junctions ---
    tj_phys = getattr(tess, "triple_line_length_A", None)
    if tj_phys is not None:
        # twin pieces: the physical length of the triple lines of the crystal
        # domains (the piece-level cell-face edges would count ghost lines at
        # periodic box faces and double count differently cut views)
        tj_len, tj_est = float(tj_phys), "exact"
    elif isinstance(tess, SingleCrystalTessellation):
        tj_len, tj_est = 0.0, "exact"
    elif isinstance(tess, FlatTessellation):
        tj_len, tj_est = triple_line_length_flat(tess, L, periodic), "exact"
    else:
        assert voxel_grid is not None
        tj_len, tj_est = triple_line_length_voxel(voxel_grid,
                                                  periodic), "voxel"
    stats["triple_junctions"] = {
        "estimator": tj_est,
        "length_total_A": tj_len,
        "L_V_per_A2": tj_len / v_total,
    }

    # --- GB character area fractions ---
    if character:
        cats = ["twist", "tilt", "mixed", "undefined"]
        if multiphase:
            cats.append("interphase")
        if amorphous_phases is not None and any(amorphous_phases):
            cats.append("amorphous")
        csec: dict[str, object] = {}
        for cat in cats:
            a_cat = float(np.sum(areas[[r.character == cat
                                        for r in boundary_reports]])) \
                if len(boundary_reports) else 0.0
            csec[f"area_fraction_{cat}"] = (a_cat / a_total if a_total > 0.0
                                            else float("nan"))
        stats["gb_character"] = csec

    # --- CSL area fractions ---
    if csl:
        labels = [r.csl_sigma for r in boundary_reports]
        ssec: dict[str, object] = {}
        a_csl = 0.0
        present = sorted(
            {lb for lb in labels if lb},
            key=lambda s: (int("".join(ch for ch in s if ch.isdigit())), s))
        for lb in present:
            a_lb = float(np.sum(areas[[x == lb for x in labels]]))
            a_csl += a_lb
            ssec[f"area_fraction_sigma{lb}"] = (a_lb / a_total
                                                if a_total > 0.0
                                                else float("nan"))
        ssec["area_fraction_non_csl"] = ((a_total - a_csl) / a_total
                                         if a_total > 0.0 else float("nan"))
        stats["csl"] = ssec

    # --- MDF scalars (within one point group ⇒ per phase when active) ---
    if multiphase:
        assert phase_names is not None
        for k, name in enumerate(phase_names):
            if amorphous_phases is not None and amorphous_phases[k]:
                continue            # undefined misorientation (Rule 30)
            stats[f"mdf:{name}"] = _mdf_section(
                [r for r in boundary_reports
                 if r.phase_i == name and r.phase_j == name])
    elif amorphous_phases is None or not amorphous_phases[0]:
        stats["mdf"] = _mdf_section(boundary_reports)

    # --- self-affine roughness ---
    if hurst_target is not None:
        stats["roughness"] = {
            "hurst_target": float(hurst_target),
            "hurst_estimated": (float(hurst_estimated)
                                if hurst_estimated is not None
                                else float("nan")),
        }

    return stats
