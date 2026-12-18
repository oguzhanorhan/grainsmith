"""Sample-based coherent-twin engine for NON-CONVEX TRD envelopes.

Used when the tessellation backend has curved TRD boundaries (domain warp, additive
weights, anisotropic, perturbed_distance / self-affine).  The exact polytope engine
(:mod:`.engine`) needs convex pieces; here a TRD is the region ``{x : tess.owns(x, i)}``
(grainsmith's own home-cell predicate in UNWRAPPED coordinates, the same one the atom fill
uses) and a piece is

    piece = home cell(TRD)  AND  half-space tests of its BSP planes.

Twin planes therefore stay FLAT and lattice-exact (registry is decided in exact
arithmetic); only the envelope is no longer exact.  Boundary bookkeeping is a set of weighted
surface samples ``(x, w, n, a, b, shift, plane id)``:

* TRD-TRD faces: marching-cubes triangles of each home cell (``skimage``; the
  ``mesh`` extra) on the field ``sign(owns) * |margin|`` (vertices on the linear zero of
  ``margin``), subdivided to ``max_edge``.  A mesh area depends on the mesh resolution
  (+8.9 % on the self-affine family), so the TRD-TRD area scale is CALIBRATED against the
  Crofton estimator (S_V = 2 P_L, isotropic random lines of the ``twins`` stream, unbiased
  for any surface shape): all envelope weights are multiplied by
  ``kappa = A_crofton / A_mesh(non-self faces)``.  Own-image faces (same TRD on both sides,
  invisible to a label-change count) are added from the mesh bookkeeping with the same kappa.
* a twin plane is sampled on a regular grid IN the plane (spacing ``h_plane``, weight
  ``h_plane^2``) at the points that pass the envelope ownership test and the parent's
  half-spaces (2-D quadrature with the ownership test).

Splitting a piece re-assigns the samples of its boundary by the half-space tests (the analogue of
the exact polygon clipping), so A_tot, A_coherent are plain sums of sample weights.  Gates,
proposal law, budgets and acceptance rule are identical to the exact engine (shared
``control.propose`` / ``control.build``).  What differs, and is reported: areas carry the
quadrature/Crofton uncertainty (Crofton +-0.6 % at the 95 % level for the default 16000
lines), and there is no exact volume/area closure (gate G27 is n/a).

Build-time gates and final audit judge the SAME contacts: ``plan_split`` gates every sample group of
ANY area, exactly what ``audit_samples`` (threshold 0, source of the hard gates G28/G30)
re-measures.  A single plane sample (h_plane^2 = 4 A^2) is a real contact of at least half its cell
by central symmetry, and at atom level it is mis-registered over a few atoms when its lattices are
not mirror-related; an exemption below an area floor (the former ``sample.min_area_A2``, now a
documented no-op) let such slivers through the build and abort the finished run (B3).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy import ndimage

from grainsmith.constants import TWIN_MARGIN_TIE_TOL
from grainsmith.errors import ConfigError, TessellationError
from grainsmith.orientation.quaternion import quat_to_matrix
from grainsmith.tessellation.base import Tessellation
from grainsmith.tessellation.twins import control, diagnostics
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.engine import (
    REASONS,
    Contact,
    CrystalDomains,
    Envelope,
    Plan,
    TwinEngine,
    mirror_separation,
    mirror_side,
)
from grainsmith.tessellation.twins.params import TwinParams
from grainsmith.tessellation.twins.result import TwinResult, finalize, lamella_cut_lists

if TYPE_CHECKING:
    from grainsmith.tessellation.twins.polytope import Piece
    from grainsmith.tessellation.voxel import VoxelGrid

BIG = 1 << 22
SHIFTS = np.array([(a, b, c) for a in (0, -1, 1) for b in (0, -1, 1) for c in (0, -1, 1)],
                  dtype=np.float64)                  # t = 0 first


def reach_shifts(reach) -> np.ndarray:
    """Periodic image shifts ``(S, 3)`` with ``|s_ax| <= reach[ax]``: first the 27 of
    :data:`SHIFTS` in their fixed order (so a search that ends inside the first shell is
    bit-identical to the plain 27-shift loop), then the farther images shell by shell (max-norm,
    then lexicographic).  ``reach == (1, 1, 1)`` returns :data:`SHIFTS` itself."""
    reach = np.maximum(np.asarray(reach, dtype=np.int64), 1)
    if (reach == 1).all():
        return SHIFTS
    axes = [np.arange(-r, r + 1) for r in reach]
    grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
    far = grid[np.abs(grid).max(axis=1) > 1]
    order = np.lexsort((far[:, 2], far[:, 1], far[:, 0], np.abs(far).max(axis=1)))
    return np.vstack([SHIFTS, far[order].astype(np.float64)])


def _image_shift(parent, X, t, L) -> np.ndarray:
    """Integer image shifts ``s`` (``(n, 3)``) such that ``X + s * L`` is the periodic image of the
    unwrapped points ``X`` NEXT TO the home cell of TRD ``t`` of ``parent``: the replica of the seed of ``t``
    that is nearest in the generalized distance that defines the diagram.

    For every parent whose cells are the cells of the (weighted) Euclidean distance -- flat, power, additive
    weights, perturbed -- that is the Euclidean minimum image about the seed (the home cell lies in the box of
    half width L/2 about its seed, because the images of one seed carry the same weight).  An anisotropic
    parent measures each grain in its own metric, so its nearest image is the metric one
    (``nearest_image_shift``, a hook of :class:`AnisotropicTessellation`), and a warp parent reads its base
    diagram at the warped point ``x + u(x)`` (``u`` is periodic, so the image shift is that of the warped
    point).  Where this image is also the one the TRD owns (every point of the TRD's cell), the margin of a
    point just outside the cell is evaluated in the image its neighbour inside the cell is evaluated in, which
    makes the piece margin continuous across the TRD boundary."""
    hook = getattr(parent, "nearest_image_shift", None)
    if hook is not None:
        return hook(X, t)
    base = getattr(parent, "_base", None)
    disp = getattr(parent, "_displacement", None)
    if base is not None and disp is not None and parent.is_warp_geometry:
        return _image_shift(base, X + disp(X), t, L)
    return -np.round((X - parent.seeds[t]) / L)


def _chunked(fn, X, chunk=150000):
    X = np.asarray(X)
    if len(X) <= chunk:
        return fn(X)
    return np.concatenate([fn(X[k:k + chunk]) for k in range(0, len(X), chunk)])


def owns_c(tess, X, i):
    """Image-exact ownership of TRD *i* at unwrapped points: ``owns_home_frame`` when the
    backend has one (``perturbed_distance``: G5 repair answers per WRAPPED voxel, so raw
    ``owns`` is True for every periodic image of a repaired voxel), plain ``owns`` otherwise
    (same dispatch as ``TwinSampledTessellation._parent_owns``)."""
    fn = getattr(tess, "owns_home_frame", None) or tess.owns
    return _chunked(lambda Y: fn(Y, i), X)


def margin_c(tess, X, i):
    return _chunked(lambda Y: tess.margin(Y, i), X)


def grain_of_c(tess, X):
    return _chunked(lambda Y: tess.grain_of(Y), X)


# --------------------------------------------------------------------------
# envelope surface samples
# --------------------------------------------------------------------------
def _main_component(o):
    """Largest face-connected component of a boolean ownership grid (``owns`` of some
    backends contains isolated islands of a few voxels far from the seed)."""
    lab, nc = ndimage.label(o)
    if nc <= 1:
        return o
    cnt = np.bincount(lab.ravel())
    cnt[0] = 0
    return lab == int(cnt.argmax())


def _home_extent(tess, i, seed_i, L, h=6.0):
    ext = 0.95 * float(np.max(L))
    while True:
        n = int(np.ceil(2 * ext / h))
        ax = [seed_i[d] - ext + h * (np.arange(n) + 0.5) for d in range(3)]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        o = _main_component(owns_c(tess, G, i).reshape(n, n, n))
        idx = np.argwhere(o)
        lo = np.array([ax[d][idx[:, d].min()] for d in range(3)]) - 1.5 * h
        hi = np.array([ax[d][idx[:, d].max()] for d in range(3)]) + 1.5 * h
        if (lo > seed_i - ext + 2 * h).all() and (hi < seed_i + ext - 2 * h).all():
            return lo, hi
        ext *= 1.5


def _tri_area(T):
    return 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)


def _mc_cell_mesh(tess, i, seed_i, L, h):
    from skimage.measure import marching_cubes
    lo, hi = _home_extent(tess, i, seed_i, L)
    lo = lo - 2 * h
    n = np.ceil((hi + 2 * h - lo) / h).astype(int)
    ax = [lo[d] + h * np.arange(n[d]) for d in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    o = _main_component(owns_c(tess, G, i).reshape(tuple(n)))
    bn = np.zeros_like(o)
    for d in range(3):
        dif = np.diff(o.astype(np.int8), axis=d) != 0
        s0 = [slice(None)] * 3
        s1 = [slice(None)] * 3
        s0[d] = slice(0, -1)
        s1[d] = slice(1, None)
        bn[tuple(s0)] |= dif
        bn[tuple(s1)] |= dif
    F = np.where(o, 1.0, -1.0)
    idx = np.flatnonzero(bn.ravel())
    m = margin_c(tess, G[idx], i)
    F.ravel()[idx] = (np.where(o.ravel()[idx], 1.0, -1.0) * np.minimum(np.abs(m), 1e3)
                      + np.where(o.ravel()[idx], 1e-12, -1e-12))
    verts, faces, _, _ = marching_cubes(F, level=0.0, spacing=(h, h, h))
    return (verts + lo)[faces]


def _find_partner(tess, P, i, L):
    """``(j, ts, ok)``: grain j and image shift ``ts`` (``(n, 3)``) of the cell containing P just beyond
    the home cell of i, ``ok`` False for a row no image owns:  x_a = y_b + L t  =>  y = P - L t lies in the
    HOME cell of j.

    The images are searched over a provable reach.  ``y`` lies in the bounding sphere of the seed of j, so
    ``|t_ax| L <= |P_ax - seed_ax| + bounding_radius(j)``: the largest integer ``t_ax`` that bound allows
    is the reach of the axis, taken over the rows of grain j (the home cells of a parent with long cells,
    e.g. a high-aspect-ratio anisotropic diagram, lie several box lengths from their seeds and so does their
    partner image).  :func:`reach_shifts` lists the 27 images of :data:`SHIFTS` first, in their historical
    order, and the farther shells after them, so every row the first shell resolves is resolved exactly as the
    fixed 27-shift loop did, and only a row left over visits a farther image."""
    j = grain_of_c(tess, P).astype(int)
    ts = np.zeros((len(P), 3))
    ok = np.zeros(len(P), dtype=bool)
    seeds = tess.seeds
    for jj in np.unique(j):
        rows = np.where(j == jj)[0]
        reach = np.floor((np.abs(P[rows] - seeds[jj]).max(axis=0) + float(tess.bounding_radius(int(jj))))
                         / L + 1e-9)
        todo = rows
        for s in reach_shifts(reach):
            if not len(todo):
                break
            hit = owns_c(tess, P[todo] - L * s, int(jj))
            ts[todo[hit]] = s
            ok[todo[hit]] = True
            todo = todo[~hit]
    return j, ts, ok


def env_surface(tess, seeds, L, h_mesh: float, max_edge: float, probe: float = 0.75) -> dict:
    """Oriented, partner-resolved, subdivided surface samples of all home-cell boundaries,
    each physical patch kept once (i < j, or i == j with lexicographically positive shift)."""
    n = tess.n_grains
    X, W, NR, A, B, S = [], [], [], [], [], []
    for i in range(n):
        T = _mc_cell_mesh(tess, i, seeds[i], L, h_mesh)
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
        cen = T.mean(1)
        inside = owns_c(tess, cen - probe * nrm, i)
        flip = ~inside
        nrm = np.where(flip[:, None], -nrm, nrm)
        T = np.where(flip[:, None, None], T[:, ::-1], T)
        j, ts, found = _find_partner(tess, cen + probe * nrm, i, L)
        if not found.all():
            r_max = max(float(tess.bounding_radius(k)) for k in range(n))
            raise TessellationError(
                f"twins: {int((~found).sum())} of {len(found)} envelope patches of TRD {i} have no partner "
                f"cell in any periodic image within the parent's bounding radius (largest {r_max:.4g} A, "
                f"box {np.array2string(np.asarray(L, dtype=float), precision=4)} A); their area would "
                "silently drop out of the envelope and of its Crofton calibration.  The parent's "
                "bounding_radius() under-reports a cell, or its grain_of and owns disagree.")
        lex = ((ts[:, 0] > 0) | ((ts[:, 0] == 0) & (ts[:, 1] > 0))
               | ((ts[:, 0] == 0) & (ts[:, 1] == 0) & (ts[:, 2] > 0)))
        keep = (j > i) | ((j == i) & lex)
        # midpoint-subdivide kept triangles to edges <= max_edge
        cur, nrm_k = T[keep], nrm[keep]
        jk, sk = j[keep], ts[keep] * L
        while len(cur):
            e = np.max(np.linalg.norm(cur - np.roll(cur, 1, axis=1), axis=2), axis=1)
            done = e <= max_edge
            if done.any():
                X.append(cur[done].mean(1))
                W.append(_tri_area(cur[done]))
                NR.append(nrm_k[done])
                A.append(np.full(int(done.sum()), i))
                B.append(jk[done])
                S.append(sk[done])
            cur, nrm_k, jk, sk = cur[~done], nrm_k[~done], jk[~done], sk[~done]
            if not len(cur):
                break
            a_, b_, c_ = cur[:, 0], cur[:, 1], cur[:, 2]
            ab, bc, ca = (a_ + b_) / 2, (b_ + c_) / 2, (c_ + a_) / 2
            cur = np.concatenate([np.stack(tt, 1) for tt in
                                  ((a_, ab, ca), (ab, b_, bc), (ca, bc, c_), (ab, bc, ca))])
            nrm_k, jk, sk = np.tile(nrm_k, (4, 1)), np.tile(jk, 4), np.tile(sk, (4, 1))
    return dict(x=np.concatenate(X), w=np.concatenate(W), nrm=np.concatenate(NR),
                a=np.concatenate(A).astype(np.int32), b=np.concatenate(B).astype(np.int32),
                s=np.concatenate(S))


# --------------------------------------------------------------------------
# Crofton estimator
# --------------------------------------------------------------------------
def crofton_sv(label, L, n_lines: int, length: float, step: float, rng: np.random.Generator,
               n_batches: int = 20, chunk_pts: int = 3_000_000) -> dict:
    """Interface-area density S_V = 2 P_L of a periodic integer label field (Cauchy-Crofton).

    For any surface and a line whose position is uniform in the box,
    E[N] = l (1/V) Int |n.u| dS; averaged over isotropic directions <|n.u|> = 1/2 for EVERY
    surface orientation, so S_V = A/V = 2 P_L with no assumption on shape or anisotropy.
    Lines: isotropic directions and uniform start points from ``rng`` (the ``twins``
    stream), sampled every ``step`` A; a crossing is a label change between consecutive
    samples.  Faces with the SAME label on both sides (own-image faces) are invisible by
    construction.  Returns S_V, its standard error (per-line), crossings and the line count."""
    L = np.broadcast_to(np.asarray(L, dtype=np.float64), (3,)).copy()
    u = rng.normal(size=(n_lines, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    p0 = rng.random((n_lines, 3)) * L
    ns = int(round(length / step)) + 1
    cr = np.zeros(n_lines)
    per = max(1, chunk_pts // ns)
    tt = (np.arange(ns) * step)[None, :, None]
    for s in range(0, n_lines, per):
        sl = slice(s, min(n_lines, s + per))
        P = (p0[sl, None, :] + tt * u[sl, None, :]).reshape(-1, 3)
        g = np.asarray(label(P)).reshape(-1, ns)
        cr[sl] = (g[:, 1:] != g[:, :-1]).sum(1)
    seg = (ns - 1) * step
    sv = 2.0 * cr.sum() / (n_lines * seg)
    se = float(2.0 * cr.std(ddof=1) / (seg * np.sqrt(n_lines)))
    return dict(S_V=float(sv), se=se, crossings=int(cr.sum()), n_lines=int(n_lines),
                step=float(step), length=float(seg))


# --------------------------------------------------------------------------
# pieces and engine
# --------------------------------------------------------------------------
class SPiece:
    """Sample-based piece: lattice (R, c) + half-spaces; geometry = samples of its boundary."""

    HS: np.ndarray
    ia: np.ndarray
    ib: np.ndarray
    p0: np.ndarray
    Ta: np.ndarray
    Tb: np.ndarray

    def __init__(self, pid: int, trd: int, R: np.ndarray, c: np.ndarray, gen: int, oid: int,
                 HN: np.ndarray, HQ: np.ndarray, parent: int = -1, role: str = "root"):
        self.pid, self.trd, self.R, self.c, self.gen, self.oid = pid, trd, R, c, gen, oid
        self.HN, self.HQ, self.parent, self.role = HN, HQ, parent, role
        self.vol = 0.0
        self.kc = -1
        self.depth = 0
        self.n_split: np.ndarray | None = None
        self.faces = None
        self.Pa: np.ndarray | None = None
        self.Pb: np.ndarray | None = None

    def extent(self, n):
        assert self.Pa is not None and self.Pb is not None, "SPiece sample cache not initialized"
        F = np.vstack([self.Pa, self.Pb]) @ n
        return float(F.min()), float(F.max())

    @property
    def hs(self):
        return [(self.HN[i], float(self.HQ[i]), bool(self.HS[i])) for i in range(len(self.HQ))]


class _SampledPlan(Plan):
    """Sample-engine split plan carrying the re-assigned sample arrays alongside the base Plan fields."""

    X: SPiece
    k: int
    sign: int
    ms: list[int]
    ups: list[int]
    n: np.ndarray
    qs: np.ndarray
    specs: list[tuple[np.ndarray, np.ndarray, int]]
    c_oid: list[int]
    ids: np.ndarray
    ra: np.ndarray
    rb: np.ndarray
    u: np.ndarray
    a_new: np.ndarray
    b_new: np.ndarray
    s3n: np.ndarray
    s9n: np.ndarray
    coh_u: np.ndarray
    pts: list[np.ndarray]
    wins: list[tuple[np.ndarray, np.ndarray, float, float, float, float]]
    s3p: np.ndarray
    s9p: np.ndarray
    coh_p: np.ndarray
    vol: np.ndarray
    cut_area: list[float]


class SampledEngine(TwinEngine):
    """Sample-based twin engine (see module docstring)."""

    def __init__(self, tess: Tessellation, L, env: dict, R_parent, seeds, params: TwinParams):
        self.P = params
        self.fcc = xtal.Fcc(params.a)
        self.tess = tess
        self.L = np.asarray(L, dtype=np.float64)
        n = len(R_parent)
        self.R_parent = np.asarray(R_parent, dtype=np.float64)
        self.envs = [Envelope(i, [], np.asarray(seeds[i], dtype=np.float64), 0.0)
                     for i in range(n)]
        self.h_p, self.a_min = params.sample.h_plane, params.sample.min_area
        N = len(env["w"])
        cap = int(N * 3.2 + 1_000_000)
        self.cap = cap
        self.POS = np.empty((cap, 3))
        self.W = np.empty(cap)
        self.WV = np.empty(cap)                  # volume weights (unscaled mesh areas)
        self.NRM = np.empty((cap, 3))
        self.A = np.empty(cap, np.int32)
        self.B = np.empty(cap, np.int32)
        self.S = np.zeros((cap, 3))
        self.PL = np.full(cap, -1, np.int32)
        self.S3 = np.zeros(cap, bool)
        self.S9 = np.zeros(cap, bool)
        self.COH = np.zeros(cap, bool)
        self.POS[:N], self.W[:N], self.WV[:N] = env["x"], env["w"], env["wv"]
        self.NRM[:N], self.A[:N], self.B[:N], self.S[:N] = env["nrm"], env["a"], env["b"], env["s"]
        self.N = N
        self.Rs: list = []
        self._okey: dict = {}
        self.poid = np.zeros(n, dtype=int)
        self.pieces: dict[int, SPiece] = {}  # type: ignore[assignment]  # SampledEngine stores SPiece rather than polytope Piece
        self.splits: list[dict] = []
        self.planes: list[dict] = []
        self.PN = np.zeros((0, 3))
        self.PQ = np.zeros(0)
        self.A_split_created = 0.0
        self.next_pid = n
        for i in range(n):
            self.poid[i] = self.get_oid(self.R_parent[i])
        for i in range(n):
            P = SPiece(i, i, self.R_parent[i], np.asarray(seeds[i], dtype=np.float64).copy(), 0,
                       int(self.poid[i]), np.zeros((0, 3)), np.zeros(0))
            P.HS = np.zeros(0, dtype=bool)
            self.pieces[i] = P
        self._index_pieces(range(n))
        for i in range(n):
            self._cache(self.pieces[i])
        self._flag_all_env()
        self.A_tot = float(self.W[:N].sum())
        self.A_env0 = self.A_tot
        self.A_coh = 0.0
        self.A_s9 = float((self.W[:N] * self.S9[:N]).sum())
        for i in range(n):
            self.pieces[i].vol = self._piece_volume(self.pieces[i])
        self.contacts: dict = {}
        self.pc: dict = {}
        self.kappa = float("nan")

    # -- orientation table ------------------------------------------------
    def get_oid(self, R) -> int:
        key = tuple((np.round(R, 8) + 0.0).ravel())
        if key not in self._okey:
            self._okey[key] = len(self.Rs)
            self.Rs.append(np.array(R))
        return self._okey[key]

    def pair_tab(self, oa, ob):
        """(s3, s9, ident) boolean arrays for orientation-id arrays.

        The classifier runs once per ordered pair of orientations that occurs.  The flags are cached by pair in
        sorted key arrays, so the memory grows with the number of distinct pairs and not with the square of the
        number of orientations."""
        oa = np.asarray(oa, dtype=np.int64)
        ob = np.asarray(ob, dtype=np.int64)
        if getattr(self, "_pair_keys", None) is None:
            self._pair_keys = np.zeros(0, np.int64)
            self._pair_flags = np.zeros((0, 3), bool)
        key = (oa << 32) | ob
        pos = np.searchsorted(self._pair_keys, key)
        known = pos < len(self._pair_keys)
        known[known] = self._pair_keys[pos[known]] == key[known]
        if not known.all():
            new = np.unique(key[~known])
            f3, f9, idn = xtal.pair_flags(np.array([self.Rs[i] for i in new >> 32]),
                                          np.array([self.Rs[i] for i in new & 0xFFFFFFFF]))
            keys = np.concatenate([self._pair_keys, new])
            flags = np.vstack([self._pair_flags, np.column_stack([f3, f9, idn]).astype(bool)])
            order = np.argsort(keys, kind="stable")
            self._pair_keys, self._pair_flags = keys[order], flags[order]
            pos = np.searchsorted(self._pair_keys, key)
        v = self._pair_flags[pos]
        return v[:, 0], v[:, 1], v[:, 2]

    def _flag_all_env(self) -> None:
        n = self.N
        oa, ob = self.poid[self.A[:n]], self.poid[self.B[:n]]
        self.S3[:n], self.S9[:n], _ = self.pair_tab(oa, ob)
        self.COH[:n] = False          # an envelope face is never a lattice-registered twin plane

    # -- sample store -----------------------------------------------------
    def _index_pieces(self, pids) -> None:
        n = self.N
        for p in pids:
            self.pieces[p].ia = np.flatnonzero(self.A[:n] == p)
            self.pieces[p].ib = np.flatnonzero(self.B[:n] == p)

    def _ensure(self, extra: int) -> None:
        if self.N + extra <= self.cap:
            return
        cap = int(max(self.cap * 1.5, self.N + extra + 100000))
        for nm in ("POS", "NRM", "S"):
            a = getattr(self, nm)
            b = np.zeros((cap, 3))
            b[:self.N] = a[:self.N]
            setattr(self, nm, b)
        for nm, dt, fill in (("W", float, 0), ("WV", float, 0), ("A", np.int32, 0),
                             ("B", np.int32, 0), ("PL", np.int32, -1), ("S3", bool, False),
                             ("S9", bool, False), ("COH", bool, False)):
            a = getattr(self, nm)
            b1 = np.full(cap, fill, dt)
            b1[:self.N] = a[:self.N]
            setattr(self, nm, b1)
        self.cap = cap

    def _cache(self, P: SPiece) -> None:
        ia, ib = P.ia, P.ib
        P.Pa = self.POS[ia]
        P.Pb = self.POS[ib] - self.S[ib]
        F = np.vstack([P.Pa, P.Pb]) if len(ia) + len(ib) else np.zeros((1, 3))
        P.p0 = F.mean(0)
        P.Ta = self.WV[ia] * np.einsum("ij,ij->i", P.Pa - P.p0, self.NRM[ia])
        P.Tb = -self.WV[ib] * np.einsum("ij,ij->i", P.Pb - P.p0, self.NRM[ib])

    @staticmethod
    def _piece_volume(P: SPiece) -> float:
        return float((P.Ta.sum() + P.Tb.sum()) / 3.0)

    # -- geometry helpers -------------------------------------------------
    @staticmethod
    def _plane_basis(n):
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        return e1, np.cross(n, e1)

    def _window(self, P: SPiece, n, q, pad=4.0, near=4.0):
        assert P.Pa is not None and P.Pb is not None, "SPiece sample cache not initialized"
        F = np.vstack([P.Pa, P.Pb])
        sel = np.abs(F @ n - q) < near
        e1, e2 = self._plane_basis(n)
        G = F[sel]
        if len(G) == 0:
            return None
        u, v = G @ e1, G @ e2
        return e1, e2, u.min() - pad, u.max() + pad, v.min() - pad, v.max() + pad

    def _sheet_points(self, win, n, q, h, trd, HN, HQ):
        e1, e2, u0, u1, v0, v1 = win
        ug = (np.arange(np.floor(u0 / h), np.ceil(u1 / h)) + 0.5) * h
        vg = (np.arange(np.floor(v0 / h), np.ceil(v1 / h)) + 0.5) * h
        U, V = np.meshgrid(ug, vg, indexing="ij")
        pts = q * n[None] + U.reshape(-1, 1) * e1[None] + V.reshape(-1, 1) * e2[None]
        if len(HQ):
            pts = pts[(pts @ HN.T <= HQ[None]).all(1)]
        if len(pts):
            pts = pts[owns_c(self.tess, pts, trd)]
        return pts

    # -- identity gate ----------------------------------------------------
    def _identity_gate(self, u, idn, a_new, b_new, Wu, base, specs, X) -> str:
        """'' if every same-orientation sample group (a, b, shift, env) -- of ANY area, exactly
        what ``audit_samples`` classifies at threshold 0 -- is a perfect or (lattice_inherit)
        inherited contact."""
        if self.P.identity_gate == "reject":
            return "identity"          # the caller guarantees ``idn.any()``: a group of any area
        sel = np.flatnonzero(idn)
        S = self.S[u][sel]
        env = (self.PL[u][sel] < 0)
        key = np.column_stack([a_new[sel], b_new[sel], np.round(S * 1000.0).astype(np.int64),
                               env.astype(np.int64)])
        _, first = np.unique(key, axis=0, return_index=True)

        def look(pid):
            if pid < base:
                p = self.pieces[pid]
                return p.R, p.c, p.trd
            R, c, _g = specs[pid - base]
            return R, c, X.trd
        for gi in range(len(first)):
            e = sel[first[gi]]
            pa, pb = int(a_new[e]), int(b_new[e])
            Ra, ca, ta = look(pa)
            _Rb, cb, tb = look(pb)
            s = self.S[u][e]
            if xtal.offset_in_lattice(Ra, cb + s - ca, self.P.a):
                continue                                           # perfect
            same = ta == tb
            ident_par = same and bool(xtal.pair_flags(self.R_parent[ta][None], np.asarray(Ra)[None])[2][0])
            if (env[first[gi]] and same and ident_par
                    and xtal.offset_in_lattice(Ra, cb - ca, self.P.a)):
                continue                                           # inherited
            return "identity"
        return ""

    # -- planning ---------------------------------------------------------
    def plan_split(self, X: Piece | SPiece, k: int, sign: int, ms: list[int],
                   ups: tuple = (0, 0)) -> tuple[Plan | None, str]:
        assert isinstance(X, SPiece), "SampledEngine.plan_split operates on SPiece"
        assert X.Pa is not None and X.Pb is not None, "SPiece sample cache not initialized"
        d = self.fcc.d111
        v = xtal.VARIANTS[k]
        n = sign * (X.R @ v)
        n = n / np.linalg.norm(n)
        qs = np.array([float(n @ X.c + (m + 0.5) * d) for m in ms])
        RT = X.R @ xtal.rot180(v)
        mm = [m + u for m, u in zip(ms, ups, strict=True)]
        if len(ms) == 1:
            specs = [(X.R, X.c, X.gen), (RT, X.c + 2 * mm[0] * d * n, X.gen + 1)]
        else:
            specs = [(X.R, X.c, X.gen), (RT, X.c + 2 * mm[0] * d * n, X.gen + 1),
                     (X.R, X.c + 2 * (mm[1] - mm[0]) * d * n, X.gen)]
        nc = len(specs)
        c_oid = [self.get_oid(s[0]) for s in specs]
        base = self.next_pid
        ids = np.arange(base, base + nc)
        ia, ib = X.ia, X.ib
        ra = ((X.Pa @ n)[:, None] > qs[None]).sum(1)
        rb = ((X.Pb @ n)[:, None] > qs[None]).sum(1)
        wins, pts_l = [], []
        for q in qs:
            w_ = self._window(X, n, float(q))
            if w_ is None:
                return None, "degenerate"
            wins.append(w_)
            pts_l.append(self._sheet_points(w_, n, float(q), self.h_p, X.trd, X.HN, X.HQ))
            if len(pts_l[-1]) == 0:
                return None, "degenerate"
        hp2 = self.h_p ** 2
        npl = [len(p) for p in pts_l]
        vol = np.zeros(nc)
        for r in range(nc):
            vol[r] = X.Ta[ra == r].sum() + X.Tb[rb == r].sum()
        for j, q in enumerate(qs):
            t = hp2 * npl[j] * (q - X.p0 @ n)
            vol[j] += t
            vol[j + 1] -= t
        vol /= 3.0
        if (vol < self.P.min_piece_volume).any():
            return None, "volume"
        # re-assigned samples
        u = np.union1d(ia, ib)
        a_new = self.A[u].copy()
        b_new = self.B[u].copy()
        a_new[np.searchsorted(u, ia)] = ids[ra]
        b_new[np.searchsorted(u, ib)] = ids[rb]
        poid_ext = np.concatenate([self.poid[:base], np.array(c_oid)])
        s3n, s9n, idn = self.pair_tab(poid_ext[a_new], poid_ext[b_new])
        Wu = self.W[u]
        if idn.any():
            if self._identity_gate(u, idn, a_new, b_new, Wu, base, specs, X):
                return None, "identity"
        pair_oa = np.array([c_oid[j] for j in range(nc - 1)])
        pair_ob = np.array([c_oid[j + 1] for j in range(nc - 1)])
        s3p, s9p, idp = self.pair_tab(pair_oa, pair_ob)
        if idp.any():
            return None, "identity"

        def look(pid):
            if pid < base:
                p = self.pieces[pid]
                return p.R, p.c
            return specs[pid - base][0], specs[pid - base][1]
        # registry on coherent plane groups
        groups = []
        pl_u = self.PL[u]
        sel = s3n & (pl_u >= 0)
        coh_u = np.zeros(len(u), bool)
        if sel.any():
            key = (a_new[sel].astype(np.int64) * BIG + b_new[sel]) * 1000003 + pl_u[sel]
            _, first, inv = np.unique(key, return_index=True, return_inverse=True)
            idx_sel = np.flatnonzero(sel)
            for g in range(len(first)):
                e = idx_sel[first[g]]
                pl = int(pl_u[e])
                groups.append((int(a_new[e]), int(b_new[e]), self.PN[pl], float(self.PQ[pl]),
                               True, idx_sel[inv == g]))
        for j in range(nc - 1):
            if s3p[j]:
                groups.append((int(ids[j]), int(ids[j + 1]), n, float(qs[j]), True, None))
        new_recs = []                                      # coherent planes of the new state
        for (pa, pb, nn, qq, gated, members) in groups:
            Ra, ca = look(pa)
            Rb, cb = look(pb)
            if (xtal.plane_dev_from_111_deg(Ra, nn) > xtal.COHERENT_TOL_DEG
                    or xtal.plane_dev_from_111_deg(Rb, nn) > xtal.COHERENT_TOL_DEG):
                continue
            e1 = (qq - float(nn @ ca)) / d - 0.5
            e2 = (qq - float(nn @ cb)) / d - 0.5
            delta = 0
            if abs(e1 - round(e1)) * d <= 1e-6 and abs(e2 - round(e2)) * d <= 1e-6:
                delta = mirror_side(self.fcc, Ra, ca, Rb, cb, nn, qq)
            if not delta:
                if gated:
                    return None, "registry"
                continue
            new_recs.append((pa, pb, nn, qq, delta))
            if members is not None:
                coh_u[members] = True
        coh_new_plane = np.array([bool(s3p[j]) and any(r[0] == int(ids[j]) and r[1] == int(ids[j + 1])
                                                       and abs(r[3] - qs[j]) < 1e-9 for r in new_recs)
                                  for j in range(nc - 1)])
        if not self._stack_ok_samples(u, a_new, b_new, coh_u, new_recs, look):
            return None, "stack"
        dA = hp2 * sum(npl)
        dCoh = float((Wu * coh_u).sum() - (Wu * self.COH[u]).sum()
                     + hp2 * sum(npl[j] for j in range(nc - 1) if coh_new_plane[j]))
        dS9 = float((Wu * s9n).sum() - (Wu * self.S9[u]).sum()
                    + hp2 * sum(npl[j] for j in range(nc - 1) if s9p[j]))
        pl_ = _SampledPlan(X.pid, [], [], [], dA, dCoh, dS9, {})
        pl_.X, pl_.k, pl_.sign, pl_.ms, pl_.ups, pl_.n, pl_.qs = X, k, sign, list(ms), list(ups), n, qs
        pl_.specs, pl_.c_oid, pl_.ids, pl_.ra, pl_.rb, pl_.u = specs, c_oid, ids, ra, rb, u
        pl_.a_new, pl_.b_new, pl_.s3n, pl_.s9n, pl_.coh_u = a_new, b_new, s3n, s9n, coh_u
        pl_.pts, pl_.wins, pl_.s3p, pl_.s9p, pl_.coh_p, pl_.vol = (
            pts_l, wins, s3p, s9p, coh_new_plane, vol)
        pl_.cut_area = [hp2 * x for x in npl]
        pl_.info = dict(trd=X.trd, k=k, sign=sign, ms=list(ms), ups=list(ups), gen=X.gen, n=n,
                        qs=list(qs), cut_area=pl_.cut_area,
                        thick_layers=(ms[1] - ms[0]) if len(ms) == 2 else None,
                        mirror_sep=(mirror_separation(ms, ups) if len(ms) == 2 else None))
        lo_x, hi_x = X.extent(n)
        edges = [lo_x, *[float(q) for q in qs], hi_x]
        ext = [(edges[i + 1] - edges[i]) / d for i in range(nc)]
        if min(ext) * d < self.P.m_min * d - 1e-6:
            return None, "thickness"                       # same bound as the exact engine
        pl_.info.update(extent_layers=ext, min_extent_layers=min(ext))
        return pl_, ""

    def _stack_ok_samples(self, u, a_new, b_new, coh_u, new_recs, look) -> bool:
        """Mirror-layer separation s >= s_min for every piece bounded by two parallel coherent
        planes in the NEW state (existing coherent plane groups + the new ones)."""
        d = self.fcc.d111
        n_all = self.N
        touched = {int(x) for r in new_recs for x in (r[0], r[1])}
        if not touched:
            return True
        # coherent plane records per touched piece: (n_out, t, delta_out); existing groups are
        # recovered from stored COH samples that are NOT re-assigned by this plan
        mask_old = np.ones(n_all, bool)
        mask_old[u] = False
        recs: dict[int, dict] = {p: {} for p in touched}
        idx = np.flatnonzero(mask_old & self.COH[:n_all])
        if len(idx):
            gk = np.unique(np.column_stack([self.A[idx], self.B[idx], self.PL[idx]]), axis=0)
            for pa, pb, pl in gk:
                if int(pa) in touched or int(pb) in touched:
                    self._add_rec(recs, int(pa), int(pb), int(pl), look)
        idu = np.flatnonzero(coh_u)
        if len(idu):
            gk = np.unique(np.column_stack([a_new[idu], b_new[idu], self.PL[u][idu]]), axis=0)
            for pa, pb, pl in gk:
                if int(pa) in touched or int(pb) in touched:
                    self._add_rec(recs, int(pa), int(pb), int(pl), look)
        for (pa, pb, nn, qq, delta) in new_recs:
            if pa in touched:
                recs[pa][("n", pb, round(qq, 6))] = (nn, qq, delta)
            if pb in touched:
                recs[pb][("n", pa, round(qq, 6))] = (-nn, -qq, -delta)
        for _p, rr in recs.items():
            L_ = list(rr.values())
            for i in range(len(L_)):
                for j in range(i + 1, len(L_)):
                    n1, t1, d1 = L_[i]
                    n2, t2, d2 = L_[j]
                    if n1 @ n2 < -1 + 1e-9:
                        s = (t1 + t2) / d + 0.5 * (d1 + d2)
                        if int(round(s)) < self.P.s_min:
                            return False
        return True

    def _add_rec(self, recs, pa, pb, pl, look) -> None:
        """Add the coherent plane (group a|b on plane pl) to ``recs`` for pieces a and b;
        ``look(pid) -> (R, c)`` also resolves the NEW pieces of a plan."""
        nn, qq = self.PN[pl], float(self.PQ[pl])
        Ra, ca = look(pa)
        Rb, cb = look(pb)
        delta = mirror_side(self.fcc, Ra, ca, Rb, cb, nn, qq)
        if not delta:
            return
        if pa in recs:
            recs[pa][("p", pb, pl)] = (nn, qq, delta)
        if pb in recs:
            recs[pb][("p", pa, pl)] = (-nn, -qq, -delta)

    # -- commit -----------------------------------------------------------
    def commit(self, pl: Plan) -> None:
        assert isinstance(pl, _SampledPlan), "SampledEngine.commit requires a plan from plan_split"
        X, nc, ids, n, qs = pl.X, len(pl.ids), pl.ids, pl.n, pl.qs
        base = int(ids[0])
        assert base == self.next_pid
        newp = []
        for r in range(nc):
            R, c, g = pl.specs[r]
            hn, hq, hsx = [X.HN], [X.HQ], [X.HS]
            if r > 0:
                hn.append((-n)[None])
                hq.append(np.array([-qs[r - 1]]))
                hsx.append(np.array([True]))
            if r < nc - 1:
                hn.append(n[None])
                hq.append(np.array([qs[r]]))
                hsx.append(np.array([False]))
            P = SPiece(base + r, X.trd, R, c, g, pl.c_oid[r], np.vstack(hn), np.concatenate(hq),
                       parent=X.pid, role=("near", "twin", "far")[r])
            P.HS = np.concatenate(hsx)
            P.vol = float(pl.vol[r])
            P.kc = int(pl.k)
            P.depth = X.depth + 1
            P.n_split = n.copy()
            newp.append(P)
        self.poid = np.concatenate([self.poid[:base], np.array(pl.c_oid)])
        self.next_pid = base + nc
        u = pl.u
        self.A[u], self.B[u] = pl.a_new, pl.b_new
        self.S3[u], self.S9[u], self.COH[u] = pl.s3n, pl.s9n, pl.coh_u
        new_idx = []
        for j, pts in enumerate(pl.pts):
            m = len(pts)
            self._ensure(m)
            s0 = self.N
            sl = slice(s0, s0 + m)
            self.POS[sl], self.W[sl], self.WV[sl], self.NRM[sl] = pts, self.h_p ** 2, self.h_p ** 2, n
            self.A[sl], self.B[sl], self.S[sl] = ids[j], ids[j + 1], 0.0
            self.PL[sl] = len(self.planes)
            self.S3[sl], self.S9[sl], self.COH[sl] = bool(pl.s3p[j]), bool(pl.s9p[j]), bool(pl.coh_p[j])
            self.N += m
            self.planes.append(dict(n=n.copy(), q=float(qs[j]), trd=X.trd, parent=X.pid,
                                    below=int(ids[j]), above=int(ids[j + 1])))
            new_idx.append(np.arange(s0, s0 + m))
        self.PN = np.vstack([self.PN, np.array([n] * len(pl.pts))])
        self.PQ = np.concatenate([self.PQ, qs])
        for r in range(nc):
            ia = X.ia[pl.ra == r]
            ib = X.ib[pl.rb == r]
            if r < nc - 1:
                ia = np.concatenate([ia, new_idx[r]])
            if r > 0:
                ib = np.concatenate([ib, new_idx[r - 1]])
            newp[r].ia, newp[r].ib = np.sort(ia), np.sort(ib)
            self.pieces[newp[r].pid] = newp[r]
            self._cache(newp[r])
        del self.pieces[X.pid]
        self.A_tot += pl.dA_tot
        self.A_coh += pl.dA_coh
        self.A_s9 += pl.dA_s9
        rec = dict(pl.info)
        rec.update(parent=X.pid, children=[int(i) for i in ids], f3_after=self.f3,
                   f9_after=self.f9, n_pieces=len(self.pieces))
        self.splits.append(rec)

    def wedge_ok(self, plan) -> bool:   # pragma: no cover - rejected by Rule 32f
        return True

    # -- final contact table (grouped samples) ----------------------------
    def build_contacts(self) -> None:
        """Group the final samples into contacts (a, b, shift, plane) and set ``contacts``/``pc``."""
        n = self.N
        key = np.column_stack([self.A[:n], self.B[:n], np.round(self.S[:n] * 1000).astype(np.int64),
                               self.PL[:n]])
        uk, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        w = np.bincount(inv, weights=self.W[:n])
        nm: np.ndarray = np.stack(
            [np.bincount(inv, weights=self.W[:n] * self.NRM[:n][:, k]) for k in range(3)], 1)
        nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-30)
        coh = np.bincount(inv, weights=self.COH[:n].astype(float)) > 0.5 * np.bincount(inv)
        s3 = np.bincount(inv, weights=self.S3[:n].astype(float)) > 0.5 * np.bincount(inv)
        s9 = np.bincount(inv, weights=self.S9[:n].astype(float)) > 0.5 * np.bincount(inv)
        self.contacts, self.pc = {}, {p: set() for p in self.pieces}
        for g in range(len(uk)):
            e = first[g]
            a, b, pl = int(self.A[e]), int(self.B[e]), int(self.PL[e])
            c = Contact(a=a, b=b, s=self.S[e].copy(), poly=cast(np.ndarray, None), n=nm[g],
                        kind="split" if pl >= 0 else "env",
                        area=float(w[g]), cid=g, s3=bool(s3[g]), s9=bool(s9[g]), coh=bool(coh[g]))
            if c.coh:
                c.delta = mirror_side(self.fcc, self.pieces[a].R, self.pieces[a].c, self.pieces[b].R,
                                      self.pieces[b].c, self.PN[pl], float(self.PQ[pl])) if pl >= 0 else 0
            self.contacts[g] = c
            self.pc[a].add(g)
            self.pc[b].add(g)

    def recompute_areas(self):
        n = self.N
        return (float(self.W[:n].sum()), float((self.W[:n] * self.COH[:n]).sum()),
                float((self.W[:n] * self.S9[:n]).sum()))

    def geometry_hash(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for s in self.splits:
            h.update(np.array([s["parent"], s["k"], s["sign"], *s["ms"], *s["ups"]], dtype=np.int64).tobytes())
            h.update(np.asarray(s["qs"]).tobytes())
        for pid in sorted(self.pieces):
            p = self.pieces[pid]
            h.update(np.array([pid, p.trd, p.gen], dtype=np.int64).tobytes())
            h.update(p.R.tobytes())
            h.update(p.c.tobytes())
        return h.hexdigest()[:16]

    def audit_samples(self) -> dict:
        """Independent re-measurement at threshold 0 (no a_min): registry, separations,
        identity classes; the exact-polytope closure fields are reported as NaN-free zeros
        with ``closure_exact = False``."""
        d = self.fcc.d111
        n = self.N
        nfail = 0
        key = np.column_stack([self.A[:n], self.B[:n], self.PL[:n]])
        sel = np.flatnonzero((self.PL[:n] >= 0) & self.S3[:n])
        uk, first = np.unique(key[sel], axis=0, return_index=True)
        n_coh = 0
        min_layers = float("inf")
        for e in sel[first]:
            a, b, pl = int(self.A[e]), int(self.B[e]), int(self.PL[e])
            nn, qq = self.PN[pl], float(self.PQ[pl])
            pa, pb = self.pieces[a], self.pieces[b]
            if (xtal.plane_dev_from_111_deg(pa.R, nn) > xtal.COHERENT_TOL_DEG
                    or xtal.plane_dev_from_111_deg(pb.R, nn) > xtal.COHERENT_TOL_DEG):
                continue
            n_coh += 1
            e1 = (qq - float(nn @ pa.c)) / d - 0.5
            e2 = (qq - float(nn @ pb.c)) / d - 0.5
            if (abs(e1 - round(e1)) * d > 1e-6 or abs(e2 - round(e2)) * d > 1e-6
                    or mirror_side(self.fcc, pa.R, pa.c, pb.R, pb.c, nn, qq) == 0):
                nfail += 1
            lo_a, hi_a = pa.extent(nn)
            lo_b, hi_b = pb.extent(nn)
            min_layers = min(min_layers, (hi_a - lo_a) / d, (hi_b - lo_b) / d)
        # separations from the final coherent groups
        recs: dict[int, dict] = {p: {} for p in self.pieces}

        def look_final(pid):
            return self.pieces[pid].R, self.pieces[pid].c
        for e in sel[first]:
            a, b, pl = int(self.A[e]), int(self.B[e]), int(self.PL[e])
            self._add_rec(recs, a, b, pl, look_final)
        seps = []
        for _p, rr in recs.items():
            L_ = list(rr.values())
            for i in range(len(L_)):
                for j in range(i + 1, len(L_)):
                    n1, t1, d1 = L_[i]
                    n2, t2, d2 = L_[j]
                    if n1 @ n2 < -1 + 1e-9:
                        seps.append(int(round((t1 + t2) / d + 0.5 * (d1 + d2))))
        classes = {"perfect": 0, "inherited": 0, "new_misfit": 0}
        area = {"perfect": 0.0, "inherited": 0.0, "new_misfit": 0.0}
        for c in self.contacts.values():
            pa, pb = self.pieces[c.a], self.pieces[c.b]
            if xtal.pair_flags(pa.R[None], pb.R[None])[2][0]:
                k = self.identity_class(pa, pb, c)
                classes[k] += 1
                area[k] += c.area
        A, Ac, A9 = self.recompute_areas()
        return dict(
            n_coherent_contacts=n_coh, n_registry_failures=nfail,
            **diagnostics.creation_thickness(self),
            coherent_area_share_below_mmin_layers=float("nan"),
            min_coherent_slab_layers=(min_layers if n_coh else float("nan")),
            n_lamella_separations=len(seps), min_mirror_separation=(min(seps) if seps else -1),
            n_separation_below_smin=int(sum(1 for s in seps if s < self.P.s_min)),
            identity_contacts=classes, identity_area_A2=area,
            n_new_misfit_contacts=classes["new_misfit"], closure_exact=False,
            total_area_bookkeeping_err_rel=abs(A - self.A_tot) / A,
            coherent_area_bookkeeping_err_rel=abs(Ac - self.A_coh) / max(Ac, 1.0))


# --------------------------------------------------------------------------
class TwinSampledTessellation(Tessellation):
    """Twin pieces of a non-polytope parent: ownership = parent.owns AND BSP half-spaces."""

    def __init__(self, parent: Tessellation, result: TwinResult, engine: SampledEngine, L):
        self._parent = parent
        self._L = np.asarray(L, dtype=np.float64).copy()
        M = result.n_pieces
        self._n = M
        self._seeds = np.asarray(result.origin, dtype=np.float64).copy()
        self._trd = np.asarray(result.trd_of, dtype=np.int64).copy()
        new_to_old = {v: k for k, v in result.old_to_new.items()}
        self._hs = []
        self._rad = np.empty(M)
        for i in range(M):
            p = engine.pieces[new_to_old[i]]
            self._hs.append(p.hs)
            assert p.Pa is not None and p.Pb is not None, "SPiece sample cache not initialized"
            pts = np.vstack([p.Pa, p.Pb]) if len(p.Pa) + len(p.Pb) else np.zeros((1, 3))
            self._rad[i] = float(np.max(np.linalg.norm(pts - self._seeds[i], axis=1))) + 2.0 * engine.h_p
        self._pieces_of_trd: dict[int, list[int]] = {}
        for i, t in enumerate(self._trd):
            self._pieces_of_trd.setdefault(int(t), []).append(i)
        # neighbours = pieces that meet through at least one grain boundary: pieces of ONE crystal whose lattices
        # continue each other (``identity_perfect`` contacts only) share no boundary, as on the exact path
        ct = result.contacts
        labels = ct["label"] if "label" in ct else [""] * len(ct["a"])
        self._adj = sorted({(int(min(a, b)), int(max(a, b)))
                            for a, b, lab in zip(ct["a"], ct["b"], labels, strict=True)
                            if a != b and str(lab) != "identity_perfect"})
        self._voxel: VoxelGrid | None = None
        self._voxel_is_explicit = False
        self._shift_cache: dict[int, np.ndarray] = {}
        self.twin_result = result
        self.memory_limit_bytes = parent.memory_limit_bytes
        self.memory_limit_source = parent.memory_limit_source

    @staticmethod
    def _mask(X, hs):
        m = np.ones(len(X), dtype=bool)
        for nv, off, strict in hs:
            t = X @ nv
            m &= (t < off) if strict else (t <= off)
        return m

    def owns(self, X, i):
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        m = self._mask(X, self._hs[i])
        idx = np.nonzero(m)[0]
        if len(idx):
            m[idx] = self._parent_owns(X[idx], int(self._trd[i]))
        return m

    def _parent_owns(self, X, t):
        """Envelope ownership of TRD *t*, image-exact at the unwrapped point.

        The cut-plane half-spaces of a piece live in the TRD's home frame, so
        the envelope test must say *which periodic image* of a point belongs
        to the TRD.  A parent that repairs periodic connectivity voxel-wise
        (``perturbed_distance``, G5) answers per wrapped voxel and exposes
        ``owns_home_frame`` for exactly this purpose; every other parent is
        image-exact already and is queried through ``owns``.
        """
        fn = getattr(self._parent, "owns_home_frame", None)
        return fn(X, t) if fn is not None else self._parent.owns(X, t)

    def _image_shifts(self, t: int) -> np.ndarray:
        """Periodic image shifts ``(S, 3)`` that can contain the home cell of TRD *t*: every integer ``s``
        with ``|s_ax| <= (R_t + span_ax) / L_ax`` (at least the 27 of :data:`SHIFTS`), ``R_t =
        parent.bounding_radius(t)``, ``span_ax = max(|seed_ax|, |L_ax - seed_ax|)``.

        A wrapped point ``W`` lies in ``[0, L)`` and the home cell lies in the bounding sphere of the seed, so
        the image ``W + s L`` that the TRD owns satisfies ``|W_ax + s_ax L_ax - seed_ax| <= R_t``, i.e.
        ``|s_ax| L_ax <= R_t + |W_ax - seed_ax| <= R_t + span_ax``.  For a seed inside the box
        (``span_ax < L_ax``, always the case for seeded grains) this is ``ceil(R_t / L_ax)``: a parent whose
        cells stay within one box length of their seeds (flat, power, weighted, perturbed, warp in practice)
        needs exactly the 27 images this module always used; a high-aspect-ratio
        :class:`AnisotropicTessellation` (cells several box lengths long) needs the farther shells, which are
        only visited for a row that the first 27 did not resolve."""
        sh = self._shift_cache.get(t)
        if sh is None:
            r = float(self._parent.bounding_radius(t))
            seed = np.asarray(self._parent.seeds[t], dtype=np.float64)
            span = np.maximum(np.abs(seed), np.abs(self._L - seed))
            reach = np.maximum(np.ceil(r / self._L - 1e-12), np.floor((r + span) / self._L + 1e-9))
            sh = reach_shifts(reach)
            self._shift_cache[t] = sh
        return sh

    def _claim(self, W, rows, t: int, out) -> np.ndarray:
        """Name, in ``out[rows]``, the piece of TRD *t* that owns each wrapped point ``W[rows]`` in some
        periodic image of it; return the rows that no image of *t* owns.  A row owned by an image of *t* that
        lies in none of the pieces raises: the cut planes of a TRD partition its home cell."""
        pieces = self._pieces_of_trd[t]
        todo = rows
        for s in self._image_shifts(t):
            if not len(todo):
                break
            Y = W[todo] + s * self._L
            inside = self._parent_owns(Y, t)
            hit, Yh = todo[inside], Y[inside]
            for p in pieces:
                mm = self._mask(Yh, self._hs[p])
                out[hit[mm]] = p
                hit, Yh = hit[~mm], Yh[~mm]
            if len(hit):
                raise TessellationError(
                    f"twins: {len(hit)} point(s) (first {np.array2string(W[hit[0]], precision=6)}) are owned "
                    f"by TRD {t} but lie in none of its {len(pieces)} pieces: the half-spaces of the pieces "
                    "do not partition the home cell.")
            todo = todo[~inside]
        return todo

    def grain_of(self, X):
        """Piece that owns each point.  The TRD is the parent's (torus) label; the piece is decided in the
        image of the point that the TRD owns.  A point no image of its TRD owns -- the parent's ``grain_of``
        and ``owns`` break an exact tie differently (lowest grain id / lowest replica index) -- is named by the
        ownership predicate, the one the atom fill and :meth:`owns` use; a point that no image of any TRD owns
        raises (the old fallback to ``pieces[0]`` named a piece the point need not even touch)."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        W = X.copy()
        W %= self._L
        W[W >= self._L] = 0.0
        trd = self._parent.grain_of(W)
        out = np.full(len(W), -1, dtype=np.int32)
        lost = []
        for t in np.unique(trd):
            sel = np.nonzero(trd == t)[0]
            pieces = self._pieces_of_trd[int(t)]
            if len(pieces) == 1:
                out[sel] = pieces[0]
                continue
            left = self._claim(W, sel, int(t), out)
            if len(left):
                lost.append(left)
        if lost:
            todo = np.concatenate(lost)
            for t in sorted(self._pieces_of_trd):
                todo = self._claim(W, todo, int(t), out)
                if not len(todo):
                    break
            if len(todo):
                raise TessellationError(
                    f"twins: {len(todo)} point(s) (first {np.array2string(W[todo[0]], precision=6)}) are owned "
                    "by no periodic image of any TRD, so no piece can be named for them: the parent's "
                    "bounding_radius() under-reports a cell (reach of the image search), or its grain_of "
                    "and owns disagree beyond an exact tie.")
        return out

    def _home_image(self, X, t):
        """``(Y, found)``: for every row the periodic image ``Y = X + s L`` in which the cut planes of
        TRD *t* are to be evaluated, and whether that image lies in the TRD's home cell.

        The cut-plane half-spaces of a piece are defined in the TRD's home frame, so any
        distance to them needs the point in that frame.

        * a point the TRD already owns (every atom of the fill/overlap stages, which are in the
          unwrapped home frame) is returned unchanged, ``found`` True;
        * a wrapped point whose torus cell belongs to *t* is searched over the images of
          :meth:`_image_shifts` (a provable reach, exactly like :meth:`grain_of`), ``found`` True;
        * a point outside the TRD in every image (``found`` False) is taken to the image NEXT TO the home cell
          (:func:`_image_shift`: the nearest replica of the seed in the diagram's own distance -- Euclidean
          for flat / power / additive / perturbed parents, the grain's metric for an anisotropic parent, the
          warped point for a warp parent), so that the half-space terms of :meth:`margin` are those of the
          home frame next to the cell and the margin does not jump where the point crosses the TRD boundary.
          That image is the one the TRD owns at the boundary, for any cell length.  (The Euclidean minimum
          image about the seed used to be taken for every parent: it is the image next to the cell only while
          the cell stays within half a box length of its seed, which a high-aspect-ratio anisotropic cell, or
          a warped cell of a few-grain box, does not.)

        A row inside the TRD's torus cell for which no image within the reach is owned is an exact tie
        (``parent.margin`` is zero: ``parent.grain_of`` and ``parent.owns`` break it differently), so it is
        outside the TRD by the ownership predicate and is treated as such; a row with a positive parent margin
        has no owned image only if the parent's ``bounding_radius`` under-reports its cell, which raises."""
        owned = self._parent_owns(X, t)
        if owned.all():
            return X, owned
        Y = X.copy()
        found = owned.copy()
        todo = np.nonzero(~owned)[0]
        W = X[todo] % self._L
        W[W >= self._L] = 0.0
        inside = self._parent.grain_of(W) == t
        res, Wr = todo[inside], W[inside]
        for s in self._image_shifts(t):
            if not len(res):
                break
            Ys = Wr + s * self._L
            ok = self._parent_owns(Ys, t)
            Y[res[ok]] = Ys[ok]
            found[res[ok]] = True
            res, Wr = res[~ok], Wr[~ok]
        if len(res) and (self._parent.margin(Wr, t) > TWIN_MARGIN_TIE_TOL).any():
            raise TessellationError(
                f"twins: {len(res)} point(s) (first {np.array2string(Wr[0], precision=6)}) lie inside the cell "
                f"of TRD {t} but no periodic image within the reach of the image search is owned by it: the "
                "parent's bounding_radius() under-reports the cell.")
        out = np.nonzero(~found)[0]
        if len(out):
            Y[out] = X[out] + _image_shift(self._parent, X[out], t, self._L) * self._L
        return Y, found

    def margin(self, X, i):
        """Signed distance estimate to the piece boundary: ``min(parent margin, slack of each
        cut-plane half-space)``, positive inside, <= 0 outside.

        The cut planes live in the TRD's home frame, so the point is first taken to its home image
        (:meth:`_home_image`): wrapped and unwrapped queries of the same torus point agree, and a
        point already in the home frame (every atom during fill/overlap) is evaluated exactly as
        given.  A point outside the TRD in every image is evaluated in the image NEXT TO the TRD's home cell
        (:func:`_image_shift`), with the SAME ``min`` over the plane slacks: the function is continuous
        where a point crosses the TRD boundary, for cells of any length (dropping the plane terms outside the
        TRD made the margin of a piece jump by the plane distance, tens of A, and corrupted the level-set
        curvature and ``gb_mesh`` of every boundary next to a twin lamella; reading them in the Euclidean
        minimum image about the seed did the same for a cell longer than half the box).

        What the value promises:

        * **sign** (always): ``margin >= 0`` inside the piece and ``<= 0`` outside -- outside the TRD the
          parent margin is negative whatever image the planes are read in, inside it the planes are read in
          the home image;
        * **continuity**: Lipschitz wherever the parent margin is (``min`` of Lipschitz functions), across a
          TRD boundary included.  At an interface of the TRD with its OWN periodic image the parent margin
          is zero (every backend's ``margin`` counts the grain's own other images among the competitors),
          so the switch of the image nearest to the seed there does not make the value jump;
        * **magnitude**: the plane terms are exact Euclidean distances to the infinite planes, so next to the
          piece the result is a lower bound of the distance to the piece boundary *whenever the parent's
          margin is one* (exact for Voronoi/power parents; the anisotropic parent's margin is
          1/s_min-Lipschitz in the Euclidean distance, a lower bound when every semi-axis scaling is >= 1;
          for the warp and perturbed parents it is the parent's own, not certified, margin -- cf.
          ``gb_shell_lower_bound``).  Far outside the TRD the value is a negative number of no further
          meaning."""
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        t = int(self._trd[i])
        Y, _found = self._home_image(X, t)
        m = self._parent.margin(Y, t)
        for nv, off, _strict in self._hs[i]:
            m = np.minimum(m, off - Y @ nv)
        return m

    def adjacency(self):
        return list(self._adj)

    def boundary_adjacency(self):
        """The pairs of pieces that share a grain boundary: ``adjacency()`` (kept for the callers that ask for the
        boundary pairs by name, ``analysis.grains``)."""
        return self.adjacency()

    def crystal_domains(self) -> CrystalDomains:
        """The crystal domains of the pieces (:meth:`TwinEngine.domain_table`): ``label[i]`` is the lowest piece
        id of the domain of piece ``i`` (the pieces joined by ``identity_perfect`` contacts, one crystal; a
        piece without such a contact is its own domain).  The sampled engine has perfect contacts only where
        a box vector is a vector of the piece lattice (a box-aligned orientation in a commensurate box); a
        random orientation never has one.  The sphericity of a piece is the sphericity of its domain: the voxel
        statistics read ``label`` (``analysis.statistics``), the voxel winding search then sees the domain."""
        res = self.twin_result
        assert isinstance(res.engine, TwinEngine), "the twin result keeps its engine"
        return res.engine.domain_table(res.old_to_new)

    def bounding_radius(self, i):
        return float(self._rad[i])

    @property
    def seeds(self):
        return self._seeds.copy()

    @property
    def n_grains(self):
        return self._n

    def voxel_grid(self):
        if self._voxel is None:
            from grainsmith.tessellation.voxel import build_voxel_grid
            self._voxel = build_voxel_grid(self, self._L, "auto")
        return self._voxel

    @property
    def parent(self):
        return self._parent

    # Envelope (parent) quantities.  The twin cuts do not change the TRD
    # envelope, so these two summary values are the parent's own; they are
    # exposed by name (no generic attribute forwarding) and raise
    # AttributeError for a parent that has no such quantity.
    @property
    def n_colors(self) -> int:
        """Number of scalar fields the ``perturbed_distance`` envelope
        synthesized (graph-colouring result + fixed slack) -- parent value."""
        return cast(Any, self._parent).n_colors

    @property
    def reassigned_fraction(self) -> float:
        """Fraction of analysis voxels the parent's G5 connectivity repair
        reassigned (``perturbed_distance`` envelope) -- parent value."""
        return cast(Any, self._parent).reassigned_fraction

    @property
    def reference_wavelength(self) -> float:
        """Resolved reference-octave anchor wavelength (A) of the ``perturbed_distance``
        envelope (``amplitude_convention`` reporting) -- parent value."""
        return cast(Any, self._parent).reference_wavelength

    @property
    def kappa(self) -> float:
        """sigma(reference octave) / sigma(whole band) used to resolve the envelope's
        total-RMS-equivalent amplitude (1.0 under ``total_rms``) -- parent value.  Not to be
        confused with the Crofton calibration ``crofton_kappa`` of the sample engine."""
        return cast(Any, self._parent).kappa

    @property
    def amplitude_total_rms(self) -> float:
        """Realized total-RMS-equivalent amplitude (A) of the ``perturbed_distance`` envelope
        (the value that multiplies the unit-RMS fields) -- parent value."""
        return cast(Any, self._parent).amplitude_total_rms

    # Warp-field quantities (``boundaries.curved.method: warp``).  The twin cuts act on the
    # warped envelope's grains and leave the displacement field u(x) untouched, so the
    # warp flag, the max-gradient guard value and the field itself are the parent's own.
    # Same contract as above: named read-only properties; ``grad_max`` / ``field`` raise
    # AttributeError for a parent that is not a ``WarpTessellation`` (test ``is_warp_geometry``
    # first).
    @property
    def is_warp_geometry(self) -> bool:
        """True exactly when the envelope is a warp tessellation -- parent value."""
        return self._parent.is_warp_geometry

    @property
    def grad_max(self) -> float:
        """max‖∇u‖ of the warp field (gate G6 quantity) -- parent value."""
        return cast(Any, self._parent).grad_max

    @property
    def field(self) -> np.ndarray:
        """The warp displacement field u, shape (3, Nx, Ny, Nz) -- parent value."""
        return cast(Any, self._parent).field


# --------------------------------------------------------------------------
def build_sampled(parent: Tessellation, quats: np.ndarray, params: TwinParams,
                  rng: np.random.Generator, L: np.ndarray) -> TwinResult:
    """Cut every TRD of a NON-CONVEX tessellation into coherent twin lamellae (sample path)."""
    try:
        import skimage  # noqa: F401
    except ImportError as exc:
        raise ConfigError("twins on curved envelopes need scikit-image (pip install "
                          "'grainsmith[mesh]'): the envelope surface is meshed by marching "
                          "cubes.") from exc
    L = np.asarray(L, dtype=np.float64)
    R_parent = np.array([quat_to_matrix(q) for q in quats])
    seeds = parent.seeds
    sp = params.sample
    env = env_surface(parent, seeds, L, sp.h_mesh, sp.max_edge)
    # Crofton calibration of the TRD-TRD area (seeded from the twins stream)
    cp = params.crofton
    cr = crofton_sv(lambda P: parent.grain_of(P), L, cp.n_lines, cp.length_factor * float(L.max()),
                    cp.step, rng)
    V = float(np.prod(L))
    ns = env["a"] != env["b"]
    A_mesh_ns = float(env["w"][ns].sum())
    if not A_mesh_ns > 0.0:
        raise TessellationError(
            "twins: the envelope has no surface between different TRDs (every face is a face of a TRD with its "
            "own periodic image, e.g. a single TRD in the box), so the Crofton calibration of the TRD-TRD area "
            "is undefined; use at least two TRDs, or commensurate twins for a single crystal.")
    kappa = cr["S_V"] * V / A_mesh_ns
    if not (0.5 < kappa < 1.5):
        raise TessellationError(
            f"twins: the Crofton area ({cr['S_V'] * V:.4g} A^2) and the envelope mesh area "
            f"({A_mesh_ns:.4g} A^2) disagree by a factor {kappa:.3f}; refine "
            "twins.sample.h_mesh_A or twins.crofton.n_lines.")
    env["wv"] = env["w"].copy()
    env["w"] = env["w"] * kappa
    eng = SampledEngine(parent, L, env, R_parent, seeds, params)
    eng.kappa = kappa
    trd_vols = np.array([p.vol for p in eng.pieces.values()])
    for i, e in enumerate(eng.envs):
        e.volume = float(trd_vols[i])
    # self-join diagnostic from the own-image samples
    report: dict = {}
    selfm = env["a"] == env["b"]
    sj_area = float((env["w"] * selfm).sum()) if selfm.any() else 0.0
    eps = (np.array([xtal.misfit_vector_lab(R_parent[a], s, params.a)
                     for a, s in zip(env["a"][selfm], env["s"][selfm], strict=True)])
           if selfm.any() else np.zeros((0, 3)))
    # per-patch aggregation (own-image samples of one patch share a, b, shift)
    if selfm.any():
        ww = env["w"][selfm]
        e = np.linalg.norm(eps, axis=1)
        en = np.abs(np.einsum("ij,ij->i", eps, env["nrm"][selfm]))
        et = np.sqrt(np.maximum(e ** 2 - en ** 2, 0.0))
        sj_eps = float((ww * e).sum() / ww.sum())
        sj_en = float((ww * en).sum() / ww.sum())
        sj_et = float((ww * et).sum() / ww.sum())
        sj_max = float(e.max())
        trds = sorted({int(a) for a in env["a"][selfm]})
        # one face per (TRD, periodic shift): the own-image samples of a patch share both
        n_faces = len(np.unique(np.column_stack([env["a"][selfm],
                                                 np.round(env["s"][selfm] * 1000.0).astype(np.int64)]), axis=0))
        vs = float(trd_vols[trds].sum() / trd_vols.sum())
        share = sj_area / eng.A_env0
        report.update(
            selfjoin_n_trd=len(trds), selfjoin_n_trd_frac=len(trds) / len(eng.envs),
            selfjoin_vol_share=vs, selfjoin_area_share=share, selfjoin_n_faces=int(n_faces),
            selfjoin_eps0_aw=sj_eps, selfjoin_eps0_normal_aw=sj_en,
            selfjoin_eps0_inplane_aw=sj_et,
            selfjoin_eps0_aw_dnn=sj_eps / eng.fcc.d_nn, selfjoin_eps0_max=sj_max,
            selfjoin_area_share_nearcommensurate=float(
                (ww * (e < diagnostics.EPS_NEAR_FRAC * eng.fcc.d_nn)).sum() / ww.sum()),
            selfjoin_f_del_pred=float((ww * diagnostics.dhat(e / eng.fcc.d_nn, params.a)).sum()
                                      / (V * 4.0 / params.a ** 3)),
            selfjoin_f3_bound=share,
            selfjoin_level=diagnostics.selfjoin_level(share, vs, len(trds)))
    else:
        report.update(selfjoin_n_trd=0, selfjoin_n_trd_frac=0.0, selfjoin_vol_share=0.0,
                      selfjoin_area_share=0.0, selfjoin_n_faces=0, selfjoin_eps0_aw=0.0,
                      selfjoin_eps0_normal_aw=0.0, selfjoin_eps0_inplane_aw=0.0,
                      selfjoin_eps0_aw_dnn=0.0, selfjoin_eps0_max=0.0,
                      selfjoin_area_share_nearcommensurate=0.0, selfjoin_f_del_pred=0.0,
                      selfjoin_f3_bound=0.0, selfjoin_level="OK")
    S_V = eng.A_env0 / V
    report.update(diagnostics.capacity_check(S_V, params))
    n_pieces0 = len(eng.pieces)
    bld = control.build(eng, rng)
    report.update({f"build_{k}": v for k, v in bld.items() if k != "eligible_trds"})
    report["build_eligible_trds"] = bld["eligible_trds"]
    eng.build_contacts()
    res = finalize(eng, quats)
    report.update(engine="sampled", n_trd=len(eng.envs), n_pieces=res.n_pieces,
                  n_pieces_untwinned=n_pieces0,
                  n_trd_twinned=int(len(set(res.trd_of[res.depth > 0].tolist()))),
                  geometry_sha256_16=eng.geometry_hash(), f3_coherent=eng.f3, f9_strict=eng.f9,
                  f3_target=params.f3_target if params.f3_target is not None else "capacity",
                  f9_target=params.f9_target, tolerance=params.tolerance,
                  S_V_trd_per_A=S_V, a_A=params.a, d111_A=eng.fcc.d111,
                  crofton_S_V_per_A=cr["S_V"], crofton_se_per_A=cr["se"],
                  crofton_n_lines=cr["n_lines"], crofton_step_A=cr["step"],
                  crofton_crossings=cr["crossings"], crofton_kappa=kappa,
                  crofton_mesh_area_nonself_A2=A_mesh_ns, plane_quadrature_h_A=eng.h_p)
    report.update(diagnostics.composition(res))
    report.update(eng.audit_samples())
    for k in ("max_trd_volume_closure_rel", "box_volume_closure_rel", "max_piece_area_closure_rel"):
        report[k] = float("nan")
    # thin-tip / junction diagnostics need exact polytopes: reported as not available
    for k in ("thin_coherent_area", "thin_thin_area", "thin_sliver_area", "thin_thin_tip_share",
              "thin_sliver_share", "thin_max_side_sliver_A2", "thin_lam", "thin_delta",
              "thin_delta_int", "thin_a_tol"):
        report[k] = float("nan")
    report.update(thin_n_coherent_contacts=0, junction_n_lines=0.0, junction_J0=0.0, junction_J1=0.0,
                  junction_J2=0.0, junction_J3=0.0, junction_strict_testable=0.0,
                  junction_strict_violating=0.0, junction_brandon_testable=0.0,
                  junction_brandon_violating=0.0, junction_types_strict={})
    report["lamella_layers"], report["lamella_mirror_sep"] = lamella_cut_lists(res.splits)
    res.report = report
    res.tess = TwinSampledTessellation(parent, res, eng, L)
    return res


__all__ = ["SampledEngine", "TwinSampledTessellation", "build_sampled", "crofton_sv",
           "env_surface", "REASONS"]
