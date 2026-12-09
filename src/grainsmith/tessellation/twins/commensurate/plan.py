"""Deterministic geometry plan of a commensurate model: box, grains, orientations, periodic
vectors -- everything that follows EXACTLY from the discrete user parameters.

The plan is a pure function of the ``twins.commensurate`` block, the lattice parameter ``a``
and ``s_min`` / ``m_min``.  It is evaluated twice: at config-resolve time (to derive
``box.lengths`` / ``grains.number`` and to refuse infeasible input with a clear error, Rules
36-40) and again at run time (to build the model).  Nothing stochastic happens here; seeded
choices (random lamella thicknesses, random families) and the grain-2 translation scan are
made by the builder with the ``twins`` RNG stream / a deterministic grid.

Orientation convention (explicit, written to ``resolved_config.yaml``): ``R`` is the
crystal->lab rotation of grainsmith (``atom = c + R @ (a * lattice point)``); its ROWS are the
lab axes expressed in the crystal frame.  Lengths in Angstrom, ``a`` = conventional cubic
lattice parameter, ``d111 = a / sqrt(3)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from grainsmith.errors import ConfigError
from grainsmith.orientation.quaternion import matrix_to_quat
from grainsmith.tessellation.twins import crystallography as xtal
from grainsmith.tessellation.twins.commensurate import bicrystal as bx
from grainsmith.tessellation.twins.commensurate import lattice as lat
from grainsmith.tessellation.twins.commensurate.slabs import SlabSpec

KINDS = ("single_crystal", "film", "bicrystal")
MIN_BOX_D_NN = 3.0
"""Minimum box length per axis in nearest-neighbour distances: the periodic pair search (overlap
cutoff 0.85 d_nn) and the CNA neighbour shell (1.2 d_nn) are only unambiguous for a box of at
least ~2 x 1.2 d_nn; 3 d_nn leaves a margin (Rule 37b)."""
SIGMA_TO_PLANE = {5: (3, 1), 13: (5, 1), 17: (4, 1)}
"""Default boundary plane ``(h k 0)`` of the Sigma values verified in the prototype study
(Sigma5 (310), Sigma13 (510), Sigma17 (410)).  Other planes are given explicitly."""


@dataclass
class CommensuratePlan:
    kind: str
    a: float
    L: np.ndarray                      # (3,) box lengths (A)
    slabs: list[SlabSpec]              # TRDs (grain 2's origin is provisional until the scan)
    vecs: list[np.ndarray]             # periodic vectors that generate twin-plane images
    info: dict = field(default_factory=dict)
    film: dict | None = None
    tilt: bx.TiltSpec | None = None
    lateral_multiples: tuple[int, int] | None = None
    translation: object = "scan"
    translation_steps: int = 8

    @property
    def d111(self) -> float:
        return self.a / math.sqrt(3.0)

    @property
    def n_grains(self) -> int:
        return len(self.slabs)

    def quats(self) -> np.ndarray:
        return np.array([matrix_to_quat(s.R) for s in self.slabs])


# ---------------------------------------------------------------------------------------
# film stacking rule
# ---------------------------------------------------------------------------------------
def alternating_sum(layers) -> int:
    """``sum(t_odd) - sum(t_even)`` with 1-based domain index (domain 1 = matrix X)."""
    return int(sum(layers[0::2]) - sum(layers[1::2]))


def stacking_periodic(layers) -> bool:
    """Mod-3 stacking rule (derived and verified, docs/physics.md): a film of domain
    thicknesses ``t_1..t_J`` (twin-plane separations in {111} layers, domain 1 = matrix) is
    periodic along z iff ``sum_odd t - sum_even t = 0 (mod 3)``.  Proof: the domain reached after
    the J twin operations (the periodic wrap included for even J) is the matrix lattice shifted
    along z by ``2 sum_even t d111``; it must coincide with the periodic image shifted by
    ``N d111 = (sum_odd t + sum_even t) d111``; the only lattice translations along [111] are
    multiples of 3 d111."""
    return alternating_sum(layers) % 3 == 0


def film_layers_check(layers, s_min: int, m_min: int | None = None) -> None:
    """Refuse a film stack the construction cannot realise.  Every domain is at least ``s_min`` layers
    (Rule 38a) and, when ``m_min`` is given and larger, at least ``m_min`` layers (the gate G29 refuses a
    smaller domain at creation; refusing it here keeps the failure at G1)."""
    if len(layers) < 1:
        raise ConfigError("twins.commensurate.layers must contain at least one domain thickness.")
    for i, t in enumerate(layers):
        if not (isinstance(t, int) and not isinstance(t, bool)) or t < s_min:
            raise ConfigError(
                f"twins.commensurate.layers[{i}] = {t!r}: every domain thickness (twin-plane "
                f"separation, in {{111}} layers) must be an integer >= s_min = {s_min} "
                "(s = 1 is an intrinsic and s = 2 an extrinsic stacking fault, not a twin; Rule 38a).")
    if m_min is not None and len(layers) > 1:
        # G29 reads the PERIOD-AWARE domain thickness: with an odd number of domains the first and the last
        # one are one crystal through the periodic boundary (cf. ChainFamily.min_layers)
        dom = list(layers)
        if len(dom) % 2 == 1:
            dom = [dom[0] + dom[-1]] + dom[1:-1]
        j = min(range(len(dom)), key=dom.__getitem__)
        if dom[j] < m_min:
            what = (f"the first and last domains (one crystal through the periodic boundary) are together "
                    f"{dom[j]} layers thick" if len(layers) % 2 == 1 and j == 0
                    else f"domain {j + 1} is {dom[j]} layers thick")
            raise ConfigError(
                f"twins.commensurate.layers = {list(layers)}: {what}, below twins.m_min = {m_min} (the "
                "minimum domain thickness of the construction, gate G29). Raise the thickness or lower "
                "twins.m_min (Rule 38a).")
    if not stacking_periodic(layers):
        asum = alternating_sum(layers)
        raise ConfigError(
            f"twins.commensurate.layers = {list(layers)}: the alternating thickness sum "
            f"sum(odd) - sum(even) = {asum} is not a multiple of 3 (residue {asum % 3}). The stack "
            "is not periodic along z: the matrix lattice reached after the twin operations is "
            "displaced from its periodic image by a non-lattice vector along [111], which would "
            "put an extra stacking fault (or overlapping atoms) at the periodic boundary "
            "(mod-3 stacking rule, Rule 38b). Change one thickness so that the alternating sum "
            "is divisible by 3, e.g. [6, 6, 6], [4, 5, 4] or [3, 9, 3].")


def random_film_feasible(n_domains: int, total: int, s_min: int, m_min: int | None = None) -> tuple[bool, str]:
    """Can ANY stack of ``n_domains`` domains and ``total`` layers be drawn by :func:`draw_layers`?
    ``(ok, reason)``: ``reason`` says which necessary condition fails (empty if ``ok``).

    A drawn stack has every domain >= ``floor = max(s_min, m_min)`` layers and satisfies the mod-3 rule
    (:func:`stacking_periodic`), so (proved; checked against an exhaustive search in the tests):

    * ``n_domains = 1``: the stack is the one domain ``[total]``: ``total >= s_min`` and ``3 | total``;
    * ``n_domains >= 2``: ``total >= n_domains * floor``, and with ``R = total - n_domains * floor`` free layers
      the even-numbered domains (``n_domains // 2`` of them) have to sum to ``E = -total (mod 3)`` (from
      ``sum(odd) - sum(even) = total - 2 E = 0 (mod 3)``); ``E = (n_domains // 2) floor + x`` with ``0 <= x <= R``
      free, so the stack exists iff ``(-total - (n_domains // 2) floor) mod 3 <= R``."""
    n, total = int(n_domains), int(total)
    floor = int(s_min) if m_min is None else max(int(s_min), int(m_min))
    if n < 1:
        return False, "n_domains must be >= 1"
    if n == 1:
        if total < s_min:
            return False, f"a single domain of {total} layers is thinner than s_min = {s_min}"
        if total % 3:
            return False, (f"a single domain of {total} layers (no twin plane) is periodic along z only if its "
                           f"thickness is a multiple of 3 (mod-3 stacking rule; residue {total % 3})")
        return True, ""
    if total < n * floor:
        return False, (f"{n} domains of at least max(s_min, m_min) = {floor} layers need total_layers >= "
                       f"{n * floor}, got {total}")
    r = (-total - (n // 2) * floor) % 3
    if r > total - n * floor:
        return False, (f"no stack of {n} domains of >= {floor} layers and total {total} layers satisfies the "
                       "mod-3 stacking rule (sum(odd) - sum(even) = 0 mod 3)")
    return True, ""


def draw_layers(rng: np.random.Generator, n_domains: int, total: int, median: float,
                sigma: float, s_min: int, max_tries: int = 100000, m_min: int | None = None) -> list[int]:
    """Seeded random stack of ``n_domains`` domains with total thickness ``total`` layers.

    ``n_domains - 1`` thicknesses follow the H+ law ``max(floor, round(median exp(sigma Z)))``
    (``Z ~ N(0,1)``, drawn from the ``twins`` stream; ``floor = max(s_min, m_min)``); the last domain
    takes the remainder.  A draw is accepted iff the remainder is ``>= floor`` and the stack satisfies the
    mod-3 rule; otherwise it is redrawn (rejection sampling, bounded by ``max_tries``).  With
    ``m_min <= s_min`` (the default) the stream is the one of the ``s_min``-only rule."""
    floor = s_min if m_min is None else max(s_min, int(m_min))
    if n_domains == 1:
        lay = [int(total)]
        film_layers_check(lay, s_min, m_min)
        return lay
    for _ in range(max_tries):
        z = rng.standard_normal(n_domains - 1)
        t = [max(floor, int(round(median * math.exp(sigma * float(zz))))) for zz in z]
        last = total - sum(t)
        if last < floor:
            continue
        lay = t + [int(last)]
        if stacking_periodic(lay):
            return lay
    raise ConfigError(
        f"twins.commensurate: no stack of {n_domains} domains with total {total} layers, median "
        f"{median:g} layers and sigma {sigma:g} satisfying s >= {floor} and the mod-3 stacking rule "
        f"was found in {max_tries} draws; increase total_layers or lower n_domains / median_layers.")


# ---------------------------------------------------------------------------------------
# plan construction
# ---------------------------------------------------------------------------------------
def _orientation_info(slabs: list[SlabSpec], axes: str) -> list[dict]:
    out = []
    for i, s in enumerate(slabs):
        out.append(dict(grain=i, x0_A=float(s.x0), x1_A=float(s.x1),
                        R_crystal_to_lab=[[float(v) for v in row] for row in s.R],
                        quaternion_scalar_first=[float(v) for v in matrix_to_quat(s.R)]))
    return out


def plan_film(cfg, a: float, s_min: int, m_min: int | None = None) -> CommensuratePlan:
    d = a / math.sqrt(3.0)
    if cfg.lateral_cells is None or len(cfg.lateral_cells) != 2:
        raise ConfigError("twins.commensurate (film): 'lateral_cells: [nx, ny]' is required (Rule 36b).")
    nx, ny = (int(v) for v in cfg.lateral_cells)
    if cfg.layers is not None:
        layers = [int(t) for t in cfg.layers]
        film_layers_check(layers, s_min, m_min)
        total, film = sum(layers), dict(layers=layers, random=None)
    else:
        if cfg.n_domains is None or cfg.total_layers is None:
            raise ConfigError(
                "twins.commensurate (film): give either 'layers: [t_1, ..., t_J]' or the random "
                "stack 'n_domains' + 'total_layers' (+ twins.thickness for the thickness law) (Rule 36b).")
        total = int(cfg.total_layers)
        ok, why = random_film_feasible(int(cfg.n_domains), total, s_min, m_min)
        if not ok:
            near = [t for t in range(max(total - 6, 1), total + 13)
                    if t != total and random_film_feasible(int(cfg.n_domains), t, s_min, m_min)[0]]
            raise ConfigError(
                f"twins.commensurate (film): the random stack n_domains = {int(cfg.n_domains)}, total_layers = "
                f"{total} cannot be drawn: {why}. Change total_layers"
                + (f" (e.g. {near[:3]})" if near else "")
                + ", lower n_domains, or lower twins.m_min / twins.s_min (Rules 38a/38b).")
        film = dict(layers=None, random=dict(n_domains=int(cfg.n_domains), total_layers=total))
    L = np.array([nx * a / math.sqrt(2.0), ny * a * math.sqrt(6.0) / 2.0, total * d])
    Rf = np.array([np.array(v, float) / np.linalg.norm(v) for v in ((1, -1, 0), (1, 1, -2), (1, 1, 1))])
    c0 = np.array([0.0, 0.0, -0.5 * d])
    slabs = [SlabSpec(0.0, float(L[0]), Rf, c0)]
    film.update(normal_lab=[0.0, 0.0, 1.0], anchor=float(c0[2]), n_layers=int(total))
    info = dict(
        kind="film", a_A=a, d111_A=d, box_lengths_A=[float(v) for v in L],
        axes="x||[1-10] (a/sqrt2 per cell), y||[11-2] (a sqrt6/2 per cell), z||[111] (d111 per layer)",
        lateral_cells=[nx, ny], n_layers=int(total),
        lattice_origin_A=[float(v) for v in c0],
        origin_note="lattice origin at z = -d111/2: no atomic layer lies on a box face; a twin plane "
                    "coinciding with the periodic boundary (even number of domains) sits at a "
                    "half-integer layer of both lattices",
        grains=_orientation_info(slabs, "film"))
    return CommensuratePlan("film", a, L, slabs, [np.array([L[0], 0, 0]), np.array([0, L[1], 0]),
                                                  np.array([0, 0, L[2]])], info, film=film)


def plan_single_crystal(cfg, a: float, s_min: int) -> CommensuratePlan:
    if cfg.cells is None or len(cfg.cells) != 3:
        raise ConfigError("twins.commensurate (single_crystal): 'cells: [n1, n2, n3]' is required (Rule 36b).")
    n = [int(v) for v in cfg.cells]
    L = np.array([v * a for v in n], dtype=float)
    R = np.eye(3)
    slabs = [SlabSpec(0.0, float(L[0]), R, np.zeros(3))]
    info = dict(kind="single_crystal", a_A=a, d111_A=a / math.sqrt(3.0),
                box_lengths_A=[float(v) for v in L], cells=n,
                axes="x||[100], y||[010], z||[001] (cubic conventional cell edges, a per cell)",
                lattice_origin_A=[0.0, 0.0, 0.0], grains=_orientation_info(slabs, "single_crystal"))
    vecs = [np.array([L[0], 0, 0]), np.array([0, L[1], 0]), np.array([0, 0, L[2]])]
    return CommensuratePlan("single_crystal", a, L, slabs, vecs, info)


def resolve_boundary_plane(cfg) -> tuple[int, int]:
    """``(h, k)`` of the boundary plane (hk0) from ``boundary_plane`` and/or ``sigma``."""
    hk = None
    if cfg.boundary_plane is not None:
        bp = [int(v) for v in cfg.boundary_plane]
        if len(bp) != 3 or bp[2] != 0 or bp[0] <= bp[1] or bp[1] <= 0 or math.gcd(bp[0], bp[1]) != 1:
            raise ConfigError(
                f"twins.commensurate.boundary_plane = {bp}: expected [h, k, 0] with integers "
                "h > k > 0, gcd(h, k) = 1 (symmetric tilt boundary about [001]; Rule 39a).")
        hk = (bp[0], bp[1])
    if cfg.sigma is not None:
        if hk is None:
            if int(cfg.sigma) not in SIGMA_TO_PLANE:
                raise ConfigError(
                    f"twins.commensurate.sigma = {cfg.sigma}: no default boundary plane; the verified "
                    f"defaults are {sorted(SIGMA_TO_PLANE)}. Give 'boundary_plane: [h, k, 0]' (Rule 39a).")
            hk = SIGMA_TO_PLANE[int(cfg.sigma)]
    if hk is None:
        raise ConfigError("twins.commensurate (bicrystal): give 'boundary_plane: [h, k, 0]' and/or "
                          "'sigma' (Rule 36b).")
    spec = bx.tilt_spec(*hk)
    if cfg.sigma is not None and int(cfg.sigma) != spec.sigma:
        raise ConfigError(
            f"twins.commensurate: boundary_plane ({hk[0]} {hk[1]} 0) is Sigma{spec.sigma}, but "
            f"sigma = {cfg.sigma} was given (Rule 39a).")
    return hk


def plan_bicrystal(cfg, a: float, s_min: int) -> CommensuratePlan:
    if cfg.tilt_axis is not None and [int(v) for v in cfg.tilt_axis] != [0, 0, 1]:
        raise ConfigError(
            f"twins.commensurate.tilt_axis = {list(cfg.tilt_axis)}: only the [001] tilt axis is "
            "implemented (verified: symmetric tilt boundaries (hk0)[001]) (Rule 39a).")
    h, k = resolve_boundary_plane(cfg)
    spec = bx.tilt_spec(h, k)
    if cfg.lateral_multiples is None or len(cfg.lateral_multiples) != 2:
        raise ConfigError(
            "twins.commensurate (bicrystal): 'lateral_multiples: [m_y, m_z]' (multiples of the "
            "coincidence-site-lattice periods along y and z) is required (Rule 36b).")
    my, mz = (int(v) for v in cfg.lateral_multiples)
    lam_y, lam_z = bx.lateral_base_multiples(spec, 0)
    by, bz = bx.vec_len_A(spec.Ey, lam_y, a), bx.vec_len_A(spec.Ez, lam_z, a)
    Ly, Lz = by * my, bz * mz
    lx = bx.x_period_A(spec, a)
    if cfg.grain_periods is not None and cfg.grain_thickness_A is not None:
        raise ConfigError("twins.commensurate: 'grain_periods' and 'grain_thickness_A' are mutually "
                          "exclusive (Rule 39c).")
    if cfg.grain_periods is not None:
        periods = [int(v) for v in cfg.grain_periods]
    else:
        wt = [float(v) for v in (cfg.grain_thickness_A if cfg.grain_thickness_A is not None else (25.0, 25.0))]
        periods = [max(1, math.ceil(w / lx - 1e-9)) for w in wt]
    if len(periods) != 2 or min(periods) < 1:
        raise ConfigError("twins.commensurate: grain widths must be two positive numbers of x periods "
                          "(Rule 39c).")
    w1, w2 = periods[0] * lx, periods[1] * lx
    L = np.array([w1 + w2, Ly, Lz])
    R1, R2 = bx.rotations(spec)
    slabs = [SlabSpec(0.0, w1, R1, np.zeros(3)), SlabSpec(w1, w1 + w2, R2, np.zeros(3))]
    info = dict(
        kind="bicrystal", a_A=a, d111_A=a / math.sqrt(3.0), box_lengths_A=[float(v) for v in L],
        sigma=int(spec.sigma), boundary_plane=[h, k, 0], tilt_axis=[0, 0, 1],
        misorientation_angle_deg=float(spec.theta_deg),
        axes=f"x||[{h} {k} 0] (boundary normal), y||[{-k} {h} 0], z||[001] in the crystal frame of grain 1",
        csl_period_y_A=float(by), csl_period_z_A=float(bz), lateral_multiples=[my, mz],
        x_period_A=float(lx), grain_periods=periods, grain_widths_A=[float(w1), float(w2)],
        grain_2="grain 1 rotated by 180 deg about the boundary normal (mirror image through the "
                "boundary plane); rigid translation chosen by the overlap scan (twins report)",
        boundaries="two (x = grain_widths[0] and the periodic wrap x = L_x = 0)",
        grains=_orientation_info(slabs, "bicrystal"))
    vecs = [np.array([0, Ly, 0.0]), np.array([0, 0, Lz])]
    plan = CommensuratePlan("bicrystal", a, L, slabs, vecs, info, tilt=spec, lateral_multiples=(my, mz))
    plan.translation = cfg.grain2_translation
    plan.translation_steps = int(cfg.translation_steps)
    return plan


def make_plan(cfg, a: float, s_min: int, m_min: int | None = None) -> CommensuratePlan:
    """Plan of ``twins.commensurate`` (kind-specific; raises ConfigError on infeasible input).

    ``m_min`` (``twins.m_min``) is optional: when given, a film stack with a domain thinner than
    ``m_min`` is refused here (G1) instead of at the hard gate G29 after the build."""
    if cfg.kind == "single_crystal":
        plan = plan_single_crystal(cfg, a, s_min)
    elif cfg.kind == "film":
        plan = plan_film(cfg, a, s_min, m_min)
    elif cfg.kind == "bicrystal":
        plan = plan_bicrystal(cfg, a, s_min)
    else:  # pragma: no cover - schema restricts kind
        raise ConfigError(f"twins.commensurate.kind {cfg.kind!r} is not one of {KINDS}")
    d_nn = a / math.sqrt(2.0)
    for ax, name in enumerate("xyz"):
        if plan.L[ax] < MIN_BOX_D_NN * d_nn:
            raise ConfigError(
                f"twins.commensurate: derived box length L_{name} = {plan.L[ax]:.3f} A is below "
                f"{MIN_BOX_D_NN:g} d_nn = {MIN_BOX_D_NN * d_nn:.3f} A (the periodic pair search and the "
                "neighbour analysis need >= 2 x 1.2 d_nn per axis); increase the cell/period counts "
                "(Rule 37b).")
    return plan
