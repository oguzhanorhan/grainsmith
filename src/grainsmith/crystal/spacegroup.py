"""Space-group orbit expansion via spglib (Hall-number lookup, symmetry
operations, Wyckoff-site orbit expansion — §6.2).

Not a legacy-defect fix — the legacy Fortran code had no symmetry-driven
atom placement at all, so this module is new capability rather than a
correction of prior wrong behavior.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import spglib

from grainsmith.errors import ConfigError, CrystalError

OCCUPANCY_KEY_TOL: float = 1e-6
"""Resolution (absolute, in site-occupancy fraction) at which two site
compositions count as the same.  Occupancy fractions are given to the schema
with a ``1 ± 1e-6`` sum tolerance, so differences below 1e-6 are not
physically meaningful; the same grid orders the species of a site (dominant
species) and types the atoms handed to spglib (``crystal/verify.py``).
Rounding to a grid is order-independent and costs no pairwise comparison; the
only values it can split are two fractions that straddle a half-grid point
(a difference of order 1e-6 at a specific location), which no input produces
by writing the same composition twice."""

# Settings whose letter is a case-insensitive spelling in the user's config
# ("h" and "r" for the hexagonal / rhombohedral axes of the seven R-centred
# groups); every other spglib setting ("2", "b1", "-cba", ...) is exact.
_CASE_INSENSITIVE_SETTINGS = ("H", "R")

# Space-group numbers of the trigonal and hexagonal crystal systems.  Their only
# axes are hexagonal axes (the R-centred groups additionally have a rhombohedral
# cell), so "H" is unambiguous for all of them.
_HEXAGONAL_AXES_GROUPS = range(143, 195)


@dataclass(frozen=True)
class WyckoffSite:
    element: str | dict[str, float]  # species or occupancy dict
    coords: list[float]              # [x, y, z] fractional, free params already substituted
    letter: str | None = None        # optional Wyckoff letter for verification


@dataclass
class Basis:
    """Expanded basis: fractional positions + species list + optional occupancy."""
    frac: np.ndarray          # (N, 3) float64, fractional
    species: list[str]        # (N,) element symbols (sampled if occupancy)
    occupancy: list[dict[str, float] | None]  # per-site occupancy (None if fixed)
    atoms_per_cell: int       # = N


@functools.lru_cache(maxsize=1)
def _build_hall_map() -> dict[tuple[int, str | None], int]:
    """Scan spglib halls 1..530, map (international_number, choice) -> first matching hall."""
    result: dict[tuple[int, str | None], int] = {}
    for hall in range(1, 531):
        try:
            info = spglib.get_spacegroup_type(hall)
        except Exception:
            continue
        if info is None:
            continue
        # Use attribute access (spglib ≥ 2.x); fall back to dict for older versions
        try:
            num = info.number
            choice = getattr(info, "choice", None) or None
        except AttributeError:
            num = info["number"]
            choice = info.get("choice", None) or None
        key_default = (num, None)
        key_choice = (num, choice) if choice else None
        if key_default not in result:
            result[key_default] = hall
        if key_choice and key_choice not in result:
            result[key_choice] = hall
    return result


@functools.lru_cache(maxsize=1)
def _settings_by_number() -> dict[int, tuple[str, ...]]:
    """number -> every non-default setting string spglib knows, database order."""
    result: dict[int, list[str]] = {}
    for number, choice in _build_hall_map():
        if choice is not None:
            result.setdefault(number, []).append(choice)
    return {n: tuple(v) for n, v in result.items()}


def normalise_setting(number: int, setting: str | None) -> str | None:
    """Return the canonical spelling of *setting* for space group *number*.

    The single place that decides what a ``space_group.setting`` string means
    (used by :func:`hall_from_international`, ``cell.family_from_sg`` and, through
    them, the pipeline and the CIF loader), so the symmetry operations, the cell
    family and the reported setting can never disagree.

    * ``None`` is the default setting and is returned unchanged.
    * ``"H"`` / ``"R"`` (hexagonal / rhombohedral axes of the seven R-centred
      groups) are case-insensitive and returned upper-case.
    * ``"H"`` (any case) is also accepted for every other group of numbers
      143-194, where hexagonal axes are the only axes and spglib lists no "H":
      it is the default setting and is returned as ``None``.  ``"R"`` is not
      accepted for them.
    * every other setting is one of the strings spglib lists for that number
      (``"2"``, ``"b1"``, ``"-cba"`` ...) and must match exactly; the empty
      string is not a setting.

    Raises
    ------
    ConfigError
        for an unknown space-group number, a non-string setting, or a setting
        spglib does not have for this number; the message lists the valid
        strings.  There is no fall-back to the default setting.
    """
    if (number, None) not in _build_hall_map():
        raise ConfigError(
            f"Space group number {number} (setting={setting!r}) not found in spglib database. "
            "Check the number (1–230) and setting string."
        )
    if setting is None:
        return None
    if not isinstance(setting, str):
        raise ConfigError(
            f"space_group.setting must be a string (e.g. '2', 'R') or null, got "
            f"{setting!r} ({type(setting).__name__})."
        )
    canonical = setting.upper() if setting.upper() in _CASE_INSENSITIVE_SETTINGS else setting
    if (number, canonical) in _build_hall_map():
        return canonical
    if canonical == "H" and number in _HEXAGONAL_AXES_GROUPS:
        return None          # hexagonal axes are the only axes of this group
    by_number = _settings_by_number()
    valid = by_number.get(number, ())
    hint = ""
    if canonical == "R":
        hint = (" Only space groups "
                f"{sorted(n for n, v in by_number.items() if 'R' in v)} "
                "have a rhombohedral ('R') setting.")
    if number in _HEXAGONAL_AXES_GROUPS and "H" not in valid:
        hint += " ('H', hexagonal axes, is accepted for this group and means the default.)"
    if not valid:
        raise ConfigError(
            f"Unknown setting {setting!r} for space group {number}: this group has no "
            f"alternative settings. Use null (omit 'setting') for the standard setting.{hint}"
        )
    raise ConfigError(
        f"Unknown setting {setting!r} for space group {number}. Valid settings: "
        f"{list(valid)} (exact spelling, except 'H'/'R' which ignore case); "
        f"null selects the first listed setting.{hint}"
    )


def hall_from_international(number: int, setting: str | None = None) -> int:
    """Return the Hall number for an ITA space-group number (1–230) + optional setting.

    ``setting=None`` is the default (first-listed) setting.  An unknown or
    wrongly spelled setting is a :class:`ConfigError` (see
    :func:`normalise_setting`), never a silent fall-back to the default.
    """
    canonical = normalise_setting(number, setting)
    return _build_hall_map()[(number, canonical)]


def symmetry_ops(hall: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (rotations (Nops,3,3) int, translations (Nops,3) float64) from spglib."""
    dataset = spglib.get_symmetry_from_database(hall)
    if dataset is None:
        raise CrystalError(f"spglib returned None for hall number {hall}.")
    rots = np.asarray(dataset["rotations"], dtype=np.int32)
    trans = np.asarray(dataset["translations"], dtype=np.float64)
    return rots, trans


def _frac_minimage(x: np.ndarray) -> np.ndarray:
    """Bring fractional coords to [0,1)."""
    return x - np.floor(x)


def _dedupe_frac(pts: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    """Remove duplicate fractional coords using minimum-image distance."""
    if len(pts) == 0:
        return pts
    unique = [pts[0]]
    for p in pts[1:]:
        dp = p - np.array(unique)
        dp -= np.round(dp)
        if np.all(np.linalg.norm(dp, axis=1) > tol):
            unique.append(p)
    return np.array(unique)


def _quantised(fraction: float) -> int:
    return int(round(float(fraction) / OCCUPANCY_KEY_TOL))


def composition_key(species: str, occupancy: dict[str, float] | None) -> tuple:
    """Canonical, order-independent identity of one atom's site composition.

    A fully occupied site is ``((species, 1.0),)``; an occupancy site is its
    sorted ``(element, fraction)`` pairs with fractions on the
    :data:`OCCUPANCY_KEY_TOL` grid (zero fractions dropped).  A pure site and a
    one-element occupancy dict of fraction 1 therefore have the same key, and
    two sites compare equal exactly when they hold the same mixture.  Used by
    ``crystal/verify.py`` to give spglib one atom type per distinct composition.
    """
    if occupancy is None:
        return ((species, _quantised(1.0)),)
    return tuple(sorted((el, q) for el, f in occupancy.items() if (q := _quantised(f)) > 0))


def dominant_species(occupancy: dict[str, float]) -> str:
    """Label of an occupancy site: the element with the largest fraction; ties
    (equal on the :data:`OCCUPANCY_KEY_TOL` grid) go to the alphabetically
    first element symbol, so the label never depends on the order of the keys.

    The label is bookkeeping only: the species of every atom of an occupancy
    site is sampled at fill time (``atoms/fill.py``) and masses / nominal
    composition read the occupancy dict itself.
    """
    return max(sorted(occupancy), key=lambda el: _quantised(occupancy[el]))


def expand_wyckoff(sites: list[WyckoffSite], rots: np.ndarray, trans: np.ndarray) -> Basis:
    """
    Expand Wyckoff sites into the full basis of the conventional cell.
    Deduplicates using min-image tolerance FRAC_DEDUPE_TOL (§6.2).
    """
    from grainsmith.constants import FRAC_DEDUPE_TOL
    all_frac: list[np.ndarray] = []
    all_species: list[str] = []
    all_occ: list[dict[str, float] | None] = []

    for site in sites:
        x0 = np.array(site.coords, dtype=np.float64)
        orbit: list[np.ndarray] = []
        for R, t in zip(rots, trans, strict=True):
            xp = _frac_minimage(R @ x0 + t)
            orbit.append(xp)
        unique_orbit = _dedupe_frac(np.array(orbit), tol=FRAC_DEDUPE_TOL)
        for pos in unique_orbit:
            all_frac.append(pos)
            if isinstance(site.element, dict):
                # occupancy site — label with the dominant species (deterministic
                # tie-break, see dominant_species); actual sampling at fill time
                all_species.append(dominant_species(site.element))
                all_occ.append(dict(site.element))
            else:
                all_species.append(site.element)
                all_occ.append(None)

    frac_arr = np.array(all_frac, dtype=np.float64)
    # Cross-site coincidence guard: each site's orbit is deduped
    # above, so any remaining coincident pair comes from two DIFFERENT sites.
    # Distinct atoms at the same point give zero separation -> d_nn = 0, which
    # silently disables overlap removal while still passing the spglib G2
    # round-trip. Reject it (use a single site with an occupancy dict for
    # genuinely mixed occupancy).
    n_at = len(frac_arr)
    for i in range(n_at):
        for j in range(i + 1, n_at):
            d = frac_arr[i] - frac_arr[j]
            d -= np.round(d)                       # min-image (fractional)
            if float(np.linalg.norm(d)) < FRAC_DEDUPE_TOL:
                raise CrystalError(
                    f"Wyckoff sites produce coincident atoms: {all_species[i]} "
                    f"and {all_species[j]} at fractional {frac_arr[i].tolist()} "
                    f"(separation < {FRAC_DEDUPE_TOL}). Distinct sites must not "
                    "share a position; use one site with an occupancy dict for "
                    "mixed occupancy.")
    return Basis(frac=frac_arr, species=all_species, occupancy=all_occ,
                 atoms_per_cell=len(all_species))
