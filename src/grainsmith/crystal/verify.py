"""spglib round-trip verification — gate G2."""
from __future__ import annotations

import logging

import numpy as np
import spglib

from grainsmith.constants import VERIFY_SYMPREC
from grainsmith.crystal.cell import CellPar, cell_matrix
from grainsmith.crystal.spacegroup import Basis, composition_key
from grainsmith.errors import CrystalError

log = logging.getLogger(__name__)


def verify_spacegroup(
    cellpar: CellPar,
    basis: Basis,
    requested_number: int,
    symprec: float = VERIFY_SYMPREC,
) -> dict:
    """
    Build the conventional cell and pass to spglib.get_symmetry_dataset().
    Require detected international number == requested_number.
    Returns the dataset dict for logging (Wyckoff letters, site symmetries).
    Raises CrystalError if verification fails.

    *symprec* is the spglib tolerance: the pipeline passes VERIFY_SYMPREC for a
    manual space group and the user's ``crystal.cif.symprec`` for a CIF crystal
    (the tolerance the group was detected at and the one summary.csv /
    METHODS.md report).

    Atom types handed to spglib are SITE COMPOSITIONS (``composition_key``): a
    fully occupied site is its element, an occupancy site is its (element,
    fraction) mixture.  Two sites with the same dominant element but different
    mixtures are different types; two sites with the same mixture (written in
    any key order) are the same type.

    IMPORTANT: Uses ATTRIBUTE access on the spglib dataset (not dict-style — deprecated in ≥2.x).
    """
    A = cell_matrix(cellpar.a, cellpar.b, cellpar.c,
                    cellpar.alpha, cellpar.beta, cellpar.gamma)
    # spglib wants lattice as (3,3) with ROW vectors = transposed A
    lattice = A.T.tolist()
    positions = basis.frac.tolist()
    # One spglib type per distinct site composition (arbitrary ints are fine; for
    # fully occupied sites the keys sort by element, i.e. the same numbering as
    # sorting the element symbols).
    keys = [composition_key(sp, occ)
            for sp, occ in zip(basis.species, basis.occupancy, strict=True)]
    type_of = {k: i + 1 for i, k in enumerate(sorted(set(keys)))}
    numbers = [type_of[k] for k in keys]

    cell = (lattice, positions, numbers)
    dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)

    if dataset is None:
        raise CrystalError(
            f"spglib.get_symmetry_dataset returned None for SG {requested_number}. "
            "Check lattice parameters and Wyckoff site coordinates."
        )

    # Attribute-style access (spglib ≥ 2.x)
    try:
        detected_number = dataset.number
        hall_number_detected = dataset.hall_number
        international = dataset.international
        wyckoff_letters = dataset.wyckoffs
        site_symmetry_symbols = dataset.site_symmetry_symbols
        pointgroup = dataset.pointgroup
    except AttributeError:
        # Fallback to dict-style if old spglib
        detected_number = dataset["number"]
        hall_number_detected = dataset["hall_number"]
        international = dataset["international"]
        wyckoff_letters = list(dataset["wyckoffs"])
        site_symmetry_symbols = list(dataset["site_symmetry_symbols"])
        pointgroup = dataset["pointgroup"]

    if detected_number != requested_number:
        raise CrystalError(
            f"Space-group verification failed: requested SG {requested_number}, "
            f"but spglib detected SG {detected_number} ({international}). "
            "Check lattice parameters and Wyckoff site coordinates."
        )

    return {
        "number": detected_number,
        "international": international,
        "hall_number": hall_number_detected,
        "pointgroup": pointgroup,
        "wyckoffs": list(wyckoff_letters),
        "site_symmetry_symbols": list(site_symmetry_symbols),
    }


def _canonical_wyckoff_letter(letter: str, sg_number: int | None = None) -> str:
    """The spglib spelling of a user-written Wyckoff letter ('' if none).

    A leading multiplicity is ignored ("4c" -> "c").  Letters a-z are matched
    case-insensitively, so "B" and "4A" are the legacy spellings of "b" and "4a".

    The one position that is not an a-z letter is the 27th position of space
    group 47 (Pmmm general position, written with the Greek letter alpha in the
    ITA tables); spglib spells it with the upper-case ``"A"``.
    * ``"α"`` / ``"alpha"`` (any case, with or without multiplicity) always mean
      spglib's ``"A"``: there is no a-z reading of them.
    * a bare ``"A"`` means alpha ONLY when *sg_number* == 47.  In every other
      group, and when *sg_number* is None (a direct caller that does not say
      which group it is checking), it folds to ``"a"`` as before.
    """
    token = "".join(ch for ch in letter if ch.isalpha())
    if token.lower() in ("α", "alpha"):
        return "A"
    if token == "A" and sg_number == 47:
        return "A"
    return token.lower()


def verify_wyckoff_letters(
    sites: list[tuple[list[float], str | None]],
    basis: Basis,
    wyckoff_letters: list[str],
    tol: float = 1e-5,
    strict: bool = True,
    sg_number: int | None = None,
) -> None:
    """Verify user-supplied Wyckoff letters against spglib's assignment
    (gate G2 extension, §7: "letter optional → verified").

    Parameters
    ----------
    sites : list of (coords, letter)
        Representative fractional coordinates and the optional letter from
        the config (e.g. "a" or "4c" — a leading multiplicity is ignored; the
        alpha position of SG 47 is written "α" or "alpha" in any group, or a
        bare "A" when *sg_number* is 47, see :func:`_canonical_wyckoff_letter`).
    basis : Basis
        Expanded orbit; row order matches *wyckoff_letters*.
    wyckoff_letters : list of str
        Per-atom letters from the spglib dataset of the SAME cell.
    tol : float
        Fractional min-image tolerance for locating the representative
        atom in the expanded basis (FRAC_DEDUPE_TOL scale).
    strict : bool
        spglib assigns letters in ITS OWN standardized description of the
        group.  For the default setting these coincide with the ITA
        letters of the user's coordinates; for a non-default
        ``space_group.setting`` (origin choice 2, R axes, ...) they may
        legitimately differ — e.g. Fd-3m origin choice 2 puts 8a at
        (1/8,1/8,1/8) while spglib reports 'b' for that orbit.  Pass
        ``strict=False`` in that case: mismatches log a warning instead
        of raising.
    sg_number : int or None
        ITA number of the group being checked.  Only used to read a bare
        upper-case "A": alpha (spglib's 27th position) in SG 47, the legacy
        folding to "a" everywhere else and when None.

    Raises
    ------
    CrystalError
        If a representative cannot be located (internal error) or the
        letters disagree (``strict=True`` only).
    """
    frac = np.asarray(basis.frac, dtype=np.float64)
    for coords, letter in sites:
        if letter is None:
            continue
        expected = _canonical_wyckoff_letter(letter, sg_number)
        if not expected:
            raise CrystalError(
                f"Invalid Wyckoff letter {letter!r} for site {coords}: "
                "expected a letter such as 'a' or '4c'."
            )
        rep = np.asarray(coords, dtype=np.float64) % 1.0
        d = frac - rep
        d -= np.round(d)
        dist = np.linalg.norm(d, axis=1)
        idx = int(np.argmin(dist))
        if dist[idx] > tol:
            raise CrystalError(
                f"Representative site {coords} not found in the expanded "
                f"orbit (min fractional distance {dist[idx]:.2e}) — "
                "internal orbit-expansion error."
            )
        detected = wyckoff_letters[idx]       # spglib's own spelling, case-sensitive
        if detected != expected:
            shown = f"'{detected}'" + (" (alpha, the 27th position of SG 47)"
                                       if detected == "A" else "")
            msg = (
                f"Wyckoff letter mismatch for site {coords}: config says "
                f"{letter!r} but spglib assigns {shown}. Fix the "
                "letter (or drop it — it is optional) or check the "
                "coordinates."
            )
            if strict:
                raise CrystalError(msg)
            log.warning(
                "%s (warning only: a non-default space-group setting is in "
                "use, and spglib letters refer to its standardized "
                "description, which may label this orbit differently.)",
                msg,
            )
