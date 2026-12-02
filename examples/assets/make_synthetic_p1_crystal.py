#!/usr/bin/env python
"""Synthetic low-symmetry P1 CRYSTAL for examples/cif/p1_crystalline_polycrystal.yaml.

NOT a real material.  An 80-atom triclinic cell that is a genuine periodic crystal whose
true space group is P1, built so that no symmetry survives by construction:

  1. the primitive FCC Cu cell (a = 3.615 A, rhombohedral 60 deg axes) is repeated 5 x 4 x 4
     -> an 80-atom triclinic supercell, a = 12.781 A, b = c = 10.225 A, alpha = beta = gamma = 60 deg;
  2. every atom is displaced by a frozen, commensurate two-wave modulation
         u(r) = sum_m  A_m  e_m  cos(2 pi h_m . s + phi_m)          (s = scaled coordinates)
     with two modulation vectors h_1 = (1,0,1), h_2 = (0,1,2), peak amplitudes 0.09 and 0.06 A,
     fixed generic polarisations e_1, e_2 and phases phi_1 = 0.30, phi_2 = 1.10 rad.
     The two waves are not related by any lattice symmetry, so the 80 atoms are all inequivalent
     (spglib: P1 at every symprec from 1e-5 to 1e-2 A) and the 80-atom cell is the smallest cell.

There is NO random number anywhere: the CIF is a deterministic function of the constants below.
The result is a periodic, long-range-ordered low-symmetry structure with more than
constants.AMORPHOUS_P1_ATOMS_MIN (= 64) atoms, i.e. exactly the case that Rule 30 refuses unless the
phase is declared (`crystal.phase_kind: crystalline`).  It has no physical energy ordering; it
exercises the declaration, not a material.

Usage:  python make_synthetic_p1_crystal.py [--out FILE]      (needs ase, spglib)
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import spglib
from ase.build import bulk
from ase.io import write
from ase.neighborlist import neighbor_list

A_CU = 3.615                      # A, FCC Cu lattice parameter (same as examples/basics)
REPEAT = (5, 4, 4)                # primitive-cell repeats -> 80 atoms
MODES = (                         # (h, phase [rad], peak amplitude [A], polarisation)
    ((1, 0, 1), 0.30, 0.09, (0.62, -0.31, 0.72)),
    ((0, 1, 2), 1.10, 0.06, (-0.40, 0.83, 0.39)),
)


def build():
    atoms = bulk("Cu", "fcc", a=A_CU).repeat(REPEAT)
    s = atoms.get_scaled_positions()
    u = np.zeros((len(atoms), 3))
    for h, phi, amp, e in MODES:
        e = np.asarray(e, float)
        e /= np.linalg.norm(e)
        u += amp * np.cos(2 * np.pi * (s @ np.asarray(h, float)) + phi)[:, None] * e[None, :]
    atoms.set_positions(atoms.get_positions() + u)
    return atoms, u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("synthetic_P1_crystal_80.cif")))
    out = Path(ap.parse_args().out)
    atoms, u = build()
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    sg = {sp: spglib.get_spacegroup(cell, symprec=sp) for sp in (1e-5, 1e-4, 1e-3, 1e-2)}
    d = neighbor_list("d", atoms, 3.2)
    header = (
        "# SYNTHETIC low-symmetry P1 crystal (not a real material), made by make_synthetic_p1_crystal.py\n"
        f"# {len(atoms)} Cu atoms: 5x4x4 primitive-FCC supercell (a = {A_CU} A) with a frozen two-wave\n"
        "# modulation (peak 0.09 and 0.06 A); no random numbers; spglib: P1 for symprec 1e-5 .. 1e-2 A\n"
    )
    tmp = out.with_suffix(".tmp.cif")
    write(str(tmp), atoms, format="cif")
    out.write_text(header + tmp.read_text())
    tmp.unlink()
    print(f"wrote {out}  ({len(atoms)} atoms)")
    print("cell parameters (a b c alpha beta gamma):", np.round(atoms.cell.cellpar(), 6))
    print("spglib:", sg)
    print(f"shortest pair {d.min():.4f} A, max |u| {np.linalg.norm(u, axis=1).max():.4f} A")
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
