# examples/amorphous — a crystalline Cu + amorphous nanocomposite

`cu_amorphous_nanocomposite.yaml` builds an 80 × 80 × 80 Å cell of 100 grains, 70 vol % crystalline
FCC Cu and 30 vol % **amorphous** grains (3.7 × 10⁴ atoms, about 40 s, all gates green).

`cu_nanoglass_single_phase.yaml` is the single-phase case: the same synthetic glass, the same 80 Å box and
100 grains, but **every** grain amorphous (`phase_kind: amorphous` on the plain `crystal:` block, no `phases:`;
3.7 × 10⁴ atoms, about a minute, 13/13 gates). A single-phase amorphous run writes no `mdf.csv` / `odf_mtex.txt`, and
its glass keys are in the `crystal` section of `summary.csv`. Grain size is limited by G34 alone: with 50 grains
the largest grain (40.0 Å) exceeds the 32.84 Å glass cell and the run stops.

`cu_nanoglass_1M_template.yaml` and `cu_amorphous_nanocomposite_1M_template.yaml` are the same two
constructions at ~10⁶ atoms (240 Å, 3000 grains, d_eq ≈ 2.1 nm; 998 447 and 997 663 atoms, 13/13 and
15/15 gates, about 4 and 3.5 min). They are templates for your own melt-quenched glass cell: each header
names the literature question it is meant for and works out the cell edge a target grain size needs
under G34. About 15 % of the built atoms are removed at the interfaces, so the as-built density is low
and must be restored in MD before any measurement.

## Why the amorphous mode is not "a crystal with P1 symmetry"

grainsmith builds every grain as a rotated copy of a periodic cell. For a crystal that is the
physical picture; for a glass three things change (`docs/physics.md` §11):

* **There is no orientation.** A glass has no point group, so orientation, disorientation and CSL
  are undefined. An amorphous grain is instead a *window* of the periodic glass: the cell's images
  are translated by a random vector and (by default) rotated by a random SO(3) rotation before the
  grain's cell clips them. Per-grain translation and rotation are written to `grains.csv`
  (`glass_shift_a/b/c`, `glass_q_w..z`); the crystal-orientation columns are `nan` for these grains.
* **The length scale is the first g(r) peak, not the shortest pair.** The cutoff `0.85*d_nn` uses,
  for an amorphous phase, `d_ref = r1` = the first g(r) peak of the glass cell (2.47 Å here) instead
  of the cell's own shortest pair (2.3114 Å, an extreme-value statistic of the one cell). With two
  phases the smaller length scale wins (the glass': cutoff 2.0995 Å). `summary.csv` and `METHODS.md`
  state the substitution.
* **A grain larger than the glass cell would contain exact replicas of it** (an artificial Bragg-like
  order). Gate **G34** (hard) therefore requires every amorphous grain to be smaller than the
  cell's shortest lattice vector (32.84 Å here; the largest glass grain of this example is 30.0 Å);
  otherwise the run stops with "provide a larger glass cell".

## The glass is a synthetic MODEL glass — not a melt-quenched / MD glass

`glass_Cu_synthetic_3000.cif` is written by `make_synthetic_glass.py` (this folder), a random
sequential addition (RSA) packing relaxed with a shifted-force Lennard-Jones potential and a
Langevin quench. The potential has an arbitrary energy scale and its minimum at the Cu bond length
2.556 Å; it is **not** a Cu potential. The result is a dense, aperiodic packing that exercises the
amorphous mode; it is not a quantitative model of glassy Cu.

| property | value |
|---|---|
| generator, seed | `make_synthetic_glass.py --n 3000 --seed 20261201` (every random draw from `numpy.random.default_rng(seed)`) |
| method | RSA (hard core lowered 2.2 → 1.9 Å until 3000 atoms fit; 2.2/2.1/2.0 Å jam at 2223/2591/2972 atoms), L-BFGS de-overlap, 2000 Langevin steps at 2000 K, linear quench 2000 → 50 K over 3000 steps (dt 2 fs, friction 1/100 fs), L-BFGS minimisation |
| atoms, cell | 3000 Cu, cubic, edge 32.840716 Å, space group P1 (spglib, detected) |
| number density | 0.0847 atoms/Å³ (FCC Cu: 4/3.615³) |
| shortest pair r_min (all periodic images) | 2.3114 Å |
| g(r) first peak r1 (0.02 Å bins, to L/2) | 2.47 Å, g(r1) = 8.26 |
| LJ energy | −2.1320 eV/atom |
| CIF sha256 | `788a507e2a5d6667db4ad32c151cc8e6f54452337406d9f6306066bd9523b14e` |

Re-running the generator (about 6 min, single core) reproduced the CIF byte for byte. The same
provenance is in the first three comment lines of the CIF.

## What to look at in the output

* `summary.csv`: section `phase:glass` (`d_ref_A`, `d_ref_source`, `glass_r1_A`, `glass_d_min_A`,
  `glass_shortest_lattice_vector_A`), section `overlap` (`cutoff_A`, `cutoff_length_scale_A`,
  `cutoff_length_scale_rule`), gates **G33** (cutoff below the glass' own shortest pair), **G34**
  (no artificial periodicity), **G35** (g(r) of the output glass grains against the input cell).
* `boundaries.csv`: `character` is `amorphous` for glass–glass boundaries (misorientation `nan`),
  `interphase` for Cu–glass, `tilt` / `twist` / `mixed` for Cu–Cu.
* no `mdf_glass.csv` / `odf_mtex_glass.txt`: a glass has neither.

## Limits

Refused together with an amorphous phase (Rules 30a–30g): any orientation scheme but `random_uniform`,
`mdf_target`, `analysis.csl`, `doping`, `twins`. The glass is whatever cell you supply — grainsmith
neither generates nor relaxes it; there is no intergranular amorphous film, no relaxation and no MD.
To use your own glass, give a periodic P1 cell (≥ 200 atoms, or set `crystal.amorphous.d_ref`) whose
shortest lattice vector exceeds the diameter of the grains you ask for.

One overlap cutoff is used for the whole run: 0.85 × min(`d_nn` Cu, `d_ref` glass) = 2.0995 Å, also on
Cu–Cu boundaries (reported in `summary.csv`; no per-phase-pair cutoff). The glass-cell build is O(N²) in
its atom count (cross-site coincidence check in `crystal.spacegroup.expand_wyckoff`): about a minute
for this 3 000-atom cell, impractical for 10⁴–10⁵-atom cells at present.
