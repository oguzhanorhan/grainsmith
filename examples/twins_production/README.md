# examples/twins_production — the six 360 Å H+ models of the MD set, and a laptop twin of each

Six production configurations (`cu_hplus_L360_*.yaml`) reproduce the 360 Å H+ models used in the large-scale
LAMMPS runs (`benchmarks/md_gpu/models/MODELS.md`): FCC Cu, 10 twin-related domains (TRDs), coherent {111} Σ3
lamellae to a coherent area fraction `f3_target: 0.4`, seed 0, overlap removal 0.85 d_nn
(`delete_shallower`), `atom_style: molecular`. Six laptop twins (`cu_hplus_L120_*.yaml`) run the same six
boundary families at a 120 Å box in seconds, so the construction can be generated, opened in OVITO and taken
apart before the production file is run. Everything under `twins:` is identical in all twelve files:

```yaml
twins: {mode: lamella, f3_target: 0.4, tolerance: 0.002, max_generation: 2, p_multi: 0.5,
        twinned_fraction: 1.0, thickness: {median_layers: 6, sigma: 0.5}, m_min: 3, s_min: 3,
        identity_gate: lattice_inherit}
```

The six models differ only in the boundary geometry, which is the variable of the MD comparison:

| family | geometry | twins engine | 360 Å atoms (delivered) | f3 coherent (delivered) |
|---|---|---|---|---|
| flat | planar Voronoi | polytope | 3 880 150 | 0.39968 |
| power | log-normal `size_distribution` (σ_log 0.35), planar | polytope | 3 884 988 | 0.40038 |
| warp | `curved.method: warp`, base power, amplitude 25 Å, correlation 120 Å | sampled | 3 884 418 | 0.40010 |
| additive | `additive_weights`, `weight_sigma` 8 Å, amplitude 4 Å, correlation 15 Å | sampled | 3 880 452 | 0.40127 |
| aniso | `anisotropic`, aspect ratio [1, 2.5], amplitude 4 Å, correlation 15 Å | sampled | 3 873 768 | 0.39988 |
| selfaff | `perturbed_distance`, `self_affine`, Hurst 0.8, 12–40 Å band, amplitude 3.6 Å | sampled | 3 865 292 | 0.40107 |

(atoms, f3 and engine are those of `MODELS.md` / `hplus_smoke/SUMMARY.md`; the polytope engine computes areas
exactly on convex envelopes, the sampled engine uses the Crofton estimator, see `docs/physics.md`.)

## Heavy files

The `cu_hplus_L360_*` files are ~3.9×10⁶ atoms. `python examples/run_examples.py twins_production` asks
before generating them, exactly like the `hpc` group (the README column is above the runner's 2×10⁶ per-file
limit and below its 10⁷ validate-only limit). Resources recorded for the delivered models: peak RSS
1525–2780 MB (campaign harness runs `S2_*_L360_s0_f40`), wall 79 s (flat), 92 s (power), 128 s (additive),
170 s (aniso), 567 s (warp); the self-affine model took 659 s and 2.31 GB through the CLI
(`benchmarks/selfaff_fix/STATUS_selfaff_L360_model.md`). Use `--jobs 10`. `grainsmith validate` takes seconds.
The `cu_hplus_L120_*` files are 1.4×10⁵ atoms, 3–15 s (`--jobs 10`), < 1 GB.

## Reproduction record

`resolved_config.yaml` of each delivered archive was compared key by key with the resolved form of the matching
`cu_hplus_L360_*.yaml` at the code of this branch (`config.resolve.load_config` → `dump_resolved`). The
only differing keys are `output.directory`, `meta.title`, `meta.verbose` and `twins.capacity_eta`:

| key | in the archive | in this file | reason |
|---|---|---|---|
| `output.directory` | campaign work directory (selfaff: `./out_selfaff`) | `./out_cu_hplus_L360_<family>` | output location |
| `meta.title` | `H+ validation campaign` | `H+ production model, <family>, 360 A, seed 0, f3 = 0.4` | label text |
| `meta.verbose` | `0` | `1` | console/log verbosity only: the archived MD-set models were generated with `verbose: 0` (WARNINGs only), these files use 1 like every other example (INFO progress lines). Atoms are identical; `config_sha256` in the output headers differs |
| `twins.capacity_eta` | absent (five archives made with `hplus` 5216c03, which had no such key) | 0.515 (code default) | report-only pre-check constant; changes no model byte. The selfaff archive carries 0.515 and does not differ |

All other keys (96–112 per family) are identical. The archived MD-set models were generated with `meta.verbose: 0`; verbosity only affects logging (the atoms are identical) but changes `config_sha256` in the output headers. The per-key table is in
`benchmarks/examples_r1/` (`resolved_config_diff_360.csv`). The 360 Å files were validated (`grainsmith
validate`, G1/G2) but not generated here; the delivered archives remain the reference models. Version note:
the five older archives were written by `hplus` 5216c03 (version string 1.2.0 in their headers); the three
sampled ones regenerate atom-for-atom identically at 9fe3b1a (`MODELS.md`).

## Laptop twins: what changes with the box

A pure scale-down of every length would put global parameters out of range, so only the parameters that a G1
guard rejects at 120 Å (or that are explicitly global) are rescaled, each by the box ratio 1/3:

| file | change relative to the 360 Å file | why |
|---|---|---|
| `cu_hplus_L120_flat`, `_power` | box only | — |
| `cu_hplus_L120_warp` | warp `amplitude` 25 → 8 Å, `correlation_length` 120 → 40 Å | global warp scale (amplitude/correlation/grain-size ratios kept; G6 gradient bound 0.355 < 0.5) |
| `cu_hplus_L120_additive` | `weight_sigma` 8 → 2.67 Å | G1 empty-cell guard: `weight_sigma` ≤ `min_seed_distance`/6 = 5.76 Å at 120 Å |
| `cu_hplus_L120_aniso` | box only, **seed 1** | kept from the time when seed 0 at 120 Å stopped on G28 through a false positive at a periodic self-join seam (fixed by the image-aware G28 accounting); seed 0 now passes too |
| `cu_hplus_L120_selfaff` | `amplitude` 3.6 → 1.2 Å | G1 seed-containment guard: amplitude ≤ 2.88 Å at 120 Å |

`grains.number` stays 10 (the 10 TRDs are the design of the set); at 120 Å the mean TRD cell edge is 55.7 Å
against 167 Å at 360 Å, and the lamella thickness law (median 6 layers = 12.5 Å) is in absolute units, so a
lamella is about three times thicker relative to its TRD. The 120 Å flat/power twins are the cases of
`benchmarks/hplus_smoke` (S3, seed 0, f3 = 0.4), the others were not part of that campaign at 120 Å (it ran
them at 150 Å).

## What to read

`twins_report.md` (targets, stop reason, Σ3ⁿ composition, gate re-measurements), `summary.csv` (gates G1–G32),
`grains.csv` (`parent_envelope_id`, `generation`, `twin_role`; the LAMMPS molecule id is `parent grain number × 1000 + twin index` (twin index 0 = parent orientation); `grains.csv` has `twin_id`, `molecule_id` and `grain_twin`; `polycrystal.extxyz` has `parent_grain`, `twin_id`, `grain_twin`),
`twins_contacts.csv` and the `coherent` / `boundary_type` / `sigma_exact` columns of `boundaries.csv`.

The six 360 Å files write `polycrystal.extxyz` as well: its `grain` column is the piece id of every atom (atom order and ids as in
`polycrystal.data`). In a twin run several pieces share one LAMMPS molecule id (parent × 1000 + twin index, twin index 0 = parent
orientation), so MD post-processing that needs the individual piece reads it from this file (or from `grains.csv`, `molecule_id`).
