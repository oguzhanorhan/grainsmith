# examples/twins_production — the six 360 Å H+ models of the MD set, and a laptop twin of each

Six production configurations (`cu_hplus_L360_*.yaml`) are the 360 Å H+ models used in the large-scale
LAMMPS runs (the *archived* models; the sha256 of each archive is in the header of its file): FCC Cu, 10
twin-related domains (TRDs), coherent {111} Σ3 lamellae to a coherent area fraction `f3_target: 0.4`, seed 0,
overlap removal 0.85 d_nn (`delete_shallower`), `atom_style: molecular`. At grainsmith 1.1.1 four of the six
files give the archived atom count and f3; `aniso` and `selfaff` do not (see *What the 360 Å files give at
1.1.1*). Six laptop twins (`cu_hplus_L120_*.yaml`) run the same six boundary families at a 120 Å box in seconds,
so the construction can be generated, opened in OVITO and taken apart before the production file is run.
Everything under `twins:` is identical in all twelve files:

```yaml
twins: {mode: lamella, f3_target: 0.4, tolerance: 0.002, max_generation: 2, p_multi: 0.5,
        twinned_fraction: 1.0, thickness: {median_layers: 6, sigma: 0.5}, m_min: 3, s_min: 3,
        identity_gate: lattice_inherit}
```

The six models differ only in the boundary geometry, which is the variable of the MD comparison:

| family | geometry | twins engine | 360 Å atoms (archived) | f3 coherent (archived) |
|---|---|---|---|---|
| flat | planar Voronoi | polytope | 3 880 150 | 0.39968 |
| power | log-normal `size_distribution` (σ_log 0.35), planar | polytope | 3 884 988 | 0.40038 |
| warp | `curved.method: warp`, base power, amplitude 25 Å, correlation 120 Å | sampled | 3 884 418 | 0.40010 |
| additive | `additive_weights`, `weight_sigma` 8 Å, amplitude 4 Å, correlation 15 Å | sampled | 3 880 452 | 0.40127 |
| aniso | `anisotropic`, aspect ratio [1, 2.5], amplitude 4 Å, correlation 15 Å | sampled | 3 873 768 | 0.39988 |
| selfaff | `perturbed_distance`, `self_affine`, Hurst 0.8, 12–40 Å band, amplitude 3.6 Å | sampled | 3 865 292 | 0.40107 |

(atoms and f3 are those of the archived models; the engine is the one a run reports, `twins,engine` in
`summary.csv`; the polytope engine computes areas exactly on convex envelopes, the sampled engine uses the
Crofton estimator, see `docs/physics.md`.)

## What the 360 Å files give at 1.1.1

`grainsmith generate <file> --jobs 0` at grainsmith 1.1.1 on 24 logical CPUs, seed 0, files unchanged:

| family | atoms | f3 coherent | pieces | boundaries | gates | wall | peak driver RSS | against the archive |
|---|---|---|---|---|---|---|---|---|
| flat | 3 880 150 | 0.39968 | 36 | 291 | 18/18 | 11 s | 0.80 GB | same atoms, same f3 |
| power | 3 884 988 | 0.40038 | 28 | 200 | 19/19 | 14 s | 0.81 GB | same atoms, same f3 |
| warp | 3 884 418 | 0.40010 | 40 | 251 | 20/20 | 113 s | 1.17 GB | same atoms, same f3 |
| additive | 3 880 452 | 0.40127 | 42 | 297 | 18/18 | 29 s | 1.24 GB | same atoms, same f3 |
| aniso | 3 873 792 | 0.40035 | 42 | 308 | 18/18 | 51 s | 1.24 GB | differs (archive: 3 873 768 atoms, f3 0.39988) |
| selfaff | 3 865 703 | 0.40079 | 46 | 367 | 21/21 | 120 s | 1.33 GB | differs (archive: 3 865 292 atoms, f3 0.40107, 54 pieces) |

Why `aniso` and `selfaff` no longer match the archive: two ownership fixes made during the 1.1.1 development
changed which atoms survive. One is the metric nearest-image margin of anisotropic cells (`aniso`; 3 950 216
atoms generated, 76 424 deleted). The other is that the G5-repaired voxels of `perturbed_distance` had been owned
in all 27 periodic images (`selfaff`; 3 950 373 atoms generated, 84 670 deleted). The archived selfaff model was
also built by an earlier development version (9fe3b1a).

## Heavy files

The `cu_hplus_L360_*` files are ~3.9×10⁶ atoms. `python examples/run_examples.py twins_production` asks
before generating them, exactly like the `hpc` group (the README column is above the runner's 2×10⁶ per-file
limit and below its 10⁷ validate-only limit). Resources at 1.1.1 (`--jobs 0`, 24 logical CPUs; table above):
wall 11 s (flat) to 120 s (selfaff), peak driver RSS 0.80–1.33 GB (`memory,peak_driver_rss_gb`; worker processes come on top). `grainsmith validate` takes seconds.
The `cu_hplus_L120_*` files are 1.4×10⁵ atoms, 3–15 s (`--jobs 0`, same machine), peak driver RSS 0.26–0.80 GB.

## Reproduction record

`resolved_config.yaml` of each archive was compared key by key with the resolved form of the matching
`cu_hplus_L360_*.yaml` with the development code that added these files, before 1.1.1
(`config.resolve.load_config` → `dump_resolved`). The only differing keys were `output.directory`,
`meta.title`, `meta.verbose` and `twins.capacity_eta`:

| key | in the archive | in this file | reason |
|---|---|---|---|
| `output.directory` | campaign work directory (selfaff: `./out_selfaff`) | `./out_cu_hplus_L360_<family>` | output location |
| `meta.title` | `H+ validation campaign` | `H+ production model, <family>, 360 A, seed 0, f3 = 0.4` | label text |
| `meta.verbose` | `0` | `1` | console/log verbosity only: the archived MD-set models were generated with `verbose: 0` (WARNINGs only), these files use 1 like every other example (INFO progress lines). Atoms are identical; `config_sha256` in the output headers differs |
| `twins.capacity_eta` | absent (five archives made with `hplus` 5216c03, which had no such key) | 0.515 (code default) | report-only pre-check constant; changes no model byte. The selfaff archive carries 0.515 and does not differ |

All other keys were identical at that comparison. Since then `output.xyz.enabled` has been set to `true` in the six
360 Å files (the archives: `false`), so that they also write `polycrystal.extxyz`; it changes no atom. The
comparison was not repeated at 1.1.1; what the files give at 1.1.1 is the table above. The per-key table is local
validation tooling, not published with this repository. Version note: the five older archives were written by
`hplus` 5216c03 (version string 1.2.0 in their headers); the three sampled ones (warp, additive, aniso)
regenerated atom-for-atom identically at 9fe3b1a (local validation record, not published with this repository).
At 1.1.1 warp and additive still give the archived atom count and f3; aniso does not (above).

## Laptop twins: what changes with the box

A pure scale-down of every length would put global parameters out of range, so only the parameters that a G1
guard rejects at 120 Å (or that are explicitly global) are rescaled, each by the box ratio 1/3:

| file | change relative to the 360 Å file | why |
|---|---|---|
| `cu_hplus_L120_flat`, `_power` | box only | — |
| `cu_hplus_L120_warp` | warp `amplitude` 25 → 8 Å, `correlation_length` 120 → 40 Å | global warp scale (amplitude/correlation/grain-size ratios kept; G6 gradient bound max‖∇u‖ = 0.370 < 0.5 at 1.1.1) |
| `cu_hplus_L120_additive` | `weight_sigma` 8 → 2.67 Å | G1 empty-cell guard (Rule 9): `weight_sigma` ≤ `min_seed_distance`/6 = 5.76 Å at 120 Å |
| `cu_hplus_L120_aniso` | box only, **seed 1** | kept from the time when seed 0 at 120 Å stopped on G28 through a false positive at a periodic self-join seam (fixed by the image-aware G28 accounting); seed 0 passes now too (137 782 atoms, 18/18 gates at 1.1.1) |
| `cu_hplus_L120_selfaff` | `amplitude` 3.6 → 1.2 Å | G1 seed-containment guard (Rule 7b): amplitude ≤ 2.88 Å at 120 Å |

`grains.number` stays 10 (the 10 TRDs are the design of the set); at 120 Å the mean TRD cell edge is 55.7 Å
against 167 Å at 360 Å, and the lamella thickness law (median 6 layers = 12.5 Å) is in absolute units, so a
lamella is about three times thicker relative to its TRD.

What the laptop twins give at 1.1.1 (`--jobs 0`, 24 logical CPUs; seed 0, except aniso: seed 1):

| file | atoms | f3 coherent | pieces | boundaries | gates | wall | peak driver RSS |
|---|---|---|---|---|---|---|---|
| `cu_hplus_L120_flat` | 138 350 | 0.40050 | 38 | 304 | 18/18 | 3.5 s | 0.27 GB |
| `cu_hplus_L120_power` | 139 143 | 0.40199 | 26 | 182 | 19/19 | 3.1 s | 0.26 GB |
| `cu_hplus_L120_warp` | 139 232 | 0.39853 | 24 | 158 | 20/20 | 10.5 s | 0.80 GB |
| `cu_hplus_L120_additive` | 138 358 | 0.40189 | 38 | 288 | 18/18 | 4.6 s | 0.46 GB |
| `cu_hplus_L120_aniso` | 138 333 | 0.40144 | 36 | 275 | 18/18 | 8.5 s | 0.37 GB |
| `cu_hplus_L120_selfaff` | 138 175 | 0.39956 | 42 | 312 | 21/21 | 15.1 s | 0.45 GB |

(G24 of the warp twin, the post-warp per-grain volume error against the unwarped power-diagram targets, reads
0.129 against its 0.1 tolerance: the gate is warn-only, `summary.csv` lists it as PASS with a `WARN:` text.)

## What to read

`twins_report.md` (targets, stop reason, Σ3ⁿ composition, gate re-measurements), `summary.csv` (the gate rows,
ids within G1–G32: 18–21 per run here),
`grains.csv` (`parent_envelope_id`, `generation`, `twin_role`; the LAMMPS molecule id is `parent grain number × 1000 + twin index` (twin index 0 = parent orientation); `grains.csv` has `twin_id`, `molecule_id` and `grain_twin`; `polycrystal.extxyz` has the integer columns `grain` (piece id), `parent_grain` and `twin_id`, no string column),
`twins_contacts.csv` and the `coherent` / `boundary_type` / `sigma_exact` columns of `boundaries.csv`.

The six 360 Å files write `polycrystal.extxyz` as well (`output.xyz.enabled: true`): its `grain` column is the piece id of every atom (atom order and ids as in
`polycrystal.data`). In a twin run several pieces share one LAMMPS molecule id (parent × 1000 + twin index, twin index 0 = parent
orientation), so MD post-processing that needs the individual piece reads it from this file (or from `grains.csv`, `molecule_id`).
