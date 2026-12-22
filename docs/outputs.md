# grainsmith outputs

Every run writes into `output.directory` (default `./out`). Files fall into six
groups: **atomistic models** (for MD), **reports** (CSV/JSON tables), **the
publication trio** (statistics + machine-readable record + methods), **the
visualization bundle** (gnuplot), an **optional boundary mesh** (PLY), and
**provenance** (log, manifest, resolved config, `verbose >= 3` diagnostics).
Filenames in the *configurable* column can be renamed in the config; the
rest are fixed.

## File inventory

| file | group | configurable? | written when |
|---|---|---|---|
| `polycrystal.data` | model | `output.lammps.filename` | always |
| `polycrystal.extxyz` | model | `output.xyz.filename` (`output.xyz.enabled`) | `xyz.enabled` (default on) |
| `grains.csv` | report | `output.csv.grains` | always |
| `boundaries.csv` | report | `output.csv.boundaries` | always |
| `vertices.csv` | report | `output.csv.vertices` | flat and power/Laguerre (SDOT) geometry only |
| `summary.csv` | report | `output.csv.summary` | always |
| `statistics.csv` | publication | fixed | `analysis.statistics` (default on) |
| `microstructure.json` | publication | fixed | `analysis.statistics` (default on) |
| `METHODS.md` | publication | fixed | `output.methods_snippet` (default on) |
| `mdf.csv` | report | fixed | always (single-phase) |
| `odf_mtex.txt` | report | fixed | always (single-phase) |
| `mdf_<name>.csv` | report | fixed | per phase (multiphase) |
| `odf_mtex_<name>.txt` | report | fixed | per phase (multiphase) |
| `slice_<axis><pos>.csv` | report | fixed | `analysis.section` set |
| `gb_curvature.csv` | report | fixed | `analysis.gb_curvature` |
| `doping.csv` | report | fixed | `doping.dopants` non-empty |
| `doping_profile.csv` | report | fixed | `doping.dopants` non-empty |
| `twins_report.csv` | report | `twins.report_csv` | `twins:` block present |
| `twins_report.md` | report | `twins.report_md` | `twins:` block present |
| `twins_contacts.csv` | report | `twins.contacts_csv` | `twins:` block present |
| `seeds.dat`, `edges.dat` / `gb_points.dat`, `box.dat`, `view.plt` | viz | fixed | `output.gnuplot.enabled` (default on) |
| `curvature_hist.plt` | viz | fixed | `analysis.gb_curvature` + gnuplot enabled |
| `doping_profile.plt` | viz | fixed | doping non-empty + gnuplot enabled |
| `boundaries.ply` | mesh | fixed (`output.mesh.enabled`/`.format`) | `mesh.enabled` (curved; needs scikit-image) |
| `diagnostics/grain_atom_counts.dat` | provenance | fixed | `meta.verbose >= 3` |
| `diagnostics/warp_field_stats.dat` | provenance | fixed | `meta.verbose >= 3` and `warp` tessellation |
| `diagnostics/voxel_histogram.dat` | provenance | fixed | `meta.verbose >= 3` and curved (non-flat) geometry |
| `resolved_config.yaml` | provenance | fixed | always |
| `run.log` | provenance | fixed | always |
| `MANIFEST.txt` | provenance | fixed | always (SHA-256 of every output) |

`edges.dat` is written for flat geometry, `gb_points.dat` for curved. On a twin run `edges.dat` draws the
grain-boundary network (the faces between two pieces of one lattice-continuous crystal are not drawn).

`boundaries.ply` is a visualisation mesh: the marching-cubes surface of every grain pair on the
non-periodic grid of voxel centres. It is not wrapped, so it is open at the periodic seams: a strip of one
voxel edge `h` is missing there and a sheet that coincides with a box face is not captured (a planar sheet
across a box of edge `L` meshes to `(L − h)²` per sheet instead of `L²`, 9.75 % short at `L/h = 20`).
`boundaries.csv` and the grain-boundary areas of the analysis carry the periodic area; take areas from them,
not from the mesh.

## Atomistic models

**`polycrystal.data`** — LAMMPS data file. `atom_style: atomic` → `id type x y z`;
`atom_style: molecular` → `id mol type x y z` with `mol = grain_id + 1` (so OVITO
can colour by molecule = grain); in a **twin run** (`twins:`) the molecule id is the
twin code `mol = parent grain number × 1000 + twin index` instead (see *Per-atom twin
identification* below; the data-file header comment states which convention applies).
A `Masses` section is written (from
`output.lammps.masses` (each a finite, positive mass in amu) or `constants.ATOMIC_MASSES`). The first line is one
comment line (a line break in `meta.title` is folded into spaces). Gate **G10** re-parses this
file to guarantee round-trip integrity: counts, box, Masses, types, ids and finite coordinates inside the box
(see G10 in [gates.md](gates.md)).

**`polycrystal.extxyz`** — extended XYZ. Per-atom columns: `species x y z grain`
(+ `gb_margin` when `analysis.per_atom_margin: true` — signed distance to the
boundary of the grain's home cell in Å: the interface with another grain, or with the grain's own
periodic image where it reaches around a periodic axis). The header `Lattice`/`Properties` line follows the extxyz
convention (OVITO/ASE-readable). In a twin run (`twins:`) the integer columns `parent_grain`
and `twin_id` are appended after `grain` / `gb_margin`; `grain` keeps its meaning (the piece
id). There is no string column in the extxyz file (OVITO 3.15.5 skips string columns with a
warning); the label `"P_k"` is the `grain_twin` column of `grains.csv`.

## Reports

**`grains.csv`** — one row per grain:

| column | meaning |
|---|---|
| `grain_id` | 0-based grain index |
| `seed_x/y/z` | seed coordinates (Å) |
| `volume_A3`, `volume_fraction` | cell volume and its fraction of the box (curved/voxel geometry: voxel-counted — a piece thinner than one voxel, e.g. a thin twin lamella, can read `0` although it owns atoms; see *Unresolved grains* below) |
| `n_atoms` | atoms in the grain after overlap removal and dopant insertion |
| `n_neighbors` | number of distinct neighbour grains |
| `q_w/q_x/q_y/q_z` | orientation quaternion (scalar-first, unit) |
| `euler_phi1_deg/Phi/phi2_deg` | Bunge Euler angles (φ1, Φ, φ2), MTEX/EBSD convention |
| `axis_x/y/z`, `angle_deg` | orientation as axis–angle |
| `z_plane_hkl`, `z_plane_dev_deg` | crystal plane nearest lab +z and its misfit |
| `x_dir_uvw`, `x_dir_dev_deg` | crystal direction nearest lab +x and its misfit |

**`boundaries.csv`** — one row per grain–grain interface:

| column | meaning |
|---|---|
| `grain_i`, `grain_j` | the two grains (i < j) |
| `seed_distance_A` | centre-to-centre distance (Å) |
| `misorientation_deg` | disorientation angle (minimal over symmetry); `NaN` for interphase |
| `axis_u/v/w`, `axis_dev_deg` | disorientation axis as integer Miller indices in the crystal frame of the first grain, in its CANONICAL form (cubic: standard stereographic triangle, `u ≥ v ≥ w ≥ 0`; other point groups: lexicographically maximal Cartesian axis of the symmetry orbit — see `docs/physics.md` §2), and the angular deviation (°) of the rationalised integer axis from the exact axis |
| `area_A2` | interface area (Å²) |
| `mean_normal_x/y/z`, `normal_spread_deg` | mean boundary-plane normal and its scatter (one area-weighted mean per pair; see the note below the table) |
| `plane_i_hkl/dev_deg`, `plane_j_hkl/dev_deg` | boundary-plane Miller indices in each crystal frame |
| `character`, `character_angle_deg` | tilt / twist / mixed and the defining angle |
| `csl_sigma` | CSL Σ from the 21-class cubic table: the smallest Σ whose Brandon window about the exact CSL rotation contains the boundary (a/b variants of equal Σ by the smaller Δθ; e.g. `5`, `29a`, `29b`); blank if none/non-cubic |
| `n_overlap_deleted` | atoms removed along this boundary |
| `H_mean_invA`, `H_std_invA`, `H_abs_mean_invA` | surface-area-weighted mean/std/mean-|H| local mean curvature (1/Å; sign: `grain_i` convex is positive); `analysis.gb_curvature` only |
| `K_mean_invA2`, `K_std_invA2` | surface-area-weighted mean/std local Gaussian curvature (1/Å²); `analysis.gb_curvature` only |
| `curv_n_samples` | number of retained (non-degenerate) local curvature samples for this boundary; `analysis.gb_curvature` only |

**One mean normal per pair.** `mean_normal_*` is the area-weighted vector mean of the normals of all
faces of the pair (oriented from grain `i` to grain `j`) and `normal_spread_deg` the area-weighted RMS
angle to it; `character`, `character_angle_deg` and `plane_*_hkl` are derived from that one normal. A
pair that meets through several distinct sheets (small-N periodic boxes, e.g. a periodic bicrystal that
touches through both box faces) therefore has one normal for all its sheets, and antiparallel sheets
cancel: exactly equal sheets leave no mean plane (`character = undefined`, `plane_*_hkl = (0 0 0)`,
`mean_normal_* = 0`, `normal_spread_deg = 90`), nearly equal ones give a normal — and with it the
character and the plane indices — that need not represent either sheet. For N ≳ 12 grains a pair
shares a single face and this does not arise. An interphase or amorphous pair keeps its `interphase` /
`amorphous` label whatever its normal. In a flat or power run a row exists only for grains whose cells
share a face of positive area (contact through a periodic image counts; a box wall or a grain's own
periodic image does not), so `area_A2 > 0` for every row.

**Amorphous-phase outputs** (`phase_kind: amorphous`; a run without an amorphous phase writes
exactly the columns above). The orientation columns of `grains.csv` (`q_*`, `euler_*`, `axis_*`,
`angle_deg`, `z_plane_*`, `x_dir_*`) are `nan` / empty for a grain of an amorphous phase — a glass has
no crystal orientation — and `grains.csv` gains, after the standard columns (all `nan` for the
crystalline grains of a mixed run): `glass_shift_a/b/c` (translation of the periodic glass cell in
fractional cell coordinates, uniform in [0, 1)) and `glass_q_w/x/y/z` (rotation of the glass cell in
the lab frame, scalar-first, active, identity when `random_rotation: false`); the grain's atoms are
`R(q) A (T + f + t) + c_i`. In `boundaries.csv` a boundary between two amorphous grains has
`character = amorphous`, `misorientation_deg = nan`, `axis_* = (0 0 0)` with `axis_dev_deg = nan`,
`character_angle_deg = nan`, `plane_i_hkl = plane_j_hkl = (0 0 0)` and an empty `csl_sigma`; a
crystalline–amorphous boundary is `interphase` with plane indices on the crystalline side only
(`null` for every `nan` in `microstructure.json`). No `mdf*.csv` / `odf_mtex*.txt` is written for an
amorphous phase; `statistics.csv` gains `area_fraction_amorphous`. `summary.csv` records, per
amorphous phase, `d_ref_A`, `d_ref_source`, `glass_r1_A`, `glass_d_min_A`,
`glass_shortest_lattice_vector_A`, and in `overlap` the length scale the cutoff expression resolved
to (`cutoff_length_scale_A`, `cutoff_length_scale_rule`); gates G33–G35 are listed in `gates`.

**Coherent-twin columns** (`twins:` runs only; a run without the block writes
exactly the columns above). `grains.csv` gains, after the standard columns:

| column | meaning |
|---|---|
| `parent_envelope_id` | id of the twin-related domain (TRD, the grain of the underlying tessellation) the piece was cut from |
| `generation` | twin generation: 0 = parent orientation, +1 per mirror operation |
| `bsp_depth` | number of {111} cuts on the piece's path from its TRD |
| `twin_role` | `root` (untouched TRD), `near` / `twin` / `far` (position in the creating operation; `far` has the parent orientation again) |
| `twin_plane_hkl` | {111} family of the creating plane in the piece's own crystal frame (`111`, `-111`, `1-11`, `11-1`); empty for roots |
| `twin_plane_nx/ny/nz` | lab-frame unit normal of the creating plane (0 for roots) |
| `lamella_layers` | cut-plane layers of the lamella this piece is (`twin` role), else -1 |
| `mirror_separation` | mirror-layer separation s of that lamella, else -1 |
| `twin_id` | twin index k of the piece within its parent: 0 = the piece has the **parent orientation** (disorientation from the parent TRD, modulo the cubic point group, below 1e-6°; decided on the orientation, not on `twin_role`, so `root`, generation-0 `near`/`far` and a piece reflected twice through the same family all have 0), 1, 2, … = the twin-orientation pieces of that parent in ascending piece id |
| `molecule_id` | the per-atom code of the piece = `(parent_envelope_id + 1) × 1000 + twin_id` (the LAMMPS molecule id of a twin run) |
| `grain_twin` | the same code as the label `"P_k"` (P = `parent_envelope_id + 1`, k = `twin_id`), e.g. `1_2` ↔ molecule id 1002 |

**Per-atom twin identification.** In a twin run every twin piece is its own grain
(`grain_id` = piece id), so the parent / twin relation is carried by one integer, the molecule
id (LAMMPS molecule ids are integers): `molecule id = P × TWIN_ID_BASE + k` with
`TWIN_ID_BASE = 1000` (`constants.py`), P = parent grain number (1-based, `parent_envelope_id + 1`)
and k = `twin_id`. All parent-orientation pieces of parent 1 therefore share molecule 1000, its
twin pieces are 1001, 1002, …; decode with `divmod(code, 1000)`. A parent that would need
k ≥ 1000 is a hard error. In `twins.mode: commensurate`, P is the number of the slab of the
construction as reported in `parent_envelope_id` (`single_crystal` and `film`: one slab, P = 1,
the parent-orientation domains are k = 0 and the mirrored domains k = 1, 2, …; `bicrystal`: the
two grains, P = 1, 2). A run without `twins:` is unchanged (`mol = grain_id + 1`, no extra columns).

For a twin piece `seed_x/y/z` is its **lattice origin** c (atom = c + R·lattice),
not a Voronoi seed: the origin is displaced by 2(m+u)·d111·n from the TRD seed.
`boundaries.csv` gains: `coherent` (every contact of the pair is a coherent
{111} twin), `coherent_area_A2`, `boundary_type` (type of the pair's largest grain-boundary contact:
`coherent_twin` | `incoherent_S3` | `S9` | `S27a` | `S27b` | `own_image` | `random` |
`identity_inherited` | `identity_new_misfit`) and `sigma_exact`
(strict Σ: within 1e-6° of the EXACT CSL rotation — Σ9 uses arccos(7/9) = 38.9424° —
`3` | `9` | `27a` | `27b` | empty; `csl_sigma` keeps the Brandon assignment).

**Perfect contacts are no boundaries.** Two pieces of one orientation whose lattices continue each other
(contact type `identity_perfect`: e.g. a periodic box face cutting one crystal, or a cut that a twin family
leaves inside a matrix band) are one crystal, and the contact between them is no interface. On the polytope
path such a contact is not a face of the boundary view of the tessellation (`cells`; the polytope of a piece,
`piece_cells`, keeps it for the surface and the margin of the piece), so it is not a row of `boundaries.csv`,
and it enters none of the statistics built from the rows: `boundaries` (`n_boundaries`, total area,
`S_V_per_A`), `gb_character`, `csl` and `mdf` (a 0° bin would otherwise appear). A pair that meets through
a perfect contact and through a boundary keeps its row, with the area, the type and the coherent share of
the boundary contacts only; a pair that meets only through perfect contacts has no row. (The sample-based
engine of curved envelopes builds its adjacency the same way, from the pairs with a boundary contact; there a
perfect contact exists only where a box vector is a vector of the piece lattice, a box-aligned orientation in
a commensurate box, and a random orientation never has one.) `grains.csv`
`n_neighbors` counts the pieces that share a boundary, not a perfect contact. `twins_contacts.csv` lists
every contact, perfect ones included, with its type. The contacts `identity_inherited` and `identity_new_misfit` (same orientation, but a translation
defect) are boundaries and stay.

**`twins_report.csv` / `twins_report.md`** — every diagnostic of the construction: targets
vs achieved, capacity pre-check, Σ3ⁿ area composition, the independent gate
re-measurements behind G27–G30, thin-tip share, self-join diagnostic, triple lines
(J0–J3 and the CSL product-rule check); the CSV is long-format
(`quantity, subkey, value`), the Markdown is the human-readable version. The self-join rows describe the
faces where an untwinned TRD touches its own periodic image: `selfjoin_n_faces` counts the distinct (TRD,
periodic image) self-image faces; `selfjoin_eps0_aw`, `selfjoin_eps0_normal_aw` and `selfjoin_eps0_inplane_aw`
are the area-weighted means, over these faces (over the area samples on the sample-based path), of the
misfit |ε0|, of its component along the face normal and of its in-plane magnitude. Where no lamella was
created (G29) or there is no coherent contact, the Markdown says so instead of printing a number; the CSV
keeps its `nan` / `-1`.
In `twins.mode: commensurate` the same files are written with the commensurate report: `twins_report.md`
lists the derived geometry (lattice parameter, units, box, axes, orientation convention, boundary Σ and CSL
periods, grain-2 translation and scan result (an explicit `grain2_translation` is reported as `not scanned`, and
its `translation_scan_overlap_pairs` and `translation_scan_n_atoms` are -1), film stack or families), the
boundary network and the gate re-measurements G27–G32 (G31 `n/a`), and the number of pieces with a volume
below one atom (`n_pieces_volume_below_one_atom`; such a piece holds less than one atom on average, so none or
one); `twins_report.csv` adds `kind`, `box_L*_A`, `n_atoms_ideal`, `film_layers`,
`families`, `translation_*`, `final_identity_misfit_max_A` and `selfjoin_level = n/a (commensurate)`. `grains.csv` /
`boundaries.csv` carry the twin columns above (`lamella_layers` = `mirror_separation` = the lamella thickness s).
**`twins_contacts.csv`** — one row per grain-boundary contact (exact polygon patch on the
polytope path; plane/envelope sample group on the sample path): piece ids, area,
normal, periodic shift, boundary type, strict Σ, coherence flag, plane deviations.

**`vertices.csv`** (flat and power/Laguerre geometry only) — Voronoi vertices
(legacy `dump.dat` parity): vertex coordinates and the grains meeting there. In a twin run
the rows are the vertices of the polytope of every piece, so a piece lists the piece of
its own crystal that it meets through a perfect contact among its adjacent grains.

**`gb_curvature.csv`** (`analysis.gb_curvature`) — one row per retained local
curvature sample on a grain-boundary (curved geometry) or per exact face
polygon with `H = K = 0` (flat geometry):

| column | meaning |
|---|---|
| `grain_i`, `grain_j` | the two grains the sample's boundary separates (i < j) |
| `x/y/z` | sample point coordinates (Å) |
| `area_A2` | the sample's surface-area weight (Å²): the exact polygon area (flat), or the voxel-face area divided by ‖n̂‖₁ (curved), i.e. the true-surface area the sample represents — a staircase over-counts a surface of unit normal n̂ by ‖n̂‖₁ |
| `H_invA` | local mean curvature (1/Å) |
| `K_invA2` | local Gaussian curvature (1/Å²) |

**Sign convention.** Curvature is evaluated on the boundary level set (the
frozen-pair distance difference, or the margin difference for the `margin`
fallback below) oriented `grain_i → grain_j`: `H > 0` means `grain_i` is
locally convex (e.g. a sphere of grain `i` in a matrix `j` has `H = +1/R`);
negate `H` for `grain_j`'s perspective. `K` is orientation-independent. **Per-grain
histogram recipe:** select rows with `grain_i == g` or `grain_j == g`, and
negate `H` where `g == grain_j` (`curvature_hist.plt`'s `grain` variable does
exactly this). The `summary.csv` `curvature` rows (`H_mean_invA`,
`H_abs_mean_invA`, `K_mean_invA2`, `n_samples`, `dropped_fraction`,
`estimator`, `g5_repaired_samples`) aggregate all samples with
the same weights; there `H_mean_invA` orients every boundary outward from the
smaller-volume grain of its pair (positive = the smaller grain is convex), so
it does not depend on how the grains are numbered, while `boundaries.csv` and
this file keep the `grain_i → grain_j` sign. `curvature,estimator` records
which curvature path ran: `exact` (flat polygon zeros and empty-adjacency
single crystals), `frozen_pair_c2` (voxel frozen-pair level set with an
analysis-only C² cubic B-spline reconstruction of grid fields), or `margin`
(voxel `margin_i − margin_j` fallback, e.g. for sampled twin tessellations).
`curvature,g5_repaired_samples` counts the retained curvature samples whose
centre voxel was reassigned by `perturbed_distance` G5 connectivity repair (`0`
for every other backend). Flat geometries are exactly
planar, so every row reports `H = K = 0`. Degenerate samples (near-zero level-set gradient) are dropped
before writing and tracked by gate **G16**. Per-grain, `Σ K·dA` over a
grain's own retained rows is a face-interior integral, not a closed-surface
Gauss-Bonnet total (edges/vertices are excluded): it is nonzero in general
and can exceed one topological unit (4π) on strongly curved or rough
boundaries. Gate **G21** warns above 4π; near-flat runs now sit at ≈ 0 (see
`docs/gates.md` G21 for the numbers). Check `curvature,estimator` and, for
`self_affine`, resolve the boundary with `analysis.voxel_grid` such that
`h ≤ l_min/8`.

**`doping.csv`** (`doping.dopants` non-empty) — one row per (grain, dopant)
pair:

| column | meaning |
|---|---|
| `grain_id` | 0-based grain index |
| `element` | dopant element symbol |
| `mode` | `substitutional` or `interstitial` |
| `n_candidate_sites` | candidate host sites (substitutional) or interstitial sites (interstitial) considered in this grain |
| `n_rejected_min_distance` | candidates rejected by the `min_distance` cutoff (interstitial only; always 0 for substitutional) |
| `n_dopant` | dopants actually placed in this grain |
| `n_dopant_shell` | of those, in the GB shell (`margin <= shell_width`) |
| `n_dopant_bulk` | of those, in the bulk (`margin > shell_width`) |
| `fraction_shell` | achieved dopant fraction among this grain's shell candidate sites (`n_dopant_shell / n_candidate_shell`; `NaN` when the shell has no candidates) |
| `fraction_bulk` | achieved dopant fraction among this grain's bulk candidate sites (`n_dopant_bulk / n_candidate_bulk`; `NaN` when the bulk has no candidates) |

For interstitial dopants, `n_candidate_sites` is the PRE-rejection count
(before the `min_distance` cutoff), so the `fraction_shell`/`fraction_bulk`
denominators `n_candidate_shell`/`n_candidate_bulk` refer to the
post-rejection survivors and satisfy `n_candidate_shell + n_candidate_bulk
= n_candidate_sites - n_rejected_min_distance`; for substitutional dopants
no rejection applies (`n_rejected_min_distance = 0`) and the identity is
exact with no subtraction needed.

Gate **G17** (warn) compares the per-dopant totals (summed over grains) to
their nominal concentration and target enrichment; gate **G18** (hard)
re-verifies every interstitial dopant's `min_distance` on the final structure.

**`doping_profile.csv`** (`doping.dopants` non-empty) — dopant–GB distance
profile (proxigram), one row per (dopant, GB-distance bin):

| column | meaning |
|---|---|
| `element`, `mode` | dopant element and placement mode |
| `bin_lo`, `bin_hi`, `bin_center` | bin edges/center in Å of distance to the nearest grain boundary |
| `n_dopant` | placed dopant atoms of this element in the bin |
| `n_candidate` | candidate sites in the bin (interstitial: `min_distance` survivors; substitutional: eligible host atoms) |
| `local_fraction` | `n_dopant / n_candidate` — local dopant fraction on the candidate sublattice at this GB distance (`nan` for empty bins) |
| `nominal_fraction`, `shell_width`, `enrichment` | config references, constant per element (`shell_width = 0`, `enrichment = 1` when segregation is off) |

The bin width is `shell_width / 3` when GB segregation is enabled (≥ 3 bins
resolve the shell step), else `max(margin) / 20`. For enrichment `E`,
`local_fraction` should step from ≈ `E·p_bulk` inside the shell to ≈ `p_bulk`
outside; without segregation it is flat at the nominal fraction. The
companion script **`doping_profile.plt`** (gnuplot bundle) renders the
dopant-count histogram and the `local_fraction(d)` profile against the
nominal line and shell edge — run `gnuplot doping_profile.plt` in the output
directory to produce `doping_profile.png`; set its `element` variable to one
symbol to filter multi-dopant runs. See `docs/physics.md` (§ doping) for why
normalising by candidates, not bin volume, is the physically meaningful
profile.

**`mdf.csv`** — misorientation-angle distribution histogram: `bin_center_deg,
area_weighted_density, number_density, haar_random_reference, target_density` (the
last is filled only when an `mdf_target` is active). `haar_random_reference` is
the deterministic random-pair disorientation-angle reference of the actual
crystal point group — it equals the Mackenzie 1958 law only for the cubic proper
point group, and is named for what the curve is everywhere (renamed from the
legacy `mackenzie_reference`). See `docs/physics.md`.

**`odf_mtex.txt`** — per-grain Bunge Euler angles + volume-fraction weights, with
an MTEX import header — drop straight into MTEX as a discrete ODF. `weight` is
the tessellation-volume fraction — the quantity grainsmith controls (gate G22,
`odf_drift_max`). When the run has an atom block with a nonzero total atom
count, a fifth column, `atom_fraction` (each grain's share of the exported
structure's atoms), is added, and the header explains why it differs from
`weight` — the atomistic discretisation floor gate **G26** measures. With no
atom block, or an all-zero atom count, the file stays the original four
columns, byte for byte. The MTEX one-liner in the header loads the file under
the name it was written with: `odf_mtex.txt`, or `odf_mtex_<name>.txt` for the
file of phase `<name>` in a multiphase run.

**`summary.csv`** — long format `section,key,value`: `meta` (title, version,
timestamp, the two full 64-hex digests `config_sha256` and `provenance_sha256`,
the payload schema id, and `source_date_epoch`), box, grains, seed, every
QA-gate result, composition, SDOT iterations, timings, dependency `versions`,
and the `environment` section. The first stop for "what happened".
The `grains` section has `number` (the grains of the tessellation: in a twin run the twin pieces) and,
only in a twin run in which pieces joined by `identity_perfect` contacts form crystal domains of more than
one piece, `n_crystal_domains` right after it: the number of crystal domains, the unit of the grain
statistics of `statistics.csv` (`METHODS.md` says the same). Every other run has no such row.

The `environment` section records what the run's floating-point bytes actually
depended on, beyond the library versions: `blas_name`, `blas_version`,
`blas_detection` and `blas_openblas_config` (NumPy's BLAS is where cross-machine
last-bit differences come from); `os`, `os_release`, `platform`, `machine`,
`processor` and `libc`; `python_implementation` and `python_version`; `numba`
(the version and whether the optional kernel was active, or `absent`); and
`jobs_requested` / `jobs_effective` (`--jobs 0` requests "all cores available to
this process", and the number it expanded to is machine-specific). Unavailable
probes record `unknown` rather than failing the run. The `timings,*_s` rows keep their
measured values also when `SOURCE_DATE_EPOCH` is set (it freezes only the provenance
headers) — see *Reproducibility scope* below. `meta,timings_status` records `measured`;
`timing_stages` lists the stages that ran and
`timings_log` points to `run.log`, which always records their actual wall
times, including at `verbose: 0`. `timings_scope` states the measurement
boundary: `total_s` ends after the primary outputs and excludes summary
serialization, manifest hashing and shutdown. `curvature_s`, when present,
is a submeasurement of `analysis_s`, not an additional stage to add to it.

The `box` section distinguishes the material region from the exported
simulation cell:

| key | meaning |
|---|---|
| `vacuum_A` | Requested total padding on each nonperiodic axis; half on each side |
| `vacuum_per_axis_A`, `export_shift_A` | Applied x/y/z padding and coordinate shift; zero on periodic axes |
| `export_lengths_A` | Exported x/y/z box spans; for triclinic cells these are the restricted-triclinic diagonal spans, with tilts recorded separately |
| `material_volume_A3` | Tessellation-box volume before vacuum padding |
| `export_volume_A3` | Simulation-cell volume including padding |
| `vacuum_volume_A3`, `vacuum_fraction` | Added padding volume and its fraction of the exported cell volume |

`vacuum_fraction` describes the explicitly added vacuum, not atomic-scale
free volume, porosity, or voids left by boundary overlap removal.

The `analysis` section records `csl`, `gb_character`, `gb_curvature`,
`statistics` and the configured `voxel_grid`; `texture,scheme` is present
for every orientation scheme and `overlap,enabled` is always explicit.
The `sigma3` fraction rows have companion `csl_status` and
`angle_window_status` values: `measured`, `not_evaluated`, or
`no_boundary_area`. Empty/`nan` numerical cells are thus distinguishable
from a measured zero without breaking the numerical column contract.

The `composition` section's `{sp}_final_fraction` rows reflect the FINAL
(post-doping) composition by design — this is the atom-count-weighted mixture
actually written to disk, dopant species included. Gate **G9**, by contrast,
measures the PRE-doping host snapshot (species drift from overlap removal
only): comparing dopant achieved-vs-nominal fractions is gate **G17**'s job,
whose per-dopant rows live in the `doping` section, keyed
`dopant{k}_{element}_*` where `k` is the dopant's index in
`doping.dopants` (`dopant{k}_{element}_element`,
`…_nominal_fraction`, `…_achieved_fraction`, `…_enrichment_target`,
`…_enrichment_achieved`, `…_rejected_min_distance`) — see
`doping.csv` above for the per-grain breakdown. The index is part of the key
because `doping.dopants` does not require distinct elements: a bulk pass and
a GB-enriched pass of the SAME species are a documented use, and keying on
the symbol alone would make the two collide on one summary row.

`nominal_basis` and `final_basis` make that pre/post-doping distinction
explicit. Each species also has `{sp}_n_final` and
`{sp}_final_mass_fraction`; `n_species_final` counts the species present.
The `lammps_masses` section records the actual exported masses, including
`output.lammps.masses` overrides. In the `atoms` section, `mass_total_amu`,
`number_density_export_per_A3` and `density_export_g_cm3` use the FINAL
atom counts and those same masses literally: every atom of the file, over
the exported box including the vacuum padding.
`number_density_material_per_A3` and `density_material_g_cm3` divide by
the material volume (before padding) and use the free-wall weighted count
N_eff = Σᵢ 2^(−kᵢ) and the weighted mass Σᵢ mᵢ·2^(−kᵢ) of the final atoms,
where kᵢ ∈ {0, 1, 2, 3} is the number of free (non-periodic) box walls the
atom sits ON (evaluated in the material box [0, L], before the export
shift). A commensurate crystal on a free axis keeps both wall planes, and
those atoms carry only 1/2 (face), 1/4 (edge) or 1/8 (corner) of a site's
volume, so an ideal Cu(100) 10-cell slab reads the bulk density
(8.9345 g/cm³), not 5 % more; this is the same weight gate G8 uses. In a
fully periodic box, and in any run with no atom exactly on a free wall
(every random-orientation polycrystal), all weights are 1 and the rows
equal `len(atoms)/V` and `mass_total_amu/V` exactly. They are box-average
densities of the generated, unrelaxed structure, not measurements of an
equilibrated bulk phase; `crystal,density_g_cm3` remains the ideal-crystal
basis density. Multiphase nominal atom fractions use expected atom counts
(`phase volume * ideal atomic number density`), not volume fractions alone.

The `odf` section (gate **G26**, report-only) records the atomistic
ODF-weighting discretisation floor: `weighting_tv_volume_vs_atoms` (the
total-variation distance between the tessellation-volume weight vector
`odf_mtex.txt` exports/`odf_drift_max` controls and the atom-count weight
vector the exported structure actually carries), `weighting_max_dw` (the
largest single-grain weight discrepancy), and `atoms_per_grain_mean`. All
three are absent entirely when the run has no atom block at all (never a
false `0.0`); on a multiphase run each key is instead suffixed
`_<phase name>` and written once per phase (atom number densities differ
by phase, so a global figure would be meaningless), with an empty cell
for a phase whose own atom counts happen to be absent. See `docs/gates.md`
G26 and `docs/physics.md` §4 for the measured floor and its
`(atoms/grain)^(-1/3)` surface-scaling.

For angle-shaping runs, the `mdf` section states the `objective`
(`area_weighted_disorientation_angle`) and `odf_constraint` (`measure_only`
or `tv_cap`), and the annealing schedule actually used: `t0`, `cooling` (as
configured: `auto` or the legacy fixed ratio), `cooling_ratio` (the per-step
ratio r of T_k = t0·r^k) and `t_final` (the last-step temperature). It also records `odf_kernel_halfwidth_requested_deg`,
`odf_kernel_degree`, `odf_kernel_halfwidth_effective_deg` and
`odf_null_samples`. These describe the configured diagnostic; G22 states
whether its memory-limited kernel calculation actually ran. A nonrepresentable
kernel parameter is marked `not_evaluated`, never reported as a zero width.

**`slice_<axis><pos>.csv`** (when `analysis.section` set) — one row per section
pixel: the two in-plane coordinates, the grain id, and the grain's Bunge Euler
angles — directly comparable to an experimental EBSD map.

## The publication trio

**`statistics.csv`** — long format `section,key,value`. Sections:

- `grain_size`: `n_grains` (the number of RESOLVED grains, see `n_unresolved` below), equivalent-diameter `d_eq_{mean,std,min,max}_A`,
  log-normal `lognormal_{mu,sigma}_hat`, and `lognormal_ks_{statistic,p}`.
- `sphericity`: Wadell sphericity `{estimator, mean, std, min, max}` over the grains that are bodies. A
  grain that touches its **own periodic image** (a *percolating* grain: in the universal cover an
  infinite slab, column or network) has no sphericity: its Ψ is `NaN` on every geometry path, it is left
  out of `mean/std/min/max` and counted in the `n_percolating` row (see *Percolating grains* below).
  In a twin run the unit is the crystal domain, not the piece: `mean/std/min/max`, `n_unresolved` and
  `n_percolating` count each domain once (per phase likewise), and `grain_size` and `topology` count the
  same unit. A periodic commensurate crystal whose domains wrap (e.g. `cu_commensurate_single_crystal_twins`,
  `cu_commensurate_bicrystal_s5_twins`) reports `nan` and `n_percolating` = number of domains.
- `n_unresolved` (a row of `grain_size` and `sphericity`, and of their per-phase sections, written
  **only when non-zero**): the number of grains the voxel estimator could not resolve and that were
  therefore left out of that section (see *Unresolved grains* below). `n_grains` of `grain_size` is
  the number of resolved grains, i.e. the number of grains the statistics are over (total grains =
  `n_grains + n_unresolved`); without unresolved grains `n_grains` is the total.
- `n_percolating` (a row of `sphericity` and of its per-phase sections, written **only when non-zero**):
  the number of grains that touch their own periodic image and were therefore left out of that section.
  It is not `n_unresolved` (a voxel-unresolved grain, V = 0 or A = 0) and a grain is never counted in both;
  when every grain is excluded the section is still well-formed (`mean/std/min/max` are `nan`).
- `topology`: faces-per-grain stats. **F is the number of grain–grain *faces*** of a grain, not its number of
  neighbours: on flat/power geometry it is exact from the cell faces — a neighbour met through two periodic
  images (a periodic bicrystal: `z = Lz/2` and `z = 0 ≡ Lz`) contributes two faces, while faces with the
  grain's own periodic image and box-wall (free-surface) faces are not grain faces. On curved / imported
  voxel geometry the image-distinct patches of one neighbour cannot be separated robustly and the number of
  distinct neighbour grains (`grains.csv` `n_neighbors`) stands in for F — an estimator that approximates F
  from below. `grains.csv` keeps its `n_neighbors` column (distinct neighbours) unchanged.
- `boundaries`: `n_boundaries`, total GB area, surface density `S_V_per_A`.
- `triple_junctions`: total TJ length and line density `L_V_per_A2`. Flat/power: the exact cell-face edges
  where at least three distinct grains meet. An edge is identified by the clusters of its wrapped end points
  (vertices closer than the vertex tolerance `EULER_TOL × max L` of G4 are one point, wherever a rounding grid
  would split them) and its wrapped midpoint: copies of one edge seen from different cells and periodic frames
  count once, while two different edges that join the same two wrapped nodes on opposite sides of a small
  periodic box are both counted. Twin runs (`twins:`, polytope path, random TRDs and commensurate builds
  alike): the physical length of the junction lines that the twin builder reports, not the edges of the pieces
  (which would add ghost lines wherever a periodic box face cuts one crystal into pieces, and drop the part of
  a line that two neighbouring TRDs cut at different points). A line counts where at least three distinct
  pieces meet (three crystal domains where perfect contacts join pieces); a view whose two neighbours are two
  images of one piece, or the piece itself, is a kink of a two-grain boundary, not a junction, and a line where
  four or more pieces meet is one line, counted once.
- `gb_character`: tilt/twist/mixed/undefined area fractions.
- `csl` (if `analysis.csl`): `area_fraction_sigma3`, `area_fraction_non_csl`.
- `mdf`: `mean_misorientation_deg`, `lagb_area_fraction`.
- `roughness` (`perturbed_distance` + `spectrum: self_affine` only): `hurst_target`, `hurst_estimated`.
- per-phase `grain_size_<name>` / `sphericity_<name>` sections (multiphase), and
  `S_V` split into same-phase vs interphase.

**`microstructure.json`** — schema `grainsmith/microstructure/v1`: a strict-JSON
record of the whole run (config echo, provenance digests, execution environment,
gate results, per-grain and per-boundary records, statistics). NaN → `null`.
In twin and amorphous runs the per-grain and per-boundary records also carry the
extra columns that `grains.csv` / `boundaries.csv` append (the `twins:` columns, the
amorphous `glass_*` window columns), with the same names, order and values.
This is the Zenodo/dataset-repository artifact.

It carries **no wall-clock stage timings**, but it *does* carry the run's UTC
timestamp (`provenance.timestamp_utc`) and the `environment` section, so two
re-runs of the same config are byte-identical only when the clock is frozen with
`SOURCE_DATE_EPOCH` (see *Reproducibility scope* below) and the environment is
unchanged. Its `provenance` block holds the full 64-hex `config_sha256` and
`provenance_sha256` — the truncated 12-hex forms in the file headers are display
forms of the same two digests.

**`METHODS.md`** — an auto-generated methods paragraph for THIS run: the exact
algorithm chain with parameter values and author-year literature citations — a
copy-paste starting point for the paper's Methods section.

## Estimator-bias notes (honest, stated per section)

The `estimator` key in each `statistics.csv` section records *how* a quantity was
measured, because **voxel-based estimators carry geometric bias that grainsmith
reports rather than silently corrects**:

- **Sphericity / S_V / L_V — flat vs voxel.** Flat geometry uses *exact polyhedral*
  areas, volumes and triple-line lengths. Curved/voxel geometry estimates them
  from the voxel grid, where an oblique boundary face is over-counted by up to a
  factor **√3** (axis-aligned voxel faces approximating a tilted plane) and triple
  lines by the voxel-edge staircase. The bias shrinks with finer
  `analysis.voxel_grid`. The `estimator` field says which applies.
- **Percolating grains (touching their own periodic image).** The Wadell sphericity
  Ψ = π^(1/3)(6V)^(2/3)/A is a property of a body. A grain with a winding vector w ≠ 0 in π1(T³) = Z³
  meets its own image: in the universal cover it is an infinite slab / column / network, so Ψ is
  undefined (a voxel face count ignores the self-contact and can exceed 1 — 1.52 for a periodic
  bicrystal, which the isoperimetric inequality forbids; a polyhedral face sum would include the
  artificial self-image cut faces and depend on the box size). Such a grain gets Ψ = NaN on every path and is counted in
  `n_percolating`. Flat/power: the cell has a positive-area face whose neighbour is the grain itself.
  Voxel: an exact winding-number search on the 6-neighbour graph over the periodic axes (a voxel reached
  with two different winding vectors); it only sees self-contacts wider than a voxel face. Single
  crystal: at least one periodic axis (an all-free box, a nanocube, keeps its exact value
  (π/6)^(1/3) for a cube). Small periodic boxes are mostly percolating (measured in a 60 Å box: all
  grains at N = 2, the large majority at N = 4, a minority at N = 8 and almost none from N ≈ 12 on; the
  exact fractions depend on the seeding); when every grain percolates the sphericity scalars are `nan`
  and `n_percolating = N`. A finer `analysis.voxel_grid` resolves thinner self-contacts. In a twin run
  the body is the crystal domain (pieces joined by `identity_perfect` contacts are one crystal), so a domain
  that wraps is counted once, however many pieces it has; see `docs/physics.md` §7.
- **Unresolved grains (voxel volumes of thin pieces).** On curved/voxel geometry the volume of a grain
  is its voxel count (`analysis.voxel_grid`, automatic voxel edge 18 Å at a 360 Å box). A piece thinner
  than a voxel — typically a thin twin lamella of a few {111} layers (≈ 6 Å) or a tiny twin piece in a
  sampled-engine `twins` run — can contain no voxel centre: its `volume_A3` in `grains.csv` is then `0`
  (the number is the measurement and is left as it is; the piece still owns its atoms, `n_atoms`), and
  its voxel surface area is `0` too. For such a grain d_eq and Ψ = π^(1/3)(6V)^(2/3)/A are undefined
  (d = 0 would bias the mean/min and void the log-normal fit; Ψ is 0/0). Grains with an estimated
  volume ≤ 0 are therefore excluded from `grain_size`, and grains with an estimated volume or surface
  area ≤ 0 from `sphericity` (per phase likewise); each section reports the count as `n_unresolved`.
  S_V and L_V divide by the total volume, to which such a grain contributes nothing, and are not
  affected. Finer `analysis.voxel_grid` resolves thinner pieces.
- **Log-normal KS p-value is optimistic.** `lognormal_ks_p` is computed with the
  *fitted* μ̂, σ̂, so it is anti-conservative (the Lilliefors caveat; Lilliefors
  1967). Treat it as a descriptive goodness indicator, not a hypothesis test at
  face value.
- **CSL Σ assignment is cubic-only**; blank for non-cubic point groups.
- **G13 Hurst** carries a constant finite-band/finite-size offset (measured:
  ~0.1, low-biased) — `hurst_estimated` vs `hurst_target` reflects this, which
  is why G13 is a warn gate.

## Diagnostics (`meta.verbose >= 3`)

At verbosity 3 the pipeline dumps extra per-run diagnostics into
`<outdir>/diagnostics/` (plain-text, `#`-commented provenance header):

| file | written when | columns/content |
|---|---|---|
| `grain_atom_counts.dat` | always at verbose ≥ 3 | `grain_id n_atoms` — final atom count per grain |
| `warp_field_stats.dat` | `boundaries.curved.method: warp` only | `max_grad_u`, `rms_u_x/y/z`, `max_norm_u` — warp-field gradient/amplitude summary (the same quantities gate **G6** checks) |
| `voxel_histogram.dat` | any curved (non-flat) geometry | `grain_id n_voxels` — voxel count per grain on the analysis grid |

## Provenance

- **`resolved_config.yaml`** — the fully-resolved config (all defaults filled,
  all `auto` values computed) actually used by the run. Re-running it reproduces
  the result. Everything below its two `#` header lines is exactly the byte
  sequence hashed into `config_sha256`, which is what lets `grainsmith verify`
  re-derive that digest from the shipped file. An input file is identified in it by
  its CONTENT, not only its path: `crystal.cif.sha256` (and `phases[].crystal.cif.sha256`
  of a multiphase run) and `boundaries.voxel_import.sha256` hold the SHA-256 of the
  CIF / label-field bytes, so two different files under one name give different
  `config_sha256` / `provenance_sha256`. The input files themselves are not listed in
  `MANIFEST.txt`, and `grainsmith verify` never needs them.
- **`run.log`** — the INFO/DEBUG log (verbosity from `meta.verbose`); ASCII-safe
  for Windows cp1254 consoles. It is the one output whose content is wall-clock
  by design, so `MANIFEST.txt` lists it *without* a digest (the only entry that may be: `grainsmith verify`
  reports a digest-less line for any other file as a mismatch).
- **`MANIFEST.txt`** — SHA-256 and byte size of every output file this run wrote,
  for integrity/FAIR. Its comment header repeats the run's provenance line and
  then the two full-length (64-hex) digests and the payload schema id:

  ```
  # grainsmith 1.1.1 | 2026-09-01T12:00:00Z | seed=555666 | config sha256=fd1c4ecb04ac | provenance sha256=9a3f0c1d2e4b
  # config_sha256 = <64 hex>
  # provenance_sha256 = <64 hex>
  # provenance_payload_schema = grainsmith-provenance/v1
  # sha256  size_bytes  path (relative to this file)
  ```

  Stale files left in a reused output directory are deliberately **not** listed,
  so a leftover artefact is never attributed to this run.

### The two digests

`config_sha256` is the SHA-256 of the canonical resolved config alone — it
identifies the *input*. `provenance_sha256` is the SHA-256 of a small payload
that also contains the grainsmith version string, so it identifies *input +
producer*: the version an output claims cannot be altered without invalidating
the digest. Both are recorded full-length in `MANIFEST.txt`, `summary.csv`
(`meta,config_sha256` / `meta,provenance_sha256`) and `microstructure.json`;
provenance headers show the first 12 hex of each.

### Verifying a directory

```bash
grainsmith verify ./out          # 0 = OK, 1 = mismatch, 2 = cannot verify
grainsmith verify ./out --strict --expect-version 1.1.1
```

See the [user manual](manual.md) for the full check list.

### Reproducibility scope

A fixed `seed.value` reproduces the scientific payload byte-for-byte for any
`--jobs` value, on the same platform and dependency versions. Two caveats that
the table in the [user manual](manual.md) spells out in full:

1. **Timestamps.** Every file that permits comments carries the run's UTC
   timestamp in its provenance header, so two default runs are not byte-identical
   as whole files, and `MANIFEST.txt` — which hashes them — differs in every
   digest. Set `SOURCE_DATE_EPOCH` to freeze the provenance-header timestamp. Every
   scientific output byte is then identical between runs, but `summary.csv` still
   differs (its wall-clock `timings,*_s` and `memory,*` rows keep their real values),
   so its one line in `MANIFEST.txt` differs too, and so does `run.log`; every other
   file and manifest digest is identical.
2. **Platform.** A different BLAS build or CPU architecture can change the last
   floating-point bit of a fraction of atom coordinates, and a different
   NumPy/SciPy/spglib *version* can change the structure outright. The
   `environment` section of `summary.csv` records what actually ran;
   `constraints-repro.txt` pins the versions to reproduce it.
