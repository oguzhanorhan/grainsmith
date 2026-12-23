"""METHODS.md generator.

Builds an auto-generated methods paragraph describing the EXACT algorithm
chain of this run — only the stages that actually executed are mentioned,
with their resolved parameter values and the re-measured gate numbers.
Citations are self-contained author-year labels — e.g. ``(Bourne et al.
2020)`` — drawn exclusively from constants.METHODS_BIBLIOGRAPHY, so a
reader can see who a method came from and add it to their own
bibliography without a separate reference list.

The text is a copy-paste STARTING POINT for a paper's methods section,
not a substitute for the author's own description — the header says so.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from grainsmith.constants import (
    CELL_PARAM_TOL,
    CHAR_TILT_DEG,
    CHAR_TWIST_DEG,
    COMMENSURATE_TOL,
    LAGB_MAX_DEG,
    METHODS_BIBLIOGRAPHY,
    OVERLAP_DEFAULT_FACTOR,
    WARP_GRAD_MAX,
)
from grainsmith.io.common import Provenance, atomic_writer

# Abbreviations are expanded at their first use in the text (CSL, LAGB, BLAS: at the sentence
# that introduces them).  METHODS.md is assembled paragraph by paragraph in reading order, so the
# first call of ``_Abbrevs.first(key)`` IS the first occurrence in the document: every site that
# writes an abbreviation asks the tracker and writes the expansion when it is the first.
_CIF = "Crystallographic Information File (CIF)"
_ASE = "Atomic Simulation Environment (ASE)"
_CIF_READ = f"the {_CIF}"          # "read directly from the Crystallographic Information File (CIF) x.cif"


class _Abbrevs:
    """Reading-order bookkeeping of abbreviations (CSL, FCC, RMS, MD, GB, ...).

    ``first(key)`` is True exactly once per key: the site that gets True writes the expanded form, every
    later site the bare abbreviation.  A mode in which an abbreviation never appears never calls it."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def first(self, key: str) -> bool:
        if key in self._seen:
            return False
        self._seen.add(key)
        return True

    def csl_noun(self) -> str:
        """The coincidence-site lattice as a noun ("... or CSL is defined")."""
        return "coincidence-site lattice (CSL)" if self.first("CSL") else "CSL"

    def fcc(self) -> str:
        return "face-centred cubic (FCC)" if self.first("FCC") else "FCC"


def _gate(gates, gate_id: str):
    if gates is None:
        return None
    for r in gates.results():
        if r.gate == gate_id:
            return r
    return None


def _lattice_str(cellpar) -> str:
    parts = [f"a = {cellpar.a:g} Å"]
    if abs(cellpar.b - cellpar.a) > CELL_PARAM_TOL:
        parts.append(f"b = {cellpar.b:g} Å")
    if abs(cellpar.c - cellpar.a) > CELL_PARAM_TOL:
        parts.append(f"c = {cellpar.c:g} Å")
    angles = (cellpar.alpha, cellpar.beta, cellpar.gamma)
    if any(abs(x - 90.0) > CELL_PARAM_TOL for x in angles):
        parts.append("α/β/γ = " + "/".join(f"{x:g}°" for x in angles))
    return ", ".join(parts)


def _commensurate_geometry_text(config, twin_res, ab: _Abbrevs) -> str:
    """METHODS paragraph of the box/grain geometry of a commensurate run."""
    r = twin_res.report
    cm = config.twins.commensurate
    info = cm.resolved or {}
    L = config.box.lengths
    head = (f"The periodic cell is COMMENSURATE with the crystal by construction (twins.mode "
            f"'commensurate', kind '{cm.kind}'): its box vectors, {L[0]:.4f} × {L[1]:.4f} × "
            f"{L[2]:.4f} Å along {info.get('axes', 'x, y, z')}, are exact vectors of the {ab.fcc()} lattice "
            f"(a = {r['a_A']:g} Å)")
    if cm.kind == "bicrystal":
        bp = info.get("boundary_plane")
        plane = (f"({bp[0]} {bp[1]} 0)[001]"
                 if bp is not None and len(bp) >= 2 else "n/a")
        sigma = info.get("sigma")
        sigma_str = f"Σ{sigma}" if sigma is not None else "Σ n/a"
        head += (f" and of the coincidence-site lattice of the two grains (symmetric tilt boundary "
                 f"{plane}, {sigma_str}; two boundaries, one of them through the periodic wrap; "
                 f"grain 2 is grain 1 rotated by 180° about the boundary normal and rigidly translated "
                 f"by {r.get('translation_mode', 'n/a')} -> "
                 f"({', '.join(f'{x:.3f}' for x in r.get('translation_uvw', []))}) of its conventional cell)")
    return head + ", so the lattice misfit across every periodic face is zero (the self-join defect of random orientations is absent by definition)."


def _commensurate_orientation_text(twin_res) -> str:
    return ("crystal->lab rotations R (atom = c + R·a·(T + f)) from the box axes; the explicit matrices "
            "and quaternions are recorded in resolved_config.yaml (twins.commensurate.resolved).")


def _twin_ids_text() -> str:
    """METHODS sentence of the per-atom twin identification (twin runs only)."""
    from grainsmith.constants import TWIN_ID_BASE

    return (f" In the atom files every twin piece is its own grain (extxyz grain = piece id); the "
            f"LAMMPS molecule id of a twin run is the parent grain number × {TWIN_ID_BASE} + the "
            "twin index (twin index 0 = parent orientation, 1, 2, … = the twin-orientation pieces "
            "of that parent in ascending piece id; the extxyz columns parent_grain and twin_id and "
            "the grains.csv columns molecule_id and grain_twin give the same code).")


def _crystal_domains_text(tess) -> str:
    """METHODS sentence of a twin run in which pieces joined by perfect contacts form one crystal ("" otherwise)."""
    from grainsmith.analysis.statistics import crystal_domain_count

    n_domains = crystal_domain_count(tess)
    if n_domains is None:
        return ""
    return (f" The {tess.n_grains} twin pieces form {n_domains} crystal domains (pieces joined by perfect "
            "contacts have one orientation and lattices that continue each other: one crystal, with no interface "
            "between them); the grain statistics of statistics.csv (grain size, sphericity, faces per grain) "
            "count crystal domains.")


def _no_lamella_separations(r: dict) -> bool:
    """True when a twin report has no lamella separations (min_mirror_separation == -1 sentinel)."""
    return r.get("n_lamella_separations") == 0 or int(r["min_mirror_separation"]) < 0


def _commensurate_twins_text(config, twin_res, tess) -> str:
    """METHODS paragraph of the twin planes of a commensurate run."""
    tw = config.twins
    r = twin_res.report
    cm = tw.commensurate
    if cm.kind == "film":
        lay = r["film_layers"]
        what = (f"The film is a stack of {len(lay)} domains with thicknesses {lay} {{111}} layers "
                f"(d111 = {r['d111_A']:.4f} Å; "
                + ("drawn from the 'twins' stream with a log-normal law, median "
                   f"{tw.thickness.median_layers:g} layers, σ = {tw.thickness.sigma:g}, remainder fixed by "
                   "the total and the stacking rule" if cm.layers is None else "explicit") + "); each "
                f"interface is a coherent Σ3 twin plane at a half-integer layer index, the next domain being the "
                f"mirror image of the previous one through the atomic layer below the plane. The stack is "
                f"periodic along [111] iff the alternating thickness sum is divisible by 3 (derived and verified; "
                f"here {r['film_alternating_sum']})")
    else:
        what = (f"{r['n_families']} periodic twin famil{'y' if r['n_families'] == 1 else 'ies'} "
                f"({'seeded random' if cm.random_families is not None else 'explicit'}): every piece of a "
                "lattice class is cut by all periodic images of pairs of parallel {111} twin planes, "
                "lamella thickness a multiple of 3 layers")
    sep_text = ("there are no lamella mirror-layer separations"
                if _no_lamella_separations(r)
                else f"the minimum mirror-layer separation is {r['min_mirror_separation']}")
    return (what + f". Mirror-layer separations are at least s_min = {tw.s_min} layers (no stacking "
            f"faults). The finished model contains {r['n_pieces']} pieces; {r['n_registry_failures']} of "
            f"{r['n_coherent_contacts']} coherent contacts fail the re-measured three-dimensional "
            f"registry test, {sep_text}, and "
            f"{r['identity_contacts']['perfect']} same-orientation contacts are perfect continuations "
            f"({r['identity_contacts']['inherited']} inherited, {r['identity_contacts']['new_misfit']} "
            "new-misfit). Gates G27–G32 report these quantities (G30 and G32 are hard in this mode); the "
            "same seed reproduces the model bit-for-bit." + _twin_ids_text() + _crystal_domains_text(tess))


def _glass_window_phrase(crystals) -> str:
    """How the glass windows of the amorphous grains are generated, from the phases' own
    ``random_rotation`` flags: every window is translated by a random vector, and rotated
    only where ``crystal.amorphous.random_rotation`` is on."""
    flags = [c.glass.random_rotation for c in crystals if c.glass is not None]
    if all(flags):
        return "translated and rotated"
    if not any(flags):
        return "translated (not rotated)"
    return "translated (and, for the phases with random_rotation on, rotated)"


def _amorphous_phase_text(label: str, g, ab: _Abbrevs) -> str:
    """METHODS.md sentence(s) for one amorphous phase (``phase_kind:
    amorphous``): what the phase is, which length scale replaces d_nn and why."""
    r1 = (f"{g.r1_A:.4g} Å" if g.r1_A == g.r1_A else "not evaluated "
          "(too few atoms)")
    return (
        f"Phase {label} is amorphous: a periodic glass cell of {g.n_atoms} atoms "
        f"(number density {g.rho_per_A3:.5g} Å⁻³, shortest pair "
        f"{g.d_min_A:.4g} Å, first peak of the radial distribution function "
        f"g(r) at r1 = {r1} from a "
        f"{g.gr_bin_A:g} Å histogram to {g.gr_rmax_A:.4g} Å) was used as a "
        "template, not as a crystal. A glass has no point group, so no "
        f"orientation, misorientation or {ab.csl_noun()} is defined for it; each of its "
        "grains is a window of the periodic images of the cell, translated by a "
        "uniform random vector"
        + (" and rotated by a Haar-uniform random SO(3) rotation (dedicated "
           "random stream 'amorphous'; the per-grain translation and rotation "
           "are listed in grains.csv)" if g.random_rotation else
           " (dedicated random stream 'amorphous'; no rotation; the per-grain "
           "translation is listed in grains.csv)")
        + f". The length scale of the overlap cutoff is d_ref = {g.d_ref_A:.4g} Å "
        f"[{g.d_ref_source}], not the cell's shortest pair d_nn = "
        f"{g.d_min_A:.4g} Å: the expression '<f>*d_nn' resolves to <f>*d_ref "
        "for this phase. Gate G34 verifies that no grain can contain two exact "
        f"replicas of the cell (shortest lattice vector {g.l_min_A:.4g} Å), G33 "
        "that the cutoff lies below the glass' own shortest pair, and G35 "
        "compares g(r) of the output grains with the input cell.")


def build_methods_md(
    *,
    config,
    provenance: Provenance,
    crystals: list,
    phase_names: list[str] | None,
    tess,
    msd: float,
    cutoff: float | None,
    n_deleted: int,
    sdot_res=None,
    mdf_res=None,
    gates=None,
    phase_achieved: np.ndarray | None = None,
    twin_res=None,
    curvature=None,
) -> str:
    """Assemble the METHODS.md text (see the module docstring).

    *curvature* is the run's ``analysis.curvature.CurvatureResult`` (``None``
    when ``analysis.gb_curvature`` is off or the caller has no result): its
    ``estimator`` selects the curvature wording and its ``g5_repaired_samples``
    adds one sentence when positive.  Without a result the exact (flat)
    wording is written.
    """
    from grainsmith.tessellation.single import SingleCrystalTessellation
    from grainsmith.tessellation.warp import is_warp_geometry

    def cite(*keys: str) -> str:
        """Render one parenthesised author-year citation group, e.g.
        ``cite('fractal_gb', 'selfaffine_psd')`` ->
        ``"(Braun et al. 2018; Jacobs et al. 2017)"``. Stateless (no
        numbering/bookkeeping) so the output depends only on the keys
        passed at each call site, keeping the generator deterministic."""
        labels = (METHODS_BIBLIOGRAPHY[k].author_year for k in keys)
        return "(" + "; ".join(labels) + ")"

    ab = _Abbrevs()
    triclinic = config.box.cells is not None
    if triclinic:
        H = np.asarray(config.box.resolved_h, dtype=np.float64)
        L = np.diag(H)
    else:
        L = config.box.lengths
    periodic = config.box.periodic
    n = tess.n_grains
    single = isinstance(tess, SingleCrystalTessellation)
    vox_import = config.boundaries.geometry == "voxel_import"
    multiphase = phase_names is not None
    any_am = any(c.glass is not None for c in crystals)
    all_am = all(c.glass is not None for c in crystals)

    paras: list[str] = []
    paras.append("# Methods")
    paras.append(
        f"> Auto-generated by grainsmith {provenance.version} "
        f"({provenance.timestamp_iso}; seed {provenance.seed}, config "
        f"sha256 {provenance.config_sha12}). This text describes the "
        "algorithm chain of THIS run with its resolved parameters — edit "
        "freely; it is a starting point, not a finished methods section.")

    # --- box ---
    if triclinic:
        n1, n2, n3 = config.box.cells
        geom = (
            f"A restricted-triclinic simulation cell built as "
            f"{n1}×{n2}×{n3} integer multiples of the crystal's own "
            f"conventional cell (box vectors a=({H[0,0]:g}, 0, 0), "
            f"b=({H[0,1]:g}, {H[1,1]:g}, 0), "
            f"c=({H[0,2]:g}, {H[1,2]:g}, {H[2,2]:g}) Å; tilt factors "
            f"xy={H[0,1]:g}, xz={H[0,2]:g}, yz={H[1,2]:g} Å) — the box is "
            "EXACTLY periodic with the crystal lattice by construction "
            "(box.cells), so gate G14 measures zero commensurability "
            "misfit; the cell"
        )
        paras.append(
            f"{geom} contains {n} grain{'s' if n != 1 else ''} and was "
            f"generated with grainsmith {provenance.version}.")
    elif all(periodic):
        geom = "A fully periodic simulation cell"
    else:
        free = ", ".join("xyz"[k] for k in range(3) if not periodic[k])
        per = ", ".join("xyz"[k] for k in range(3) if periodic[k])
        if per:
            geom = (f"A simulation cell periodic along {per} and free along "
                    f"{free} ({config.box.vacuum:g} Å vacuum)")
        else:
            geom = (f"A non-periodic simulation cell (free along {free}; "
                    f"{config.box.vacuum:g} Å vacuum)")
    if not triclinic:
        paras.append(
            f"{geom} of {L[0]:g} × {L[1]:g} × {L[2]:g} Å³ "
        f"containing {n} grain{'s' if n != 1 else ''} was generated with "
        f"grainsmith {provenance.version}.")

    # --- crystal / phases ---
    if multiphase:
        assert config.phases is not None
        descs = []
        cif_intro = False                 # expand "CIF"/"ASE" at the first CIF phase only
        for p, (pc, c) in enumerate(zip(config.phases, crystals,
                                        strict=True)):
            pcif = pc.crystal.cif
            if pcif is None:
                src = ""
            elif not cif_intro:
                cif_intro = True
                src = (f", read directly from {_CIF_READ} {pcif.file} with the "
                       f"{_ASE} and spglib symprec = {pcif.symprec:g}")
            else:
                src = (f", read directly from the CIF {pcif.file} with spglib "
                       f"symprec = {pcif.symprec:g}")
            if c.glass is not None:
                frag = (f"{pc.name} — amorphous cell of {c.glass.n_atoms} atoms "
                        f"({_lattice_str(c.cellpar)}){src}, target volume fraction "
                        f"{pc.fraction:g}")
            else:
                frag = (f"{pc.name} — {c.dataset['international']} (space "
                        f"group No. {c.dataset['number']}; "
                        f"{_lattice_str(c.cellpar)}){src}, target volume fraction "
                        f"{pc.fraction:g}")
            if phase_achieved is not None:
                frag += f" (achieved {float(phase_achieved[p]):.4f})"
            descs.append(frag)
        any_special = any(pc.crystal.cif is not None or c.glass is not None
                          for pc, c in zip(config.phases, crystals, strict=True))
        if any_special:
            manual = [pc.name for pc, c in zip(config.phases, crystals, strict=True)
                      if pc.crystal.cif is None and c.glass is None]
            # "CIF" was expanded in the phase descriptions above iff some phase is read from one;
            # a run without a CIF file must not introduce the abbreviation here unexpanded
            given_as = ("CIF file or atom list" if any(pc.crystal.cif is not None for pc in config.phases)
                        else "atom list")
            lead = ("The phases given site by site (" + ", ".join(manual)
                    + ") were expanded from their Wyckoff sites, the others "
                    f"were read as given ({given_as}); every"
                    if manual else "Every")
            verify_txt = (f". {lead} crystalline phase was verified by an "
                          f"spglib symmetry round-trip {cite('spglib')} (gate G2)"
                          if not all(c.glass is not None for c in crystals) else
                          f". The spglib symmetry check {cite('spglib')} (gate G2) was "
                          "run on every cell")
        else:
            verify_txt = (". Each phase was expanded from its Wyckoff sites and "
                          f"verified by an spglib symmetry round-trip {cite('spglib')} "
                          "(gate G2)")
        paras.append(
            f"The cell contains {len(crystals)} phases: "
            + "; ".join(descs)
            + verify_txt
            + ". Grains were partitioned among the phases by a "
            "deterministic greedy (largest-grain-first) assignment of the "
            "measured cell volumes; the achieved volume fractions were "
            "re-measured by gate G15.")
        for pc, c in zip(config.phases, crystals, strict=True):
            if c.glass is not None:
                paras.append(_amorphous_phase_text(pc.name, c.glass, ab))
    else:
        c = crystals[0]
        cif_cfg = config.crystal.cif if config.crystal is not None else None
        if c.glass is not None:
            # a glass cell is a template, not a crystal: no Wyckoff expansion
            # or crystal symmetry is claimed for it (_amorphous_phase_text)
            src = (f"read directly from {_CIF_READ} {cif_cfg.file}, parsed with the {_ASE}"
                   if cif_cfg is not None else "taken from the configuration")
            crystal_para = (
                f"The amorphous cell ({c.glass.n_atoms} atoms; "
                f"{_lattice_str(c.cellpar)}) was {src}; its spglib symmetry "
                f"check {cite('spglib')}"
                + (f" at symprec = {cif_cfg.symprec:g}" if cif_cfg is not None else "")
                + f" (gate G2) detected space group No. {c.dataset['number']} "
                f"({c.dataset['international']}); no crystal symmetry is applied "
                "to a glass (see below).")
        else:
            crystal_para = (
                f"The {c.dataset['international']} structure (space group "
                f"No. {c.dataset['number']}; {_lattice_str(c.cellpar)}) was ")
            if cif_cfg is not None:
                crystal_para += (
                    f"read directly from {_CIF_READ} {cif_cfg.file}, parsed with the "
                    f"{_ASE}, with its space group detected by spglib at "
                    f"symprec = {cif_cfg.symprec:g} {cite('spglib')} (gate G2); "
                    "the symmetry-inequivalent Wyckoff sites were expanded "
                    "and re-verified against the same detected group.")
            else:
                crystal_para += (
                    "expanded from its Wyckoff sites and verified by an "
                    f"spglib symmetry round-trip {cite('spglib')} (gate G2).")
        paras.append(crystal_para)
        if c.glass is not None:
            paras.append(_amorphous_phase_text("'crystal'", c.glass, ab))

    comm = twin_res is not None and twin_res.report.get("mode") == "commensurate"

    # --- seeding ---
    if not single and not vox_import and not comm:
        seed_txt = ("Grain centres were placed by random sequential "
                    f"addition (RSA) with a minimum centre separation of "
                    f"{msd:.4g} Å")
        if config.grains.lloyd_iterations > 0:
            seed_txt += (f", followed by {config.grains.lloyd_iterations} "
                         "iterations of Lloyd centroidal relaxation")
        paras.append(seed_txt + ".")

    # --- tessellation ---
    if comm:
        paras.append(_commensurate_geometry_text(config, twin_res, ab))
    elif single and any_am:
        paras.append(
            "The box constitutes a single amorphous grain (one window of the "
            "glass cell spanning the whole cell; no tessellation); its periodic "
            "box faces are self-boundaries resolved by the overlap-removal "
            "stage like any grain boundary.")
    elif single:
        g14 = _gate(gates, "G14")
        eps = f"{float(g14.measured):.3g}" if g14 is not None else "n/a"
        commensurate = (g14 is not None
                        and float(g14.measured) <= COMMENSURATE_TOL)
        if commensurate:
            defect_txt = (
                "the lattice is commensurate with the box to within the "
                f"{COMMENSURATE_TOL:g} (dimensionless strain) tolerance, "
                "so the periodic box faces introduce no self-boundary "
                "defect")
        else:
            defect_txt = (
                "the lattice is INCOMMENSURATE with the box beyond the "
                f"{COMMENSURATE_TOL:g} (dimensionless strain) tolerance, "
                "so the periodic box faces are self-boundary defects, "
                "resolved by the overlap-removal stage like any grain "
                "boundary")
        paras.append(
            "The box constitutes a single crystal (one grain spanning the "
            "whole cell; no tessellation). The maximum per-axis "
            "box/lattice commensurability misfit of the rotated lattice "
            f"is ε = {eps} (gate G14); {defect_txt}.")
    elif vox_import:
        vi = config.boundaries.voxel_import
        assert vi is not None
        shape = "×".join(str(s) for s in tess.voxel_grid.shape)
        paras.append(
            f"The grain geometry was imported from an external voxel "
            f"label field ({vi.file}; {shape} voxels, {n} grains) and "
            "atomized directly — per-axis fundamental windows around the "
            "minimum-image grain centroids preserve the exact one-cover "
            "tiling of the periodic cell.")
    else:
        # geometry 'curved' always carries its block here: resolve_config fills the
        # CurvedBoundaryConfig defaults at G1 when the YAML has none (Rule 6/7 area)
        curved_cfg = (config.boundaries.curved
                      if config.boundaries.geometry == "curved" else None)
        warp_base = (curved_cfg.base
                     if curved_cfg is not None and curved_cfg.method == "warp"
                     else None)
        if sdot_res is not None:
            sd = config.grains.size_distribution
            assert sd is not None
            tess_txt = (
                "Grain shapes follow a Laguerre (power) tessellation "
                f"{cite('laguerre_volumes', 'sdot_periodic')} whose "
                "weights were fitted by damped-Newton semi-discrete "
                f"optimal transport {cite('sdot_newton')} "
                f"({sdot_res.iterations} iterations) so the cell volumes "
                f"match {sd.type} targets to a maximum relative error of "
                f"{sdot_res.max_rel_error:.2e} (gate G11)")
            if sd.centroidal_iterations > 0:
                tess_txt += (
                    f", alternated with {sd.centroidal_iterations} "
                    "centroidal (seed-to-centroid) outer iterations "
                    f"{cite('centroidal_laguerre')}")
        elif warp_base == "additive_weights":
            assert curved_cfg is not None
            tess_txt = (
                "Grain shapes follow an additive-weight (Johnson–Mehl) "
                f"diagram of the seed points (weight spread σ_w = "
                f"{curved_cfg.weight_sigma:g} Å), used here as the "
                "pre-warp base tessellation")
        elif warp_base == "anisotropic":
            assert curved_cfg is not None
            lo, hi = curved_cfg.aspect_ratio_range
            tess_txt = (
                "Grain shapes follow a per-grain ellipsoidal-metric "
                f"(anisotropic) diagram of the seed points (aspect ratios "
                f"in [{lo:g}, {hi:g}]), used here as the pre-warp base "
                "tessellation")
        else:
            tess_txt = (
                "Grain shapes follow the periodic Voronoi tessellation of "
                "the seed points (Qhull), the standard space-filling "
                "model of equiaxed polycrystals as used by "
                f"state-of-practice generators {cite('neper')}")
        if config.boundaries.geometry == "curved":
            curved = curved_cfg
            assert curved is not None
            if curved.method == "warp":
                # warp accepts spectrum: gaussian only (a coordinate
                # diffeomorphism cannot produce a genuinely self-affine
                # boundary regardless of Hurst exponent, so self_affine
                # is not a valid warp spectrum — docs/physics.md §5b);
                # this paragraph does not branch on curved.spectrum.
                grad = (f"{tess.grad_max:.3f}"
                        if is_warp_geometry(tess) else "n/a")
                # u has three INDEPENDENT scalar GRF components
                # (tessellation.warp.synthesize_grf) and no solenoidal
                # projection: it is not divergence-free, so cell volumes are
                # not conserved (G24 re-measures them against size targets).
                rms_amp = ("root-mean-square (RMS) amplitude" if ab.first("RMS")
                           else "RMS amplitude")
                vol_txt = (" and the deviation of the final grain volumes from "
                           "the size-distribution targets is re-measured by "
                           "gate G24" if sdot_res is not None else "")
                tess_txt += (
                    ". Boundaries were curved by a domain warp u(x) whose "
                    "three components are independent periodic Gaussian random "
                    f"fields ({rms_amp} {curved.amplitude:g} Å per "
                    f"component, correlation length ℓ = {curved.correlation_length:g} Å; "
                    "no solenoidal projection is applied, so the warp is "
                    f"not volume-preserving{vol_txt}; bijectivity guard "
                    f"max‖∇u‖ = {grad} < {WARP_GRAD_MAX:g}, gate G6)")
                free_ax = [k for k in range(3) if not periodic[k]]
                if free_ax:
                    names = ", ".join("xyz"[k] for k in free_ax)
                    axes_word = "axes" if len(free_ax) > 1 else "axis"
                    tess_txt += (
                        f". On the free {axes_word} {names} the wall-normal "
                        "component of u is tapered to "
                        "zero at the free walls over D = max(ℓ, 2·max‖u‖), so "
                        "the free surfaces are not moved")
            elif curved.method == "additive_weights":
                tess_txt += (
                    ", generalized to an additive-weight (Johnson–Mehl) "
                    f"diagram with weight spread σ_w = "
                    f"{curved.weight_sigma:g} Å")
            elif curved.method == "perturbed_distance":
                # amplitude_convention: curved.amplitude means a DIFFERENT
                # physical quantity depending on convention -- total-band
                # RMS (the legacy default) vs. RMS at one named reference
                # wavelength -- so the
                # generated text must say which, not label both
                # identically as "RMS amplitude" (a silently-wrong
                # methods paragraph is worse than a verbose one).
                convention = getattr(curved, "amplitude_convention", "total_rms")
                if convention == "reference_wavelength":
                    ref_wl = tess.reference_wavelength
                    amp_txt = (
                        f"RMS amplitude {curved.amplitude:g} Å at the "
                        f"{ref_wl:g} Å reference wavelength (equivalent "
                        f"whole-band RMS amplitude "
                        f"{tess.amplitude_total_rms:g} Å, κ = "
                        f"{tess.kappa:.4g})"
                    )
                else:
                    amp_txt = f"RMS amplitude {curved.amplitude:g} Å"
                if ab.first("RMS"):
                    amp_txt = f"amplitude A as a root-mean-square (RMS) value: {amp_txt}"
                if curved.spectrum == "gaussian":
                    amp_txt += ("; single-scale Gaussian spectrum with "
                                f"correlation length ℓ = {curved.correlation_length:g} Å, "
                                "exp(−k²ℓ²/4)")
                tess_txt += (
                    ", replaced by a perturbed-distance level-set "
                    "assignment argmin_i[d(x,s_i) − A·η_i(x)] with an "
                    f"independent per-grain scalar field ({amp_txt})")
                if curved.spectrum == "self_affine":
                    md_txt = "molecular dynamics (MD)" if ab.first("MD") else "MD"
                    g13 = _gate(gates, "G13")
                    h_est = (f"{float(g13.measured):.3f}"
                             if g13 is not None else "n/a")
                    g20 = _gate(gates, "G20")
                    db_est = (f"{float(g20.measured):.3f}"
                             if g20 is not None
                             and np.isfinite(g20.measured) else "n/a")
                    tess_txt += (
                        ". The per-grain fields follow the band-limited "
                        "self-affine power law √Φ(k) ∝ k^(−(3+2H)/2) with "
                        f"Hurst exponent H = {curved.hurst:g} for "
                        f"wavelengths {curved.l_min:g}–{curved.l_max:g} Å "
                        f"{cite('fractal_gb', 'selfaffine_psd', 'fractal_substrates')}"
                        f" (Hurst back-estimated from the synthesized "
                        f"fields is Ĥ = {h_est}, gate G13); unlike a "
                        "domain warp (a bijective coordinate map, which "
                        "cannot alter the flat-Voronoi surface's fractal "
                        "dimension), this level-set rule can produce a "
                        "genuinely self-affine boundary. Following the "
                        "box-counting protocol "
                        f"{cite('braun2020fractal')}, the box-counting "
                        "roughness index "
                        "estimated from 2D cross-sections over the "
                        f"synthesis band is D_b = {db_est} (flat-Voronoi "
                        "limit D_b = 1.000, gate G20); at the grain sizes and "
                        f"synthesis-band widths typical of {md_txt} simulations this is "
                        "evidence of local cross-section roughness, not "
                        "a converged, large-effect-size fractal-dimension "
                        "measurement (docs/physics.md §5b)")
                reassigned = tess.reassigned_fraction
                tess_txt += (
                    f"; periodic connectivity was repaired by "
                    f"reassigning {reassigned:.3%} of voxels to their "
                    "most-contacted neighbor (gate G19)")
            else:
                lo, hi = curved.aspect_ratio_range
                tess_txt += (
                    ", generalized to a per-grain ellipsoidal-metric "
                    "(anisotropic) diagram with aspect ratios in "
                    f"[{lo:g}, {hi:g}]")
        paras.append(tess_txt + ".")

    # --- orientation ---
    o = config.orientation
    if comm:
        ori_txt = ("Grain orientations were derived from the geometry (no sampling, no random "
                   "stream): " + _commensurate_orientation_text(twin_res))
    elif o.scheme == "random_uniform":
        ori_txt = ("Grain orientations were drawn Haar-uniformly from "
                   "SO(3)")
    elif o.scheme == "fiber":
        assert o.fiber is not None
        axis = " ".join(f"{v:g}" for v in o.fiber.crystal_axis)
        ori_txt = (
            f"Grain orientations were sampled around a ⟨{axis}⟩ ∥ "
            f"{o.fiber.sample_direction} fiber with {o.fiber.spread_deg:g}° "
            "Gaussian angular spread")
    elif o.scheme == "odf_components":
        assert o.components is not None
        n_euler = sum(1 for c in o.components if c.euler_bunge_deg is not None)
        n_fiber = sum(1 for c in o.components if c.fiber is not None)
        n_random = sum(1 for c in o.components if c.random)
        mix_parts = []
        if n_euler:
            mix_parts.append(
                f"{n_euler} Euler-angle centre{'s' if n_euler != 1 else ''} "
                "(isotropic spread under the exact Haar sin²(θ/2) "
                "correction where configured)")
        if n_fiber:
            mix_parts.append(
                f"{n_fiber} fiber component{'s' if n_fiber != 1 else ''}")
        if n_random:
            mix_parts.append(
                f"{n_random} Haar-uniform random component"
                f"{'s' if n_random != 1 else ''}")
        if o.component_weight_basis == "volume":
            basis_txt = ("weight = target volume fraction of material; grains "
                         "were assigned to components by a deterministic "
                         "volume-balanced partition, largest grain first, "
                         "component_weight_basis 'volume'")
        else:
            basis_txt = ("weight = grain-count fraction; independent categorical "
                         "draw ∝ weight per grain, component_weight_basis 'count', "
                         "so the realised volume fractions differ from the "
                         "weights by the grain-size distribution")
        ori_txt = (
            f"Grain orientations were sampled from {len(o.components)} "
            f"weighted texture components ({basis_txt}): "
            + "; ".join(mix_parts))
    elif o.scheme == "imported":
        ori_txt = ("Grain orientations were read from the imported "
                   "field's per-grain average Euler angles")
    else:  # fixed / from_list
        ori_txt = ("Grain orientations were prescribed explicitly "
                   f"(scheme '{o.scheme}')")
    if mdf_res is not None:
        assert o.mdf_target is not None
        drift_clause = (
            "annealing ran with a hard cap of "
            f"{o.mdf_target.odf_drift_max:g} on that drift"
            if o.mdf_target.odf_drift_max is not None else
            "the drift was measured (uncapped) during annealing"
        )
        mt = o.mdf_target
        t_final = (mdf_res.t_final if mdf_res.t_final is not None
                   else mt.t_end)
        if mt.cooling == "auto":
            sched_txt = ("geometric cooling T_k = T_0·(T_end/T_0)^(k/(n−1)) "
                         "spanning the whole move budget (cooling: auto)")
        else:
            sched_txt = (f"geometric cooling T_k = T_0·r^k with the fixed ratio "
                         f"r = {mt.cooling:g} (cooling: {mt.cooling:g})")
        t_end_txt = f", T_end = {t_final:g}" if t_final is not None else ""
        ori_txt += (
            ". The grain-to-orientation assignment was annealed "
            f"({mdf_res.n_steps} swap moves; Metropolis acceptance, "
            f"T_0 = {mt.t0:g}{t_end_txt} in χ² units, {sched_txt}) toward a "
            f"{o.mdf_target.type} target for the boundary-area-weighted "
            "disorientation-ANGLE distribution — a one-dimensional "
            "marginal of the full misorientation distribution; no "
            f"misorientation-axis condition enters the objective (true {ab.csl_noun()} "
            "character, including the ⟨111⟩ axis condition, is reported "
            "independently, gate G23). The anneal only permutes which "
            "grain receives which orientation from the fixed sampled set: "
            "the number-weighted orientation distribution is invariant "
            "under such permutations, while the volume-weighted "
            "orientation distribution function (ODF) is not in general — "
            + drift_clause + ", and the final drift is re-measured on the "
            "final structure (gate G22). The boundary network is reported "
            "against the deterministic Haar-random disorientation-angle "
            "reference of the crystal point group (the Mackenzie law in "
            f"the cubic case) {cite('mackenzie')} (gate G12)")
    if all_am:
        ori_txt = ("No crystal orientation was assigned: every grain is a "
                   f"randomly {_glass_window_phrase(crystals)} window of the "
                   "amorphous cell, so orientation, misorientation and the "
                   f"{ab.csl_noun()} are undefined")
    elif any_am:
        ori_txt += (" for the grains of the crystalline phase(s); the "
                    "amorphous grains carry no orientation")
    paras.append(ori_txt + ".")

    # --- fill + overlap ---
    if all_am:
        fill_txt = (
            "Each grain was filled by direct enumeration of the periodic "
            "images of the glass cell — a window randomly "
            f"{_glass_window_phrase(crystals)} — inside its compact home "
            "cell; home cells tile the periodic cell exactly once, so every "
            "image atom is generated exactly once, with no "
            "wrap-and-deduplicate step.")
    elif any_am:
        fill_txt = (
            "Each crystalline grain was filled by direct lattice enumeration "
            "of its compact home cell and each amorphous grain by the same "
            "enumeration over the periodic images of its glass cell — a "
            f"window randomly {_glass_window_phrase(crystals)}; home cells tile the "
            "periodic cell exactly once, so any — also incommensurate — "
            "lattice orientation yields each lattice point exactly once, "
            "with no wrap-and-deduplicate step.")
    else:
        fill_txt = (
            "Each grain was filled by direct lattice enumeration of its "
            "compact home cell; home cells tile the periodic cell exactly "
            "once, so any — also incommensurate — lattice orientation yields "
            "each lattice point exactly once, with no wrap-and-deduplicate "
            "step.")
    if cutoff is not None:
        ov = config.boundaries.overlap_removal
        fill_txt += (
            f" Inter-grain atom pairs closer than {cutoff:.4g} Å "
            f"(cutoff '{ov.cutoff}', default factor "
            f"{OVERLAP_DEFAULT_FACTOR:g}·d_nn) were resolved by the "
            f"'{ov.policy}' policy, deleting {n_deleted} atoms; the final "
            "minimum inter-grain distance was re-verified (gate G7).")
        if any_am:
            fill_txt += (
                " For the amorphous phase(s) d_nn in the cutoff expression is "
                "replaced by d_ref (see above); with several phases the "
                "smallest length scale is used, "
                f"{min(c.d_ref for c in crystals):.4g} Å here.")
    else:
        fill_txt += " Overlap removal was disabled."
    paras.append(fill_txt)

    # --- coherent twins ---
    if comm:
        paras.append(_commensurate_twins_text(config, twin_res, tess))
    elif twin_res is not None:
        tw = config.twins
        r = twin_res.report
        a_cu = r["a_A"]
        t3 = r["f3_target"]
        tgt = ("the largest coherent fraction the constraints allow ('capacity')"
               if isinstance(t3, str) else f"a target coherent fraction of {t3:g}")
        eng = ("exact convex-polytope bookkeeping" if r["engine"] == "polytope" else
               "sample-based bookkeeping with the envelope area calibrated by the "
               f"Crofton estimator (S_V = 2 P_L, {r['crofton_n_lines']} seeded isotropic "
               f"lines, step {r['crofton_step_A']:g} Å; calibration factor "
               f"{r['crofton_kappa']:.3f})")
        fcc1 = ab.fcc()
        sep_text = ("there were no lamella mirror-layer separations"
                    if _no_lamella_separations(r)
                    else f"the minimum mirror-layer separation was {r['min_mirror_separation']}")
        paras.append(
            f"Every grain of the tessellation was treated as a twin-related domain "
            f"(TRD) with its own {fcc1} lattice (a = {a_cu:g} Å, d111 = {r['d111_A']:.4f} Å). "
            f"Inside each TRD, coherent Σ3 lamellae were created by a multi-generation "
            f"binary space partition by {{111}} planes of the lattice of the piece being cut "
            f"(maximum generation {tw.max_generation}; mode '{tw.mode}': "
            + ("each operation places two parallel planes, X | T | X′, cutting "
               "out a twin lamella T" if tw.mode == "lamella" else
               "each operation places one plane, X | T")
            + "): a plane at a "
            f"half-integer layer index (m + 1/2)·d111 cuts the piece, and the far side "
            f"receives the mirror image of the lattice through the atomic layer next to the "
            f"plane (a 180° rotation about the plane normal, exact for the "
            f"centrosymmetric {ab.fcc()} lattice, with the lattice origin shifted by "
            f"2·(m + u)·d111·n), so every cut plane is a perfect coherent twin. Variant "
            f"({{111}} plane), layer indices and mirror parities were drawn from a "
            f"dedicated random stream ('twins'; p_multi = {tw.p_multi:g}"
            + (f", log-normal lamella thickness with median {tw.thickness.median_layers:g} "
               f"layers and σ = {tw.thickness.sigma:g}" if tw.thickness is not None else "")
            + f"); splits were accepted only if the coherent {{111}} Σ3 area fraction "
            f"moved strictly closer to {tgt} (tolerance {tw.tolerance:g}), using "
            f"{eng}. Every candidate had to pass the following gates: no same-"
            f"orientation contact with a new misfit (identity gate '{tw.identity_gate}'), a "
            f"full three-dimensional lattice-registry test of each coherent contact "
            f"(in-plane and normal offsets), at least {tw.m_min} cut-plane layers per "
            f"piece and a mirror-layer separation of at least {tw.s_min} for every "
            f"lamella (s = 1 and s = 2 are intrinsic and extrinsic stacking faults), and a "
            f"minimum piece volume of {tw.min_piece_volume_A3:g} Å³"
            + (", and the local chord (wedge) rule" if tw.wedge_rule.enabled else "")
            + f". The run produced {r['n_pieces']} pieces from {r['n_trd']} TRDs with a "
            f"coherent Σ3 area fraction of {r['f3_coherent']:.4f} (strict Σ9 "
            f"{r['strict_f9']:.4f}); {r['n_registry_failures']} of {r['n_coherent_contacts']} "
            f"coherent contacts failed the re-measured registry test, {sep_text}, and the self-join "
            f"diagnostic of the untwinned tessellation was '{r['selfjoin_level']}'. "
            f"Gates G27–G32 report these quantities; the same seed reproduces the model "
            f"bit-for-bit." + _twin_ids_text() + _crystal_domains_text(tess))

    # --- doping ---
    if config.doping is not None:
        n_dop = len(config.doping.dopants)
        names = ", ".join(d.element for d in config.doping.dopants)
        paras.append(
            f"After overlap removal, {n_dop} dopant species ({names}) "
            "were inserted deterministically from a dedicated per-grain "
            "random stream family: substitutional dopants replace host "
            "atoms in place and interstitial dopants occupy "
            "crystallographic interstices of each grain's own lattice "
            "and orientation, with candidate sites rejected inside the "
            "per-dopant minimum-distance cutoff.  "
            f"{'Grain-boundary (GB)' if ab.first('GB') else 'GB'} segregation uses a "
            "two-level shell/bulk Bernoulli model (target enrichment "
            "E = c_shell/c_bulk); target concentrations are atom "
            "fractions of the final structure "
            "(n_dopant / n_total_after_doping) and per-grain placement "
            "is tabulated in doping.csv.  Gate G17 (warn) compares "
            "achieved dopant fractions and enrichment to their targets; "
            "gate G18 (hard) re-verifies the minimum-distance "
            "constraint on the final structure.")

    # --- analysis ---
    ana: list[str] = []
    if config.analysis.csl:
        csl_adj = "coincidence-site-lattice (CSL)" if ab.first("CSL") else "CSL"
        ana.append(
            "Boundaries were classified against the cubic "
            f"{csl_adj} table under the Brandon criterion "
            f"Δθ ≤ 15°·Σ^(−1/2) {cite('brandon', 'csl_table')}.")
    if config.analysis.gb_character:
        ana.append(
            "Each boundary was classified as twist "
            f"(ψ < {CHAR_TWIST_DEG:g}°), tilt (ψ > {CHAR_TILT_DEG:g}°), "
            "or mixed, where ψ is the angle between the physical "
            "misorientation axis and the mean boundary normal"
            + (" (cross-phase pairs are labeled 'interphase' instead)"
               if multiphase else "")
            + ", with boundary-plane Miller indices reported in both "
            "grains' crystal frames (boundaries.csv)"
            + ("; boundaries between two amorphous grains are labeled "
               "'amorphous' and have no misorientation, tilt/twist angle or "
               "plane indices (undefined without a crystal frame), "
               "crystalline-amorphous boundaries are 'interphase'"
               if any_am else "")
            + ".")
    if all_am:
        ana.append(
            "No misorientation-angle distribution is reported: the "
            "misorientation of two glass grains is undefined.")
    elif not multiphase:
        ana.append(
            "The boundary misorientation-angle distribution is reported "
            "against a deterministic Haar-random disorientation-angle "
            "reference of the crystal point group (the Mackenzie law in "
            f"the cubic case) {cite('mackenzie')} (mdf.csv).")
    else:
        ana.append(
            "Misorientation-angle distributions are reported per phase "
            "against each phase's deterministic Haar-random "
            "disorientation-angle reference (the Mackenzie law for cubic "
            f"phases) {cite('mackenzie')} (mdf_<phase>.csv); "
            "interphase boundaries carry per-frame habit-plane Miller "
            "indices instead of a misorientation"
            + ("; no distribution is reported for an amorphous phase"
               if any_am else "") + ".")
    if config.analysis.statistics:
        ana.append(
            "Grain-size statistics (equivalent-sphere diameters with a "
            "log-normal fit), Wadell sphericity, grain-boundary area per "
            "volume S_V, triple-junction line length per volume L_V, and "
            "boundary-character area fractions (low-angle grain boundaries, "
            f"LAGB < {LAGB_MAX_DEG:g}°) "
            "are tabulated in statistics.csv; the complete "
            "machine-readable record of the run is microstructure.json.")
    if config.analysis.gb_curvature:
        g16 = _gate(gates, "G16")
        drop = (f"{float(g16.measured):.3%}" if g16 is not None
                else "n/a")
        g21 = _gate(gates, "G21")
        gb_resid = (f"{float(g21.measured):.3g}" if g21 is not None
                    else "n/a")
        estimator = curvature.estimator if curvature is not None else "exact"
        exact = estimator == "exact"
        # the h <= l_min/8 resolution rule belongs to the self_affine spectrum only
        self_affine = (config.boundaries.geometry == "curved"
                       and config.boundaries.curved is not None
                       and config.boundaries.curved.spectrum == "self_affine")
        sign_txt = (
            "Sign: H > 0 means grain_i is locally convex; a per-grain "
            "histogram selects rows with grain_i == g or grain_j == g "
            "and negates H where g == grain_j.  ")
        if exact:
            # exact polygons: no stencil, no voxel grid, no curvature formula
            head_txt = (
                "The grain boundaries are the planar faces of the exact "
                "cell polygons, so the local grain-boundary mean and "
                "Gaussian curvatures (H, K) are written as one sample per "
                "face polygon (its centroid, weighted by the face area) "
                "with H = K = 0 exactly; area-weighted per-boundary "
                "statistics are appended to boundaries.csv and the local "
                "samples written to gb_curvature.csv.  ")
            res_txt = ""
            drop_txt = (f"Degenerate samples are reported by gate G16 "
                        f"(dropped fraction {drop}).  ")
            sampled_txt = (
                "Because only one sample per face polygon is taken "
                "(edges/vertices, where the boundary network is not "
                "twice-differentiable, are excluded), the per-grain "
                "closed-surface Gauss-Bonnet identity ∮_S K dA = 4π·(1−g) "
                "does not apply to the retained samples: ")
            g21_txt = (
                "gate G21 reports the worst-grain face-interior integral "
                f"|Σ K·dA| = {gb_resid} and warns above one topological "
                "unit (4π).  It diagnoses the curvature estimate, not the "
                "generated geometry (already certified independently by "
                "gates G3/G4/G7).")
        else:
            if estimator == "frozen_pair_c2":
                curv_method = (
                    "by central differences of the smooth level set formed, "
                    "at each sample point, by the distance functions of the "
                    "two seeds (periodic images) that bound the boundary "
                    f"there {cite('goldman2005')}; grid-sampled warp and "
                    "perturbation fields are reconstructed as C² cubic "
                    f"B-splines for this evaluation only {cite('unser1999')}, "
                    "while the structure itself is generated from the "
                    "trilinear fields")
                curv_sep = ".  Area-weighted"
            else:
                curv_method = (
                    "by central differences of the implicit level set of "
                    f"the margin difference {cite('goldman2005')}")
                if estimator == "margin":
                    curv_method += (
                        "; this fallback keeps C⁰ ridges of the margin "
                        "difference where the nearest competing seed "
                        "changes")
                curv_sep = "; area-weighted"
            head_txt = (
                "Local grain-boundary mean and Gaussian curvatures (H, K) "
                f"were evaluated at the boundary sample points {curv_method}"
                f"{curv_sep} per-boundary statistics are appended to "
                "boundaries.csv and the local samples written to "
                "gb_curvature.csv.  ")
            res_txt = ("Curvature magnitudes beyond 1/(2h) of the "
                       "analysis-grid voxel spacing h are not resolvable; "
                       "degenerate")
            drop_txt = (f" samples are reported by gate G16 (dropped "
                        f"fraction {drop}).  ")
            sampled_txt = (
                "Because the estimator samples curvature only at "
                "face-interior points (edges/vertices, where the boundary "
                "network is not twice-differentiable, are excluded), the "
                "per-grain closed-surface Gauss-Bonnet identity "
                "∮_S K dA = 4π·(1−g) does not apply to the retained "
                "samples: ")
            res_note = (" (for self-affine boundaries the voxel spacing "
                        "should satisfy h ≤ l_min/8)"
                        if self_affine else "")
            g21_txt = (
                "gate G21 reports the worst-grain face-interior integral "
                f"|Σ K·dA| = {gb_resid} and warns above one topological "
                "unit (4π).  On a resolved analysis grid a larger value "
                "reflects strongly curved or rough boundaries; on an "
                f"under-resolved grid it also carries discretisation "
                f"error{res_note}.  It diagnoses the curvature estimate, "
                "not the generated geometry (already certified "
                "independently by gates G3/G4/G7).")
        g5_n = (int(curvature.g5_repaired_samples)
                if curvature is not None else 0)
        g5_txt = (
            "The number of retained samples in voxels reassigned by the "
            f"connectivity repair (gate G5) is {g5_n}; they are evaluated "
            "with the same level set.  " if g5_n > 0 else "")
        ana.append(
            head_txt + g5_txt + sign_txt + res_txt + drop_txt + sampled_txt
            + "for a surface patch "
            "∫_face K dA = 2π·χ(face) − ∮ k_g ds − Σ turning angles, a "
            "property of the boundary network's geometry that is nonzero "
            "in general; " + g21_txt)
    paras.append(" ".join(ana))

    # --- reproducibility ---
    paras.append(
        f"All stochastic stages draw from a single master seed "
        f"({provenance.seed}) through named child streams (one numpy PCG64 "
        "generator per stage, spawned from a single SeedSequence of the "
        "master seed; a stage that does not run draws nothing), independent of "
        "the number of worker processes. Re-running this configuration on "
        "the same machine (Basic Linear Algebra Subprograms (BLAS) vendor, "
        "CPU family) with the pinned "
        "library set (constraints-repro.txt) reproduces the scientific data "
        "byte-for-byte for any supported number of worker processes; the "
        "execution records (worker-count metadata, timing and memory "
        "measurements, run.log) and the provenance timestamps lie outside "
        "that guarantee (SOURCE_DATE_EPOCH fixes the timestamps), and the "
        "MANIFEST.txt digests reflect the actual file contents. A "
        "different BLAS build or CPU "
        "keeps the same grains, atom count, species and gate values but "
        "perturbs a minority of coordinates by ~1 ulp, so the digests "
        "differ without any physical change; different numpy/scipy/"
        "spglib versions carry no reproducibility guarantee at all. "
        "`grainsmith verify <outdir>` re-derives both digests from the "
        "shipped files for independent checking.")

    return "\n\n".join(paras) + "\n"


def write_methods_md(path: Path, **kwargs) -> Path:
    """Write METHODS.md (UTF-8, ``\\n`` line ends, byte-identical across
    re-runs of the same config)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_writer(path) as fh:
        fh.write(build_methods_md(**kwargs))
    return path
