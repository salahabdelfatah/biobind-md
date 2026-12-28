# `biobind-md`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/salahabdelfatah/biobind-md/actions/workflows/ci.yml/badge.svg)](https://github.com/salahabdelfatah/biobind-md/actions/workflows/ci.yml)

Reproducible, cloud-agnostic **GPU GROMACS**, **PBC conformational stability**, **2D PCA free-energy landscape (FEL)**, **ProLIF interaction fingerprinting**, and **statistically rigorous MM/GBSA & Poisson–Boltzmann (PB) validation** toolkit powered by **one shared Python core** and **three dedicated modality notebooks** covering **Protein–Peptide**, **Protein–Protein (PPI)**, and **Protein–Small-Molecule Chemistry**.

---

## Supported Modalities & Public Ground-Truth Benchmarks

| Biomolecular Modality | Dedicated End-to-End Notebook | Public Validation Benchmark | Key Physics & Validation Features |
|---|---|---|---|
| **Protein–Peptide** | [`workflow_protein_peptide_1YCR.ipynb`](notebooks/workflow_protein_peptide_1YCR.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-md/blob/main/notebooks/workflow_protein_peptide_1YCR.ipynb) | **`PDB 1YCR`** (MDM2–p53, `CHARMM36m`) · [`benchmark_1ycr_mdm2_p53.yaml`](configs/benchmark_1ycr_mdm2_p53.yaml) | Backbone/pose RMSD, DSSP secondary-structure heatmap, $Q$, FEL + global-min PDB, **`Phe19`, `Trp23`, `Leu26`** |
| **Protein–Protein (PPI)** | [`workflow_protein_protein_1BRS.ipynb`](notebooks/workflow_protein_protein_1BRS.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-md/blob/main/notebooks/workflow_protein_protein_1BRS.ipynb) | **`PDB 1BRS`** (Barnase–Barstar, `CHARMM36m`) · [`benchmark_1brs_barnase_barstar.yaml`](configs/benchmark_1brs_barnase_barstar.yaml) | Multi-chain PPI groups, BSA, DSSP, DCCM allostery, GROMOS clustering, **`Arg59`/`Arg87`/`His102`/`Asp35`/`Asp39`** |
| **Protein–Small Molecule** | [`workflow_protein_small_molecule_3PTB.ipynb`](notebooks/workflow_protein_small_molecule_3PTB.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-md/blob/main/notebooks/workflow_protein_small_molecule_3PTB.ipynb) | **`PDB 3PTB`** (Trypsin + $\mathrm{Ca}^{2+}$ + Benzamidine, `AMBER99SB-ILDN` + `GAFF2`) · [`benchmark_3ptb_trypsin_benzamidine.yaml`](configs/benchmark_3ptb_trypsin_benzamidine.yaml) | `acpype`/AM1-BCC parameterization, `.gro`/`.top` merging, two-group coupling, DCCM, heavy-atom pose RMSD/RMSF, **`Asp189`** salt bridge |

---

## Architecture Overview

```mermaid
flowchart LR
    A[PDB / mmCIF + YAML Config] --> B[prep.py: Chain Cleaning, Trim & Cα QC]
    B --> C[runner.py: Terminus-Safe pdb2gmx + GPU GROMACS + Auto-Resume]
    C --> D[stability.py: PBC, DSSP, DCCM, GROMOS Cluster, Q & FEL-Min PDB]
    C --> E[energetics.py: gmx_MMPBSA GB/PB + IE + ProLIF + Block Bootstrap]
    D --> F[plotting.py: 600-DPI Colorblind-Safe Figures + CSV Summary]
    E --> F
```

---

## Key Engineering Highlights

* **Three Modalities, One Shared Core:** Supports **Protein–Peptide**, **Protein–Protein (PPI)** (single or multi-chain partners), and **Protein–Small-Molecule Chemistry** (`GAFF2`/`AM1-BCC` via `acpype` or prebuilt `CGenFF` topologies, `[ atomtypes ]` splitting, `.gro`/`.top` merging, complement two-group `Protein_LIG Non_Complex` coupling, heavy-atom RMSD/RMSF).
* **Terminus-Safe `pdb2gmx` Prompt Parser:** Programmatically parses interactive GROMACS `-ter` menus (`NH3+` / `COO-`) so differing N-terminal options (e.g., `MET` vs standard residues) never misassign neutral termini on subsequent chains.
* **Cloud-Agnostic Checkpoint Resume:** Automatically detects **Google Colab**, **Kaggle** (`11.5 h` `-maxh` chunking), or **Local HPC**, verifying `.tpr`/`.cpt` step integrity via `gmx dump` before extending or resuming production MD.
* **Structural Biophysics & Conformational Landscape Suite:**
  * **DSSP Secondary Structure Evolution (`gmx dssp`):** Residue-by-time class heatmap and % $\alpha$-Helix / $\beta$-Sheet evolution for peptide and protein partners.
  * **Dynamic Cross-Correlation Matrix (DCCM):** Pure-NumPy Kabsch-aligned Cα displacement covariance ($C_{ij} \in [-1, 1]$) with diverging heatmap visualization.
  * **FEL Global-Minimum PDB Export & GROMOS Clustering:** Locates the deepest 2D PCA free-energy basin, dumps its 3D coordinate structure (`_fel_global_min.pdb`), and runs `gmx cluster` medoid extraction.
* **Statistical & Solvation Rigor:**
  * Temporal **weighted block-bootstrap 95% confidence intervals** (no naive i.i.d. SEMs).
  * **Interaction Entropy (`-TΔS_IE`)** enabled alongside enthalpy decomposition in `gmx_MMPBSA`.
  * First-positive-run **integrated autocorrelation time ($\tau$)**, effective sample size ($N_{\mathrm{eff}}$), and half-split **stationarity diagnostics**.
  * Paired **GB-OBC2 (`igb=5, mbondi2`)** + **Poisson–Boltzmann sensitivity (`PBRadii=7` for CHARMM)** per-frame cross-checks.
* **Force-Field Preset Engine:** Version-controlled parameter rendering for `CHARMM36m` (`Force-switch 1.0–1.2 nm`, `DispCorr = no`), `AMBER99SB-ILDN`, and `OPLS-AA`.

---

## Public Ground-Truth Validation Benchmark: MDM2–p53 (`PDB 1YCR`)

Rather than shipping private project files, the repository ships with a standalone validation benchmark targeting the canonical **MDM2–p53 transactivation peptide complex (`PDB 1YCR`, Kussie et al., *Science* 1996)** configured in [`configs/benchmark_1ycr_mdm2_p53.yaml`](configs/benchmark_1ycr_mdm2_p53.yaml).

Why `1YCR`? Its binding energetics are anchored by a classic experimentally validated hydrophobic triad on Chain B (**`Phe19`**, **`Trp23`**, **`Leu26`**), making it an objective test of whether the workflow recovers genuine stabilizing hotspots, sustained native contacts $Q$, and sub-2 Å receptor-fitted pose stability without domain-specific tuning.

---

## Quickstart

### 1. Local Installation & Test Suite

```bash
git clone https://github.com/salahabdelfatah/biobind-md.git
cd biobind-md
pip install -e ".[dev]"
pytest -v
```

*(Install full MDAnalysis/Biopython/ProLIF support with `pip install -e ".[bio]"`. For live MD & MM/GBSA execution on Colab, Kaggle, or Linux HPC, install external binaries via conda/micromamba: `micromamba install -y -c conda-forge gromacs acpype ambertools gmx_mmpbsa`. `CHARMM36m` (`charmm36-jul2022.ff`) is fetched automatically from the MacKerell Lab if not already installed.)*

### 2. CLI Commands

```bash
# Validate a benchmark or custom YAML config
biobind-md validate-config configs/benchmark_1ycr_mdm2_p53.yaml

# Download and inspect the public 1YCR benchmark
biobind-md fetch-benchmark 1YCR --out work/1YCR

# Render CHARMM36m / AMBER / OPLS-AA .mdp templates
biobind-md render-mdp configs/benchmark_1ycr_mdm2_p53.yaml --out work/1YCR/mdp

# Summarize existing gmx_MMPBSA CSV outputs with block-bootstrap CIs & hotspot checks
biobind-md summarize-mmpbsa configs/benchmark_1ycr_mdm2_p53.yaml \
  --energy FINAL_RESULTS_MMPBSA.csv \
  --decomp FINAL_DECOMP_MMPBSA.csv \
  --out results/1YCR
```

### 3. Clean Cloud Notebooks

All heavy Python logic lives inside `src/peptide_md/`; [`notebooks/`](notebooks) contains **3 end-to-end modality workflow notebooks** plus **3 modular stage launchers** (all output-stripped for GitHub CI):
* **End-to-End Modality Workflows:**
  1. [`workflow_protein_peptide_1YCR.ipynb`](notebooks/workflow_protein_peptide_1YCR.ipynb) — **Protein–Peptide** (`PDB 1YCR`, MDM2–p53)
  2. [`workflow_protein_protein_1BRS.ipynb`](notebooks/workflow_protein_protein_1BRS.ipynb) — **Protein–Protein (PPI)** (`PDB 1BRS`, Barnase–Barstar)
  3. [`workflow_protein_small_molecule_3PTB.ipynb`](notebooks/workflow_protein_small_molecule_3PTB.ipynb) — **Protein–Small-Molecule** (`PDB 3PTB`, Trypsin–Benzamidine + `GAFF2`)
* **Modular Stage Launchers:**
  1. [`01_setup_and_gpu_md.ipynb`](notebooks/01_setup_and_gpu_md.ipynb) — Setup, solvation, equilibration, and resumable GPU MD
  2. [`02_pbc_stability_and_fel.ipynb`](notebooks/02_pbc_stability_and_fel.ipynb) — PBC cleanup, RMSD/RMSF/Rg/SASA/H-bonds, $Q$, 2D PCA/FEL
  3. [`03_mmgbsa_pb_prolif_energetics.ipynb`](notebooks/03_mmgbsa_pb_prolif_energetics.ipynb) — Standardized MM/GBSA, PB sensitivity, ProLIF, and residue decomposition

---

## Repository Layout

```text
biobind-md/
├── .github/workflows/ci.yml        # Automated pytest + notebook integrity CI
├── configs/
│   ├── benchmark_1ycr_mdm2_p53.yaml
│   ├── benchmark_1brs_barnase_barstar.yaml
│   ├── benchmark_3ptb_trypsin_benzamidine.yaml
│   └── template_multichain_heterodimer.yaml
├── mdp/                            # Reference CHARMM36m .mdp templates
├── notebooks/                      # 3 modality workflows + 3 modular stage launchers
├── src/peptide_md/
│   ├── cli.py                      # CLI entry point (`peptide-md`)
│   ├── config.py                   # Typed YAML schema & biophysical validation
│   ├── energetics.py               # MM/GBSA, PB sensitivity, ProLIF & hotspot check
│   ├── ligand_prep.py              # Small-molecule extraction, GAFF2/acpype, .gro/.top merge
│   ├── parsers.py                  # GROMACS, gmx_MMPBSA, MDP & terminus parsers
│   ├── plotting.py                 # Colorblind-safe 300/600-DPI figure suite
│   ├── prep.py                     # RCSB fetch, PDB cleaning & Kabsch RMSD
│   ├── runner.py                   # Cloud-agnostic GROMACS setup & resume engine
│   ├── stability.py                # PBC unwrapping, Q, RMSF, SASA, BSA & 2D PCA/FEL
│   └── stats.py                    # Block-bootstrap 95% CI, ACF tau & stationarity
└── tests/                          # Standalone pytest suite (no GPU required)
```

---

## License & Citation

Released under the [MIT License](LICENSE). If you use this toolkit in academic work, please cite this repository along with GROMACS, MDAnalysis, `gmx_MMPBSA`, and ProLIF.
