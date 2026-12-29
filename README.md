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
| **Protein–Small Molecule** | [`workflow_protein_small_molecule_3PTB.ipynb`](notebooks/workflow_protein_small_molecule_3PTB.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/salahabdelfatah/biobind-md/blob/main/notebooks/workflow_protein_small_molecule_3PTB.ipynb) | **`PDB 3PTB`** (Beta-Trypsin + Benzamidine, `AMBER99SB-ILDN` + `GAFF2`) · [`benchmark_3ptb_trypsin_benzamidine.yaml`](configs/benchmark_3ptb_trypsin_benzamidine.yaml) | `acpype`/AM1-BCC parameterization, `.gro`/`.top` merging, two-group coupling, DCCM, heavy-atom pose RMSD/RMSF, **`Asp189`** salt bridge |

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

Why `1YCR`? Its binding energetics are anchored by a classic experimentally validated hydrophobic triad on p53 Chain B (**`Phe19`**, **`Trp23`**, **`Leu26`**), making it an objective test of whether the workflow recovers genuine stabilizing hotspots, sustained native contacts $Q$, and sub-2 Å receptor-fitted pose stability without domain-specific tuning.

### Verified `20 ns` GPU Benchmark Results (`CHARMM36m`, `4–20 ns` Production Window)

| Structural & Energetic Metric | `biobind-md` Benchmark Result | Physical Validation |
| :--- | :--- | :--- |
| **Complex Backbone RMSD** | **`0.107 ± 0.019 nm`** (`1.07 Å`) | Crystal-tight backbone stability |
| **Receptor-Fitted p53 Pose RMSD** | **`0.167 nm`** (`1.67 Å`; Welch $p = 0.085$) | Sub-2 Å pose retention, stationary |
| **Native Contacts ($Q$)** | **`0.876`** (`87.6%`) · Chain A contact **`100.0%`** | Sustained native interface |
| **Buried Surface Area (BSA)** | **`7.32 nm²`** (`732 Å²`) | Matches MDM2–p53 crystal interface |
| **Intermolecular H-Bonds** | **`2.32`** (`Trp23–Leu54` ProLIF H-bond **`100.0%`**) | Recovers signature canonical H-bond |
| **MM/GBSA $\Delta G_{\text{total}}$ (GB-OBC2)** | **`-39.16 kcal/mol`** (`95%` block CI: `[-41.40, -36.69]`) | $\tau = 0.83\text{ ns}$, $N_{\mathrm{eff}} \approx 19.8$, Welch $p = 0.080$ |
| **Canonical Triad Recall (`Phe19`, `Trp23`, `Leu26`)** | **Ranks `#1`, `#2`, `#3` (`100%` Top-3 Recall)** | `Phe19: -5.99`, `Trp23: -3.69`, `Leu26: -3.65 kcal/mol` |

<details>
<summary><strong>Top 5 Per-Residue MM/GBSA Stabilizing Hotspots (Block-Bootstrapped 95% CIs)</strong></summary>

| Rank | Residue | $\Delta G_{\text{res}}$ (kcal/mol) | 95% Block-Bootstrap CI (kcal/mol) | Role in MDM2–p53 Interface |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **`p53 Phe19`** | **`-5.99`** | `[-6.36, -5.60]` | Core hydrophobic pocket anchor (`Ile61`/`Tyr67`) |
| **2** | **`p53 Trp23`** | **`-3.69`** | `[-3.88, -3.52]` | Deep indole cleft + `100%` H-bond to `MDM2 Leu54` |
| **3** | **`p53 Leu26`** | **`-3.65`** | `[-3.78, -3.53]` | C-terminal triad anchor (`His96` cleft) |
| **4** | **`MDM2 Leu54`** | **`-3.09`** | `[-3.36, -2.84]` | Direct H-bond acceptor for `p53 Trp23` |
| **5** | **`p53 Leu22`** | **`-3.08`** | `[-3.36, -2.83]` | Secondary helical hydrophobic contact |

</details>

| Stability Dashboard (`RMSD`, `RMSF`, `Rg`, `SASA`, `H-Bonds`) | Receptor-Fitted Pose RMSD, Min Distance & Native Contacts ($Q$) |
| :---: | :---: |
| ![1YCR Stability Dashboard](docs/figures/stability_dashboard.png) | ![1YCR Pose and Contacts](docs/figures/pose_and_contacts.png) |

| 2D PCA Free-Energy Landscape (KDE) | p53 Secondary Structure Evolution (`gmx dssp`) |
| :---: | :---: |
| ![1YCR 2D FEL](docs/figures/1YCR_MDM2_p53_fel_2d.png) | ![1YCR DSSP](docs/figures/1YCR_MDM2_p53_dssp.png) |

| Dynamic Cross-Correlation Matrix (`DCCM`) | Per-Residue MM/GBSA Energy Decomposition |
| :---: | :---: |
| ![1YCR DCCM](docs/figures/1YCR_MDM2_p53_dccm.png) | ![1YCR Energy Decomposition](docs/figures/1YCR_MDM2_p53_energy_decomposition.png) |

---

## Protein–Protein Interaction (PPI) Benchmark: Barnase–Barstar (`PDB 1BRS`)

To validate multi-chain **Protein–Protein Interaction (PPI)** dynamics, automated crystal heavy-atom sidechain repair (`PDBFixer`), domain cross-correlation (`DCCM`), and highly charged electrostatic interface decomposition, we ran **Barnase–Barstar (`PDB 1BRS`, Chains A & D)** for **`20 ns`** (`CHARMM36m`, `4–20 ns` production window):

| Structural & Energetic Metric | `biobind-md` Benchmark Result | Physical Validation |
| :--- | :--- | :--- |
| **GROMOS Clustering (`0.20 nm` cutoff)** | **`1` single cluster (`100.0%` occupancy, `81/81` frames)** | Cohesive bound heterodimer ensemble |
| **Barstar Secondary Structure (`gmx dssp`)** | **`43.5%` $\alpha$-Helix · `18.2%` $\beta$-Sheet** | Intact 4-helix / 3-strand fold across `4–20 ns` |
| **2D PCA Free-Energy Landscape (KDE)** | **`58.8%` variance (`PC1 45.4% + PC2 13.4%`)** | Well-defined global free-energy minimum |
| **Intermolecular Hydrogen Bonds** | **`8.6` mean interfacial H-bonds** | Matches canonical Barnase–Barstar H-bond network |
| **ProLIF PPI Fingerprint (`88` channels)** | **`Anionic` salt bridges + `PiCation` (`Trp38–Arg59`) + `PiStacking` (`Tyr29–His102`)** | Full electrostatic & aromatic recognition |
| **MM/GBSA $\Delta G_{\text{total}}$ (GB-OBC2)** | **`-59.78 kcal/mol`** (`95%` block CI: `[-71.03, -48.57]`) | High-affinity electrostatic PPI energetics |
| **Canonical Hotspot Recall (`4/5 = 80%` Top-10)** | **`#1 Arg59` (`-10.73`), `#2 Arg83` (`-5.57`), `#4 Arg87` (`-4.67`), `#5 His102` (`-4.15`), `#8 Asp39` (`-3.21 kcal/mol`)** | Recovers Schreiber–Fersht PPI hotspot triad/network |

<details>
<summary><strong>1BRS Validation Figures (Per-Residue Hotspots, KDE 2D FEL, DSSP, DCCM, Pose/Contacts &amp; Stability Dashboard)</strong></summary>

| Top-20 Per-Residue MM/GBSA Contributors | 2D PCA Free-Energy Landscape (KDE) |
| :---: | :---: |
| ![1BRS Energy Decomposition](docs/figures/1BRS/1BRS_Barnase_Barstar_energy_decomposition.png) | ![1BRS 2D FEL](docs/figures/1BRS/1BRS_Barnase_Barstar_fel_2d.png) |

| Barstar Secondary Structure Evolution (`gmx dssp`) | Dynamic Cross-Correlation Matrix (`DCCM`) |
| :---: | :---: |
| ![1BRS DSSP](docs/figures/1BRS/1BRS_Barnase_Barstar_dssp.png) | ![1BRS DCCM](docs/figures/1BRS/1BRS_Barnase_Barstar_dccm.png) |

| Receptor-Fitted Pose RMSD, Min Distance &amp; Native Contacts ($Q$) | Stability Dashboard (`RMSD`, `RMSF`, `Rg`, `SASA`, `H-Bonds`) |
| :---: | :---: |
| ![1BRS Pose and Contacts](docs/figures/1BRS/pose_and_contacts.png) | ![1BRS Stability Dashboard](docs/figures/1BRS/stability_dashboard.png) |

</details>

---

## Small-Molecule Chemistry Benchmark: Trypsin–Benzamidine (`PDB 3PTB`)

To validate end-to-end **small-molecule parameterization (`OpenBabel -p 7.4` → `ACPYPE`/`GAFF2`/AM1-BCC)**, `.gro`/`.top` merging, two-group coupling (`Protein_BEN Non_Complex`), heavy-atom pose tracking, and PDB insertion-code parsing (`ALA:221A`), we ran the canonical **$\beta$-Trypsin–Benzamidine (`PDB 3PTB`)** benchmark for **`20 ns`** (`AMBER99SB-ILDN + GAFF2`, `4–20 ns` production window):

| Structural & Energetic Metric | `biobind-md` Benchmark Result | Physical Validation |
| :--- | :--- | :--- |
| **Complex Backbone RMSD** | **`0.081 ± 0.011 nm`** (`0.81 Å`) | Crystal-tight protease backbone stability |
| **Benzamidine Heavy-Atom Pose RMSD** | **`0.067 nm`** (`0.67 Å`; Welch $p = 0.338$) | Sub-1 Å S1-pocket lock, stationary |
| **Native Contacts ($Q$)** | **`0.9999`** (`99.99%`) · Chain A contact **`100.0%`** | Complete S1-pocket contact retention |
| **Buried Surface Area (BSA)** | **`1.95 nm²`** (`195 Å²`) | Tight aromatic S1 cleft burial |
| **ProLIF Salt Bridge (`BEN ↔ Asp189`)** | **`Cationic 100%` · `HBDonor 100%` · `VdW 100%`** | Exact canonical amidinium–`Asp189` salt bridge |
| **MM/GBSA $\Delta G_{\text{total}}$ (GB-OBC2)** | **`-23.76 kcal/mol`** (`95%` block CI: `[-24.09, -23.45]`) | $\tau = 0.40\text{ ns}$, $N_{\mathrm{eff}} = 41.0$, Welch $p = 0.940$ |
| **Top Receptor Hotspots** | **`#1 Asp189` (`-7.56`), `#2 Ser190` (`-2.58`), `#3 Trp215` (`-1.92 kcal/mol`)** | Recovers S1 salt bridge, H-bond & aromatic wall |

<details>
<summary><strong>3PTB Validation Figures (KDE 2D FEL, Pose &amp; Native Contacts, Stability Dashboard, DCCM &amp; Energy Decomposition)</strong></summary>

| 2D PCA Free-Energy Landscape (KDE) | Benzamidine Heavy-Atom Pose &amp; Native Contacts ($Q$) |
| :---: | :---: |
| ![3PTB 2D FEL](docs/figures/3PTB/3PTB_Trypsin_Benzamidine_fel_2d.png) | ![3PTB Pose and Contacts](docs/figures/3PTB/pose_and_contacts.png) |

| Dynamic Cross-Correlation Matrix (`DCCM`) | Per-Residue MM/GBSA Energy Decomposition |
| :---: | :---: |
| ![3PTB DCCM](docs/figures/3PTB/3PTB_Trypsin_Benzamidine_dccm.png) | ![3PTB Energy Decomposition](docs/figures/3PTB/3PTB_Trypsin_Benzamidine_energy_decomposition.png) |

</details>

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
