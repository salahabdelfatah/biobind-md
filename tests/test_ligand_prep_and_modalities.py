"""Unit tests for Protein-Protein, Protein-Peptide, and Protein-Small-Molecule workflows."""

from pathlib import Path
import pytest

from peptide_md.config import PipelineConfig, load_config
from peptide_md.energetics import _parse_ndx_groups, compute_stripped_mmpbsa_frames
from peptide_md.ligand_prep import (
    extract_small_molecule_from_pdb,
    inject_ligand_into_topol,
    merge_protein_and_ligand_gro,
    sanitize_and_split_ligand_itp,
)
from peptide_md.runner import render_mdp_files


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_ppi_and_small_molecule_benchmark_configs() -> None:
    ppi = load_config(REPO_ROOT / "configs" / "benchmark_1brs_barnase_barstar.yaml")
    assert ppi.ligand_type == "protein"
    assert ppi.pdb_id == "1BRS"
    assert ppi.receptor_chains == ["A"]
    assert ppi.ligand_chains == ["D"]
    assert ppi.validate() == []

    lig = load_config(REPO_ROOT / "configs" / "benchmark_3ptb_trypsin_benzamidine.yaml")
    assert lig.ligand_type == "small_molecule"
    assert lig.pdb_id == "3PTB"
    assert lig.ligand_resname == "BEN"
    assert lig.ligand_charge == 1
    assert lig.ligand_ff == "gaff2"
    assert lig.cofactor_resnames == ["CA"]
    assert lig.validate() == []


def test_small_molecule_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="ligand_type"):
        PipelineConfig(model_name="BadType", ligand_type="rna_invalid").validate()

    with pytest.raises(ValueError, match="ligand_resname"):
        PipelineConfig(
            model_name="MissingRes",
            ligand_type="small_molecule",
            ligand_resname=None,
        ).validate()

    with pytest.raises(ValueError, match="ligand_ff"):
        PipelineConfig(
            model_name="BadFF",
            ligand_type="small_molecule",
            ligand_resname="BEN",
            ligand_ff="unknown_lig_ff",
        ).validate()

    with pytest.raises(ValueError, match="ligand_charge"):
        PipelineConfig(
            model_name="BoolCharge",
            ligand_type="small_molecule",
            ligand_resname="BEN",
            ligand_charge=True,  # type: ignore[arg-type]
        ).validate()


def test_extract_small_molecule_from_pdb(tmp_path: Path) -> None:
    raw = tmp_path / "complex.pdb"
    raw.write_text(
        "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00  0.00           C\n"
        "HETATM    2  CA   CA A 250      15.000  15.000  15.000  1.00  0.00          CA\n"
        "HETATM    3  C1  BEN A 301A      1.000   2.000   3.000  0.50  0.00           C\n"
        "HETATM    4  C1  BEN A 301B      1.200   2.100   3.100  0.50  0.00           C\n"
        "HETATM    5  N1  BEN A 301       2.000   2.500   3.000  1.00  0.00           N\n"
        "HETATM    6  O   HOH A 401      20.000  20.000  20.000  1.00  0.00           O\n"
        "END\n",
        encoding="utf-8",
    )
    out = extract_small_molecule_from_pdb(raw, resname="BEN", out_pdb=tmp_path / "ben.pdb")
    lines = [ln for ln in out.read_text(encoding="utf-8").splitlines() if ln.startswith("HETATM")]
    assert len(lines) == 2
    assert "N1" in lines[1]


def test_merge_protein_and_ligand_gro(tmp_path: Path) -> None:
    prot = tmp_path / "receptor.gro"
    lig = tmp_path / "ligand.gro"
    prot.write_text(
        "Receptor\n"
        "2\n"
        "    1ALA      N    1   1.000   1.000   1.000\n"
        "    1ALA     CA    2   1.100   1.100   1.100\n"
        "   5.00000   5.00000   5.00000\n",
        encoding="utf-8",
    )
    lig.write_text(
        "Ligand\n"
        "2\n"
        "    1BEN     C1    1   2.000   2.000   2.000\n"
        "    1BEN     N1    2   2.100   2.100   2.100\n"
        "   1.00000   1.00000   1.00000\n",
        encoding="utf-8",
    )
    merged = merge_protein_and_ligand_gro(prot, lig, tmp_path / "complex.gro")
    lines = merged.read_text(encoding="utf-8").splitlines()
    assert int(lines[1].strip()) == 4
    assert lines[4][15:20].strip() == "3"
    assert lines[5][15:20].strip() == "4"
    assert lines[6].strip() == "5.00000   5.00000   5.00000"


def test_inject_ligand_into_topol_and_two_group_mdp(tmp_path: Path) -> None:
    topol = tmp_path / "topol.top"
    topol.write_text(
        '#include "amber99sb-ildn.ff/forcefield.itp"\n'
        "\n"
        "[ moleculetype ]\n"
        "Protein_chain_A   3\n"
        "\n"
        '#include "amber99sb-ildn.ff/tip3p.itp"\n'
        "\n"
        "[ system ]\n"
        "Protein\n"
        "\n"
        "[ molecules ]\n"
        "Protein_chain_A     1\n",
        encoding="utf-8",
    )
    inject_ligand_into_topol(
        topol,
        ligand_itp_name="BEN_GMX.itp",
        ligand_molname="BEN",
        ligand_atomtypes_itp="BEN_atomtypes.itp",
        posre_itp_name="posre_BEN.itp",
    )
    txt = topol.read_text(encoding="utf-8")
    assert txt.index("BEN_atomtypes.itp") < txt.index("[ moleculetype ]")
    assert txt.index("BEN_GMX.itp") < txt.index("tip3p.itp")
    assert "POSRES_LIG" in txt
    assert "BEN                1" in txt

    cfg = load_config(REPO_ROOT / "configs" / "benchmark_3ptb_trypsin_benzamidine.yaml")
    mdps = render_mdp_files(
        tmp_path / "mdp",
        cfg.md,
        tc_grps="Protein_BEN Non_Complex",
        posres_define="-DPOSRES -DPOSRES_LIG",
    )
    nvt_txt = mdps["nvt"].read_text(encoding="utf-8")
    assert "tc-grps                  = Protein_BEN Non_Complex" in nvt_txt
    assert "define                   = -DPOSRES -DPOSRES_LIG" in nvt_txt
    assert "tau_t                    = 0.1 0.1" in nvt_txt
    assert "ref_t                    = 300.0 300.0" in nvt_txt


def test_sanitize_and_split_acpype_itp_and_stripped_frame_math(tmp_path: Path) -> None:
    raw_itp = tmp_path / "BEN_GMX.itp"
    raw_itp.write_text(
        "; ACPYPE generated topology\n"
        "[ atomtypes ]\n"
        ";name   bond_type     mass     charge   ptype   sigma         epsilon\n"
        " ca       ca          0.00000  0.00000   A     3.39967e-01   3.59824e-01\n"
        "\n"
        "[ moleculetype ]\n"
        ";name            nrexcl\n"
        " BEN              3\n"
        "\n"
        "[ atoms ]\n"
        "   1   ca     1   BEN    C1    1    0.120000   12.01000\n",
        encoding="utf-8",
    )
    split = sanitize_and_split_ligand_itp(raw_itp, tmp_path / "split", prefix="BEN")
    assert split["molname"] == "BEN"
    assert split["atomtypes_itp"] is not None
    assert "[ atomtypes ]" in split["atomtypes_itp"].read_text(encoding="utf-8")
    assert "[ atomtypes ]" not in split["mol_itp"].read_text(encoding="utf-8")
    assert "[ moleculetype ]" in split["mol_itp"].read_text(encoding="utf-8")

    cfg = load_config(REPO_ROOT / "configs" / "benchmark_1ycr_mdm2_p53.yaml")
    assert compute_stripped_mmpbsa_frames(cfg, sensitivity=False) == (1, 81, 2)
    assert compute_stripped_mmpbsa_frames(cfg, sensitivity=True) == (1, 81, 4)

    ndx = tmp_path / "complex_local.ndx"
    ndx.write_text("[ Receptor ]\n1 2 3\n[ Ligand ]\n4 5\n", encoding="utf-8")
    parsed_ndx = _parse_ndx_groups(ndx)
    assert parsed_ndx["Receptor"].tolist() == [0, 1, 2]
    assert parsed_ndx["Ligand"].tolist() == [3, 4]
