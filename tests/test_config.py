"""Unit tests for YAML configuration loading and biophysical parameter validation."""

from pathlib import Path
import pytest

from peptide_md.config import AnalysisConfig, MDRunConfig, PipelineConfig, load_config


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_public_1ycr_benchmark_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "benchmark_1ycr_mdm2_p53.yaml")
    assert cfg.model_name == "1YCR_MDM2_p53"
    assert cfg.pdb_id == "1YCR"
    assert cfg.receptor_chains == ["A"]
    assert cfg.ligand_chains == ["B"]
    assert cfg.analysis.expected_hotspots == ["B:PHE:19", "B:TRP:23", "B:LEU:26"]
    warnings = cfg.validate()
    assert warnings == []


def test_load_multichain_heterodimer_template() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "template_multichain_heterodimer.yaml")
    assert cfg.receptor_chains == ["A", "B"]
    assert cfg.ligand_chains == ["C"]
    assert cfg.cofactor_resnames == ["CA"]
    assert cfg.validate() == []


def test_reject_mismatched_gb_model_and_radii() -> None:
    cfg = PipelineConfig(
        model_name="TestComplex",
        md=MDRunConfig(production_ns=20.0),
        analysis=AnalysisConfig(gb_model=5, gb_radii=1),  # igb=5 requires PBRadii=3
    )
    with pytest.raises(ValueError, match="PBRadii=3"):
        cfg.validate()


def test_reject_overlapping_receptor_and_ligand_chains() -> None:
    cfg = PipelineConfig(
        model_name="TestOverlap",
        receptor_chains=["A", "B"],
        ligand_chains=["B"],
    )
    with pytest.raises(ValueError, match="disjoint"):
        cfg.validate()


def test_reject_invalid_model_name_and_force_field() -> None:
    with pytest.raises(ValueError, match="model_name"):
        PipelineConfig(model_name="bad/name").validate()

    with pytest.raises(ValueError, match="force_field"):
        PipelineConfig(model_name="GoodName", md=MDRunConfig(force_field="unknown_ff")).validate()


def test_reject_non_divisible_block_length() -> None:
    cfg = PipelineConfig(
        model_name="BadBlocks",
        md=MDRunConfig(production_ns=20.0),
        analysis=AnalysisConfig(
            analysis_begin_ns=4.0,
            analysis_end_ns=20.0,
            interaction_spacing_ns=0.2,
            mmpbsa_spacing_ns=0.4,
            mmpbsa_sensitivity_spacing_ns=0.8,
            block_length_ns=3.0,  # does not divide 16.0 evenly
        ),
    )
    with pytest.raises(ValueError, match="divide the analysis duration"):
        cfg.validate()


def test_warn_when_fewer_than_five_blocks() -> None:
    cfg = PipelineConfig(
        model_name="FourBlocks",
        md=MDRunConfig(production_ns=20.0),
        analysis=AnalysisConfig(
            analysis_begin_ns=4.0,
            analysis_end_ns=20.0,
            interaction_spacing_ns=0.2,
            mmpbsa_spacing_ns=0.4,
            mmpbsa_sensitivity_spacing_ns=0.8,
            block_length_ns=4.0,
        ),
    )
    warnings = cfg.validate()
    assert len(warnings) == 1
    assert "Fewer than 5 temporal blocks" in warnings[0]
