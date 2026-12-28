"""Command-line interface for configuration validation, benchmark fetching, and summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from peptide_md.config import load_config
from peptide_md.energetics import summarize_mmpbsa_results
from peptide_md.plotting import plot_energy_decomposition
from peptide_md.prep import clean_and_prepare_pdb, fetch_rcsb_pdb, inspect_pdb_inventory
from peptide_md.runner import render_mdp_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="peptide-md",
        description="Reproducible GROMACS MD, stability, and MM/GBSA validation toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-config", help="Validate a YAML pipeline configuration.")
    p_val.add_argument("config", type=Path, help="Path to YAML config file.")

    p_fetch = sub.add_parser("fetch-benchmark", help="Download and clean a public RCSB PDB benchmark.")
    p_fetch.add_argument("pdb_id", type=str, help="4-character RCSB PDB code (e.g., 1YCR).")
    p_fetch.add_argument("--out", type=Path, default=Path("work/benchmark"), help="Output directory.")

    p_mdp = sub.add_parser("render-mdp", help="Generate force-field-matched .mdp parameter files.")
    p_mdp.add_argument("config", type=Path, help="Path to YAML config file.")
    p_mdp.add_argument("--out", type=Path, default=Path("work/mdp"), help="Output directory.")

    p_sum = sub.add_parser("summarize-mmpbsa", help="Run block-bootstrap stats & plot decomposition.")
    p_sum.add_argument("config", type=Path, help="Path to YAML config file.")
    p_sum.add_argument("--energy", type=Path, required=True, help="FINAL_RESULTS_MMPBSA.csv path.")
    p_sum.add_argument("--decomp", type=Path, required=True, help="FINAL_DECOMP_MMPBSA.csv path.")
    p_sum.add_argument("--pb-energy", type=Path, default=None, help="Optional PB sensitivity CSV.")
    p_sum.add_argument("--out", type=Path, default=Path("results"), help="Output directory.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-config":
        cfg = load_config(args.config)
        warnings = cfg.validate()
        print(
            json.dumps(
                {
                    "status": "valid",
                    "model_name": cfg.model_name,
                    "force_field": cfg.md.force_field,
                    "window_ns": [cfg.analysis.analysis_begin_ns, cfg.analysis.analysis_end_ns],
                    "warnings": warnings,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "fetch-benchmark":
        raw = fetch_rcsb_pdb(args.pdb_id, args.out)
        cleaned = clean_and_prepare_pdb(raw, args.out / f"{args.pdb_id.upper()}_clean.pdb")
        inv = inspect_pdb_inventory(cleaned)
        print(json.dumps({"raw_pdb": str(raw), "clean_pdb": str(cleaned), "inventory": inv}, indent=2))
        return 0

    if args.command == "render-mdp":
        cfg = load_config(args.config)
        written = render_mdp_files(args.out, cfg.md)
        print(json.dumps({k: str(v) for k, v in written.items()}, indent=2))
        return 0

    if args.command == "summarize-mmpbsa":
        cfg = load_config(args.config)
        res = summarize_mmpbsa_results(
            args.energy,
            args.decomp,
            cfg,
            pb_energy_csv=args.pb_energy,
            out_dir=args.out,
        )
        plot_energy_decomposition(res["decomp_summary_df"], args.out / "plots", cfg.model_name)
        print(json.dumps(res["summary"], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
