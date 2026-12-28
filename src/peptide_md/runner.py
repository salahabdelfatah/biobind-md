"""Cloud-agnostic GPU GROMACS runner, MDP renderer, and auto-resuming checkpoint manager."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from typing import Any
import urllib.request
import zipfile

from peptide_md.config import MDRunConfig, PipelineConfig
from peptide_md.parsers import (
    parse_gmx_dump_checkpoint_step,
    parse_gmx_dump_tpr_settings,
    parse_pdb2gmx_terminus_choices,
)

FORCE_FIELD_PRESETS: dict[str, dict[str, Any]] = {
    "charmm36m": {
        "gmx_ff": "charmm36-jul2022",
        "water": "tip3p",
        "nonbonded": {
            "cutoff-scheme": "Verlet",
            "vdwtype": "Cut-off",
            "vdw-modifier": "Force-switch",
            "rlist": "1.2",
            "rvdw-switch": "1.0",
            "rvdw": "1.2",
            "coulombtype": "PME",
            "rcoulomb": "1.2",
            "DispCorr": "no",
        },
    },
    "amber99sb-ildn": {
        "gmx_ff": "amber99sb-ildn",
        "water": "tip3p",
        "nonbonded": {
            "cutoff-scheme": "Verlet",
            "vdwtype": "Cut-off",
            "rlist": "1.0",
            "rvdw": "1.0",
            "coulombtype": "PME",
            "rcoulomb": "1.0",
            "DispCorr": "EnerPres",
        },
    },
    "oplsaa": {
        "gmx_ff": "oplsaa",
        "water": "spce",
        "nonbonded": {
            "cutoff-scheme": "Verlet",
            "vdwtype": "Cut-off",
            "rlist": "1.0",
            "rvdw": "1.0",
            "coulombtype": "PME",
            "rcoulomb": "1.0",
            "DispCorr": "EnerPres",
        },
    },
}


def detect_runtime() -> dict[str, Any]:
    """Detect Kaggle, Google Colab, or local HPC/workstation execution runtime."""
    if Path("/kaggle/working").is_dir():
        return {
            "platform": "kaggle",
            "work_root": Path("/kaggle/working"),
            "default_max_hours": 11.5,
        }
    if Path("/content").is_dir():
        drive_root = Path("/content/drive/MyDrive")
        return {
            "platform": "colab",
            "work_root": Path("/content/working"),
            "checkpoint_root": drive_root / "peptide_md_runs" if drive_root.exists() else Path("/content/working"),
            "default_max_hours": 23.0,
        }
    return {
        "platform": "local",
        "work_root": Path.cwd() / "work",
        "default_max_hours": 24.0,
    }


def _format_mdp_block(header: str, params: dict[str, Any]) -> str:
    lines = [f"; {header}"]
    for key, val in params.items():
        lines.append(f"{key:<24} = {val}")
    return "\n".join(lines) + "\n"


def render_mdp_files(
    out_dir: str | Path,
    md_cfg: MDRunConfig,
    tc_grps: str = "System",
    posres_define: str = "-DPOSRES",
) -> dict[str, Path]:
    """Generate force-field-matched em.mdp, nvt.mdp, npt.mdp, and md_prod.mdp files."""
    if md_cfg.force_field not in FORCE_FIELD_PRESETS:
        raise ValueError(f"Unsupported force_field={md_cfg.force_field!r}")
    preset = FORCE_FIELD_PRESETS[md_cfg.force_field]
    nb = preset["nonbonded"]
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    grp_tokens = tc_grps.split()
    n_tc = max(1, len(grp_tokens))
    tc_grps_str = " ".join(grp_tokens) if grp_tokens else "System"
    tau_t_str = " ".join(["0.1"] * n_tc)
    ref_t_str = " ".join([f"{md_cfg.temperature_k}"] * n_tc)

    prod_steps = int(round((md_cfg.production_ns * 1000.0) / md_cfg.dt_ps))
    save_steps = max(1, int(round(md_cfg.save_interval_ps / md_cfg.dt_ps)))

    em_params = {
        "integrator": "steep",
        "emtol": "1000.0",
        "emstep": "0.01",
        "nsteps": "50000",
        "nstlist": "20",
        **nb,
        "pbc": "xyz",
    }
    nvt_params = {
        "define": posres_define,
        "integrator": "md",
        "dt": f"{md_cfg.dt_ps}",
        "nsteps": "125000",
        "nstxout-compressed": "5000",
        "nstenergy": "5000",
        "nstlog": "5000",
        "continuation": "no",
        "constraint_algorithm": "lincs",
        "constraints": "h-bonds",
        "lincs_iter": "1",
        "lincs_order": "4",
        "nstlist": "20",
        **nb,
        "tcoupl": "V-rescale",
        "tc-grps": tc_grps_str,
        "tau_t": tau_t_str,
        "ref_t": ref_t_str,
        "pcoupl": "no",
        "pbc": "xyz",
        "gen_vel": "yes",
        "gen_temp": f"{md_cfg.temperature_k}",
        "gen_seed": f"{md_cfg.random_seed}",
    }
    npt_params = {
        "define": posres_define,
        "integrator": "md",
        "dt": f"{md_cfg.dt_ps}",
        "nsteps": "250000",
        "nstxout-compressed": "5000",
        "nstenergy": "5000",
        "nstlog": "5000",
        "continuation": "yes",
        "constraint_algorithm": "lincs",
        "constraints": "h-bonds",
        "lincs_iter": "1",
        "lincs_order": "4",
        "nstlist": "20",
        **nb,
        "tcoupl": "V-rescale",
        "tc-grps": tc_grps_str,
        "tau_t": tau_t_str,
        "ref_t": ref_t_str,
        "pcoupl": "C-rescale",
        "pcoupltype": "isotropic",
        "tau_p": "5.0",
        "ref_p": "1.0",
        "compressibility": "4.5e-5",
        "refcoord_scaling": "com",
        "pbc": "xyz",
        "gen_vel": "no",
    }
    md_params = {
        "integrator": "md",
        "dt": f"{md_cfg.dt_ps}",
        "nsteps": f"{prod_steps}",
        "nstxout-compressed": f"{save_steps}",
        "compressed-x-grps": "System",
        "nstenergy": f"{save_steps}",
        "nstlog": f"{save_steps}",
        "continuation": "yes",
        "constraint_algorithm": "lincs",
        "constraints": "h-bonds",
        "lincs_iter": "1",
        "lincs_order": "4",
        "nstlist": "20",
        **nb,
        "tcoupl": "V-rescale",
        "tc-grps": tc_grps_str,
        "tau_t": tau_t_str,
        "ref_t": ref_t_str,
        "pcoupl": "C-rescale",
        "pcoupltype": "isotropic",
        "tau_p": "5.0",
        "ref_p": "1.0",
        "compressibility": "4.5e-5",
        "pbc": "xyz",
        "gen_vel": "no",
    }

    files = {
        "em": target_dir / "em.mdp",
        "nvt": target_dir / "nvt.mdp",
        "npt": target_dir / "npt.mdp",
        "md_prod": target_dir / "md_prod.mdp",
    }
    files["em"].write_text(_format_mdp_block(f"Energy minimization ({md_cfg.force_field})", em_params), encoding="utf-8")
    files["nvt"].write_text(_format_mdp_block(f"NVT equilibration ({md_cfg.force_field})", nvt_params), encoding="utf-8")
    files["npt"].write_text(_format_mdp_block(f"NPT equilibration ({md_cfg.force_field})", npt_params), encoding="utf-8")
    files["md_prod"].write_text(_format_mdp_block(f"Production MD ({md_cfg.force_field})", md_params), encoding="utf-8")
    return files


def run_checked(
    cmd: list[str | Path],
    cwd: str | Path | None = None,
    stdin_text: str | None = None,
    log_path: str | Path | None = None,
) -> str:
    """Execute a subprocess command with fail-fast error propagation and optional logging."""
    cmd_str = [str(item) for item in cmd]
    proc = subprocess.run(
        cmd_str,
        cwd=str(cwd) if cwd else None,
        input=stdin_text,
        text=True,
        capture_output=True,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if log_path is not None:
        lp = Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(combined, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd_str)}\n{combined[-2000:]}"
        )
    return combined


def detect_gpu_available(gmx_bin: str | None = None) -> bool:
    """Return True if an NVIDIA GPU is accessible and (when given) `gmx_bin` has GPU support."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    probe = subprocess.run([smi], capture_output=True, text=True)
    if probe.returncode != 0:
        return False
    if gmx_bin is not None:
        vprobe = subprocess.run([gmx_bin, "--version"], capture_output=True, text=True)
        ver_text = (vprobe.stdout or "") + "\n" + (vprobe.stderr or "")
        if vprobe.returncode != 0 or not re.search(
            r"GPU support:\s*(?!disabled\b)\S+", ver_text, re.IGNORECASE
        ):
            return False
    return True


def resolve_pdb2gmx_termini_inputs(
    pdb_path: Path,
    work_dir: Path,
    gmx_bin: str,
    ff_name: str,
    water_model: str,
    target_nter: str = "NH3+",
    target_cter: str = "COO-",
) -> str:
    """Probe `gmx pdb2gmx -ter` menus once and build exact stdin answers for all chains."""
    probe_cmd = [
        gmx_bin,
        "pdb2gmx",
        "-f",
        str(pdb_path),
        "-o",
        str(work_dir / "_ter_probe.gro"),
        "-p",
        str(work_dir / "_ter_probe.top"),
        "-ignh",
        "-ff",
        ff_name,
        "-water",
        water_model,
        "-ter",
    ]
    probe = subprocess.run(probe_cmd, cwd=str(work_dir), input="\n" * 20, text=True, capture_output=True)
    choices = parse_pdb2gmx_terminus_choices(
        (probe.stdout or "") + "\n" + (probe.stderr or ""),
        target_nter=target_nter,
        target_cter=target_cter,
    )
    for tmp in work_dir.glob("_ter_probe*"):
        tmp.unlink(missing_ok=True)
    for tmp in work_dir.glob("posre*.itp"):
        tmp.unlink(missing_ok=True)
    return "\n".join(choices) + "\n"


def _link_or_copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst, target_is_directory=True)
    except OSError:
        shutil.copytree(src, dst)


def ensure_force_field(
    work_dir: Path,
    force_field: str,
    ff_dir: str | Path | None = None,
) -> None:
    """Ensure the requested GROMACS force-field directory is accessible in `work_dir`.

    Standard GROMACS distributions bundle AMBER99SB-ILDN and OPLS-AA, whereas
    `charmm36-jul2022.ff` is distributed by the MacKerell Lab and automatically
    fetched into `work_dir` if not already present locally or in `$GMXLIB`.
    """
    if ff_dir is not None:
        ff_src = Path(ff_dir)
        if not ff_src.is_dir():
            raise FileNotFoundError(f"Provided force-field directory does not exist: {ff_src}")
        _link_or_copy_dir(ff_src, work_dir / ff_src.name)
        return

    if force_field != "charmm36m":
        return

    ff_folder = "charmm36-jul2022.ff"
    local_ff = work_dir / ff_folder
    if local_ff.is_dir():
        return

    gmxlib = os.environ.get("GMXLIB")
    if gmxlib and (Path(gmxlib) / ff_folder).is_dir():
        return

    cache_ff = Path.home() / ".cache" / "biobind-md" / ff_folder
    if (cache_ff / "forcefield.itp").is_file():
        _link_or_copy_dir(cache_ff, local_ff)
        return

    sources = (
        ("tgz", "https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-jul2022.ff.tgz"),
        ("tgz", "http://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-jul2022.ff.tgz"),
        ("zip", "https://raw.githubusercontent.com/CornyC/Osmotic_pressure_simulations_w_Gromacs_pull_code/main/charmm36-jul2022.ff.zip"),
    )
    last_err: Exception | None = None
    for fmt, url in sources:
        arc_path = work_dir / f"charmm36-jul2022.ff.{fmt}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (biobind-md)"})
            with urllib.request.urlopen(req, timeout=45) as resp, arc_path.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            if fmt == "tgz":
                with tarfile.open(arc_path, "r:gz") as tf:
                    tf.extractall(path=work_dir)
            else:
                with zipfile.ZipFile(arc_path, "r") as zf:
                    zf.extractall(path=work_dir)
            arc_path.unlink(missing_ok=True)
            if (local_ff / "forcefield.itp").is_file():
                cache_ff.parent.mkdir(parents=True, exist_ok=True)
                if not cache_ff.exists():
                    shutil.copytree(local_ff, cache_ff)
                return
        except Exception as exc:  # pragma: no cover - network fallback
            last_err = exc
            arc_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Could not auto-download {ff_folder}. Download charmm36-jul2022.ff.tgz from "
        f"https://mackerell.umaryland.edu/charmm_ff.shtml#gromacs and pass ff_dir=... ({last_err})"
    )


def prepare_system(
    pdb_path: str | Path,
    work_dir: str | Path,
    cfg: PipelineConfig,
    gmx_bin: str = "gmx",
    ff_dir: str | Path | None = None,
    explicit_termini: bool = False,
) -> Path:
    """Run pdb2gmx, solvation, ion neutralization, EM, NVT, and NPT equilibration."""
    rdir = Path(work_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    logs = rdir / "logs"
    logs.mkdir(exist_ok=True)

    preset = FORCE_FIELD_PRESETS[cfg.md.force_field]
    ff_name = preset["gmx_ff"]
    water = cfg.md.water_model or preset["water"]

    ensure_force_field(rdir, cfg.md.force_field, ff_dir=ff_dir)

    mdp_files = render_mdp_files(rdir / "mdp", cfg.md)
    in_pdb = rdir / "input_clean.pdb"
    shutil.copy2(pdb_path, in_pdb)

    npt_gro = rdir / "npt.gro"
    if not npt_gro.exists():
        pdb2gmx_cmd = [
            gmx_bin, "pdb2gmx", "-f", str(in_pdb), "-o", "processed.gro",
            "-p", "topol.top", "-ignh", "-ff", ff_name, "-water", water,
        ]
        stdin_ter: str | None = None
        if explicit_termini:
            stdin_ter = resolve_pdb2gmx_termini_inputs(in_pdb, rdir, gmx_bin, ff_name, water)
            pdb2gmx_cmd.append("-ter")
        run_checked(pdb2gmx_cmd, cwd=rdir, stdin_text=stdin_ter, log_path=logs / "01_pdb2gmx.log")
        print(f"[{cfg.model_name}] 1/4 pdb2gmx complete ({ff_name})", flush=True)

        run_checked(
            [gmx_bin, "editconf", "-f", "processed.gro", "-o", "boxed.gro",
             "-c", "-d", str(cfg.md.box_padding_nm), "-bt", cfg.md.box_type],
            cwd=rdir, log_path=logs / "02_editconf.log",
        )
        run_checked(
            [gmx_bin, "solvate", "-cp", "boxed.gro", "-cs", "spc216.gro",
             "-o", "solv.gro", "-p", "topol.top"],
            cwd=rdir, log_path=logs / "03_solvate.log",
        )
        # Net non-zero solute charge before genion triggers 1 GROMACS warning.
        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["em"]), "-c", "solv.gro",
             "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "1"],
            cwd=rdir, log_path=logs / "04_grompp_ions.log",
        )
        run_checked(
            [gmx_bin, "genion", "-s", "ions.tpr", "-o", "solv_ions.gro", "-p", "topol.top",
             "-pname", cfg.md.cation, "-nname", cfg.md.anion, "-neutral", "-conc", str(cfg.md.ionic_strength_m)],
            cwd=rdir, stdin_text="SOL\n", log_path=logs / "05_genion.log",
        )
        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["em"]), "-c", "solv_ions.gro",
             "-p", "topol.top", "-o", "em.tpr"],
            cwd=rdir, log_path=logs / "06_grompp_em.log",
        )
        run_checked([gmx_bin, "mdrun", "-v", "-deffnm", "em"], cwd=rdir, log_path=logs / "07_em.log")
        use_gpu = detect_gpu_available(gmx_bin)
        print(f"[{cfg.model_name}] 2/4 Solvation, ions & EM complete | starting NVT/NPT (GPU={use_gpu})", flush=True)

        gpu_flags = ["-nb", "gpu", "-pme", "gpu", "-update", "gpu"] if use_gpu else []
        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["nvt"]), "-c", "em.gro",
             "-r", "em.gro", "-p", "topol.top", "-o", "nvt.tpr"],
            cwd=rdir, log_path=logs / "08_grompp_nvt.log",
        )
        run_checked([gmx_bin, "mdrun", "-deffnm", "nvt", *gpu_flags], cwd=rdir, log_path=logs / "09_nvt.log")
        print(f"[{cfg.model_name}] 3/4 NVT equilibration complete | starting NPT", flush=True)

        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["npt"]), "-c", "nvt.gro",
             "-r", "nvt.gro", "-t", "nvt.cpt", "-p", "topol.top", "-o", "npt.tpr"],
            cwd=rdir, log_path=logs / "10_grompp_npt.log",
        )
        run_checked([gmx_bin, "mdrun", "-deffnm", "npt", *gpu_flags], cwd=rdir, log_path=logs / "11_npt.log")
        print(f"[{cfg.model_name}] 4/4 NPT equilibration complete", flush=True)

    return npt_gro


def prepare_protein_ligand_system(
    receptor_pdb: str | Path,
    ligand_input: str | Path,
    work_dir: str | Path,
    cfg: PipelineConfig,
    gmx_bin: str = "gmx",
    ff_dir: str | Path | None = None,
    prebuilt_ligand_dir: str | Path | None = None,
    explicit_termini: bool = False,
) -> Path:
    """Prepare and equilibrate a protein + small-molecule complex (AMBER/GAFF2 or CGenFF)."""
    from peptide_md.ligand_prep import (
        inject_ligand_into_topol,
        merge_protein_and_ligand_gro,
        parameterize_ligand_acpype,
        sanitize_and_split_ligand_itp,
    )

    rdir = Path(work_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    logs = rdir / "logs"
    logs.mkdir(exist_ok=True)

    preset = FORCE_FIELD_PRESETS[cfg.md.force_field]
    ff_name = preset["gmx_ff"]
    water = cfg.md.water_model or preset["water"]
    resname = (cfg.ligand_resname or "LIG").strip().upper()
    tc_grps_str = f"Protein_{resname} Non_Complex"

    ensure_force_field(rdir, cfg.md.force_field, ff_dir=ff_dir)

    mdp_files = render_mdp_files(rdir / "mdp", cfg.md, tc_grps=tc_grps_str)
    in_rec = rdir / "receptor_clean.pdb"
    shutil.copy2(receptor_pdb, in_rec)

    npt_gro = rdir / "npt.gro"
    if not npt_gro.exists():
        pdb2gmx_cmd = [
            gmx_bin, "pdb2gmx", "-f", str(in_rec), "-o", "receptor.gro",
            "-p", "topol.top", "-ignh", "-ff", ff_name, "-water", water,
        ]
        stdin_ter: str | None = None
        if explicit_termini:
            stdin_ter = resolve_pdb2gmx_termini_inputs(in_rec, rdir, gmx_bin, ff_name, water)
            pdb2gmx_cmd.append("-ter")
        run_checked(pdb2gmx_cmd, cwd=rdir, stdin_text=stdin_ter, log_path=logs / "01_pdb2gmx.log")
        print(f"[{cfg.model_name}] 1/4 pdb2gmx complete ({ff_name})", flush=True)

        if prebuilt_ligand_dir is not None:
            pdir = Path(prebuilt_ligand_dir)
            lig_gro = next(pdir.glob("*.gro"))
            lig_itp = next(
                p for p in pdir.glob("*.itp")
                if not p.name.startswith("posre") and not p.name.endswith("_atomtypes.itp")
            )
            lig_files: dict[str, Path] = {"gro": lig_gro, "itp": lig_itp}
            posre_cand = next(pdir.glob("posre*.itp"), None)
            if posre_cand is not None:
                lig_files["posre_itp"] = posre_cand
        else:
            lig_files = parameterize_ligand_acpype(
                ligand_input=ligand_input,
                out_dir=rdir / "ligand_param",
                net_charge=cfg.ligand_charge,
                atom_type=cfg.ligand_ff if cfg.ligand_ff in {"gaff", "gaff2"} else "gaff2",
                resname=resname,
            )

        split_itp = sanitize_and_split_ligand_itp(lig_files["itp"], rdir, prefix=resname)
        local_lig_gro = rdir / lig_files["gro"].name
        if lig_files["gro"].resolve() != local_lig_gro.resolve():
            shutil.copy2(lig_files["gro"], local_lig_gro)
        posre_name: str | None = None
        if "posre_itp" in lig_files:
            dst_posre = rdir / lig_files["posre_itp"].name
            if lig_files["posre_itp"].resolve() != dst_posre.resolve():
                shutil.copy2(lig_files["posre_itp"], dst_posre)
            posre_name = dst_posre.name

        if posre_name is not None:
            mdp_files = render_mdp_files(
                rdir / "mdp",
                cfg.md,
                tc_grps=tc_grps_str,
                posres_define="-DPOSRES -DPOSRES_LIG",
            )

        merge_protein_and_ligand_gro(rdir / "receptor.gro", local_lig_gro, rdir / "complex.gro")
        inject_ligand_into_topol(
            rdir / "topol.top",
            ligand_itp_name=split_itp["mol_itp"].name,
            ligand_molname=split_itp["molname"],
            ligand_atomtypes_itp=(
                split_itp["atomtypes_itp"].name if split_itp["atomtypes_itp"] is not None else None
            ),
            posre_itp_name=posre_name,
        )
        print(f"[{cfg.model_name}] 2/5 Ligand {resname} parameterized ({cfg.ligand_ff}) & merged", flush=True)

        run_checked(
            [gmx_bin, "editconf", "-f", "complex.gro", "-o", "boxed.gro",
             "-c", "-d", str(cfg.md.box_padding_nm), "-bt", cfg.md.box_type],
            cwd=rdir, log_path=logs / "02_editconf.log",
        )
        run_checked(
            [gmx_bin, "solvate", "-cp", "boxed.gro", "-cs", "spc216.gro",
             "-o", "solv.gro", "-p", "topol.top"],
            cwd=rdir, log_path=logs / "03_solvate.log",
        )
        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["em"]), "-c", "solv.gro",
             "-p", "topol.top", "-o", "ions.tpr", "-maxwarn", "1"],
            cwd=rdir, log_path=logs / "04_grompp_ions.log",
        )
        run_checked(
            [gmx_bin, "genion", "-s", "ions.tpr", "-o", "solv_ions.gro", "-p", "topol.top",
             "-pname", cfg.md.cation, "-nname", cfg.md.anion, "-neutral", "-conc", str(cfg.md.ionic_strength_m)],
            cwd=rdir, stdin_text="SOL\n", log_path=logs / "05_genion.log",
        )
        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["em"]), "-c", "solv_ions.gro",
             "-p", "topol.top", "-o", "em.tpr"],
            cwd=rdir, log_path=logs / "06_grompp_em.log",
        )
        run_checked([gmx_bin, "mdrun", "-v", "-deffnm", "em"], cwd=rdir, log_path=logs / "07_em.log")

        ndx_probe = run_checked(
            [gmx_bin, "make_ndx", "-f", "em.gro", "-o", "tc_groups.ndx"],
            cwd=rdir,
            stdin_text="q\n",
        )
        existing_ids = [int(m) for m in re.findall(r"^\s*(\d+)\s+\S+\s*:", ndx_probe, re.MULTILINE)]
        next_idx = (max(existing_ids) + 1) if existing_ids else 0
        run_checked(
            [gmx_bin, "make_ndx", "-f", "em.gro", "-o", "tc_groups.ndx"],
            cwd=rdir,
            stdin_text=(
                f'"Protein" | "{resname}"\n'
                f"name {next_idx} Protein_{resname}\n"
                f"! {next_idx}\n"
                f"name {next_idx + 1} Non_Complex\n"
                "q\n"
            ),
            log_path=logs / "07b_make_ndx_tc.log",
        )

        use_gpu = detect_gpu_available(gmx_bin)
        print(f"[{cfg.model_name}] 3/5 Solvation, ions & EM complete | starting NVT/NPT (GPU={use_gpu})", flush=True)
        gpu_flags = ["-nb", "gpu", "-pme", "gpu", "-update", "gpu"] if use_gpu else []
        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["nvt"]), "-c", "em.gro",
             "-r", "em.gro", "-p", "topol.top", "-n", "tc_groups.ndx", "-o", "nvt.tpr"],
            cwd=rdir, log_path=logs / "08_grompp_nvt.log",
        )
        run_checked([gmx_bin, "mdrun", "-deffnm", "nvt", *gpu_flags], cwd=rdir, log_path=logs / "09_nvt.log")
        print(f"[{cfg.model_name}] 4/5 NVT equilibration complete | starting NPT", flush=True)

        run_checked(
            [gmx_bin, "grompp", "-f", str(mdp_files["npt"]), "-c", "nvt.gro",
             "-r", "nvt.gro", "-t", "nvt.cpt", "-p", "topol.top", "-n", "tc_groups.ndx", "-o", "npt.tpr"],
            cwd=rdir, log_path=logs / "10_grompp_npt.log",
        )
        run_checked([gmx_bin, "mdrun", "-deffnm", "npt", *gpu_flags], cwd=rdir, log_path=logs / "11_npt.log")
        print(f"[{cfg.model_name}] 5/5 NPT equilibration complete", flush=True)

    return npt_gro


def run_or_resume_production(
    work_dir: str | Path,
    cfg: PipelineConfig,
    gmx_bin: str = "gmx",
    max_hours: float = 11.5,
    use_gpu: bool | None = None,
) -> dict[str, Any]:
    """Run or checkpoint-resume production MD up to `cfg.md.production_ns`."""
    rdir = Path(work_dir)
    logs = rdir / "logs"
    logs.mkdir(exist_ok=True)
    tc_ndx = rdir / "tc_groups.ndx"
    tc_grps_str = (
        f"Protein_{(cfg.ligand_resname or 'LIG').strip().upper()} Non_Complex"
        if cfg.ligand_type == "small_molecule" and tc_ndx.is_file()
        else "System"
    )
    mdp_files = render_mdp_files(rdir / "mdp", cfg.md, tc_grps=tc_grps_str)

    prod_tpr = rdir / "md_prod.tpr"
    prod_cpt = rdir / "md_prod.cpt"
    target_ps = cfg.md.production_ns * 1000.0

    if not prod_tpr.is_file():
        grompp_prod = [
            gmx_bin, "grompp", "-f", str(mdp_files["md_prod"]), "-c", "npt.gro",
            "-t", "npt.cpt", "-p", "topol.top", "-o", "md_prod.tpr",
        ]
        if tc_ndx.is_file():
            grompp_prod.extend(["-n", str(tc_ndx)])
        run_checked(grompp_prod, cwd=rdir, log_path=logs / "12_grompp_prod.log")
    else:
        tpr_dump = run_checked([gmx_bin, "dump", "-s", str(prod_tpr)], cwd=rdir)
        dt_ps, existing_nsteps = parse_gmx_dump_tpr_settings(tpr_dump)
        expected_nsteps = round(target_ps / dt_ps)
        if existing_nsteps < expected_nsteps:
            extended_tpr = rdir / "md_prod_extended.tpr"
            run_checked(
                [gmx_bin, "convert-tpr", "-s", str(prod_tpr), "-o", str(extended_tpr), "-until", str(target_ps)],
                cwd=rdir, log_path=logs / "12b_extend_tpr.log",
            )
            shutil.move(extended_tpr, prod_tpr)

    tpr_dump = run_checked([gmx_bin, "dump", "-s", str(prod_tpr)], cwd=rdir)
    dt_ps, _ = parse_gmx_dump_tpr_settings(tpr_dump)
    current_ns = 0.0
    if prod_cpt.is_file():
        cpt_dump = run_checked([gmx_bin, "dump", "-cp", str(prod_cpt)], cwd=rdir)
        current_ns = parse_gmx_dump_checkpoint_step(cpt_dump) * dt_ps / 1000.0

    gpu = detect_gpu_available(gmx_bin) if use_gpu is None else bool(use_gpu)
    if current_ns < cfg.md.production_ns - 1e-6:
        print(
            f"[{cfg.model_name}] Running production MD: {current_ns:.2f} -> {cfg.md.production_ns:.2f} ns (GPU={gpu})",
            flush=True,
        )
        cmd: list[str | Path] = [
            gmx_bin, "mdrun", "-s", "md_prod.tpr", "-deffnm", "md_prod",
            "-cpt", "15", "-maxh", f"{max_hours}", "-v",
        ]
        if prod_cpt.is_file():
            cmd.extend(["-cpi", "md_prod.cpt", "-cpo", "md_prod.cpt"])
        if gpu:
            cmd.extend(["-nb", "gpu", "-pme", "gpu", "-update", "gpu"])
        run_checked(cmd, cwd=rdir, log_path=logs / "13_mdrun_prod.log")
        print(f"[{cfg.model_name}] Production MD chunk finished", flush=True)

    prod_xtc = rdir / "md_prod.xtc"
    if not prod_xtc.is_file():
        part_xtcs = sorted(rdir.glob("md_prod.part*.xtc"))
        if part_xtcs:
            run_checked(
                [gmx_bin, "trjcat", "-f", *[p.name for p in part_xtcs], "-o", "md_prod.xtc", "-cat"],
                cwd=rdir,
                log_path=logs / "13b_trjcat_parts.log",
            )

    final_ns = current_ns
    if prod_cpt.is_file():
        cpt_dump = run_checked([gmx_bin, "dump", "-cp", str(prod_cpt)], cwd=rdir)
        final_ns = parse_gmx_dump_checkpoint_step(cpt_dump) * dt_ps / 1000.0

    restart_archive = rdir / "restart_state.tar.gz"
    if prod_cpt.is_file() and prod_tpr.is_file():
        with tarfile.open(restart_archive, "w:gz") as tf:
            tf.add(prod_tpr, arcname=prod_tpr.name)
            tf.add(prod_cpt, arcname=prod_cpt.name)

    return {
        "completed_ns": final_ns,
        "target_ns": cfg.md.production_ns,
        "is_complete": final_ns >= cfg.md.production_ns - 1e-6,
        "restart_archive": str(restart_archive) if restart_archive.is_file() else None,
    }
