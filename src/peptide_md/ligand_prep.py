"""Small-molecule ligand extraction, GAFF2/acpype parameterization, and GROMACS merging."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Any

from peptide_md.runner import run_checked


def sanitize_and_split_ligand_itp(
    itp_path: str | Path,
    out_dir: str | Path,
    prefix: str = "LIG",
) -> dict[str, Any]:
    """Extract `[ atomtypes ]` from an ACPYPE/CGenFF `.itp` and detect `[ moleculetype ]` name.

    GROMACS requires all `[ atomtypes ]` directives to appear before the first
    `[ moleculetype ]` in `topol.top`. Splitting `[ atomtypes ]` into a dedicated
    file prevents `gmx grompp` `Invalid order for directive atomtypes` errors.
    """
    src = Path(itp_path)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    stem = prefix.strip() or "LIG"

    atomtype_lines: list[str] = []
    mol_lines: list[str] = []
    current_section: str | None = None
    molname: str | None = None
    expecting_molname = False

    sec_re = re.compile(r"^\s*\[\s*([A-Za-z0-9_]+)\s*\]")
    for ln in src.read_text(encoding="utf-8", errors="replace").splitlines():
        sec_m = sec_re.match(ln)
        if sec_m:
            current_section = sec_m.group(1).lower()
            expecting_molname = current_section == "moleculetype" and molname is None
            if current_section == "atomtypes":
                atomtype_lines.append(ln)
            else:
                mol_lines.append(ln)
            continue

        if current_section == "atomtypes":
            atomtype_lines.append(ln)
        else:
            mol_lines.append(ln)
            if expecting_molname:
                code = ln.split(";", 1)[0].strip()
                if code:
                    molname = code.split()[0]
                    expecting_molname = False

    if not molname:
        raise ValueError(f"Could not detect [ moleculetype ] name in {src}.")

    mol_itp = odir / f"{stem}_mol.itp"
    mol_itp.write_text("\n".join(mol_lines).strip() + "\n", encoding="utf-8")

    atomtypes_itp: Path | None = None
    has_atomtype_entries = any(
        ln.split(";", 1)[0].strip() and not sec_re.match(ln) for ln in atomtype_lines
    )
    if has_atomtype_entries:
        atomtypes_itp = odir / f"{stem}_atomtypes.itp"
        atomtypes_itp.write_text("\n".join(atomtype_lines).strip() + "\n", encoding="utf-8")

    return {
        "mol_itp": mol_itp,
        "atomtypes_itp": atomtypes_itp,
        "molname": molname,
    }


def extract_small_molecule_from_pdb(
    pdb_path: str | Path,
    resname: str,
    out_pdb: str | Path,
    chain: str | None = None,
    altloc: str = "A",
) -> Path:
    """Extract a specific small-molecule HETATM ligand residue from a PDB file."""
    src = Path(pdb_path)
    out = Path(out_pdb)
    out.parent.mkdir(parents=True, exist_ok=True)
    target_res = resname.strip().upper()
    if not target_res:
        raise ValueError("resname must be non-empty.")

    kept: list[str] = []
    seen_atoms: set[tuple[str, int, str]] = set()
    first_instance_key: tuple[str, int] | None = None

    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = raw[:6].strip()
        if rec == "ENDMDL":
            break
        if rec != "HETATM" or len(raw) < 54:
            continue
        atom_res = raw[17:20].strip().upper()
        if atom_res != target_res:
            continue
        chain_id = raw[21].strip() or "A"
        if chain is not None and chain_id != chain:
            continue
        alt = raw[16]
        if alt not in {" ", altloc}:
            continue
        try:
            resnum = int(raw[22:26].strip())
        except ValueError:
            continue

        # Take the first matching ligand copy if multiple crystallographic copies exist.
        if first_instance_key is None:
            first_instance_key = (chain_id, resnum)
        elif (chain_id, resnum) != first_instance_key:
            continue

        atom_name = raw[12:16].strip()
        key = (chain_id, resnum, atom_name)
        if key in seen_atoms:
            continue
        seen_atoms.add(key)
        kept.append(raw[:16] + " " + raw[17:])

    if not kept:
        raise ValueError(f"No HETATM records found for resname={target_res!r} in {src}.")

    kept.append("END")
    out.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return out


def _parse_gro_sections(gro_path: Path) -> tuple[str, list[str], str]:
    lines = gro_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 4:
        raise ValueError(f"Malformed .gro file (too few lines): {gro_path}")
    title = lines[0]
    try:
        n_atoms = int(lines[1].strip())
    except ValueError as exc:
        raise ValueError(f"Invalid atom count line in {gro_path}: {lines[1]!r}") from exc
    if len(lines) < 3 + n_atoms:
        raise ValueError(f"Truncated .gro file {gro_path}: expected {n_atoms} atom lines.")
    atom_lines = lines[2 : 2 + n_atoms]
    box_line = lines[2 + n_atoms]
    return title, atom_lines, box_line


def _renumber_gro_atom_line(line: str, serial_idx: int) -> str:
    if len(line) < 20:
        raise ValueError(f"Malformed .gro atom line: {line!r}")
    wrapped = ((serial_idx - 1) % 99999) + 1
    return line[:15] + f"{wrapped:5d}" + line[20:]


def merge_protein_and_ligand_gro(
    protein_gro: str | Path,
    ligand_gro: str | Path,
    output_gro: str | Path,
) -> Path:
    """Merge protein and parameterized ligand .gro files, renumbering atoms cleanly."""
    prot_title, prot_atoms, prot_box = _parse_gro_sections(Path(protein_gro))
    _, lig_atoms, _ = _parse_gro_sections(Path(ligand_gro))

    combined = prot_atoms + lig_atoms
    renumbered = [_renumber_gro_atom_line(ln, idx) for idx, ln in enumerate(combined, start=1)]
    out_lines = [prot_title, f"{len(renumbered):5d}", *renumbered, prot_box]

    out = Path(output_gro)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out


def inject_ligand_into_topol(
    topol_path: str | Path,
    ligand_itp_name: str,
    ligand_molname: str,
    ligand_atomtypes_itp: str | None = None,
    posre_itp_name: str | None = None,
) -> Path:
    """Insert ligand includes and molecule count into a GROMACS topol.top file."""
    top_file = Path(topol_path)
    lines = top_file.read_text(encoding="utf-8").splitlines()

    if ligand_atomtypes_itp:
        at_include = f'#include "{ligand_atomtypes_itp}"'
        if not any(at_include in ln for ln in lines):
            inserted_at = False
            new_lines: list[str] = []
            for ln in lines:
                new_lines.append(ln)
                if not inserted_at and "forcefield.itp" in ln:
                    new_lines.append("; Small-molecule ligand atomtypes")
                    new_lines.append(at_include)
                    inserted_at = True
            if not inserted_at:
                raise ValueError(f"Could not find forcefield.itp include in {top_file}.")
            lines = new_lines

    lig_include = f'#include "{ligand_itp_name}"'
    if not any(lig_include in ln for ln in lines):
        lig_block = ["; Small-molecule ligand topology", lig_include]
        if posre_itp_name:
            lig_block.extend(["#ifdef POSRES_LIG", f'#include "{posre_itp_name}"', "#endif"])

        inserted_lig = False
        new_lines = []
        water_or_system_re = re.compile(r'(#include\s+".*(?:tip3|tip4|spc|water).*\.itp"|^\[\s*system\s*\])', re.I)
        for ln in lines:
            if not inserted_lig and water_or_system_re.search(ln.strip()):
                new_lines.extend(lig_block)
                new_lines.append("")
                inserted_lig = True
            new_lines.append(ln)
        if not inserted_lig:
            raise ValueError(f"Could not locate water topology or [ system ] in {top_file}.")
        lines = new_lines

    mol_header_idx = next(
        (idx for idx, ln in enumerate(lines) if re.match(r"^\s*\[\s*molecules\s*\]", ln, re.I)),
        None,
    )
    if mol_header_idx is None:
        raise ValueError(f"No [ molecules ] section found in {top_file}.")

    mol_token_re = re.compile(rf"^\s*{re.escape(ligand_molname)}\s+\d+\b")
    already_listed = any(mol_token_re.match(ln) for ln in lines[mol_header_idx + 1 :])
    if not already_listed:
        lines.append(f"{ligand_molname:<18} 1")

    top_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return top_file


def _normalize_ligand_resname(gro_path: Path, itp_path: Path, resname: str) -> None:
    """Force consistent ligand residue naming in ACPYPE .gro and .itp files."""
    res = resname.strip().upper()[:5] or "LIG"
    # Update .gro columns 5..10 (residue name field) on every atom line
    title, atom_lines, box_line = _parse_gro_sections(gro_path)
    norm_atoms = [ln[:5] + f"{res:<5}" + ln[10:] for ln in atom_lines]
    gro_path.write_text("\n".join([title, f"{len(norm_atoms):5d}", *norm_atoms, box_line]) + "\n", encoding="utf-8")

    # Update [ atoms ] residue column (4th token) in .itp
    sec_re = re.compile(r"^\s*\[\s*([A-Za-z0-9_]+)\s*\]")
    in_atoms = False
    out_lines: list[str] = []
    for ln in itp_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = sec_re.match(ln)
        if m:
            in_atoms = m.group(1).lower() == "atoms"
            out_lines.append(ln)
            continue
        if in_atoms:
            code, *comment = ln.split(";", 1)
            toks = code.split()
            if len(toks) >= 7 and toks[0].isdigit():
                toks[3] = res
                rebuilt = (
                    f"{int(toks[0]):6d} {toks[1]:>6s} {int(toks[2]):5d} {toks[3]:<5s} "
                    f"{toks[4]:>5s} {int(toks[5]):5d} {toks[6]:>10s}"
                    + (" " + " ".join(toks[7:]) if len(toks) > 7 else "")
                )
                if comment:
                    rebuilt += " ;" + comment[0]
                out_lines.append(rebuilt)
                continue
        out_lines.append(ln)
    itp_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def parameterize_ligand_acpype(
    ligand_input: str | Path,
    out_dir: str | Path,
    net_charge: int = 0,
    atom_type: str = "gaff2",
    charge_method: str = "bcc",
    resname: str = "LIG",
) -> dict[str, Path]:
    """Generate GROMACS ligand topology and coordinates using ACPYPE/AmberTools.

    If `ligand_input` is a `.pdb`, prefers OpenBabel (`-p 7.4`) to assign physiological
    protonation & bond orders cleanly before invoking `acpype`, falling back to RDKit.
    """
    src = Path(ligand_input).resolve()
    target_dir = Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    basename = resname.strip().upper() or "LIG"

    acpype_input = src
    if src.suffix.lower() == ".pdb":
        sdf_path = target_dir / f"{basename}_withH.sdf"
        if shutil.which("obabel") is not None:
            run_checked(
                ["obabel", "-ipdb", str(src), "-osdf", "-O", str(sdf_path), "-p", "7.4"],
                cwd=target_dir,
                log_path=target_dir / "obabel_protonate.log",
            )
            if sdf_path.is_file() and sdf_path.stat().st_size > 0:
                acpype_input = sdf_path
        if acpype_input == src:
            try:
                from rdkit import Chem

                mol = Chem.MolFromPDBFile(str(src), removeHs=False, sanitize=True)
                if mol is not None:
                    mol_h = Chem.AddHs(mol, addCoords=True)
                    writer = Chem.SDWriter(str(sdf_path))
                    writer.write(mol_h)
                    writer.close()
                    acpype_input = sdf_path
            except ImportError:
                pass

    cmd = [
        "acpype",
        "-i",
        str(acpype_input),
        "-c",
        charge_method,
        "-a",
        atom_type,
        "-n",
        str(int(net_charge)),
        "-b",
        basename,
    ]
    run_checked(cmd, cwd=target_dir, log_path=target_dir / "acpype.log")

    acpype_dir = target_dir / f"{basename}.acpype"
    if not acpype_dir.is_dir():
        raise FileNotFoundError(f"Expected ACPYPE output directory not found: {acpype_dir}")

    gro = next(acpype_dir.glob("*_GMX.gro"), None)
    itp = next(acpype_dir.glob("*_GMX.itp"), None)
    posre = next(acpype_dir.glob("posre_*.itp"), None)
    if gro is None or itp is None:
        raise FileNotFoundError(f"Missing *_GMX.gro or *_GMX.itp in {acpype_dir}")

    _normalize_ligand_resname(gro, itp, basename)

    result: dict[str, Path] = {"gro": gro, "itp": itp}
    if posre is not None:
        result["posre_itp"] = posre
    return result
