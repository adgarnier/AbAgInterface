import argparse
import json
import os
import pandas as pd
from pathlib import Path
from utils import read_pdb_line, pqr2xyzr
import subprocess
import shutil
from cif_to_pdb import convert_cif_to_pdb

from constants import EXPOSED_DIR



class System:
    def __init__(self, fname, atoms, prot_dir):
        self.fname = fname
        self.atoms = atoms
        self.indices = {}
        self.surface_atoms = []
        self.prot_dir = prot_dir
        self.fpdb = f"{prot_dir}{fname}.pdb"
        self.fpqr = f"{prot_dir}{fname}.pqr"
        self.fxyzr = f"{prot_dir}{fname}.xyzr"
        self.fexposed = f"{prot_dir}{fname}_exposed.txt"

    def trim_xyzr(self, complex_pqr, complex_xyzr):
        self_xyzr = []
        idx = 0
        with open(complex_pqr) as f_pqr, open(complex_xyzr) as f_xyzr:
            for line_pqr, line_xyzr in zip(f_pqr, f_xyzr):
                chain, (_, resnumb), (_, anumb), (x, y, z), radius = read_pdb_line(
                    line_pqr, pqr=True
                )
                if chain in self.atoms and resnumb in self.atoms[chain]:
                    self_xyzr.append(line_xyzr)
                    self.indices[idx] = anumb
                    idx += 1

        with open(self.fxyzr, "w") as f:
            f.write("".join(self_xyzr))

    def get_surface_atoms(self):
        with open(self.fexposed) as f:
            for line in f:
                idx = line.strip()
                if idx:
                    idx = int(idx)
                    anumb = self.indices[idx]
                    self.surface_atoms.append(anumb)
        self.surface_atoms = set(self.surface_atoms)


def run_command(command, cwd=None):
    try:
        cmd = command
        proc = subprocess.run(
            cmd,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd,
        )
        return proc.stdout.decode("ascii")
    except subprocess.CalledProcessError as e:
        raise Exception(
            f"-> {command} <- did not run successfully\nMessage: {e.stdout.decode('ascii')}"
        )


def run_nanoshaper(systems: list, recalc: bool, complex_system=None):
    nanoshaper = shutil.which("NanoShaper") or shutil.which("nanoshaper")
    if not nanoshaper:
        raise RuntimeError("NanoShaper executable not found on PATH")
    if complex_system is None:
        complex_system = systems[0]

    for system in systems:
        print(system.fname)
        system.trim_xyzr(complex_system.fpqr, complex_system.fxyzr)
        if not os.path.isfile(system.fxyzr) or os.path.getsize(system.fxyzr) == 0:
            raise ValueError(
                f"No atoms were selected for {system.fname}; check that PDB2PQR "
                "preserved the requested chain IDs."
            )

        if os.path.isfile(system.fexposed) and not recalc:
            try:
                system.get_surface_atoms()
            except KeyError:
                print("STALE exposed indices; recalculating", system.fexposed)
                system.surface_atoms.clear()
            else:
                #print("SKIPPED", system.fexposed)
                continue

        cmd = f"""sed "s/__XYZRFILENAME__/{system.fxyzr.split('/')[-1]}/" template.prm > {system.prot_dir}conf.prm"""
        os.system(cmd)

        print("running NanoShaper")
        cmd = f'"{nanoshaper}" conf.prm'
        run_command(cmd, cwd=system.prot_dir)

        os.system(
            f"cp {system.prot_dir}exposedIndices.txt {system.fexposed}; rm -f {system.prot_dir}exposedIndices.txt"
        )
        system.get_surface_atoms()
    return


def get_pair_systems(idcode, chain_a, chain_b, cif_path):
    """Prepare a two-chain complex and its two isolated partners for NanoShaper."""
    pdb_input = convert_cif_to_pdb(cif_path)
    atom_lines_by_chain = {chain_a: {}, chain_b: {}}
    ter_lines_by_chain = {chain_a: [], chain_b: []}
    chain_res = {chain_a: [], chain_b: []}
    with open(pdb_input) as f:
        for line in f:
            if line.startswith("ATOM"):
                chain, (_, resnumb), _, _ = read_pdb_line(line)
                if chain in chain_res:
                    chain_res[chain].append(resnumb)
                    atom_lines_by_chain[chain].setdefault(resnumb, []).append(line)
            elif line.startswith("TER") and line[21].strip() in chain_res:
                # Keep chain terminators so PDB2PQR does not merge or split chains.
                ter_lines_by_chain[line[21].strip()].append(line)

    # CIF atom records can list residues out of sequence; PDB2PQR may split such chains.
    def residue_sort_key(resnumb):
        value = resnumb.strip()
        insertion_code = value[-1] if value and value[-1].isalpha() else ""
        number = value[:-1] if insertion_code else value
        return int(number), insertion_code

    pair_pdb = []
    for chain in (chain_a, chain_b):
        for resnumb in sorted(atom_lines_by_chain[chain], key=residue_sort_key):
            pair_pdb.extend(atom_lines_by_chain[chain][resnumb])
        pair_pdb.extend(ter_lines_by_chain[chain])
    pair_pdb.append("END\n")

    missing_chains = [chain for chain in (chain_a, chain_b) if not chain_res[chain]]
    if missing_chains:
        raise ValueError(
            f"Converted structure {pdb_input} is missing protein chains: "
            f"{missing_chains}"
        )

    chain_a_res = list(set(chain_res[chain_a]))
    chain_b_res = list(set(chain_res[chain_b]))
    prot_dir = f"{EXPOSED_DIR}/{idcode}/"
    complex_system = System(
        f"{idcode}_paircomplex_{chain_a}_{chain_b}",
        {chain_a: chain_a_res, chain_b: chain_b_res},
        prot_dir,
    )
    partner_a = System(
        f"{idcode}_pair_{chain_a}_{chain_b}_partner_{chain_a}",
        {chain_a: chain_a_res},
        prot_dir,
    )
    partner_b = System(
        f"{idcode}_pair_{chain_a}_{chain_b}_partner_{chain_b}",
        {chain_b: chain_b_res},
        prot_dir,
    )

    pair_pdb_content = "".join(pair_pdb)
    pdb_input_changed = not os.path.isfile(complex_system.fpdb)
    if not pdb_input_changed:
        with open(complex_system.fpdb) as f:
            pdb_input_changed = f.read() != pair_pdb_content
    if pdb_input_changed:
        with open(complex_system.fpdb, "w") as f:
            f.write(pair_pdb_content)

    pdb2pqr_err = False
    pqr_needs_update = pdb_input_changed or not os.path.isfile(complex_system.fpqr)
    if not pqr_needs_update:
        pqr_needs_update = os.path.getmtime(complex_system.fpdb) > os.path.getmtime(
            complex_system.fpqr
        )
    if pqr_needs_update:

        cmd = f"""
        pdb2pqr --ff=AMBER --keep-chain --noopt --nodebump {complex_system.fpdb} {complex_system.fpqr};
        if [ -f {complex_system.fpqr} ];
        then
            grep "ATOM" {complex_system.fpqr} > {prot_dir}/tmp.pqr;
            mv {prot_dir}/tmp.pqr {complex_system.fpqr};
        fi
        """
        stdout = run_command(cmd)
        if not os.path.isfile(complex_system.fpqr):
            pdb2pqr_err = stdout
    else:
        print(f"SKIPPING pdb2pqr run of {complex_system.fpdb}")

    return complex_system, partner_a, partner_b, pdb2pqr_err, pqr_needs_update


def get_pair_interfaces(
    atom_res,
    complex_system,
    partner_a,
    partner_b,
    contact_cutoff=5.0,
    use_contact_filter=True,
    use_burial_filter=True,
):
    """Select interface atoms using the enabled contact and burial filters."""
    if use_contact_filter and contact_cutoff <= 0:
        raise ValueError("contact_cutoff must be greater than zero")

    chain_a = next(iter(partner_a.atoms))
    chain_b = next(iter(partner_b.atoms))
    coords = {}
    with open(complex_system.fpqr) as f:
        for line in f:
            if line.startswith("ATOM "):
                chain, _, (aname, anumb), (x, y, z) = read_pdb_line(line)
                coords[anumb] = (chain, (x, y, z))

    atoms_a = [atom for atom, details in coords.items() if details[0] == chain_a]
    atoms_b = [atom for atom, details in coords.items() if details[0] == chain_b]
    if not atoms_a or not atoms_b:
        raise ValueError(f"No atom coordinates found for chains {chain_a} and {chain_b}")

    if use_contact_filter:
        from scipy.spatial import cKDTree

        atom_pairs = cKDTree([coords[atom][1] for atom in atoms_a]).query_ball_tree(
            cKDTree([coords[atom][1] for atom in atoms_b]), contact_cutoff
        )
        contact_a = {atoms_a[i] for i, neighbors in enumerate(atom_pairs) if neighbors}
        contact_b = {atoms_b[j] for neighbors in atom_pairs for j in neighbors}
    else:
        contact_a = set()
        contact_b = set()

    if use_burial_filter:
        buried_a = partner_a.surface_atoms - complex_system.surface_atoms
        buried_b = partner_b.surface_atoms - complex_system.surface_atoms
    else:
        buried_a = set(atoms_a)
        buried_b = set(atoms_b)

    interface_a = buried_a & contact_a if use_contact_filter else buried_a
    interface_b = buried_b & contact_b if use_contact_filter else buried_b

    def residues_for(atom_ids):
        return sorted({tuple(atom_res[atom_id][:3]) for atom_id in atom_ids})

    return (
        interface_a,
        interface_b,
        residues_for(interface_a),
        residues_for(interface_b),
        contact_a,
        contact_b,
        buried_a if use_burial_filter else set(),
        buried_b if use_burial_filter else set(),
    )


def run_pair_workflow(
    df_pairs,
    output_path=None,
    contact_cutoff=5.0,
    use_contact_filter=True,
    use_burial_filter=True,
):
    """Run solvent-surface interface calculations for generic CIF chain pairs."""
    project_root = Path(__file__).resolve().parents[1]
    records = []
    skipped_pairs = []
    for i, pair in df_pairs.iterrows():
        idcode = str(pair["idcode"])
        chain_a = str(pair["chain_a"])
        chain_b = str(pair["chain_b"])
        cif_path = Path(pair["cif_path"])
        if not cif_path.is_absolute():
            cif_path = project_root / cif_path

        print(f"{i}: {idcode} chains {chain_a}, {chain_b}")
        prot_dir = Path(EXPOSED_DIR) / idcode
        prot_dir.mkdir(parents=True, exist_ok=True)
        (
            complex_system,
            partner_a,
            partner_b,
            pdb2pqr_err,
            pqr_recalculated,
        ) = get_pair_systems(idcode, chain_a, chain_b, cif_path)
        if pdb2pqr_err:
            print(f"PDB2PQR failed for {idcode}: {pdb2pqr_err}")
            skipped_pairs.append(f"{idcode}_{chain_a}_{chain_b}")
            continue

        atom_res, recalc = pqr2xyzr(complex_system.fpqr, complex_system.fxyzr, 0)
        recalc = recalc or pqr_recalculated
        if use_burial_filter:
            run_nanoshaper(
                [complex_system, partner_a, partner_b], recalc, complex_system
            )
        (
            chain_a_atoms,
            chain_b_atoms,
            chain_a_residues,
            chain_b_residues,
            chain_a_contact_atoms,
            chain_b_contact_atoms,
            chain_a_buried_atoms,
            chain_b_buried_atoms,
        ) = get_pair_interfaces(
            atom_res,
            complex_system,
            partner_a,
            partner_b,
            contact_cutoff,
            use_contact_filter,
            use_burial_filter,
        )

        record = pair.to_dict()
        record["chain_a_interface_atoms"] = sorted(chain_a_atoms)
        record["chain_b_interface_atoms"] = sorted(chain_b_atoms)
        record["chain_a_interface_residues"] = chain_a_residues
        record["chain_b_interface_residues"] = chain_b_residues
        record["chain_a_buried_surface_atoms"] = sorted(chain_a_buried_atoms)
        record["chain_b_buried_surface_atoms"] = sorted(chain_b_buried_atoms)
        record["chain_a_contact_atoms"] = sorted(chain_a_contact_atoms)
        record["chain_b_contact_atoms"] = sorted(chain_b_contact_atoms)
        record["interface_contact_cutoff_angstrom"] = (
            contact_cutoff if use_contact_filter else None
        )
        record["interface_used_contact_filter"] = use_contact_filter
        record["interface_used_burial_filter"] = use_burial_filter
        records.append(record)

    if output_path is None:
        output_path = project_root / "data" / "interface_buried_pairs.pickle"
    else:
        output_path = Path(output_path)
        if not output_path.is_absolute():
            output_path = Path.cwd() / output_path

    # Write both formats: pickle for same-environment Python work and readable JSON for Docker.
    if output_path.suffix.lower() == ".json":
        json_path = output_path
        pickle_path = output_path.with_suffix(".pickle")
    else:
        pickle_path = output_path
        json_path = output_path.with_suffix(".json")

    output_df = pd.DataFrame(records)
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_pickle(pickle_path)
    with json_path.open("w") as json_file:
        # Write one compact JSON record per pair for easy scanning and diffs.
        for record in records:
            json.dump(record, json_file, separators=(",", ":"), default=_json_default)
            json_file.write("\n")
    # Summarize completed interfaces and provide absolute output locations.
    atoms_a = sum(len(record["chain_a_interface_atoms"]) for record in records)
    atoms_b = sum(len(record["chain_b_interface_atoms"]) for record in records)
    residues_a = sum(len(record["chain_a_interface_residues"]) for record in records)
    residues_b = sum(len(record["chain_b_interface_residues"]) for record in records)
    print("\nInterface calculation summary")
    print(f"Pairs in input: {len(df_pairs)}")
    print(f"Pairs processed: {len(records)}")
    print(f"Pairs skipped: {len(skipped_pairs)}")
    print(f"Contact filter enabled: {use_contact_filter}")
    print(f"NanoShaper burial filter enabled: {use_burial_filter}")
    print(f"Interface atoms: chain A {atoms_a}; chain B {atoms_b}")
    print(f"Interface residues: chain A {residues_a}; chain B {residues_b}")
    if skipped_pairs:
        print("Skipped pairs: " + ", ".join(skipped_pairs))
    print(f"Pickle output: {pickle_path.resolve()}")
    print(f"JSON output:   {json_path.resolve()}")


def _json_default(value):
    """Convert NumPy scalar values in pandas rows to standard JSON values."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot convert {type(value).__name__} to JSON")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate contact interfaces for generic CIF chain pairs."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Pair-index pickle with idcode, chain_a, chain_b, and cif_path columns",
    )
    parser.add_argument(
        "--output",
        help="Output base path; writes both a pickle and readable JSON file",
    )
    parser.add_argument(
        "--contact-cutoff",
        type=float,
        default=5.0,
        help="Inter-chain atom distance in angstroms for the contact interface",
    )
    parser.add_argument(
        "--no-contact-filter",
        action="store_true",
        help="Do not restrict interface atoms by inter-chain distance",
    )
    parser.add_argument(
        "--no-burial-filter",
        action="store_true",
        help="Do not restrict interface atoms to NanoShaper-buried atoms",
    )
    args = parser.parse_args()

    input_df = pd.read_pickle(args.input)
    pair_columns = {"idcode", "chain_a", "chain_b", "cif_path"}
    missing_columns = pair_columns - set(input_df.columns)
    if missing_columns:
        parser.error(
            "input must be a generic chain-pair index; missing columns: "
            + ", ".join(sorted(missing_columns))
        )
    run_pair_workflow(
        input_df,
        args.output,
        args.contact_cutoff,
        use_contact_filter=not args.no_contact_filter,
        use_burial_filter=not args.no_burial_filter,
    )
