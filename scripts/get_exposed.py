import argparse
import json
import os
import pandas as pd
from glob import glob
from pathlib import Path
from utils import read_pdb_line, get_sabdab_details, pqr2xyzr
import subprocess
import shutil
from cif_to_pdb import convert_cif_to_pdb

from constants import EXPOSED_DIR, RAW_STRUCTURES_DIR


def iterate_prots(df_fname):
    # b, e = 8500, 9000
    df = pd.read_pickle(df_fname)  # .iloc[8500:]
    # print(b, e)
    print(f"CDRs: {len(df)}\tAbAg: {len(df)/6}")
    for i, row in df.iterrows():
        yield row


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


def get_pdb_input(idcode, ab_chains, antigen_chains):
    """Convert a matching CIF to PDB, or use the existing raw PDB as fallback."""
    required_chains = {
        str(chain) for chain in ab_chains if pd.notna(chain)
    } | set(antigen_chains)
    cif_paths = sorted(glob(f"{RAW_STRUCTURES_DIR}/full_structure_cif/{idcode}.cif"))
    # cif_paths = sorted(glob(f"{RAW_STRUCTURES_DIR}/cif/{idcode}_*_*.cif"))
    matching_pdbs = []

    for cif_path in cif_paths:
        pdb_path = convert_cif_to_pdb(cif_path)
        pdb_chains = set()
        with open(pdb_path) as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    chain = line[21].strip()
                    if chain:
                        pdb_chains.add(chain)
        if required_chains.issubset(pdb_chains):
            matching_pdbs.append(pdb_path)

    if len(matching_pdbs) == 1:
        print(f"Using converted CIF structure: {matching_pdbs[0]}")
        return matching_pdbs[0]
    if len(matching_pdbs) > 1:
        raise ValueError(
            f"Multiple CIF files for {idcode} contain chains "
            f"{sorted(required_chains)}: {matching_pdbs}"
        )

    raw_pdb = Path(RAW_STRUCTURES_DIR) / f"{idcode}.pdb"
    if raw_pdb.is_file():
        if cif_paths:
            print(
                f"No matching CIF for {idcode} contains chains "
                f"{sorted(required_chains)}; using existing PDB: {raw_pdb}"
            )
        else:
            print(f"No CIF found for {idcode}; using existing PDB: {raw_pdb}")
        return raw_pdb

    raise FileNotFoundError(
        f"No CIF or raw PDB for {idcode} contains the required chains "
        f"{sorted(required_chains)}"
    )


def get_systems(idcode, cdr_atoms, antigen_chains, cdr_chain, ab_chains, cdr_numb):
    complex_pdb = []
    ab_cdr_atoms = []
    chain_res = {}
    pdb_input = get_pdb_input(idcode, ab_chains, antigen_chains)
    with open(pdb_input) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            (
                chain,
                (resname, resnumb),
                (aname, anumb),
                (x, y, z),
            ) = read_pdb_line(line)

            if chain not in chain_res:
                chain_res[chain] = []
            chain_res[chain].append(resnumb)

            if anumb in cdr_atoms and resnumb not in ab_cdr_atoms:
                ab_cdr_atoms.append(resnumb)

            if chain in ab_chains or chain in antigen_chains:
                complex_pdb.append(line)

    if ab_chains[0] != ab_chains[0] or ab_chains[1] != ab_chains[1]:
        otherab_chain = ""
        chains = ab_chains[0] if ab_chains[1] != ab_chains[1] else ab_chains[1]
    else:
        chains = "".join(ab_chains)
        otherab_chain = chains.replace(cdr_chain, "").strip()

    f_complex = f"{idcode}_complex_{chains}_{antigen_chains}"  # antibody + antigen
    f_chaincomplex = f"{idcode}_chaincomplex_{cdr_chain}_{antigen_chains}"  # one antibody chain + antigen
    f_cdrcomplex = f"{idcode}_cdrcomplex_{cdr_chain}{cdr_numb}_{antigen_chains}"  # one CDR + antigen
    f_antibody = f"{idcode}_antibody_{chains}"  # only antibody
    f_antigen = f"{idcode}_antigen_{antigen_chains}"  # only antigen

    prot_dir = f"{EXPOSED_DIR}/{idcode}/"

    ab_ag_complex = System(
        f_complex,
        {
            chain: list(set(chain_res[chain]))
            for chain in antigen_chains + cdr_chain + otherab_chain
        },
        prot_dir,
    )
    cdrchain_ag_complex = System(
        f_chaincomplex,
        {chain: list(set(chain_res[chain])) for chain in antigen_chains + cdr_chain},
        prot_dir,
    )
    cdr_ag_complex = System(
        f_cdrcomplex,
        dict(
            {chain: list(set(chain_res[chain])) for chain in antigen_chains},
            **{cdr_chain: ab_cdr_atoms},
        ),
        prot_dir,
    )
    # cdrchain = System(f_cdrchain, {cdr_chain: ab_cdrchain_res})
    antibody = System(
        f_antibody,
        {chain: list(set(chain_res[chain])) for chain in cdr_chain + otherab_chain},
        prot_dir,
    )
    antigen = System(
        f_antigen,
        {chain: list(set(chain_res[chain])) for chain in antigen_chains},
        prot_dir,
    )

    pdb2pqr_err = False
    if not os.path.isfile(ab_ag_complex.fpqr):
        with open(ab_ag_complex.fpdb, "w") as f:
            f.write("".join(complex_pdb))

        cmd = f"""
        pdb2pqr --ff=AMBER --keep-chain --noopt --nodebump {ab_ag_complex.fpdb} {ab_ag_complex.fpqr};
        if [ -f {ab_ag_complex.fpqr} ];
        then 
            grep "ATOM" {ab_ag_complex.fpqr} > {prot_dir}/tmp.pqr;
            mv {prot_dir}/tmp.pqr {ab_ag_complex.fpqr};
        fi
        """
        stdout = run_command(cmd)

        # check if pdb2pqr crashed
        if not os.path.isfile(ab_ag_complex.fpqr):
            pdb2pqr_err = stdout
    else:
        print(f"SKIPPING pdb2pqr run of {ab_ag_complex.fpdb}")

    return (
        ab_ag_complex,
        cdrchain_ag_complex,
        cdr_ag_complex,
        antibody,
        antigen,
        pdb2pqr_err,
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


def get_pair_interfaces(atom_res, complex_system, partner_a, partner_b):
    """Find atoms exposed on each isolated chain but buried in the complex."""
    chain_a_atoms = partner_a.surface_atoms - complex_system.surface_atoms
    chain_b_atoms = partner_b.surface_atoms - complex_system.surface_atoms

    def residues_for(atom_ids):
        return sorted({tuple(atom_res[atom_id][:3]) for atom_id in atom_ids})

    return (
        chain_a_atoms,
        chain_b_atoms,
        residues_for(chain_a_atoms),
        residues_for(chain_b_atoms),
    )


def run_pair_workflow(df_pairs, output_path=None):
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
        run_nanoshaper(
            [complex_system, partner_a, partner_b], recalc, complex_system
        )
        (
            chain_a_atoms,
            chain_b_atoms,
            chain_a_residues,
            chain_b_residues,
        ) = get_pair_interfaces(atom_res, complex_system, partner_a, partner_b)

        record = pair.to_dict()
        record["chain_a_interface_atoms"] = sorted(chain_a_atoms)
        record["chain_b_interface_atoms"] = sorted(chain_b_atoms)
        record["chain_a_interface_residues"] = chain_a_residues
        record["chain_b_interface_residues"] = chain_b_residues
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


def get_interfaces(atom_res):
    ag_ab_interface = antigen.surface_atoms - ab_ag_complex.surface_atoms
    ag_cdrchain_interface = antigen.surface_atoms - cdrchain_ag_complex.surface_atoms
    ag_cdr_interface = antigen.surface_atoms - cdr_ag_complex.surface_atoms
    ab_ag_interface = antibody.surface_atoms - ab_ag_complex.surface_atoms
    ag_interface = antigen.surface_atoms

    ag_ab_interface_res = [atom_res[i] for i in ag_ab_interface]
    ag_cdrchain_interface_res = [atom_res[i] for i in ag_cdrchain_interface]
    ag_cdr_interface_res = [atom_res[i] for i in ag_cdr_interface]
    ab_ag_interface_res = [atom_res[i] for i in ab_ag_interface]
    ag_interface_res = [atom_res[i] for i in ag_interface]

    # print(set(ag_ab_interface_res))
    # print(set(ag_cdrchain_interface_res))
    # print(set(ag_cdr_interface_res))
    # print(set(ab_ag_interface_res))
    # exit()

    return (
        (ag_ab_interface, ag_ab_interface_res),
        (ag_cdrchain_interface, ag_cdrchain_interface_res),
        (ag_cdr_interface, ag_cdr_interface_res),
        (ab_ag_interface, ab_ag_interface_res),
        (ag_interface, ag_interface_res),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate buried-surface interfaces from CDR or generic pair data."
    )
    parser.add_argument(
        "--input",
        help="Input pickle; generic pair data needs idcode, chain_a, chain_b, and cif_path columns",
    )
    parser.add_argument(
        "--output",
        help="Output base path; generic pair mode writes both pickle and readable JSON",
    )
    args = parser.parse_args()

    f_epitopes = args.input or "../data/cdr_epitope.pickle"
    input_df = pd.read_pickle(f_epitopes)
    pair_columns = {"idcode", "chain_a", "chain_b", "cif_path"}
    if pair_columns.issubset(input_df.columns):
        run_pair_workflow(input_df, args.output)
        raise SystemExit(0)

    df_sabdab_all = get_sabdab_details()

    new_df = []
    c = 0
    skipped_nonprotein = 0
    skipped_pdb2pqr = 0
    skipped_special_case = 0
    pdb2pqr_fails = "PDB2PQR_FAILS"
    os.system(f"rm -f {pdb2pqr_fails}")
    for prot in iterate_prots(f_epitopes):
        c += 1
        print(c)

        ab_chain_type = prot["chain_type"]
        if prot["chain_type"] == "K":
            ab_chain_type = "L"

        df_sabdab_prot = df_sabdab_all.query(
            f"pdb == '{prot['idcode']}' and {ab_chain_type}chain == '{prot['chainID']}'"
        )
        antigen_type = df_sabdab_prot["antigen_type"].values[0]
        antigen_chains = df_sabdab_prot["antigen_chain"].values[0].replace(" | ", "")
        if "protein" not in antigen_type:
            print("IGNORING:", antigen_type)
            skipped_nonprotein += 1
            continue

        antibody_chains = df_sabdab_prot[["Hchain", "Lchain"]].values[0]

        if prot["idcode"] == "4cc8" and antigen_chains == "G":
            print("IGNORING 4cc8")
            skipped_special_case += 1
            continue

        prot_dir = f'{EXPOSED_DIR}/{prot["idcode"]}/'
        if not os.path.isdir(prot_dir):
            os.mkdir(prot_dir)

        (
            ab_ag_complex,
            cdrchain_ag_complex,
            cdr_ag_complex,
            antibody,
            antigen,
            pdb2pqr_err,
        ) = get_systems(
            prot["idcode"],
            prot["cdr_atoms"],
            antigen_chains,
            prot["chainID"],
            antibody_chains,
            prot["cdr"],
        )

        if pdb2pqr_err:
            print(pdb2pqr_err)
            with open(pdb2pqr_fails, "a") as f:
                f.write(f"{prot['idcode']}\n")
            skipped_pdb2pqr += 1
            continue

        if not antigen.atoms:
            print(antigen)
            print(antigen.atoms)
            print("IGNORING:", prot)
            exit()
            continue

        atom_res, recalc = pqr2xyzr(
            ab_ag_complex.fpqr, ab_ag_complex.fxyzr, prot["cdr"]
        )

        run_nanoshaper(
            [ab_ag_complex, cdrchain_ag_complex, cdr_ag_complex, antibody, antigen],
            recalc,
        )

        (
            (ag_ab_interface, ag_ab_interface_res),
            (ag_cdrchain_interface, ag_cdrchain_interface_res),
            (ag_cdr_interface, ag_cdr_interface_res),
            (ab_ag_interface, ab_ag_interface_res),
            (ag_interface, ag_interface_res),
        ) = get_interfaces(atom_res)

        prot["ag_ab_interface"] = ag_ab_interface  # Ag residues interfacing with the Ab
        prot[
            "ag_cdrchain_interface"
        ] = ag_cdrchain_interface  # Ab residues interfacing with one Ab chain
        prot[
            "ag_cdr_interface"
        ] = ag_cdr_interface  # Ag residues interfacing with one CDR
        prot["ab_ag_interface"] = ab_ag_interface  # Ab residues interfacing with the Ag
        prot["ag_interface"] = ag_interface

        prot["ag_ab_interface_res"] = ag_ab_interface_res
        prot["ag_cdrchain_interface_res"] = ag_cdrchain_interface_res
        prot["ag_cdr_interface_res"] = ag_cdr_interface_res
        prot["ab_ag_interface_res"] = ab_ag_interface_res
        prot["ag_interface_res"] = ag_interface_res

        new_df.append(prot.to_dict())

    print(c)

    df = pd.DataFrame(new_df)
    output_path = Path("../data/epitope_buried_.pickle").resolve()
    df.to_pickle(output_path)
    ag_atoms = sum(len(record["ag_ab_interface"]) for record in new_df)
    ab_atoms = sum(len(record["ab_ag_interface"]) for record in new_df)
    ag_residues = sum(
        len({tuple(res[:3]) for res in record["ag_ab_interface_res"]})
        for record in new_df
    )
    ab_residues = sum(
        len({tuple(res[:3]) for res in record["ab_ag_interface_res"]})
        for record in new_df
    )
    print("\nCDR interface calculation summary")
    print(f"Input rows: {len(input_df)}")
    print(f"Rows processed: {len(new_df)}")
    print(
        "Rows skipped: "
        f"{skipped_nonprotein + skipped_pdb2pqr + skipped_special_case} "
        f"(non-protein antigen: {skipped_nonprotein}; "
        f"PDB2PQR failures: {skipped_pdb2pqr}; "
        f"excluded 4cc8 case: {skipped_special_case})"
    )
    print(f"Interface atoms: antigen {ag_atoms}; antibody {ab_atoms}")
    print(f"Interface residues: antigen {ag_residues}; antibody {ab_residues}")
    print(f"Output pickle: {output_path}")
