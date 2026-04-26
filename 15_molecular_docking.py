"""
TODO-12: Molecular docking validation
AutoDock Vina docking of Pexidartinib/CSF1R, Dasatinib/CSF1R, Galunisertib/TGFBR1
"""
import matplotlib
matplotlib.use('Agg')

import os
import subprocess
import tempfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from Bio.PDB import PDBParser, PDBIO, Select
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from meeko import MoleculePreparation, PDBQTWriterLegacy
from vina import Vina

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'docking')
RESULT_DIR = os.path.join(BASE_DIR, 'results', 'Molecular_Docking')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

DPI = 600
EXHAUSTIVENESS = 32
NUM_MODES = 9
RANDOM_SEED = 42
BOX_SIZE = 25  # Angstroms, each dimension

DOCKING_JOBS = [
    {
        'drug': 'Pexidartinib',
        'target': 'CSF1R',
        'pdb_id': '4R7H',
        'ligand_resname': 'P31',
        'smiles': None,  # will extract from PDB or use PubChem
        'pubchem_cid': 25151352,
        'is_redocking': True,
    },
    {
        'drug': 'Dasatinib',
        'target': 'CSF1R',
        'pdb_id': '4R7H',
        'ligand_resname': 'P31',
        'smiles': None,
        'pubchem_cid': 3062316,
        'is_redocking': False,
    },
    {
        'drug': 'Galunisertib',
        'target': 'TGFBR1',
        'pdb_id': '3TZM',
        'ligand_resname': '085',
        'smiles': None,
        'pubchem_cid': 9911830,
        'is_redocking': False,
    },
]


def download_pdb(pdb_id, out_dir):
    """Download PDB file from RCSB."""
    out_path = os.path.join(out_dir, f'{pdb_id}.pdb')
    if os.path.exists(out_path):
        print(f"    {pdb_id}.pdb already exists")
        return out_path
    import urllib.request
    url = f'https://files.rcsb.org/download/{pdb_id}.pdb'
    print(f"    Downloading {pdb_id} from RCSB...")
    urllib.request.urlretrieve(url, out_path)
    return out_path


class ProteinSelect(Select):
    """Select only protein atoms (no water, no ligands)."""
    def accept_residue(self, residue):
        return residue.id[0] == ' '  # standard residues only


def get_ligand_center(pdb_path, ligand_resname):
    """Get center of mass of co-crystallized ligand for grid box."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_path)
    coords = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.get_resname() == ligand_resname:
                    for atom in residue:
                        coords.append(atom.get_vector().get_array())
    if not coords:
        raise ValueError(f"Ligand {ligand_resname} not found in {pdb_path}")
    center = np.mean(coords, axis=0)
    return center.tolist()


def extract_ligand_pdb(pdb_path, ligand_resname, out_path):
    """Extract co-crystallized ligand atoms to a separate PDB file."""
    with open(pdb_path) as f, open(out_path, 'w') as out:
        for line in f:
            if line.startswith('HETATM'):
                resname = line[17:20].strip()
                if resname == ligand_resname:
                    out.write(line)
        out.write('END\n')


def prepare_receptor(pdb_path, out_path):
    """Clean PDB and save protein-only structure."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_path)
    io = PDBIO()
    io.set_structure(structure)
    io.save(out_path, ProteinSelect())
    return out_path


def receptor_to_pdbqt(pdb_path, pdbqt_path):
    """Convert receptor PDB to PDBQT using Open Babel."""
    from openbabel import openbabel
    conv = openbabel.OBConversion()
    conv.SetInAndOutFormats("pdb", "pdbqt")
    conv.AddOption("r", openbabel.OBConversion.OUTOPTIONS)  # rigid receptor
    conv.AddOption("x", openbabel.OBConversion.OUTOPTIONS)  # no flexible residues
    conv.AddOption("h", openbabel.OBConversion.GENOPTIONS)  # add hydrogens
    mol = openbabel.OBMol()
    conv.ReadFile(mol, pdb_path)
    mol.AddHydrogens()
    conv.WriteFile(mol, pdbqt_path)
    return pdbqt_path


def get_smiles_from_pubchem(cid):
    """Fetch canonical SMILES from PubChem."""
    import urllib.request
    import json
    url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/CanonicalSMILES,IsomericSMILES/JSON'
    with urllib.request.urlopen(url) as resp:
        data = json.loads(resp.read())
    props = data['PropertyTable']['Properties'][0]
    # PubChem may return key as 'CanonicalSMILES', 'IsomericSMILES', 'SMILES', or 'ConnectivitySMILES'
    for key in ('CanonicalSMILES', 'IsomericSMILES', 'SMILES', 'ConnectivitySMILES'):
        if key in props:
            return props[key]
    raise KeyError(f"No SMILES key found in PubChem response for CID {cid}: {props}")


def prepare_ligand(smiles, name, out_dir):
    """Generate 3D conformation and convert to PDBQT."""
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=RANDOM_SEED)
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)

    # Save as SDF for reference
    sdf_path = os.path.join(out_dir, f'{name}.sdf')
    writer = Chem.SDWriter(sdf_path)
    writer.write(mol)
    writer.close()

    # Convert to PDBQT using Meeko
    preparator = MoleculePreparation()
    mol_setup_list = preparator.prepare(mol)
    pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(mol_setup_list[0])
    if not is_ok:
        raise RuntimeError(f"Meeko PDBQT conversion failed for {name}: {error_msg}")

    pdbqt_path = os.path.join(out_dir, f'{name}.pdbqt')
    with open(pdbqt_path, 'w') as f:
        f.write(pdbqt_string)

    return pdbqt_path, mol


def run_docking(receptor_pdbqt, ligand_pdbqt, center, box_size, out_path,
                exhaustiveness=EXHAUSTIVENESS, n_modes=NUM_MODES, seed=RANDOM_SEED):
    """Run AutoDock Vina docking."""
    v = Vina(sf_name='vina')
    v.set_receptor(receptor_pdbqt)
    v.set_ligand_from_file(ligand_pdbqt)
    v.compute_vina_maps(
        center=center,
        box_size=[box_size, box_size, box_size]
    )
    v.dock(exhaustiveness=exhaustiveness, n_poses=n_modes)

    # Save docked poses
    v.write_poses(out_path, n_poses=n_modes, overwrite=True)

    # Parse energies
    energies = v.energies()
    results = []
    for i, e in enumerate(energies):
        results.append({
            'pose': i + 1,
            'affinity_kcal_mol': e[0],
            'rmsd_lb': e[1],
            'rmsd_ub': e[2],
        })
    return results


def calc_rmsd_to_crystal(docked_pdbqt_path, crystal_ligand_pdb_path):
    """Calculate RMSD between best docked pose and crystal ligand (heavy atoms).
    Uses Hungarian algorithm for optimal atom matching to handle different atom orderings."""
    # Parse crystal ligand coordinates
    crystal_coords = []
    with open(crystal_ligand_pdb_path) as f:
        for line in f:
            if line.startswith('HETATM'):
                element = line[76:78].strip()
                if element and element != 'H':
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    crystal_coords.append([x, y, z])
    crystal_coords = np.array(crystal_coords)

    # Parse docked pose (first MODEL only) from PDBQT
    docked_coords = []
    in_first_model = False
    with open(docked_pdbqt_path) as f:
        for line in f:
            if line.startswith('MODEL'):
                if not in_first_model:
                    in_first_model = True
                else:
                    break
            if in_first_model and (line.startswith('ATOM') or line.startswith('HETATM')):
                atom_type = line[77:79].strip()
                if atom_type != 'H' and atom_type != 'HD':
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    docked_coords.append([x, y, z])
    docked_coords = np.array(docked_coords)

    n = min(len(crystal_coords), len(docked_coords))
    if n == 0:
        return float('nan')

    # Use Hungarian algorithm for optimal atom matching
    dist_matrix = cdist(crystal_coords[:n], docked_coords[:n])
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    matched_crystal = crystal_coords[row_ind]
    matched_docked = docked_coords[col_ind]
    rmsd = np.sqrt(np.mean(np.sum((matched_crystal - matched_docked)**2, axis=1)))
    return rmsd


def pdbqt_best_pose_to_pdb(pdbqt_path, pdb_path):
    """Extract first model from PDBQT, convert to PDB via openbabel."""
    from openbabel import openbabel
    lines = []
    with open(pdbqt_path) as f:
        in_model = False
        for line in f:
            if line.startswith('MODEL'):
                if in_model:
                    break
                in_model = True
                continue
            if line.startswith('ENDMDL'):
                break
            if in_model and (line.startswith('ATOM') or line.startswith('HETATM')):
                lines.append(line)

    tmp_pdbqt = pdbqt_path + '.tmp'
    with open(tmp_pdbqt, 'w') as f:
        f.writelines(lines)
        f.write('END\n')

    conv = openbabel.OBConversion()
    conv.SetInAndOutFormats("pdbqt", "pdb")
    mol = openbabel.OBMol()
    conv.ReadFile(mol, tmp_pdbqt)
    conv.WriteFile(mol, pdb_path)
    os.remove(tmp_pdbqt)
    return pdb_path


def merge_receptor_ligand(receptor_pdb, ligand_pdb, out_path):
    """Merge receptor and ligand PDB files for PLIP analysis."""
    with open(out_path, 'w') as out:
        with open(receptor_pdb) as f:
            for line in f:
                if line.startswith(('ATOM', 'HETATM', 'TER')):
                    out.write(line)
        with open(ligand_pdb) as f:
            for line in f:
                if line.startswith(('ATOM', 'HETATM')):
                    new_line = 'HETATM' + line[6:17] + 'LIG' + line[20:]
                    out.write(new_line)
        out.write('END\n')
    return out_path


def run_plip_analysis(complex_pdb):
    """Run PLIP to identify protein-ligand interactions."""
    from plip.structure.preparation import PDBComplex

    my_mol = PDBComplex()
    my_mol.load_pdb(complex_pdb)
    my_mol.analyze()

    interactions = {}
    for bsid, site in sorted(my_mol.interaction_sets.items()):
        interactions[str(bsid)] = {
            'hydrogen_bonds': len(site.hbonds_pdon) + len(site.hbonds_ldon),
            'hydrophobic': len(site.hydrophobic_contacts),
            'pi_stacking': len(site.pistacking),
            'salt_bridges': len(site.saltbridge_lneg) + len(site.saltbridge_pneg),
            'pi_cation': len(site.pication_laro) + len(site.pication_paro),
            'halogen_bonds': len(site.halogen_bonds),
            'hbond_residues': [f"{h.resnr}{h.reschain}({h.restype})" for h in
                               list(site.hbonds_pdon) + list(site.hbonds_ldon)],
            'hydrophobic_residues': [f"{h.resnr}{h.reschain}({h.restype})" for h in
                                     site.hydrophobic_contacts],
        }
    return interactions


def run_docking_pipeline(job):
    """Complete docking pipeline for one drug-target pair."""
    drug = job['drug']
    target = job['target']
    pdb_id = job['pdb_id']
    lig_resname = job['ligand_resname']

    print(f"\n  --- {drug} / {target} ({pdb_id}) ---")

    # 1. Download PDB
    pdb_path = download_pdb(pdb_id, DATA_DIR)

    # 2. Get grid center from co-crystallized ligand
    center = get_ligand_center(pdb_path, lig_resname)
    print(f"    Grid center (from {lig_resname}): [{center[0]:.1f}, {center[1]:.1f}, {center[2]:.1f}]")

    # 3. Prepare receptor
    rec_pdb = os.path.join(DATA_DIR, f'{pdb_id}_receptor.pdb')
    rec_pdbqt = os.path.join(DATA_DIR, f'{pdb_id}_receptor.pdbqt')
    if not os.path.exists(rec_pdbqt):
        prepare_receptor(pdb_path, rec_pdb)
        receptor_to_pdbqt(rec_pdb, rec_pdbqt)
    print(f"    Receptor: {rec_pdbqt}")

    # 4. Prepare ligand
    smiles = job['smiles']
    if smiles is None:
        smiles = get_smiles_from_pubchem(job['pubchem_cid'])
        print(f"    SMILES ({drug}): {smiles[:60]}...")
    lig_pdbqt, lig_mol = prepare_ligand(smiles, drug, DATA_DIR)
    print(f"    Ligand: {lig_pdbqt}")

    # 5. Run docking
    out_pdbqt = os.path.join(RESULT_DIR, f'{drug}_{target}_docked.pdbqt')
    results = run_docking(rec_pdbqt, lig_pdbqt, center, BOX_SIZE, out_pdbqt)
    best = results[0]
    print(f"    Best affinity: {best['affinity_kcal_mol']:.1f} kcal/mol")

    # 6. RMSD for redocking
    rmsd = None
    if job['is_redocking']:
        crystal_lig_pdb = os.path.join(DATA_DIR, f'{pdb_id}_{lig_resname}_crystal.pdb')
        if not os.path.exists(crystal_lig_pdb):
            extract_ligand_pdb(pdb_path, lig_resname, crystal_lig_pdb)
        rmsd = calc_rmsd_to_crystal(out_pdbqt, crystal_lig_pdb)
        print(f"    Redocking RMSD: {rmsd:.2f} Å")

    # 7. PLIP interaction analysis
    docked_pdb = os.path.join(RESULT_DIR, f'{drug}_{target}_docked_pose1.pdb')
    pdbqt_best_pose_to_pdb(out_pdbqt, docked_pdb)

    complex_pdb = os.path.join(RESULT_DIR, f'{drug}_{target}_complex.pdb')
    merge_receptor_ligand(rec_pdb, docked_pdb, complex_pdb)

    interactions = run_plip_analysis(complex_pdb)
    print(f"    Interactions: {interactions}")

    return {
        'Drug': drug,
        'Target': target,
        'PDB': pdb_id,
        'Affinity_kcal_mol': best['affinity_kcal_mol'],
        'RMSD_redocking': f'{rmsd:.2f}' if rmsd is not None else 'N/A',
        'All_poses': results,
        'Grid_center': center,
        'SMILES': smiles,
        'interactions': interactions,
    }


def generate_summary_table(all_results):
    """Generate TableS7 with docking results."""
    rows = []
    for r in all_results:
        interactions = r.get('interactions', {})
        total_hbonds = sum(v['hydrogen_bonds'] for v in interactions.values())
        total_hydrophobic = sum(v['hydrophobic'] for v in interactions.values())
        total_pi = sum(v['pi_stacking'] for v in interactions.values())
        key_residues = []
        for v in interactions.values():
            key_residues.extend(v.get('hbond_residues', []))
            key_residues.extend(v.get('hydrophobic_residues', []))
        key_residues_str = ', '.join(sorted(set(key_residues))[:10])

        rows.append({
            'Drug': r['Drug'],
            'Target': r['Target'],
            'PDB': r['PDB'],
            'Binding_Affinity_kcal_mol': r['Affinity_kcal_mol'],
            'Redocking_RMSD_A': r['RMSD_redocking'],
            'H_bonds': total_hbonds,
            'Hydrophobic_contacts': total_hydrophobic,
            'Pi_stacking': total_pi,
            'Key_residues': key_residues_str,
        })
    return pd.DataFrame(rows)


def plot_docking_summary(all_results):
    """Generate summary figure with binding affinities and interaction counts."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    drugs = [r['Drug'] for r in all_results]
    affinities = [r['Affinity_kcal_mol'] for r in all_results]
    colors = ['#E64B35', '#3C5488', '#00A087']

    # Panel A: Binding affinity bar chart
    ax = axes[0]
    bars = ax.barh(drugs, [-a for a in affinities], color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Binding Affinity (-kcal/mol)', fontsize=11)
    ax.set_title('a) Binding Affinity', fontsize=12, fontweight='bold')
    for bar, aff in zip(bars, affinities):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{aff:.1f}', va='center', fontsize=10)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.invert_yaxis()

    # Panel B: Interaction count stacked bar chart
    ax = axes[1]
    hbonds = []
    hydrophobic = []
    pi_stack = []
    for r in all_results:
        interactions = r.get('interactions', {})
        hbonds.append(sum(v['hydrogen_bonds'] for v in interactions.values()))
        hydrophobic.append(sum(v['hydrophobic'] for v in interactions.values()))
        pi_stack.append(sum(v['pi_stacking'] for v in interactions.values()))

    x = np.arange(len(drugs))
    w = 0.6
    ax.bar(x, hbonds, w, label='H-bonds', color='#4DBBD5')
    ax.bar(x, hydrophobic, w, bottom=hbonds, label='Hydrophobic', color='#E64B35')
    bottom2 = [h + hp for h, hp in zip(hbonds, hydrophobic)]
    ax.bar(x, pi_stack, w, bottom=bottom2, label='π-stacking', color='#00A087')
    ax.set_xticks(x)
    ax.set_xticklabels(drugs, fontsize=10)
    ax.set_ylabel('Number of interactions', fontsize=11)
    ax.set_title('b) Binding Interactions', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    plt.tight_layout()
    return fig


if __name__ == '__main__':
    print("=" * 65)
    print("Molecular Docking Validation (TODO-12)")
    print("AutoDock Vina: Pexidartinib, Dasatinib, Galunisertib")
    print("=" * 65)

    all_results = []
    for i, job in enumerate(DOCKING_JOBS):
        print(f"\n[{i+1}/{len(DOCKING_JOBS)}] {job['drug']} / {job['target']}")
        result = run_docking_pipeline(job)
        all_results.append(result)

    # Summary table
    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)
    table = generate_summary_table(all_results)
    table_path = os.path.join(RESULT_DIR, 'TableS7_Docking_Results.csv')
    table.to_csv(table_path, index=False)
    print(table.to_string(index=False))
    print(f"\n  -> TableS7 saved: {table_path}")

    # Visualization
    fig = plot_docking_summary(all_results)
    fig_path = os.path.join(RESULT_DIR, 'FigS8_Docking_Summary.png')
    fig.savefig(fig_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> FigS8 saved: {fig_path}")

    print(f"\nAll outputs saved to: {RESULT_DIR}")
