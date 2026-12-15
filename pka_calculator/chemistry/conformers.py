"""Conformer generation and geometry-preserving ion enumeration."""
from pathlib import Path

import numpy as np

from .rdkit_tools import _rdkit
from ..models import MoleculeState


def canonical_parent(smiles: str) -> str:
    Chem, _, _ = _rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    if (len(Chem.GetMolFrags(mol)) != 1 or Chem.GetFormalCharge(mol) != 0
            or any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())):
        raise ValueError(f"Expected a single, neutral, closed-shell parent: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def neutral_conformers(smiles: str, molecule_id: str, directory: Path) -> list[MoleculeState]:
    Chem, AllChem, _ = _rdkit()
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    # Use the training protocol's first seed independently of the query order.
    params.randomSeed = 20260913
    params.pruneRmsThresh = .10
    params.numThreads = 1
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=8, params=params))
    if not ids:
        params.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=8, params=params))
    directory.mkdir(parents=True, exist_ok=True)
    states = []
    optimize = (AllChem.MMFFOptimizeMolecule if AllChem.MMFFHasAllMoleculeParams(mol)
                else AllChem.UFFOptimizeMolecule)
    for i, cid in enumerate(ids, 1):
        state_id = f"neutral_c{i:02d}"
        path = directory / f"{state_id}.xyz"
        try:
            optimize(mol, confId=cid, maxIters=500)
        except (ValueError, RuntimeError):
            pass  # The embedded geometry can still be optimized by xTB.
        Chem.MolToXYZFile(mol, str(path), confId=cid)
        states.append(MoleculeState(molecule_id, state_id, "neutral", path, 0, 1,
                                    smiles=smiles))
    return states


def _hydrogen_position(mol, center_index):
    from rdkit.Geometry import Point3D

    conf = mol.GetConformer()
    origin = np.asarray(conf.GetAtomPosition(center_index))
    atom = mol.GetAtomWithIdx(center_index)
    vectors = []
    for neighbor in atom.GetNeighbors():
        offset = np.asarray(conf.GetAtomPosition(neighbor.GetIdx())) - origin
        norm = np.linalg.norm(offset)
        if norm > 1e-8:
            vectors.append(offset / norm)
    direction = -np.sum(vectors, axis=0) if vectors else np.array([1., 0., 0.])
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        direction, norm = np.array([0., 0., 1.]), 1.
    length = {"N": 1.02, "O": 1.02, "S": 1.34}.get(atom.GetSymbol(), 1.10)
    return Point3D(*(origin + length * direction / norm))


def ion_conformers(
    smiles: str, molecule_id: str, parent_id: str, optimized_xyz: str, target: str, directory: Path,
) -> list[MoleculeState]:
    Chem, _, _ = _rdkit()
    from rdkit.Geometry import Point3D

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    lines = optimized_xyz.splitlines()
    xyz = [line.split() for line in lines[2:2 + int(lines[0])]]
    if [a[0] for a in xyz] != [a.GetSymbol() for a in mol.GetAtoms()]:
        raise ValueError(f"ORCA geometry atom order differs for {smiles}")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for index, row in enumerate(xyz):
        conf.SetAtomPosition(index, Point3D(*map(float, row[1:4])))
    mol.AddConformer(conf, assignId=True)
    charge, state = (-1, "deprotonated") if target == "pka" else (1, "protonated")
    seen, states = set(), []
    directory.mkdir(parents=True, exist_ok=True)
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in {"O", "N", "S", "P"} or (charge > 0 and atom.GetFormalCharge() > 0):
            continue
        index = atom.GetIdx()
        hydrogens = [a.GetIdx() for a in atom.GetNeighbors() if a.GetAtomicNum() == 1]
        for remove in hydrogens if charge < 0 else [None]:
            edit = Chem.RWMol(mol)
            center = edit.GetAtomWithIdx(index)
            center.SetFormalCharge(center.GetFormalCharge() + charge)
            if remove is not None:
                edit.RemoveAtom(remove)
            else:
                hydrogen = edit.AddAtom(Chem.Atom("H"))
                edit.AddBond(index, hydrogen, Chem.BondType.SINGLE)
                edit.GetConformer().SetAtomPosition(hydrogen, _hydrogen_position(mol, index))
            candidate = edit.GetMol()
            if Chem.SanitizeMol(candidate, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                continue
            key = Chem.MolToSmiles(Chem.RemoveHs(candidate), canonical=True)
            if key in seen:
                continue
            seen.add(key)
            state_id = f"{state}_{len(states) + 1:02d}__from_{parent_id}"
            path = directory / f"{state_id}.xyz"
            Chem.MolToXYZFile(candidate, str(path))
            states.append(MoleculeState(
                molecule_id, state_id, state, path, charge, 1,
                f"atom{index}_{atom.GetSymbol()}", parent_id, key,
            ))
    return states
