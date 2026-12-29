"""Building-block sequence -> 3D MOFData builder and CIF/ASE converter."""

from __future__ import annotations

import copy
import pickle
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from ase import Atoms
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdDistGeom

from pro_mof.models.loader import ensure_mofflow2_on_path

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", message="SMILES provided.*")


class MOFSequenceBuilder:
    """Converts SMILES sequences into batched PyG MOFData objects and 3D structures."""

    _BRACKET_RE = re.compile(r"\[[^\]]+\]")

    def __init__(
        self,
        mofflow2_repo: str,
        metal_lib_path: str,
        max_bbs: int = 20,
        max_atoms: int = 200,
    ):
        ensure_mofflow2_on_path(mofflow2_repo)
        from utils import conformer_matching as cu
        from utils import data as du
        from utils import torsion as tu
        from utils.pyg_data import MOFData, custom_collate_fn

        self._cu = cu
        self._du = du
        self._tu = tu
        self._MOFData = MOFData
        self._collate = custom_collate_fn

        self.max_bbs = max_bbs
        self.max_atoms = max_atoms

        with open(metal_lib_path, "rb") as f:
            raw = pickle.load(f)
        self.metal_lib: Dict[str, Chem.Mol] = raw["metal_bb_library"] if isinstance(raw, dict) else raw
        self._conformer_cache: Dict[str, Optional[Chem.Mol]] = {}
        self._seq_feats_cache: Dict[str, Optional[dict]] = {}

    @classmethod
    def normalize_sequence(cls, seq: str) -> str:
        return (
            seq.replace("<BOS>", "")
            .replace("<EOS>", "")
            .replace("<PAD>", "")
            .replace(" ", "")
            .strip()
        )

    @classmethod
    def parse_sequence(cls, decoded_str: str) -> Tuple[List[str], List[str]]:
        if "<SEP>" not in decoded_str:
            return [], []
        metal_part, organic_part = decoded_str.split("<SEP>", maxsplit=1)
        metal_part = metal_part.replace("<BOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()
        organic_part = organic_part.replace("<BOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()

        metal_bbs = [s for s in metal_part.split(".") if s]
        organic_bbs = [s for s in organic_part.split(".") if s]

        metal_bbs_dotted = [".".join(cls._BRACKET_RE.findall(block)) for block in metal_bbs]
        return metal_bbs_dotted, organic_bbs

    def _get_organic_conformer(self, smi: str) -> Optional[Chem.Mol]:
        if smi in self._conformer_cache:
            mol = self._conformer_cache[smi]
            return None if mol is None else copy.deepcopy(mol)
        try:
            rd_mol = Chem.MolFromSmiles(smi)
            if rd_mol is None:
                self._conformer_cache[smi] = None
                return None
            rd_mol = Chem.AddHs(rd_mol)
            ps = rdDistGeom.ETKDGv3()
            ps.randomSeed = 42
            ps.trackFailures = True
            val = rdDistGeom.EmbedMolecule(rd_mol, ps)
            if val < 0:
                self._conformer_cache[smi] = None
                return None
            AllChem.MMFFOptimizeMolecule(rd_mol, maxIters=100)
            if rd_mol.GetNumConformers() > 0:
                self._conformer_cache[smi] = copy.deepcopy(rd_mol)
                return rd_mol
        except Exception:
            pass
        self._conformer_cache[smi] = None
        return None

    def sequence_to_mof_data(self, seq_str: str, data_idx: int = 0):
        """Parse and featurize a single MOF SMILES sequence into a MOFFlow-2 MOFData object."""
        norm = self.normalize_sequence(seq_str)
        if norm in self._seq_feats_cache:
            feats = self._seq_feats_cache[norm]
            if feats is None:
                return None
            return self._feats_to_mof_data(feats, data_idx=data_idx)

        metal_strs, organic_strs = self.parse_sequence(seq_str)
        if not metal_strs or not organic_strs:
            self._seq_feats_cache[norm] = None
            return None
        if len(metal_strs) + len(organic_strs) > self.max_bbs:
            self._seq_feats_cache[norm] = None
            return None

        # Lookup metal templates
        metal_mols = []
        for m in metal_strs:
            if m not in self.metal_lib:
                self._seq_feats_cache[norm] = None
                return None
            metal_mols.append(copy.deepcopy(self.metal_lib[m]))

        # Build organic RDKit conformers
        organic_mols = []
        for smi in organic_strs:
            mol = self._get_organic_conformer(smi)
            if mol is None:
                self._seq_feats_cache[norm] = None
                return None
            organic_mols.append(mol)

        metal_mols = sorted(metal_mols, key=lambda x: Descriptors.ExactMolWt(x))
        organic_mols = sorted(organic_mols, key=lambda x: Descriptors.ExactMolWt(x))
        bb_mols = metal_mols + organic_mols

        total_atoms = sum(m.GetNumAtoms() for m in bb_mols)
        if total_atoms == 0 or total_atoms > self.max_atoms:
            self._seq_feats_cache[norm] = None
            return None

        try:
            feats = self._featurize_mol_list(bb_mols)
        except Exception:
            self._seq_feats_cache[norm] = None
            return None

        self._seq_feats_cache[norm] = feats
        return self._feats_to_mof_data(feats, data_idx=data_idx)

    def _featurize_mol_list(self, bb_mols: List[Chem.Mol]) -> dict:
        bb_num_vec = [mol.GetNumAtoms() for mol in bb_mols]
        all_coords = []
        all_atom_types = []
        for mol in bb_mols:
            coords = mol.GetConformer().GetPositions()
            atom_types = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
            all_coords.append(torch.tensor(coords, dtype=torch.float32))
            all_atom_types.append(torch.tensor(atom_types, dtype=torch.long))

        feats = {
            "bb_num_vec": torch.tensor(bb_num_vec, dtype=torch.long),
            "init_coords": torch.cat(all_coords, dim=0),
            "atom_types": torch.cat(all_atom_types, dim=0),
        }
        feats["bb_pos_idx"] = self._du.repeat_interleave(feats["bb_num_vec"])
        rb_data = self._tu.get_rotable_bond_data(bb_mols, bb_num_vec)
        for key, value in rb_data.items():
            feats[key] = value
        return feats

    def _feats_to_mof_data(self, feats: dict, data_idx: int = 0):
        return self._MOFData(
            data_idx=data_idx,
            num_nodes=len(feats["bb_num_vec"]),
            num_atoms=int(feats["init_coords"].shape[0]),
            num_bbs=len(feats["bb_num_vec"]),
            num_rotable_bonds=int(feats["rotable_bond_mask"].sum().item()),
            init_coords=feats["init_coords"].clone(),
            bb_num_vec=feats["bb_num_vec"].clone(),
            bb_pos_idx=feats["bb_pos_idx"].clone(),
            atom_types=feats["atom_types"].clone(),
            atom_feats=feats["atom_feats"].clone(),
            bond_index=feats["bond_index"].clone(),
            bond_feats=feats["bond_feats"].clone(),
            rotable_bond_mask=feats["rotable_bond_mask"].clone(),
            rotable_atom_mask=feats["rotable_atom_mask"].clone(),
            canonical_torsion_tuples=feats["canonical_torsion_tuples"].clone(),
        )

    def collate(self, data_list: list):
        return self._collate(data_list, follow_batch=None, exclude_keys=["rotable_atom_mask"])

    def replicate_for_group(self, mof_data, k: int):
        """Replicate a single MOFData object k times into one batched PyG Batch."""
        clones = [copy.deepcopy(mof_data) for _ in range(k)]
        for idx, d in enumerate(clones):
            d.data_idx = idx
        return self.collate(clones)

    @staticmethod
    def tensors_to_structures(
        cart_coords: torch.Tensor,
        atom_types: torch.Tensor,
        lattices: torch.Tensor,
        num_atoms: torch.Tensor,
    ) -> List[Optional[Structure]]:
        """Split batched Cartesian coordinates & lattice params into pymatgen Structures."""
        coords_cpu = cart_coords.detach().cpu().numpy()
        atoms_cpu = atom_types.detach().cpu().numpy()
        lat_cpu = lattices.detach().cpu().numpy()
        counts = [int(x) for x in num_atoms.detach().cpu().tolist()]

        structures: List[Optional[Structure]] = []
        offset = 0
        for b, n in enumerate(counts):
            c = coords_cpu[offset : offset + n]
            z = atoms_cpu[offset : offset + n].tolist()
            lat = lat_cpu[b].copy()
            offset += n
            try:
                lat[:3] = np.clip(lat[:3], 3.0, 150.0)
                lat[3:] = np.clip(lat[3:], 30.0, 150.0)
                if not np.all(np.isfinite(c)) or not np.all(np.isfinite(lat)):
                    structures.append(None)
                    continue
                lattice = Lattice.from_parameters(*lat.tolist())
                if lattice.volume <= 10.0 or not np.isfinite(lattice.volume):
                    structures.append(None)
                    continue
                struct = Structure(
                    lattice=lattice,
                    species=z,
                    coords=c,
                    coords_are_cartesian=True,
                )
                structures.append(struct)
            except Exception:
                structures.append(None)
        return structures

    @staticmethod
    def structure_to_ase(struct: Structure) -> Atoms:
        atoms = AseAtomsAdaptor.get_atoms(struct)
        atoms.set_pbc([True, True, True])
        return atoms

    @staticmethod
    def ase_to_structure(atoms: Atoms) -> Structure:
        return AseAtomsAdaptor.get_structure(atoms)

    @staticmethod
    def write_cif(struct: Structure, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        CifWriter(struct).write_file(str(path))
