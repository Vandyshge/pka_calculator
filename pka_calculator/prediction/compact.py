"""Inference for the compact 44-atom/14-bond feature D-MPNN checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from .weights import load_checkpoint


def onehot(value, choices):
    return [float(value == item) for item in choices] + [float(value not in choices)]


def molecular_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"Invalid molecule: {smiles}")
    hybridizations = [int(getattr(Chem.HybridizationType, name))
                      for name in ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2")]
    atoms = [
        onehot(a.GetAtomicNum(), (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53))
        + onehot(a.GetDegree(), range(6))
        + onehot(a.GetFormalCharge(), (-2, -1, 0, 1, 2))
        + onehot(int(a.GetHybridization()), hybridizations)
        + onehot(a.GetTotalNumHs(), range(5))
        + [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() / 100]
        for a in mol.GetAtoms()
    ]
    bond_types = (Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
                  Chem.BondType.TRIPLE, Chem.BondType.AROMATIC)
    edges, attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = (onehot(bond.GetBondType(), bond_types)
                   + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
                   + onehot(int(bond.GetStereo()), range(6)))
        edges.extend([(i, j), (j, i)])
        attrs.extend([feature, feature])
    return Data(x=torch.tensor(atoms, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1, 14))


class CompactNetwork(nn.Module):
    def __init__(self, use_qc):
        super().__init__()
        self.use_qc = use_qc
        self.bond_in = nn.Linear(58, 128, bias=False)
        self.bond_message = nn.Linear(128, 128, bias=False)
        self.atom_out = nn.Linear(172, 128)
        self.head = nn.Sequential(nn.Linear(385 + int(use_qc), 128), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(128, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, batch):
        src, dst = batch.edge_index
        initial = F.relu(self.bond_in(torch.cat([batch.x[src], batch.edge_attr], dim=1)))
        h = initial
        reverse = torch.arange(len(src), device=src.device) ^ 1
        for _ in range(2):
            incoming = h.new_zeros((len(batch.x), 128)).index_add_(0, dst, h)
            h = F.relu(initial + self.bond_message(incoming[src] - h[reverse]))
        incoming = h.new_zeros((len(batch.x), 128)).index_add_(0, dst, h)
        h = F.relu(self.atom_out(torch.cat([batch.x, incoming], dim=1)))
        counts = torch.bincount(batch.batch, minlength=batch.num_graphs).float().reshape(-1, 1)
        features = [global_mean_pool(h, batch.batch),
                    global_add_pool(h, batch.batch) / counts.sqrt(),
                    global_max_pool(h, batch.batch), torch.log1p(counts)]
        if self.use_qc:
            features.append(batch.q.reshape(-1, 1))
        return self.head(torch.cat(features, dim=1)).flatten()


class CompactDMPNN:
    def __init__(self, spec):
        checkpoint = load_checkpoint(spec.checkpoint)
        config = checkpoint["config"]
        self.protocol = spec.qc_protocol
        features = "macro" if self.protocol else "structural"
        actual = (config["mode"], config["arch"], config["features"],
                  config["atom_dim"], config["bond_dim"])
        if actual != (spec.target, "dmpnn", features, 44, 14):
            raise ValueError(f"Incompatible compact checkpoint: {spec.id}")
        self.model = CompactNetwork(self.protocol is not None)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        self.mean, self.std = float(checkpoint["mean"]), float(checkpoint["std"])
        if self.protocol:
            self.slope = float(checkpoint["qc_coefficient"])
            self.intercept = float(checkpoint["qc_intercept"])

    @torch.inference_mode()
    def predict(self, smiles, qc=None):
        if self.protocol and (qc is None or len(qc) != len(smiles)
                              or any(x.protocol != self.protocol for x in qc)):
            raise ValueError("QC features do not match the model protocol")
        values = []
        for offset in range(0, len(smiles), 128):
            graphs = [molecular_graph(s) for s in smiles[offset:offset + 128]]
            if self.protocol:
                for graph, features in zip(graphs, qc[offset:offset + 128]):
                    calibrated = self.slope * features.macro_energy_kcal_mol + self.intercept
                    graph.q = torch.tensor([(calibrated - self.mean) / self.std], dtype=torch.float32)
            values.extend((self.model(Batch.from_data_list(graphs)) * self.std + self.mean).tolist())
        return values
