"""Inference with the wide (CheMeleon architecture, trained from scratch) D-MPNN."""
import torch
from torch import nn
from rdkit import Chem
from chemprop.data import BatchMolGraph
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.nn import BondMessagePassing, MeanAggregation

from .weights import load_checkpoint


class WideNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.mp = BondMessagePassing(d_v=72, d_e=14, d_h=2048, depth=6, bias=False,
                                     dropout=0.0, undirected=False)
        self.agg = MeanAggregation()
        self.head = nn.Sequential(nn.Linear(2048, 300), nn.ReLU(), nn.Dropout(.1),
                                  nn.Linear(300, 1))

    def forward(self, batch):
        return self.head(self.agg(self.mp(batch), batch.batch)).flatten()


class WideDMPNN:
    def __init__(self, spec):
        checkpoint = load_checkpoint(spec.checkpoint)
        config = checkpoint["config"]
        if spec.qc_protocol or config["mode"] != spec.target or config["regime"] != "scratch":
            raise ValueError(f"Incompatible wide checkpoint: {spec.id}")
        self.model = WideNetwork()
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        self.mean, self.std = float(checkpoint["mean"]), float(checkpoint["std"])
        self.featurize = SimpleMoleculeMolGraphFeaturizer()

    @torch.inference_mode()
    def predict(self, smiles, qc=None):
        values = []
        for offset in range(0, len(smiles), 128):
            batch = BatchMolGraph([self.featurize(Chem.MolFromSmiles(s))
                                   for s in smiles[offset:offset + 128]])
            values.extend((self.model(batch) * self.std + self.mean).tolist())
        return values
