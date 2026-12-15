"""Read tensor checkpoints without allowing arbitrary pickle classes."""
import torch
from torch.torch_version import TorchVersion


def load_checkpoint(path):
    # Older training scripts stored torch.__version__ as this string subclass.
    with torch.serialization.safe_globals([TorchVersion]):
        return torch.load(path, map_location="cpu", weights_only=True)
