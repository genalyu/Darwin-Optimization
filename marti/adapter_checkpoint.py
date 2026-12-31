"""Verify the serialized adapter against the in-memory policy before evaluation."""
from pathlib import Path
import torch


def verify_adapter(directory, expected):
    from safetensors.torch import load_file
    directory = Path(directory)
    if (directory / "adapter_model.bin").exists():
        raise RuntimeError("ambiguous legacy adapter checkpoint")
    actual = load_file(str(directory / "adapter_model.safetensors"))
    if not expected or actual.keys() != expected.keys():
        raise RuntimeError("adapter checkpoint keys differ")
    for name, value in actual.items():
        ref = expected[name]
        if (not value.numel() or value.dtype != ref.dtype or not torch.isfinite(value).all()
                or not torch.equal(value, ref.cpu())):
            raise RuntimeError(f"invalid adapter checkpoint tensor {name}")
