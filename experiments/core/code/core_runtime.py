"""Allow CPU tests while retaining CUDA by default when available."""

if not __debug__:
    raise RuntimeError("Run without -O or -OO to keep protocol checks enabled.")


import os
import torch

DEVICE = torch.device(os.getenv("LITEPERT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))


def device_label():
    return torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else str(DEVICE)
