"""Torch helpers that avoid the NumPy 2 / torch 2.2 bridge on Intel Mac."""

from __future__ import annotations

import numpy as np


def tensor_from_numpy(array, dtype=None):
    import torch

    array = np.asarray(array)
    if dtype is None:
        if np.issubdtype(array.dtype, np.integer):
            dtype = torch.long
        else:
            dtype = torch.float32
    return torch.tensor(array.tolist(), dtype=dtype)


def numpy_from_tensor(tensor) -> np.ndarray:
    return np.asarray(tensor.detach().cpu().tolist())
