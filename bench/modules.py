"""PyTorch modules that get traced by torch_neuronx. Weights live inside the module,
so they become device-resident constants and only x crosses the host boundary."""

from __future__ import annotations

from types import ModuleType

import torch
from torch import nn


class RMSNormLinear(nn.Module):
    """The baseline: plain PyTorch, left to the Neuron compiler to fuse and schedule.

    Mirrors Hugging Face's LlamaRMSNorm: normalize in fp32, cast back, then scale by gamma.
    """

    def __init__(self, gamma: torch.Tensor, w: torch.Tensor, eps: float):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(gamma, requires_grad=False)  # [D]
        self.w = nn.Parameter(w, requires_grad=False)  # [D, N]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        xn = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.gamma * xn.to(x.dtype)) @ self.w


class NkiKernel(nn.Module):
    """Wraps an NKI kernel variant. `weights` are whatever prepare_args() returned after x."""

    def __init__(self, variant: ModuleType, weights: list[torch.Tensor]):
        super().__init__()
        self.kernel = variant.kernel
        for i, t in enumerate(weights):
            self.register_buffer(f"weight{i}", t)
        self.n = len(weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kernel(x, *(getattr(self, f"weight{i}") for i in range(self.n)))
