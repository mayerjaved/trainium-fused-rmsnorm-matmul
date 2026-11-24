"""NKI kernels, one module per variant. Importing them needs `nki` (Linux x86_64 only).

Every variant module exposes:

    kernel          the @nki.jit kernel
    IMPLEMENTED     False until you write it; tests and benchmarks skip it until then
    EPS             RMSNorm epsilon baked into the kernel
    DTYPES          input dtypes the kernel supports, e.g. ("float32",)
    SUPPORTS_RAGGED True once it handles dims that are not multiples of the tile sizes
    prepare(x, gamma, w) -> tuple   optional: offline weight transforms
                                     (e.g. folding gamma into W). Weights are static
                                     in inference, so this is fair game, but it is
                                     excluded from timing, so say so in the README.

Default kernel signature: kernel(x [T, D], gamma [1, D], w [D, N]) -> y [T, N].
"""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np

# Order = the order they appear in the results table.
VARIANTS = ["naive", "fused", "optimized", "deferred"]


def load(name: str) -> ModuleType:
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; expected one of {VARIANTS}")
    return importlib.import_module(f"rmsnorm_matmul.kernels.{name}")


def prepare_args(mod: ModuleType, x: np.ndarray, gamma: np.ndarray, w: np.ndarray) -> tuple:
    """Kernel arguments for a variant. Only weights may be transformed, never x."""
    if hasattr(mod, "prepare"):
        return mod.prepare(x, gamma, w)
    return x, gamma.reshape(1, -1), w
