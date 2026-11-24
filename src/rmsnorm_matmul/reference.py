"""NumPy reference for y = RMSNorm(x; gamma) @ W.

This is the ground truth every kernel is checked against. It runs anywhere
(including macOS), so you can reason about the math without the Neuron SDK.

Shapes
    x      [T, D]   activations: T tokens, D hidden size
    gamma  [D]      RMSNorm weight
    w      [D, N]   projection weight, e.g. a fused QKV projection
                    where N = D + 2 * kv_dim
    y      [T, N]

RMSNorm(x)[t, :] = x[t, :] / sqrt(mean(x[t, :] ** 2) + eps) * gamma
"""

from __future__ import annotations

import numpy as np

DEFAULT_EPS = 1e-6

# Kernel output vs. float64 reference, measured as max|err| / max|ref|.
# fp32 is loose on purpose: ScalarE's rsqrt is an approximation. Tighten these
# once you see what the simulator and hardware actually give you.
TOLERANCES = {
    "float32": 2e-3,
    "bfloat16": 2e-2,
}


def rmsnorm(x: np.ndarray, gamma: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """RMSNorm over the last axis, computed in float64."""
    x64 = np.asarray(x, dtype=np.float64)
    mean_sq = np.mean(np.square(x64), axis=-1, keepdims=True)
    return x64 / np.sqrt(mean_sq + eps) * np.asarray(gamma, dtype=np.float64)


def rmsnorm_matmul(
    x: np.ndarray, gamma: np.ndarray, w: np.ndarray, eps: float = DEFAULT_EPS
) -> np.ndarray:
    """The fused op the kernels implement, computed in float64."""
    return rmsnorm(x, gamma, eps) @ np.asarray(w, dtype=np.float64)


def inv_rms(x: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """1 / rms(x) per row, shape [T, 1]. One scalar per token."""
    x64 = np.asarray(x, dtype=np.float64)
    return 1.0 / np.sqrt(np.mean(np.square(x64), axis=-1, keepdims=True) + eps)


def fold_gamma(gamma: np.ndarray, w: np.ndarray) -> np.ndarray:
    """diag(gamma) @ W. Weights are static, so this can be done once, offline."""
    return np.asarray(gamma, dtype=np.float64)[:, None] * np.asarray(w, dtype=np.float64)


def rmsnorm_matmul_deferred(
    x: np.ndarray, w_folded: np.ndarray, eps: float = DEFAULT_EPS
) -> np.ndarray:
    """Same result as rmsnorm_matmul, computed in a different order.

    y = diag(1/rms(x)) @ x @ diag(gamma) @ W

    1/rms(x) is one scalar per row (token), so it commutes with the matmul.
    A kernel can run the matmul on the raw x against a gamma-folded W and apply
    the per-token scale when it evicts PSUM, so the normalized activations never
    exist anywhere, not even in SBUF. See PLAN.md, Day 5.
    """
    acc = np.asarray(x, dtype=np.float64) @ np.asarray(w_folded, dtype=np.float64)
    return acc * inv_rms(x, eps)


def to_bf16(a: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16 (ties to even), returned as float32.

    NumPy has no bfloat16 dtype. Use this to build test inputs whose values are
    exactly representable in bf16, so the reference and the kernel start from
    identical numbers. Inputs are assumed finite.
    """
    a32 = np.ascontiguousarray(a, dtype=np.float32)
    bits = a32.view(np.uint32)
    round_up = ((bits >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    rounded = (bits + round_up) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def make_inputs(
    T: int, D: int, N: int, seed: int = 0, bf16_exact: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random float32 (x, gamma, w) with realistic scales.

    x ~ N(0, 1), gamma ~ 1 + N(0, 0.1), w ~ N(0, 1/D) so y stays O(1).
    With bf16_exact=True every value is representable in bfloat16.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, D), dtype=np.float32)
    gamma = (1.0 + 0.1 * rng.standard_normal(D)).astype(np.float32)
    w = (rng.standard_normal((D, N)) / np.sqrt(D)).astype(np.float32)
    if bf16_exact:
        x, gamma, w = to_bf16(x), to_bf16(gamma), to_bf16(w)
    return x, gamma, w


def max_rel_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """max|actual - expected| / max|expected|. Scale-free, robust to near-zero entries."""
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    denom = max(float(np.max(np.abs(expected))), np.finfo(np.float64).tiny)
    return float(np.max(np.abs(actual - expected)) / denom)


def assert_close(actual: np.ndarray, expected: np.ndarray, dtype: str = "float32") -> None:
    """Raise AssertionError if actual is outside the tolerance for dtype."""
    if actual.shape != expected.shape:
        raise AssertionError(f"shape {actual.shape} != expected {expected.shape}")
    if not np.all(np.isfinite(actual)):
        # The simulator fills uninitialized tensors with NaN, so NaN here usually
        # means the kernel read or returned memory it never wrote.
        raise AssertionError("output has NaN/Inf: check for reads of unwritten tiles")
    err = max_rel_error(actual, expected)
    tol = TOLERANCES[dtype]
    if err > tol:
        raise AssertionError(f"max relative error {err:.3e} > {tol:.0e} ({dtype})")
