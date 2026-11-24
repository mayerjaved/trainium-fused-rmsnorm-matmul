"""v-deferred, Day 5 stretch: skip materializing the normalized activations.

The identity (tested in tests/test_reference.py):

    RMSNorm(x) @ W  =  diag(1/rms(x)) @ ( x @ (diag(gamma) @ W) )

* diag(gamma) @ W is a one-off weight transform (prepare() below), so gamma leaves the kernel.
* 1/rms(x) is one scalar per token. In the [tokens, N] PSUM output, tokens are on
  the partitions, so the scale is a per-partition scalar, which you can apply
  for free during PSUM eviction: nisa.activation(op=nl.copy, data=psum, scale=inv_rms_tile).
* The matmul runs on raw x. The sum of squares can be computed off the critical
  path, either on VectorE from the token-major x tile, or on TensorE as
  (x^T * x^T) contracted against a ones vector, reusing the transposed tiles the
  matmul needs anyway.

What to check: numerics in bf16 (raw x is unnormalized, but PSUM accumulates in
fp32), and whether removing the normalize step actually shortens the critical
path in the profile or just moves work around.

Prior art: AWS's nki-library ships a QKV kernel with optional norm fusion. Write
yours first, then read theirs and note in the README what they did differently.
"""

import nki
import nki.isa as nisa  # noqa: F401
import nki.language as nl
import numpy as np

from rmsnorm_matmul.reference import fold_gamma

IMPLEMENTED = False
EPS = 1e-6
DTYPES = ("float32", "bfloat16")
SUPPORTS_RAGGED = False


def prepare(x: np.ndarray, gamma: np.ndarray, w: np.ndarray) -> tuple:
    """Fold gamma into W offline. Kernel signature becomes kernel(x, w_folded)."""
    return x, fold_gamma(gamma, w).astype(w.dtype)


@nki.jit
def kernel(x, w_folded):
    T, D = x.shape
    _, N = w_folded.shape
    y = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    # TODO(day 5)
    return y
