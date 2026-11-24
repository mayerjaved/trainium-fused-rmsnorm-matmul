"""v2, Day 3: the actual fusion. Normalized activations never touch HBM.

Start from a copy of your working naive.py, not from a blank file.

Plan
----
for each block of 128 tokens:
    load x_tile [128, D]                      HBM -> SBUF, once
    compute inv_rms [128, 1] and xn_tile      exactly as in naive.py
    transpose xn_tile into D/128 tiles of     xnT[k] : [128 (d), 128 (tokens)], kept in SBUF
    for each output tile n (512 wide):
        for each k:
            nc_matmul(dst=psum, stationary=xnT[k], moving=w[k-tile, n-tile])
        evict psum -> SBUF, DMA -> y

SBUF budget per partition, Llama-3.1-8B (D = 4096), fp32:
    x_tile     D * 4 B              = 16 KiB
    xnT tiles  (D/128) * 128 * 4 B  = 16 KiB
    w tile     512 * 4 B            =  2 KiB per buffer
    y tile     512 * 4 B            =  2 KiB per buffer
    -> well under 192 KiB (trn1) / 224 KiB (trn2) per partition.
The simulator does NOT check SBUF/PSUM capacity, so do this arithmetic yourself
and assert on it.

What this version still wastes
------------------------------
W is re-read from HBM for every 128-token block: ceil(T / 128) full reads of W.
For Llama-3.1-8B, W is 48 MiB in bf16, which does not fit in SBUF.
`python -m rmsnorm_matmul.roofline` shows how much traffic that adds.
Day 5 fixes it with a different loop order.
"""

import nki
import nki.isa as nisa  # noqa: F401
import nki.language as nl

IMPLEMENTED = False
EPS = 1e-6
DTYPES = ("float32",)
SUPPORTS_RAGGED = False

P = 128
N_TILE = 512


@nki.jit
def kernel(x, gamma, w):
    T, D = x.shape
    _, N = w.shape
    assert T % P == 0 and D % P == 0 and N % N_TILE == 0, "full tiles only for now"

    y = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)

    for t in nl.affine_range(T // P):
        pass  # TODO(day 3): norm + transpose into SBUF, then the n/k matmul loops

    return y
