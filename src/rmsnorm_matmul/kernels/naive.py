"""v1, Day 2: correct first, fast later.

One kernel, two phases. The normalized activations are written to an HBM
scratch buffer and read back, which is exactly the round trip that Day 3 removes.
Keep this version: it is the "unfused" row of the results table.

Layout tension (the core design problem of the whole project)
-------------------------------------------------------------
* RMSNorm reduces along D. Reductions along the FREE axis are cheap (VectorE /
  ScalarE), reductions across PARTITIONS are not. So the norm wants tokens on
  the 128 partitions and D on the free axis: x as stored, [T, D].
* nc_matmul contracts over the PARTITION dim of both operands:
  nc_matmul(stationary [K, M], moving [K, N]) -> stationary.T @ moving, [M, N] in PSUM.
  So the matmul wants D on the partitions: xn^T, [D, T].
  You have to transpose somewhere. Where you do it is a decision you will
  defend in the README.

Phase 1: RMSNorm (tokens on partitions)
---------------------------------------
for each block of 128 tokens:
    x_tile  [128, D]  nisa.dma_copy HBM -> SBUF
    sumsq   [128, 1]  sum of x^2 along the free axis. Options:
                        nisa.activation(op=nl.square, ..., reduce_op=nl.add, reduce_res=sumsq)
                        or nisa.tensor_tensor (multiply) + nisa.tensor_reduce(op=nl.add, axis=1)
    inv_rms [128, 1]  rsqrt(sumsq / D + eps)
                        nisa.activation(op=nl.rsqrt, data=sumsq, scale=1/D, bias=eps_tile)
                        On NeuronCore-v2 the bias must be a [128, 1] tile, not a float.
    xn_tile [128, D]  x * inv_rms: one scalar per partition -> nisa.tensor_scalar(op0=nl.multiply)
                      then * gamma. gamma varies along the free axis, so every partition
                      needs a copy of it (broadcast DMA), OR see the hint below.
    nisa.dma_copy xn_tile -> xn_hbm

Phase 2: matmul (the tutorial pattern)
--------------------------------------
for m in token tiles (128), n in output tiles (512):
    psum [128, 512] fp32   nl.ndarray(..., dtype=nl.float32, buffer=nl.psum)
    for k in D tiles (128):
        nisa.nc_matmul(dst=psum, stationary=xnT[k-tile, m-tile], moving=w[k-tile, n-tile])
        (repeated calls into the same PSUM tile accumulate: see the matmul tutorial)
    evict PSUM -> SBUF (nisa.tensor_copy), then nisa.dma_copy -> y[m-tile, n-tile]
    PSUM cannot DMA straight to HBM.

Getting xn^T: nisa.dma_transpose (the fast path needs 2-byte dtypes) or
nisa.nc_transpose on TensorE (up to 128 x 128, goes through PSUM).

Hint on gamma: once a tile is transposed to [D, T], gamma is one scalar per
partition, so it becomes a cheap tensor_scalar multiply. Or fold it into W
offline (reference.fold_gamma) and drop it from the kernel entirely.

Check every signature against the API reference for your SDK version: the
names above are from the v2.32 docs, and NKI has changed between releases.
"""

import nki
import nki.isa as nisa  # noqa: F401  (you will need it)
import nki.language as nl

IMPLEMENTED = False  # flip to True when the tests should run this kernel
EPS = 1e-6
DTYPES = ("float32",)
SUPPORTS_RAGGED = False

P = 128  # partitions per tile (nl.tile_size.pmax)
N_TILE = 512  # matmul moving free size (nl.tile_size.gemm_moving_fmax)


@nki.jit
def kernel(x, gamma, w):
    T, D = x.shape
    D_w, N = w.shape
    assert D == D_w, f"x is [T, {D}] but w is [{D_w}, N]"
    assert T % P == 0 and D % P == 0 and N % N_TILE == 0, "v1 handles full tiles only"

    y = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    xn_hbm = nl.ndarray((T, D), dtype=x.dtype, buffer=nl.hbm)  # the round trip

    # Phase 1: RMSNorm, one block of 128 tokens at a time.
    for t in nl.affine_range(T // P):
        pass  # TODO(day 2): load x[t], compute inv_rms, normalize, scale by gamma, store to xn_hbm

    # Phase 2: tiled matmul over xn_hbm and w.
    for m in nl.affine_range(T // P):
        for n in nl.affine_range(N // N_TILE):
            pass  # TODO(day 2): accumulate over D tiles in PSUM, evict, store y[m, n]

    return y
