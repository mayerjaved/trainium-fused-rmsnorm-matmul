"""v3+, Day 5: one change at a time, measured after each.

Build the kernel through a factory so each experiment is a parameter, not a fork:
`make_kernel(n_tile=256)` and `make_kernel(n_tile=512)` are two rows in the results
table from the same source.

Experiments, roughly in order of expected payoff. Record every one in
docs/devlog.md, including the ones that made things slower.

1. bf16 inputs. TensorE runs fp32 at 1/4 the bf16 rate. PSUM still accumulates
   in fp32, so accuracy holds; the norm math (sum of squares, rsqrt) should stay
   in fp32.
2. Loop order / W reuse. Stop re-reading W for every token block:
     a. If all of xn^T fits in SBUF (T * D * 2 B; 16 MiB for T = 2048, D = 4096),
        normalize every token block first, then stream W exactly once.
     b. Otherwise make N the outer loop: hold one [D, n_tile] column block of W
        in SBUF (4096 x 512 x 2 B = 4 MiB) and sweep the token blocks under it.
   Compare measured bytes against roofline.tiled_bytes(w_reads=...).
3. Overlap DMA with compute. Allocate 2-3 buffers for the W and x tiles so the
   load for iteration i+1 is in flight while TensorE works on iteration i.
   Check the profile: TensorE should not sit idle waiting on DMA.
4. Tile sizes. Sweep n_tile in {128, 256, 512} and the token block. Bigger moving
   tiles amortize fixed matmul overhead; check that PSUM eviction (ScalarE /
   VectorE copying 128 x n_tile fp32 out) does not become the bottleneck.
5. Transpose strategy. dma_transpose (DMA engines) vs nc_transpose (TensorE time,
   via PSUM). The second competes with the matmul for the PE array.
"""

import nki
import nki.isa as nisa  # noqa: F401
import nki.language as nl

IMPLEMENTED = False
EPS = 1e-6
DTYPES = ("float32", "bfloat16")
SUPPORTS_RAGGED = False

P = 128


def make_kernel(*, n_tile: int = 512, token_block: int = 128, w_resident: bool = False, buffers: int = 2):
    """Return an @nki.jit kernel specialized for these compile-time choices."""
    assert n_tile <= 512 and token_block == P, "start simple; relax once it works"

    @nki.jit
    def kernel(x, gamma, w):
        T, D = x.shape
        _, N = w.shape
        y = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
        # TODO(day 5)
        return y

    return kernel


kernel = make_kernel()
