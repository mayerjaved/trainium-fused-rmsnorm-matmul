"""Day 1 smoke test: elementwise add, following the NKI quickstart pattern.

If this runs in the simulator, your environment works. Run it with
`python scripts/smoke_simulator.py`.
"""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def add_kernel(a_input, b_input):
    assert a_input.shape == b_input.shape
    assert a_input.shape[0] <= nl.tile_size.pmax  # at most 128 partitions

    a_tile = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_tile, src=a_input)  # HBM -> SBUF

    b_tile = nl.ndarray(b_input.shape, dtype=b_input.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_tile, src=b_input)

    c_tile = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=c_tile, data1=a_tile, data2=b_tile, op=nl.add)  # VectorE

    c_output = nl.ndarray(a_input.shape, dtype=a_input.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=c_output, src=c_tile)  # SBUF -> HBM
    return c_output
