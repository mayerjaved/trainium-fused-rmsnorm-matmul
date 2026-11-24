"""Every kernel variant vs. the float64 reference, in the NKI CPU simulator.

Needs the `nki` package (Linux x86_64: WSL2, Codespaces or an EC2 box).
Skipped elsewhere. A variant is skipped until its IMPLEMENTED flag is True.

    pytest tests/test_kernels_sim.py -k naive -v
"""

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="nki wheels are Linux x86_64 only")

from rmsnorm_matmul import reference as ref  # noqa: E402
from rmsnorm_matmul.kernels import VARIANTS, load, prepare_args  # noqa: E402
from rmsnorm_matmul.shapes import CORRECTNESS_SHAPES, RAGGED_SHAPES  # noqa: E402

pytestmark = pytest.mark.nki


def _cast(arrays, dtype):
    if dtype == "float32":
        return [np.asarray(a, dtype=np.float32) for a in arrays]
    ml_dtypes = pytest.importorskip("ml_dtypes")
    return [np.asarray(a).astype(ml_dtypes.bfloat16) for a in arrays]


def _check(variant, shape, dtype):
    mod = load(variant)
    if not mod.IMPLEMENTED:
        pytest.skip(f"{variant} not implemented yet")
    if dtype not in mod.DTYPES:
        pytest.skip(f"{variant} does not support {dtype}")

    # bf16-exact inputs: the kernel and the reference start from identical values.
    x, gamma, w = ref.make_inputs(shape.T, shape.D, shape.N, seed=shape.T + shape.D, bf16_exact=True)
    expected = ref.rmsnorm_matmul(x, gamma, w, eps=mod.EPS)

    args = _cast(prepare_args(mod, x, gamma, w), dtype)
    out = nki.simulate(mod.kernel)(*args)
    ref.assert_close(np.asarray(out, dtype=np.float64), expected, dtype)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=lambda s: s.id)
@pytest.mark.parametrize("variant", VARIANTS)
def test_matches_reference(variant, shape, dtype):
    _check(variant, shape, dtype)


@pytest.mark.parametrize("shape", RAGGED_SHAPES, ids=lambda s: s.id)
@pytest.mark.parametrize("variant", VARIANTS)
def test_ragged_shapes(variant, shape):
    if not load(variant).SUPPORTS_RAGGED:
        pytest.skip(f"{variant} needs full tiles")
    _check(variant, shape, "float32")
