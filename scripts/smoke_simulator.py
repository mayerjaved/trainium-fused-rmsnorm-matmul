"""Day 1: prove the simulator works before writing anything real.

    python scripts/smoke_simulator.py
"""

import os

import numpy as np

os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn1")

import nki  # noqa: E402

from rmsnorm_matmul.kernels.smoke import add_kernel  # noqa: E402

a = np.random.default_rng(0).standard_normal((128, 512)).astype(np.float32)
b = np.random.default_rng(1).standard_normal((128, 512)).astype(np.float32)

out = nki.simulate(add_kernel)(a, b)
np.testing.assert_allclose(np.asarray(out), a + b, rtol=1e-6)
print(f"simulator OK (target={os.environ['NEURON_PLATFORM_TARGET_OVERRIDE']}, nki {getattr(nki, '__version__', '?')})")
