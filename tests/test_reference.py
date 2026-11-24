"""Checks on the reference math. These run anywhere, including macOS."""

import numpy as np
import pytest

from rmsnorm_matmul import reference as ref
from rmsnorm_matmul.shapes import CORRECTNESS_SHAPES, RAGGED_SHAPES


def test_rows_have_unit_rms_when_gamma_is_one():
    x, _, _ = ref.make_inputs(64, 256, 512)
    xn = ref.rmsnorm(x, np.ones(256), eps=0.0)
    np.testing.assert_allclose(np.sqrt(np.mean(xn**2, axis=-1)), 1.0, rtol=1e-12)


def test_rmsnorm_is_scale_invariant():
    x, gamma, _ = ref.make_inputs(32, 256, 512)
    x = x.astype(np.float64)  # scale in float64, so the input itself isn't rounded
    np.testing.assert_allclose(ref.rmsnorm(7.5 * x, gamma, eps=0.0), ref.rmsnorm(x, gamma, eps=0.0), rtol=1e-12)


def test_matches_hand_computed_example():
    x = np.array([[3.0, 4.0]])  # mean of squares = 12.5
    out = ref.rmsnorm(x, np.array([1.0, 2.0]), eps=0.0)
    np.testing.assert_allclose(out, [[3 / np.sqrt(12.5), 8 / np.sqrt(12.5)]])


@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES + RAGGED_SHAPES, ids=lambda s: s.id)
def test_deferred_normalization_is_exact(shape):
    """The Day 5 reordering gives the same answer, up to float64 rounding."""
    x, gamma, w = ref.make_inputs(shape.T, shape.D, shape.N, seed=1)
    direct = ref.rmsnorm_matmul(x, gamma, w)
    deferred = ref.rmsnorm_matmul_deferred(x, ref.fold_gamma(gamma, w))
    assert ref.max_rel_error(deferred, direct) < 1e-12


def test_bf16_rounding_clears_low_bits():
    a = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    assert np.all(ref.to_bf16(a).view(np.uint32) & 0xFFFF == 0)


def test_bf16_rounding_keeps_representable_values():
    a = np.array([0.0, 1.0, -2.5, 0.15625, 65280.0], dtype=np.float32)
    np.testing.assert_array_equal(ref.to_bf16(a), a)


def test_bf16_rounding_ties_to_even():
    # bf16 spacing at 1.0 is 2^-7, so these two sit exactly halfway between neighbors.
    a = np.array([1 + 2**-8, 1 + 3 * 2**-8], dtype=np.float32)
    np.testing.assert_array_equal(ref.to_bf16(a), [1.0, 1 + 2**-6])


def test_bf16_exact_inputs_are_bf16_exact():
    x, gamma, w = ref.make_inputs(128, 256, 512, bf16_exact=True)
    for a in (x, gamma, w):
        np.testing.assert_array_equal(ref.to_bf16(a), a)


def test_assert_close_flags_nan():
    expected = np.ones((4, 4))
    actual = expected.copy()
    actual[0, 0] = np.nan
    with pytest.raises(AssertionError, match="NaN"):
        ref.assert_close(actual, expected)


def test_assert_close_flags_large_error():
    expected = np.ones((4, 4))
    with pytest.raises(AssertionError, match="relative error"):
        ref.assert_close(expected * 1.01, expected, "float32")
    ref.assert_close(expected * 1.01, expected, "bfloat16")  # within bf16 tolerance
