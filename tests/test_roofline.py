"""Sanity checks on the traffic model and ceilings. These run anywhere."""

import pytest

from rmsnorm_matmul import roofline as rl
from rmsnorm_matmul.shapes import LLAMA_3_1_8B

D, N = LLAMA_3_1_8B.hidden, LLAMA_3_1_8B.qkv_out


def test_intensity_grows_with_tokens():
    values = [rl.intensity(T, D, N) for T in (1, 16, 128, 1024, 4096)]
    assert values == sorted(values)


def test_unfused_costs_exactly_one_activation_round_trip():
    T = 512
    extra = rl.unfused_bytes(T, D, N) - rl.min_bytes(T, D, N)
    assert extra == 2 * T * D * 2  # write + read, bf16


def test_streaming_w_once_is_compulsory_traffic():
    assert rl.tiled_bytes(2048, D, N, w_reads=1) == rl.min_bytes(2048, D, N)


def test_rereading_w_per_block_dominates_at_large_T():
    T = 4096
    assert rl.tiled_bytes(T, D, N) > 10 * rl.min_bytes(T, D, N)


def test_trn1_peak_matches_pe_array_math():
    assert rl.TRN1.peak_tflops["bfloat16"] == pytest.approx(128 * 128 * 2 * 2.8e9 / 1e12, rel=1e-3)


def test_trn1_ridge_point():
    # 91.8 TFLOPS over 410 GB/s (820 GB/s split across 2 cores)
    assert rl.TRN1.ridge_point("bfloat16", rl.TRN1.hbm_gbps_core_share) == pytest.approx(224, rel=0.01)


@pytest.mark.parametrize("spec", [rl.TRN1, rl.TRN2], ids=lambda s: s.target)
def test_decode_is_memory_bound_and_long_prefill_is_compute_bound(spec):
    bw = spec.hbm_gbps_core_share
    ridge = spec.ridge_point("bfloat16", bw)
    assert rl.intensity(1, D, N) < ridge
    assert rl.intensity(4096, D, N) > ridge


def test_latency_bound_is_positive_and_monotonic():
    lat = [rl.predicted_latency_us(rl.TRN1, T, D, N, "bfloat16", 410.0) for T in (128, 512, 2048)]
    assert all(v > 0 for v in lat) and lat == sorted(lat)


@pytest.mark.parametrize(
    "variant, w_reads, mib",
    [("naive", 16, 840), ("fused", 16, 808), ("optimized", 2, 136), ("deferred", 16, 808)],
)
def test_variant_traffic_at_t2048(variant, w_reads, mib):
    p = rl.predict_variant(rl.TRN1, variant, 2048, D, N, "bfloat16", 410.0)
    assert p.w_reads == w_reads
    assert p.hbm_bytes / rl.MiB == pytest.approx(mib, abs=0.01)  # + 8 KiB of gamma


def test_super_blocks_flip_the_kernel_to_compute_bound():
    fused = rl.predict_variant(rl.TRN1, "fused", 2048, D, N, "bfloat16", 410.0)
    opt = rl.predict_variant(rl.TRN1, "optimized", 2048, D, N, "bfloat16", 410.0)
    assert fused.bound == "memory" and opt.bound == "compute"
    assert fused.floor_us / opt.floor_us == pytest.approx(1.8, abs=0.1)


def test_one_token_tile_reads_w_once_in_every_variant():
    preds = [rl.predict_variant(rl.TRN1, v, 128, D, N, "bfloat16", 410.0) for v in rl.VARIANT_TOKEN_BLOCK]
    assert {p.w_reads for p in preds} == {1}
