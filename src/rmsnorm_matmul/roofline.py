"""Hardware ceilings and a traffic model for the roofline analysis.

Spec numbers come from the NKI architecture guides for Neuron SDK v2.32
(NeuronCore-v2 = Trn1/Inf2, NeuronCore-v3 = Trn2). They are vendor peaks.
On Day 4 you measure your own ceilings with a DMA-copy probe and a large
resident matmul, then record them in MEASURED below. Plot both: the gap
between spec and measured is part of the story.

Run `python -m rmsnorm_matmul.roofline` to print a prediction table for the
benchmark shapes before you measure anything.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

MiB = 1024 * 1024
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "fp8": 1}


@dataclass(frozen=True)
class NeuronCoreSpec:
    name: str
    target: str  # value for NEURON_PLATFORM_TARGET_OVERRIDE
    clock_ghz: float
    peak_tflops: dict[str, float]  # dense, per NeuronCore
    hbm_gbps_device: float  # whole device (chip)
    cores_per_device: int
    sbuf_bytes: int
    psum_bytes: int
    partitions: int = 128
    notes: str = ""

    @property
    def hbm_gbps_core_share(self) -> float:
        """Device bandwidth split evenly across its cores. A single-core kernel may get more."""
        return self.hbm_gbps_device / self.cores_per_device

    def ridge_point(self, dtype: str, hbm_gbps: float) -> float:
        """FLOP/byte where the kernel stops being memory-bound."""
        return self.peak_tflops[dtype] * 1e12 / (hbm_gbps * 1e9)


TRN1 = NeuronCoreSpec(
    name="NeuronCore-v2 (Trn1 / Inf2)",
    target="trn1",
    clock_ghz=2.8,
    # 128 x 128 PE array x 2 FLOP/MAC x 2.8 GHz = 91.8 TFLOPS
    peak_tflops={"bfloat16": 91.8, "float32": 22.9},
    hbm_gbps_device=820.0,
    cores_per_device=2,
    sbuf_bytes=24 * MiB,  # 128 partitions x 192 KiB
    psum_bytes=2 * MiB,  # 128 partitions x 16 KiB, 8 banks of 512 fp32
)

TRN2 = NeuronCoreSpec(
    name="NeuronCore-v3 (Trn2)",
    target="trn2",
    clock_ghz=2.4,
    peak_tflops={"bfloat16": 79.0, "float32": 20.0, "fp8": 158.0},
    hbm_gbps_device=3000.0,
    cores_per_device=8,
    sbuf_bytes=28 * MiB,  # 128 partitions x 224 KiB
    psum_bytes=2 * MiB,
    notes="Trn2 runs two physical cores as one logical core by default (LNC=2). "
    "Compile with --lnc=1 to compare against one physical core.",
)

SPECS = {s.target: s for s in (TRN1, TRN2)}


@dataclass
class MeasuredCeilings:
    """Fill these in on Day 4 from your probe kernels."""

    dma_gbps: float | None = None
    matmul_tflops: dict[str, float] = field(default_factory=dict)


MEASURED: dict[str, MeasuredCeilings] = {
    "trn1": MeasuredCeilings(),
    "trn2": MeasuredCeilings(),
}


# ---------------------------------------------------------------- traffic model


def flops(T: int, D: int, N: int) -> int:
    """Matmul FLOPs plus the norm (square, sum, scale by 1/rms, scale by gamma)."""
    return 2 * T * D * N + 4 * T * D


def min_bytes(T: int, D: int, N: int, in_dtype: str = "bfloat16", out_dtype: str = "bfloat16") -> int:
    """Compulsory HBM traffic: read x, gamma and W once, write y once.

    This is the x-axis convention for the roofline (arithmetic intensity =
    flops / min_bytes), so every variant of the same shape sits at the same x.
    """
    b_in, b_out = DTYPE_BYTES[in_dtype], DTYPE_BYTES[out_dtype]
    return b_in * (T * D + D + D * N) + b_out * T * N


def unfused_bytes(T: int, D: int, N: int, in_dtype: str = "bfloat16", out_dtype: str = "bfloat16") -> int:
    """Two kernels: the normalized x is written to HBM and read back.

    That round trip is 2 * T * D extra elements. It is what fusion removes.
    """
    return min_bytes(T, D, N, in_dtype, out_dtype) + 2 * T * D * DTYPE_BYTES[in_dtype]


def tiled_bytes(
    T: int,
    D: int,
    N: int,
    token_block: int = 128,
    w_reads: int | None = None,
    in_dtype: str = "bfloat16",
    out_dtype: str = "bfloat16",
) -> int:
    """Traffic for a kernel that loops over token blocks and re-reads W each block.

    W is D x N. For Llama-3.1-8B QKV that is 4096 x 6144 x 2 B = 48 MiB, which
    does not fit in SBUF, so a simple loop order reads it ceil(T / token_block)
    times. Pass w_reads=1 for a loop order that streams W exactly once.
    """
    if w_reads is None:
        w_reads = math.ceil(T / token_block)
    b_in, b_out = DTYPE_BYTES[in_dtype], DTYPE_BYTES[out_dtype]
    return b_in * (T * D + D + w_reads * D * N) + b_out * T * N


def intensity(T: int, D: int, N: int, in_dtype: str = "bfloat16", out_dtype: str = "bfloat16") -> float:
    return flops(T, D, N) / min_bytes(T, D, N, in_dtype, out_dtype)


def attainable_tflops(spec: NeuronCoreSpec, dtype: str, ai: float, hbm_gbps: float) -> float:
    """Roofline: min(compute peak, intensity x bandwidth)."""
    return min(spec.peak_tflops[dtype], ai * hbm_gbps * 1e9 / 1e12)


def predicted_latency_us(spec: NeuronCoreSpec, T: int, D: int, N: int, dtype: str, hbm_gbps: float) -> float:
    """Lower bound on latency: whichever of compute or compulsory traffic takes longer."""
    t_compute = flops(T, D, N) / (spec.peak_tflops[dtype] * 1e12)
    t_memory = min_bytes(T, D, N, dtype, dtype) / (hbm_gbps * 1e9)
    return max(t_compute, t_memory) * 1e6


def sbuf_fraction(n_bytes: int, spec: NeuronCoreSpec) -> float:
    """How much of SBUF a buffer takes. The simulator does NOT check capacity, so check it yourself."""
    return n_bytes / spec.sbuf_bytes


# ---------------------------------------------------------------- CLI


def _main() -> None:
    from rmsnorm_matmul.shapes import DECODE_TOKENS, MODELS, PREFILL_TOKENS

    p = argparse.ArgumentParser(description="Print roofline predictions for the benchmark shapes.")
    p.add_argument("--target", choices=sorted(SPECS), default="trn1")
    p.add_argument("--model", choices=sorted(MODELS), default="Llama-3.1-8B")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument(
        "--bandwidth",
        choices=["device", "core-share"],
        default="core-share",
        help="HBM ceiling: whole-device bandwidth, or the device split evenly across cores",
    )
    args = p.parse_args()

    spec, model = SPECS[args.target], MODELS[args.model]
    bw = spec.hbm_gbps_device if args.bandwidth == "device" else spec.hbm_gbps_core_share
    ridge = spec.ridge_point(args.dtype, bw)
    elem = DTYPE_BYTES[args.dtype]

    print(f"{spec.name}, {args.dtype}, HBM {bw:.0f} GB/s ({args.bandwidth})")
    print(f"peak {spec.peak_tflops[args.dtype]:.1f} TFLOPS, ridge point {ridge:.0f} FLOP/byte")
    print(f"{model.name}: D={model.hidden}, N={model.qkv_out}, "
          f"W = {model.hidden * model.qkv_out * elem / MiB:.1f} MiB "
          f"({sbuf_fraction(model.hidden * model.qkv_out * elem, spec):.0%} of SBUF)\n")

    hdr = f"{'T':>6} {'FLOP/B':>8} {'bound':>7} {'roof TF':>8} {'min us':>8} {'unfused +%':>10} {'W re-read +%':>12}"
    print(hdr)
    print("-" * len(hdr))
    for T in DECODE_TOKENS + PREFILL_TOKENS:
        D, N = model.hidden, model.qkv_out
        ai = intensity(T, D, N, args.dtype, args.dtype)
        base = min_bytes(T, D, N, args.dtype, args.dtype)
        extra_unfused = unfused_bytes(T, D, N, args.dtype, args.dtype) / base - 1
        extra_reread = tiled_bytes(T, D, N, in_dtype=args.dtype, out_dtype=args.dtype) / base - 1
        print(
            f"{T:>6} {ai:>8.1f} {'memory' if ai < ridge else 'compute':>7} "
            f"{attainable_tflops(spec, args.dtype, ai, bw):>8.1f} "
            f"{predicted_latency_us(spec, T, D, N, args.dtype, bw):>8.1f} "
            f"{extra_unfused:>10.1%} {extra_reread:>12.1%}"
        )
    print("\nunfused +%: extra HBM bytes if normalized x round-trips through HBM")
    print("W re-read +%: extra HBM bytes if W is re-read for every 128-token block")


if __name__ == "__main__":
    _main()
