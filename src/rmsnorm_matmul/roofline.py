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


# ---------------------------------------------------------------- per-variant model

# Tokens that share one load of each W block. naive, fused and deferred sweep W
# once per 128-token tile. optimized groups 8 tiles into a 1,024-token super-block,
# the largest that fits next to a double-buffered W block in 192 KiB per partition.
VARIANT_TOKEN_BLOCK = {"naive": 128, "fused": 128, "optimized": 1024, "deferred": 128}


@dataclass(frozen=True)
class VariantPrediction:
    """Predicted HBM traffic and time for one kernel variant at one shape.

    floor_us assumes DMA and TensorE overlap perfectly, so the slower one sets
    the time. serial_us assumes they never overlap (load, then compute). A real
    kernel lands between the two, or above serial_us if DMA or TensorE run
    below their spec peaks.
    """

    variant: str
    T: int
    w_reads: int
    hbm_bytes: int
    t_memory_us: float
    t_compute_us: float
    t_serial_pass_us: float  # naive's norm pass: runs before the matmul, overlaps nothing
    useful_flops: int

    @property
    def floor_us(self) -> float:
        return self.t_serial_pass_us + max(self.t_memory_us, self.t_compute_us)

    @property
    def serial_us(self) -> float:
        return self.t_serial_pass_us + self.t_memory_us + self.t_compute_us

    @property
    def bound(self) -> str:
        return "memory" if self.t_memory_us > self.t_compute_us else "compute"

    def pct_of_peak(self, spec: NeuronCoreSpec, dtype: str, time_us: float) -> float:
        """Useful matmul FLOPs over what TensorE could do at peak in that time."""
        return self.useful_flops / (time_us * 1e-6 * spec.peak_tflops[dtype] * 1e12)


def predict_variant(
    spec: NeuronCoreSpec, variant: str, T: int, D: int, N: int, dtype: str, hbm_gbps: float
) -> VariantPrediction:
    """Bytes and time for naive / fused / optimized / deferred, from the loop structure alone.

    TensorE streams one moving column per cycle through its 128 x 128 array, so
    the matmul takes 2*T*D*N / peak. Each 128 x 128 transpose is one more
    128-column pass, which adds P / N of the matmul time (about 2% for N = 6144).
    Every variant transposes its token tiles on TensorE: deferred flips raw x
    instead of the normalized x, but still flips it. ScalarE / VectorE work (the
    norm, PSUM eviction) is assumed hidden under the TensorE and DMA time.

    deferred reads the gamma-folded W, which is prepared offline and has the same
    size as W, so its traffic equals fused.
    """
    b = DTYPE_BYTES[dtype]
    w_reads = math.ceil(T / VARIANT_TOKEN_BLOCK[variant])
    traffic = tiled_bytes(T, D, N, w_reads=w_reads, in_dtype=dtype, out_dtype=dtype)

    serial_pass_bytes = 0
    if variant == "naive":
        # Pass 1 writes xn to HBM; pass 2 reads xn instead of x, so x is still read once.
        serial_pass_bytes = b * (T * D + D) + b * T * D  # read x and gamma, write xn
        # Pass 2 reads xn (same size as x) in place of x, and gamma belongs to pass 1.
        traffic -= b * D

    matmul_flops = 2 * T * D * N
    t_matmul = matmul_flops / (spec.peak_tflops[dtype] * 1e12)
    t_compute = t_matmul * (1 + spec.partitions / N)  # + transposes on TensorE
    t_memory = traffic / (hbm_gbps * 1e9)
    t_serial = serial_pass_bytes / (hbm_gbps * 1e9)

    return VariantPrediction(
        variant=variant,
        T=T,
        w_reads=w_reads,
        hbm_bytes=traffic + serial_pass_bytes,
        t_memory_us=t_memory * 1e6,
        t_compute_us=t_compute * 1e6,
        t_serial_pass_us=t_serial * 1e6,
        useful_flops=matmul_flops,
    )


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
    p.add_argument(
        "--variants",
        action="store_true",
        help="print predicted time per kernel variant (naive / fused / optimized / deferred) instead",
    )
    args = p.parse_args()
    if args.variants:
        _print_variants(args)
        return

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


def _print_variants(args: argparse.Namespace) -> None:
    from rmsnorm_matmul.shapes import MODELS

    spec, model = SPECS[args.target], MODELS[args.model]
    bw = spec.hbm_gbps_device if args.bandwidth == "device" else spec.hbm_gbps_core_share
    D, N = model.hidden, model.qkv_out
    tokens = (128, 512, 2048)
    variants = ("naive", "fused", "optimized", "deferred")
    preds = {(v, T): predict_variant(spec, v, T, D, N, args.dtype, bw) for v in variants for T in tokens}

    print(f"{spec.name}, {args.dtype}, HBM {bw:.0f} GB/s ({args.bandwidth}), {model.name} QKV")
    print("time in us: floor (DMA and TensorE overlap) - serial (no overlap)\n")
    print("| Variant | " + " | ".join(f"T={T}" for T in tokens)
          + f" | W reads (T={tokens[-1]}) | HBM MiB (T={tokens[-1]}) | bound | % of peak | vs naive |")
    print("|---|" + "---:|" * (len(tokens) + 5))
    naive_floor = preds[("naive", tokens[-1])].floor_us
    for v in variants:
        last = preds[(v, tokens[-1])]
        cells = [f"{preds[(v, T)].floor_us:,.0f}-{preds[(v, T)].serial_us:,.0f}" for T in tokens]
        pct = f"{last.pct_of_peak(spec, args.dtype, last.serial_us):.0%}-{last.pct_of_peak(spec, args.dtype, last.floor_us):.0%}"
        print(f"| {v} | " + " | ".join(cells)
              + f" | {last.w_reads} | {last.hbm_bytes / MiB:,.0f} | {last.bound} | {pct}"
              + f" | {naive_floor / last.floor_us:.2f}x |")


if __name__ == "__main__":
    _main()
