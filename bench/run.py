"""Benchmark one variant across token counts on a Neuron device.

    python -m bench.run --target trn1 --variant baseline --model Llama-3.1-8B --dtype bfloat16
    python -m bench.run --target trn1 --variant fused    --model Llama-3.1-8B --dtype bfloat16

Each shape: build inputs, trace with torch_neuronx, check the output against the
float64 reference (a fast wrong kernel is worthless), then time it. One CSV row
per shape goes to bench/results/<target>.csv. Every NEFF lands in
build/<variant>/<shape>/ so you can profile it afterwards.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path

import numpy as np

from bench.harness import append_rows, env_info, flatten, time_callable
from rmsnorm_matmul import reference as ref
from rmsnorm_matmul import roofline as rl
from rmsnorm_matmul.shapes import MODELS, PREFILL_TOKENS, Shape

ROOT = Path(__file__).resolve().parent.parent


def compiler_args(target: str, extra: str) -> str:
    # --auto-cast=none: by default the compiler may downcast fp32 matmuls to bf16,
    # which would make an fp32 baseline secretly a bf16 one.
    args = ["--auto-cast=none"]
    if target == "trn2":
        args.append("--lnc=1")  # one physical core, to match a single-core kernel
    if extra:
        args.append(extra)
    return " ".join(args)


def build_module(variant: str, x, gamma, w, eps: float, torch_dtype):
    import torch

    from bench.modules import NkiKernel, RMSNormLinear
    from rmsnorm_matmul.kernels import load, prepare_args

    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch_dtype)  # noqa: E731
    if variant == "baseline":
        return RMSNormLinear(to_t(gamma), to_t(w), eps), eps
    mod = load(variant)
    if not mod.IMPLEMENTED:
        raise SystemExit(f"{variant} is not implemented yet")
    _, *weights = prepare_args(mod, x, gamma, w)
    return NkiKernel(mod, [to_t(a) for a in weights]), mod.EPS


def run_shape(args, shape: Shape) -> dict:
    import torch
    import torch_neuronx

    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    x, gamma, w = ref.make_inputs(shape.T, shape.D, shape.N, seed=0, bf16_exact=True)
    module, eps = build_module(args.variant, x, gamma, w, args.eps, torch_dtype)
    x_t = torch.from_numpy(x).to(torch_dtype)

    workdir = ROOT / "build" / args.variant / f"{shape.id}-{args.dtype}"
    cargs = compiler_args(args.target, args.compiler_args)
    traced = torch_neuronx.trace(module, (x_t,), compiler_args=cargs, compiler_workdir=str(workdir))

    out = traced(x_t).float().numpy()
    err = ref.max_rel_error(out, ref.rmsnorm_matmul(x, gamma, w, eps))
    if err > ref.TOLERANCES[args.dtype]:
        raise SystemExit(f"{args.variant} {shape.id}: max rel error {err:.2e}, refusing to time a wrong result")

    timing = time_callable(traced, x_t, warmup=args.warmup, iters=args.iters)
    flops = rl.flops(shape.T, shape.D, shape.N)
    return {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "target": args.target,
        "variant": args.variant,
        "label": args.label,
        "model": args.model,
        "T": shape.T,
        "D": shape.D,
        "N": shape.N,
        "dtype": args.dtype,
        **flatten(timing),
        "wall_tflops": round(flops / (timing.median_us * 1e-6) / 1e12, 3),
        "device_us": "",  # fill in from the profiler
        "intensity": round(rl.intensity(shape.T, shape.D, shape.N, args.dtype, args.dtype), 2),
        "max_rel_err": f"{err:.2e}",
        "compiler_args": cargs,
        "workdir": str(workdir.relative_to(ROOT)),
        **env_info(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", choices=sorted(rl.SPECS), required=True)
    p.add_argument("--variant", required=True, help="baseline, or a kernel variant name")
    p.add_argument("--model", choices=sorted(MODELS), default="Llama-3.1-8B")
    p.add_argument("--tokens", type=int, nargs="+", default=PREFILL_TOKENS)
    p.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    p.add_argument("--eps", type=float, default=ref.DEFAULT_EPS)
    p.add_argument("--label", default="", help="free text for this run, e.g. 'n_tile=256'")
    p.add_argument("--compiler-args", default="", help="extra neuronx-cc flags")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", args.target)
    out = args.out or ROOT / "bench" / "results" / f"{args.target}.csv"
    model = MODELS[args.model]
    for T in args.tokens:
        row = run_shape(args, model.qkv_shape(T))
        append_rows(out, [row])
        print(f"{row['variant']:>10} T={T:<5} median {row['median_us']:>9.1f} us  "
              f"{row['wall_tflops']:>6.2f} TFLOPS (wall)  err {row['max_rel_err']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
