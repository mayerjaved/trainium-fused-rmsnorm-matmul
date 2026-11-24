"""Draw the roofline chart for the README.

    python scripts/plot_roofline.py --target trn1                 # ceilings + where each shape sits
    python scripts/plot_roofline.py --target trn1 --csv bench/results/trn1.csv

x = arithmetic intensity using compulsory traffic (roofline.min_bytes), so every
variant of the same shape lines up vertically. y = achieved TFLOPS. Uses the
profiler's device_us when present, otherwise wall-clock median_us (and says so).
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rmsnorm_matmul import roofline as rl  # noqa: E402
from rmsnorm_matmul.shapes import DECODE_TOKENS, MODELS, PREFILL_TOKENS  # noqa: E402

# Fixed categorical order: a variant keeps its color across every chart.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
VARIANT_ORDER = ["baseline", "naive", "fused", "optimized", "deferred"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def load_rows(paths: list[Path], dtype: str) -> tuple[dict, bool]:
    series, used_wall = defaultdict(list), False
    for path in paths:
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["dtype"] != dtype:
                    continue
                T, D, N = int(r["T"]), int(r["D"]), int(r["N"])
                us = float(r["device_us"]) if r.get("device_us") else float(r["median_us"])
                used_wall |= not r.get("device_us")
                name = r["variant"] + (f" ({r['label']})" if r.get("label") else "")
                series[name].append((rl.intensity(T, D, N, dtype, dtype), rl.flops(T, D, N) / (us * 1e-6) / 1e12, T))
    return series, used_wall


def color_index(name: str, seen: list[str]) -> int:
    base = name.split(" (")[0]
    if base in VARIANT_ORDER and name == base:
        return VARIANT_ORDER.index(base)
    if name not in seen:
        seen.append(name)
    return (len(VARIANT_ORDER) + seen.index(name)) % len(SERIES)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=sorted(rl.SPECS), default="trn1")
    p.add_argument("--model", choices=sorted(MODELS), default="Llama-3.1-8B")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--csv", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    spec, model = rl.SPECS[args.target], MODELS[args.model]
    peak = spec.peak_tflops[args.dtype]
    D, N = model.hidden, model.qkv_out
    tokens = DECODE_TOKENS + PREFILL_TOKENS
    xs = [rl.intensity(T, D, N, args.dtype, args.dtype) for T in tokens]
    x_lo, x_hi = min(xs) / 2, max(xs) * 2

    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)

    y_lo, y_hi = x_lo * spec.hbm_gbps_core_share / 1e3, peak * 2.2
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)

    # Ceilings: recessive gray, labeled directly along each slope.
    roofs = [("HBM, whole device", spec.hbm_gbps_device, "-"), ("HBM, per-core share", spec.hbm_gbps_core_share, "--")]
    measured = rl.MEASURED[args.target]
    if measured.dma_gbps:
        roofs.append(("HBM, measured", measured.dma_gbps, ":"))
    slope_labels = []
    for label, bw, style in roofs:
        ridge = peak * 1e12 / (bw * 1e9)
        ax.plot([x_lo, ridge, x_hi], [x_lo * bw / 1e3, peak, peak], color=INK_2, lw=1.2, ls=style)
        x_txt = (x_lo * ridge) ** 0.5 / 2
        slope_labels.append((f"{label}, {bw:.0f} GB/s", x_txt, x_txt * bw / 1e3))
    ax.annotate(f"{args.dtype} peak {peak:.0f} TFLOPS", (x_hi / 1.1, peak / 1.1), color=INK_2, fontsize=7,
                ha="right", va="top")
    if measured.matmul_tflops.get(args.dtype):
        m = measured.matmul_tflops[args.dtype]
        ax.axhline(m, color=INK_2, lw=1.2, ls=":")
        ax.annotate(f"measured matmul {m:.0f} TFLOPS", (x_hi / 1.1, m / 1.1), color=INK_2, fontsize=7,
                    ha="right", va="top")

    # Where each shape sits on the x-axis, labeled above the compute roof.
    for T, x in zip(tokens, xs):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
        ax.annotate(f"T={T}", (x, peak * 1.12), color=INK_2, fontsize=6, ha="center", rotation=90, va="bottom")

    series, used_wall = load_rows(args.csv, args.dtype) if args.csv else ({}, False)
    seen: list[str] = []
    def ladder_order(n: str) -> tuple:
        base = n.split(" (")[0]
        return (VARIANT_ORDER.index(base) if base in VARIANT_ORDER else len(VARIANT_ORDER), n)

    for name in sorted(series, key=ladder_order):
        pts = sorted(series[name])
        i = color_index(name, seen)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], lw=2, marker=MARKERS[i], ms=6,
                mec=SURFACE, mew=1.5, label=name, zorder=3)

    ax.set_xlabel("arithmetic intensity (FLOP / byte of compulsory HBM traffic)", color=INK, fontsize=9)
    ax.set_ylabel("achieved TFLOPS", color=INK, fontsize=9)
    title = f"Fused RMSNorm + matmul on {spec.name}: {model.name} QKV (D={D}, N={N}), {args.dtype}"
    ax.set_title(title, color=INK, fontsize=9, loc="left")
    if not series:
        ax.text(0.02, 0.78, "no measurements yet: ceilings and shape positions only", transform=ax.transAxes,
                color=INK_2, fontsize=8)
    elif used_wall:
        ax.text(0.02, 0.78, "some points use wall-clock time (includes host transfer)", transform=ax.transAxes,
                color=INK_2, fontsize=7)
    if len(series) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, 0.76))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=7)
    ax.grid(False)

    fig.tight_layout()
    # Rotate each slope label to match its line, now that the layout is final.
    for text, x, y in slope_labels:
        (px0, py0), (px1, py1) = ax.transData.transform([(x, y), (x * 4, y * 4)])
        angle = math.degrees(math.atan2(py1 - py0, px1 - px0))
        ax.annotate(text, (x, y * 1.15), color=INK_2, fontsize=7, rotation=angle, rotation_mode="anchor",
                    ha="left", va="bottom")

    out = args.out or Path("docs/img") / f"roofline-{args.target}-{args.dtype}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
