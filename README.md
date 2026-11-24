# Fused RMSNorm + matmul on AWS Trainium

A hand-written [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/)
kernel for the step just before attention in an LLM:
`y = RMSNorm(x; γ) · W_qkv`. It is benchmarked against the same PyTorch code
compiled by the Neuron compiler (`neuronx-cc`) and explained with a roofline model
and hardware profiles.

> **Status: in progress.** Everything below the line marked *Results* is filled in
> as it's measured. Numbers marked *predicted* come from the traffic model in
> [`roofline.py`](src/rmsnorm_matmul/roofline.py), not from hardware.

## The problem

| | Shape | Llama-3.1-8B |
|---|---|---|
| activations `x` | `[T, D]` | T tokens, D = 4096 |
| RMSNorm weight `γ` | `[D]` | |
| fused QKV weight `W` | `[D, N]` | N = 4096 + 2·1024 = 6144, 48 MiB in bf16 |
| output `y` | `[T, N]` | |

`RMSNorm(x)[t] = x[t] / sqrt(mean(x[t]²) + ε) · γ`

**Why fuse?** Run separately, the norm writes the normalized activations to HBM
and the matmul reads them back: `2·T·D` extra elements. A fused kernel keeps them on-chip.

**Why it's harder than it looks.** On a NeuronCore, reductions are cheap along the
free axis and expensive across the 128 partitions. The matmul engine contracts
over the partition axis. RMSNorm reduces over D, and the matmul contracts over D,
so the two halves want opposite layouts. Where the transpose goes, and whether it
can be avoided, is the central design decision.

## Predicted: where this sits on the roofline

Trn1 (NeuronCore-v2), bf16, Llama-3.1-8B QKV. This is the output of
`python -m rmsnorm_matmul.roofline --target trn1`: a model, not a measurement.

| T | FLOP/byte | bound (ridge ≈ 224) | extra bytes if unfused | extra bytes if W is re-read per 128-token block |
|---:|---:|---|---:|---:|
| 1 | 1 | memory | 0% | 0% |
| 128 | 122 | memory | 4% | 0% |
| 512 | 424 | compute | 14% | 248% |
| 2048 | 1117 | compute | 36% | 818% |

The model's prediction: the fusion saving in bytes is small where the kernel is
memory-bound. The loop order (how often W is re-read) matters far more. Day 4-5
measurements will confirm or refute this.

![Roofline, ceilings only](docs/img/roofline-trn1-bfloat16.png)

## Kernel variants

| Variant | Idea | File |
|---|---|---|
| baseline | Plain PyTorch, compiled by `neuronx-cc` | [`bench/modules.py`](bench/modules.py) |
| naive | Norm, then normalized x through HBM, then tiled matmul | [`kernels/naive.py`](src/rmsnorm_matmul/kernels/naive.py) |
| fused | Normalized x stays in SBUF and is transposed on-chip | [`kernels/fused.py`](src/rmsnorm_matmul/kernels/fused.py) |
| optimized | bf16, W streamed once, multi-buffered DMA, tuned tiles | [`kernels/optimized.py`](src/rmsnorm_matmul/kernels/optimized.py) |
| deferred | γ folded into W; `1/rms` applied at PSUM eviction, so the normalized x is never stored | [`kernels/deferred.py`](src/rmsnorm_matmul/kernels/deferred.py) |

---

## Results

*To be measured on Days 4-6.* Device time is from `neuron-explorer` profiles, at
bf16, Llama-3.1-8B QKV, on `trn1.2xlarge` (one NeuronCore).

| Variant | T=128 | T=512 | T=2048 | % of bf16 peak (T=2048) | vs baseline |
|---|---:|---:|---:|---:|---:|
| baseline (neuronx-cc) | | | | | 1.00× |
| naive | | | | | |
| fused | | | | | |
| optimized | | | | | |
| deferred | | | | | |

## What limited performance

*To be written from the profiles.*

## Prior art

* The NKI tutorials (matmul, kernel optimization, fused Mamba) were the learning
  material. This kernel isn't one of them.
* AWS's [`nki-library`](https://github.com/aws-neuron/nki-library) has a
  production QKV kernel with optional norm fusion. I wrote this one independently
  first and compare the approaches here: *to be written*.

## Reproduce

| Where | What |
|---|---|
| Any machine | `pip install -r requirements-dev.txt && pip install -e . && pytest`: reference math and traffic-model tests |
| Linux x86_64 (WSL2, Codespaces, EC2) | `bash scripts/setup_neuron.sh && pytest tests/test_kernels_sim.py`: kernels in the NKI simulator |
| Trainium | `python -m bench.run --target trn1 --variant fused`: see [the runbook](docs/hardware-runbook.md) |

SDK versions for every result are in [`env/`](env/).

## Layout

```
src/rmsnorm_matmul/
  reference.py     NumPy ground truth, bf16 rounding, tolerances
  shapes.py        test shapes, model configs (TinyLlama, Llama 3.x)
  roofline.py      hardware ceilings + HBM traffic model  (python -m rmsnorm_matmul.roofline)
  kernels/         one NKI kernel per variant
tests/             reference + roofline tests (run anywhere), simulator tests (Linux x86_64)
bench/             torch_neuronx tracing, timing, CSV output
scripts/           SDK setup, simulator smoke test, roofline plot
docs/              dev environments, hardware runbook, architecture notes, dev log
PLAN.md            the day-by-day plan
```

## License

MIT
