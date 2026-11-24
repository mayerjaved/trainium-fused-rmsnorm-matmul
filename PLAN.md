# Execution plan

Seven working days, roughly 5-8 hours each. Hardware time is about 8-12 instance
hours in total, all on Days 4-6.

## What "done" means

1. A ladder of NKI kernels (naive, fused, optimized, deferred) that pass the
   simulator tests in fp32 and bf16.
2. A results table comparing each kernel with PyTorch compiled by `neuronx-cc`, in
   **device time**, for Llama-3.1-8B QKV shapes (D=4096, N=6144) at T = 128 to 4096 tokens.
3. A roofline chart with spec ceilings and **your measured** ceilings.
4. A profile-backed explanation of what limits each variant.
5. Stretch: the kernel running inside one TinyLlama decoder block, end to end.
6. A README an interviewer can read in five minutes.

## Machines

| Machine | Days | Purpose |
|---|---|---|
| Mac | all | Editing, reference tests, roofline predictions, plots |
| Titan RTX desktop, WSL2 (3060M laptop as backup) | 1-3, 5 | Neuron simulator and trial compiles: free, no quota needed |
| Trainium (`trn1.2xlarge`, or the smallest Trn2 size) | 4-6 | Real timings and profiles |

Setup steps are in [docs/dev-environments.md](docs/dev-environments.md), and the
instance checklist is in [docs/hardware-runbook.md](docs/hardware-runbook.md).

---

## Cheat sheet: read before Day 2

**Engines.** TensorE is a 128x128 systolic array that does matmuls and transposes.
VectorE does elementwise ops and reductions along the free axis. ScalarE does
activation functions with a fused `scale` and `bias`, and can reduce while it
does so. GpSimdE is general purpose. DMA engines move data between HBM and SBUF.

**Memories.**
* HBM is big and slow: on Trn1, 32 GiB and 820 GB/s per chip.
* SBUF is the on-chip working memory: 24 MiB, laid out as 128 partitions x 192 KiB.
* PSUM is where matmul results land and accumulate in fp32: 2 MiB, 8 banks of 512 fp32 per partition.
* The path is HBM -> SBUF -> engines -> SBUF -> HBM. PSUM -> SBUF -> HBM is the only way out for matmul results.

**Matmul contract.** `nc_matmul(stationary [K, M], moving [K, N])` returns
`stationary.T @ moving` as `[M, N]` in PSUM. Both operands contract over K, the
**partition** dim. Limits: K <= 128, M <= 128, N <= 512.

**The layout tension.** This is the core design problem, and the first thing to
explain in an interview.
* RMSNorm reduces over D. That is cheap along the free axis, so the norm wants
  x token-major: `[T on partitions, D free]`, which is how x is stored.
* The matmul contracts over D, which must be the partition dim, so it wants
  `xn^T`: `[D on partitions, T free]`.
* So something has to transpose: DMA transpose, a TensorE transpose, or the
  algebra in the deferred variant that sidesteps the problem.

**What fusion saves.** An unfused version writes the normalized x to HBM and
reads it back: 2·T·D extra elements. Run `python -m rmsnorm_matmul.roofline` and
look at the output. These are predictions to test, not results:

* For Llama-3.1-8B QKV on Trn1, T ≥ 256 is **compute-bound** (ridge ≈ 224 FLOP/B
  at the per-core bandwidth share). The round trip adds 8-50% bytes there, but if
  DMA overlaps with compute, extra bytes shouldn't cost time.
* At T ≤ 128 the kernel is **memory-bound**, but W dominates the traffic, so
  fusion saves only 0-4% of the bytes.
* **Re-reading W for every 128-token block adds up to 1160% more traffic.** That
  is enough to push a compute-bound shape below the ridge, so loop order may
  matter more than fusion. Test this on Day 5.

Your real fusion win may come from somewhere else: one kernel launch instead of
two, no write-then-read dependency, and the norm work hidden under the matmul.
Measure and find out. Whichever way it goes, the explanation is what interviewers want.

---

## Day 0 (today, 30 minutes): unblock hardware

- [ ] **Request Trainium quota now.** Follow runbook §1. Approval can take days,
      and nothing before Day 4 depends on it.
- [ ] Set an AWS Budgets alert.
- [ ] Clone this repo on the Titan RTX desktop under WSL2. See docs/dev-environments.md.

## Day 1: environment and architecture

**Goal:** a working simulator, the tutorial matmul running, and a mental model of the chip.

1. On WSL2, run `bash scripts/setup_neuron.sh`, then `python scripts/smoke_simulator.py`.
   Commit the generated `env/pip-freeze-*.txt`.
2. Work through the **Matrix Multiplication** tutorial in the simulator. Copy the
   tutorial's code into a git-ignored `scratch/` folder and don't commit AWS code.
   Then break it on purpose:
   * make a tile 256 wide and read the error;
   * drop the transpose and see what comes out;
   * set `NEURON_PLATFORM_TARGET_OVERRIDE` to `trn1` and then `trn2`.
3. Read these guides: the NeuronCore-v2 architecture page (and v3 if you're
   targeting Trn2), the NKI programming model, the simulator guide, and the
   **Kernel Optimization** tutorial (you'll need it on Day 5). Skim the Fused
   Mamba tutorial: it is the closest example of a fused, multi-engine kernel.
4. Fill in [docs/architecture-notes.md](docs/architecture-notes.md) **in your own words**.
5. On the Mac, run `python -m rmsnorm_matmul.roofline --target trn1` and write
   your predictions in the devlog.
6. **Choose the hardware.** Check the NKI release notes for your SDK version and
   confirm Trn1 runs NKI kernels on device. Then compare `trn1.2xlarge` with the
   smallest Trn2 size on price. Set the default target in `tests/conftest.py` to match.

**Done when** the smoke test passes, the tutorial runs, the notes are written and
quota is requested.

**Interview angle:** "Why is the partition dim 128, and what lives in SBUF vs PSUM?"

## Day 2: naive kernel, correctness first

**Goal:** `kernels/naive.py` passes every `CORRECTNESS_SHAPES` case in fp32.

Read the docstring in `src/rmsnorm_matmul/kernels/naive.py` first. It sets out the two phases.

1. **Build phase 1 in small steps, checking each one.** Temporarily return the
   intermediates and compare each with NumPy:
   1. the per-token sum of squares, a `[128, 1]` tile;
   2. `inv_rms`, using `activation(op=nl.rsqrt, scale=1/D, bias=eps_tile)`
      (on NeuronCore-v2 the bias must be a `[128, 1]` tile);
   3. `x * inv_rms`, a per-partition scalar multiply;
   4. the gamma scaling. Pick one approach: broadcast gamma across partitions,
      apply it after transposing, or fold it into W.

   NaN in the output almost always means you read a tile you never wrote.
2. **Phase 2:** the tutorial's tiled matmul, reading `xn` back from HBM.
   Transpose with `dma_transpose` (its fast path needs 2-byte dtypes) or `nc_transpose`.
3. Set `IMPLEMENTED = True` and run `pytest tests/test_kernels_sim.py -k naive -v`.
4. If you have time, get bf16 passing too.

**Pitfalls**
* The simulator defaults to trn3 when no target is set. `conftest.py` pins it.
* Use `affine_range` only for loops with no loop-carried dependency. Follow the
  tutorial's pattern for the PSUM accumulation loop.
* `rsqrt` is only valid on roughly [2^-87, 2^97]. A zero row plus eps is fine; eps=0 is not.
* NKI names have changed between SDK releases. When a call fails, check the API
  reference for **your** version before anything else.

**Commit:** "Naive kernel passes simulator tests".

**Interview angle:** walk through the layout tension and how you resolved it.

## Day 3: the fused kernel

**Goal:** `kernels/fused.py` keeps the normalized activations on-chip and passes all shapes.

1. Copy naive.py to fused.py. Remove the `xn_hbm` scratch buffer.
2. For each 128-token block: load x once, normalize, transpose into `D/128` SBUF
   tiles of `[128 d, 128 t]`, then run the n/k matmul loops from those tiles.
3. **Work out the SBUF budget by hand and assert it in the kernel.** The
   simulator doesn't check capacity, so an overflow only shows up on hardware.
   The fused.py docstring has the arithmetic.
4. Tests in fp32, then bf16.
5. **Write the probe kernels you'll need on Day 4.** It's cheaper to write them
   now than on rented time:
   * a DMA copy kernel (HBM to SBUF to HBM, 64 MiB or more) to measure attainable bandwidth;
   * a resident matmul (one x tile and one W tile, `nc_matmul` in a loop) to measure attainable TFLOPS.

   Check both in the simulator.
6. **Try compiling on WSL2:** `python -m bench.run --target trn1 --variant baseline --tokens 128`.
   Tracing may compile without a device and then fail when it tries to run. If it
   gets as far as compiling, you've caught compile errors before paying for hardware.
   If `torch_neuronx.trace` refuses to run without a device, skip this step.

**Done when** fused passes all shapes and the probes are ready. Push everything, because Day 4 starts with `git clone`.

**Interview angle:** "What exactly did fusion remove, and how big should that saving be?"

## Day 4: hardware, baseline, profiles, roofline

**Goal:** real numbers for baseline, naive and fused, measured ceilings, and two profiles.

Follow [docs/hardware-runbook.md](docs/hardware-runbook.md). Start a shutdown timer the moment you log in.

1. Run `neuron-ls`, then a smoke run on the device.
2. **Probes first.** Record the attainable DMA bandwidth and matmul TFLOPS in
   `roofline.MEASURED`. They are your real ceilings.
3. Baseline at bf16 and fp32: `python -m bench.run --target trn1 --variant baseline --dtype bfloat16`.
4. Then naive and fused.
5. **Profile** the baseline and fused NEFFs at T=512 and T=2048. Record device
   time in the CSV's `device_us` column and save screenshots to `docs/img/`.
6. Answer the questions in runbook §5 in the devlog. The most important one: what
   did the compiler do with the baseline?
7. Run `python scripts/plot_roofline.py --target trn1 --csv bench/results/trn1.csv`.
8. Commit and push the results, then stop or terminate the instance.

**Done when** the CSV has three variants at four or more token counts with device
time, the roofline PNG is drawn, and the devlog explains the profiles.

**Interview angle:** "Where does your kernel sit on the roofline, and what's between it and the roof?"

## Day 5: optimize, one change at a time

**Loop:** change, run the simulator tests on WSL2, benchmark on the device, add a
devlog row. Do all the simulator work before you launch the instance, then
benchmark in a batch.

Work in this order. The `optimized.py` docstring has details on each one.

1. **bf16.** Expect about a 4x higher TensorE ceiling than fp32. Keep the norm math in fp32.
2. **Loop order / W reuse.** Stream W once instead of once per token block.
   Compare the measured change with `roofline.tiled_bytes`. On paper this is the biggest lever.
3. **Overlap DMA with compute** using 2-3 buffers. In the profile, TensorE gaps should shrink.
4. **Tile-size sweep**: `n_tile` in {128, 256, 512}. Watch PSUM eviction cost.
5. **Transpose placement:** DMA engines vs TensorE.
6. **The deferred variant** (`deferred.py`): fold gamma into W, apply `1/rms` at
   PSUM eviction, and never materialize `xn`. Check the bf16 numerics.
7. Then, and only then, read AWS's `nki-library` QKV kernel, which has optional
   norm fusion. Note what it does differently, and benchmark it as a reference row
   if its interface allows.

Keep the regressions in the table. "Bigger tiles were slower because PSUM
eviction became the bottleneck" is a better interview answer than another 3%.

**Done when** each experiment has a row, and the best variant is plotted on the roofline.

## Day 6 (stretch): end to end in a TinyLlama block

1. Load TinyLlama-1.1B with Hugging Face `transformers` on CPU. Take decoder
   layer 0's `input_layernorm` and its `q_proj`, `k_proj` and `v_proj`.
2. Build `W = concat(Wq, Wk, Wv)`, transposed to `[2048, 2560]`. Hugging Face
   stores Linear weights as `[out, in]`. This shape needs no new tiling: D=2048,
   and N=2560 is 5x512. Use eps=1e-5.
3. Replace the norm and projections with your kernel, then split the result into
   q, k and v. Check the layer's output against the CPU reference.
4. Trace the decoder layer both ways and time it. Use Amdahl's law to explain the
   end-to-end gain: the QKV projection is only one part of the block.

**Done when** you have an accuracy check and block latency with and without the kernel.

## Day 7: README and story

1. Fill in the README: the results table (one row per step), the roofline chart,
   **what limited performance** (evidence from the profiles), design decisions,
   prior art, and reproduction steps with SDK versions from `env/`.
2. Be explicit about what's excluded from timing: offline weight prep such as
   gamma folding, and host transfer if you report wall-clock time.
3. Write three resume bullets with real numbers. For example: "Wrote a fused
   RMSNorm+QKV kernel in NKI for AWS Trainium; X× faster than neuronx-cc at T=…,
   Y% of bf16 peak; identified W re-reads as the bottleneck via roofline + profiling."
4. Rehearse a five-minute walkthrough: problem, layout tension, ladder of
   variants, the one surprising finding, and what you'd do next.

---

## Measurement rules (Days 4-6)

* **Correctness before timing.** `bench/run.py` refuses to time a wrong result.
* Use the same harness, shapes, dtype and compiler flags for every variant.
  Compiler flags are recorded in each CSV row.
* Device time from the profiler goes in the README. Wall-clock is only for quick checks.
* Change one thing at a time, and write the prediction before you measure.
* Commit `bench/results/*.csv` and `env/` with every batch of runs.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Quota isn't approved by Day 4 | Swap the day order: do the Day 5 simulator work, and polish the README with predictions. Ask AWS support to expedite. |
| NKI doesn't run on Trn1 with this SDK | Use the smallest Trn2 size, or pin an SDK version that documents Trn1 support for NKI. |
| The compiler baseline already fuses and wins | That's a finding, not a failure. Show where you match it, beat it (likely at a specific T or dtype) or lose, and explain why from the profiles. |
| A kernel works in the simulator but fails on hardware | The usual cause is an SBUF/PSUM overflow that the simulator didn't check. Re-check the budget asserts. |
| Instance cost creeps up | Use the shutdown timer, a budget alert, Spot for long sweeps, and batch your runs. |

## Optional GPU stretch (after Day 7)

Port the same fused op to **Triton** on the Titan RTX (WSL2 + CUDA, fp16, since
Turing has no bf16) and write half a page comparing the two architectures:
* SBUF partitions vs shared memory banks;
* the systolic array's fixed stationary/moving roles vs tensor-core MMA fragments;
* cross-partition reductions vs warp shuffles.

It's a strong interview topic, but it isn't needed for the Trainium story.

## Questions this project should let you answer

* Walk me through your kernel's data movement from HBM to HBM.
* Why does the matmul output go to PSUM? What does eviction cost you?
* Where is your kernel on the roofline at T=1, 128 and 2048, and what limits it at each point?
* What did the compiler do that you didn't, and vice versa?
* What would change on Trn2 (more cores, LNC=2, a bigger SBUF, a different bandwidth-to-compute ratio)?
* How would you handle T not being a multiple of 128? Decode with T=1? (Hint: swap operand roles, making W stationary.)
