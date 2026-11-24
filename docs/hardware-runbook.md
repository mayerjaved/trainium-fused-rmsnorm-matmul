# Hardware runbook

Instance hours cost money, so do every simulator-only task before you launch.

## 1. Quota (Day 1, before anything else)

New AWS accounts often have **0** quota for Trainium, and approval can take days.

1. Pick a region with Trn1 capacity. us-east-1 and us-west-2 are safe bets. Check
   the EC2 console's instance-type list for your region.
2. Open **Service Quotas > AWS services > Amazon EC2** and search for `Trn`.
3. Request an increase on **Running On-Demand Trn instances**. It is counted in vCPUs:
   `trn1.2xlarge` has 8. Ask for 8, or 32 if you might switch to a Trn2 size. Look
   up the smallest Trn2 size and its vCPU count on the EC2 Trn2 page first.
4. Optional: request the matching **Spot** quota too. Spot can cost much less, but
   AWS can interrupt it, so save often.
5. Use case text: "Single-instance kernel development and benchmarking with the
   AWS Neuron SDK (NKI). A few hours of use per week."

Also set an **AWS Budgets** alert (for example at $50) so a forgotten instance can't surprise you.

## 2. Pick the target

* `trn1.2xlarge`: 1 Trainium chip, 2 NeuronCore-v2. The cheapest real Trainium,
  at about $1.34/hr on demand in us-east-1 when this was written. Check current pricing.
* Smallest Trn2 size: NeuronCore-v3. The NKI v2.32 docs are written mainly for
  Trn2/Trn3. The SDK still supports Trn1, and the simulator still accepts the
  `trn1` target.

**Day 1 check:** read the NKI component release notes for your SDK version and
confirm that NKI kernels run on Trn1 hardware. If they do, use `trn1.2xlarge`. If
not, use the smallest Trn2 size and set `NEURON_PLATFORM_TARGET_OVERRIDE=trn2` in
`tests/conftest.py`. Whichever you pick, simulate for the same target you benchmark on.

## 3. Launch

* AMI: search the AMI catalog for **Deep Learning AMI Neuron**, Ubuntu 24.04. It
  ships the driver, runtime, tools and a PyTorch venv under `/opt`.
* Storage: 100 GB gp3 or more. Compiler workdirs get large.
* Security group: SSH from **your IP only**.

```bash
ssh -i key.pem ubuntu@<ip>
sudo shutdown -h +240            # safety net: the instance stops itself in 4 h
neuron-ls                        # should list the Neuron devices
ls /opt | grep -i venv           # find the PyTorch Neuron venv
source /opt/<that venv>/bin/activate
git clone https://github.com/<you>/trainium-fused-rmsnorm-matmul.git && cd trainium-fused-rmsnorm-matmul
pip install -e . && pip install pytest matplotlib ml_dtypes
python scripts/smoke_simulator.py   # quick environment check
```

`shutdown -h` stops the instance, it doesn't terminate it. Stopped instances don't
bill compute, but their EBS volume still bills a little.

## 4. Benchmark

```bash
# Baseline: plain PyTorch through neuronx-cc
python -m bench.run --target trn1 --variant baseline --dtype bfloat16
python -m bench.run --target trn1 --variant baseline --dtype float32
# Your kernels
python -m bench.run --target trn1 --variant naive --dtype float32
python -m bench.run --target trn1 --variant fused --dtype float32
```

Each run prints a summary and appends to `bench/results/trn1.csv`. It also refuses
to time a kernel whose output doesn't match the reference.

The wall-clock numbers include copying `x` to the device and `y` back. For the
README, use device time from the profiler.

## 5. Profile

Each compiled NEFF is under `build/<variant>/<shape>-<dtype>/`.

```bash
NEFF=$(find build/fused/T2048-D4096-N6144-bfloat16 -name '*.neff' | head -1)
neuron-explorer capture -n "$NEFF" -s fused-T2048.ntff --profile-nth-exec=2 --enable-dge-notifs
neuron-explorer view --help     # the docs' viewer flags; it serves a UI on :3001 (API on :3002)
```

From your laptop, forward the ports, then open http://localhost:3001:

```bash
ssh -i key.pem -L 3001:localhost:3001 -L 3002:localhost:3002 ubuntu@<ip>
```

`--profile-nth-exec=2` skips the warm-up run. Copy the device time into the
`device_us` column of the CSV and save screenshots to `docs/img/`.

What to read in a profile:

* **TensorE active time** as a share of the kernel. This is how close you are to the compute roof.
* **DMA queues**: are they busy the whole time, or in bursts with gaps?
* **Gaps on TensorE that line up with DMA activity.** That pattern means compute
  is waiting on loads, which is what double-buffering fixes.
* **PSUM eviction**: how long ScalarE or VectorE spends copying PSUM to SBUF,
  compared with the matmul time.
* **Transposes**: are they on TensorE (competing with the matmul) or on the DMA engines?
* For the baseline: did the compiler fuse the norm into the matmul, and where did
  it put the transposes?

## 6. Wrap up

```bash
git add bench/results docs/img env && git commit -m "Day 4 results" && git push
```

Then **terminate** the instance if you're done for the week, or stop it if you're
coming back tomorrow.
