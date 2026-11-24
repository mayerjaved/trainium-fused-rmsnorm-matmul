# NeuronCore notes (Day 1)

Write the "in your own words" parts yourself. Interviewers will ask about all of
them, and you can't fake an answer you only read.

## The numbers

From the NKI v2.32 architecture guides. Check them against the docs for your SDK version.

| | NeuronCore-v2 (Trn1/Inf2) | NeuronCore-v3 (Trn2) |
|---|---|---|
| Cores per chip | 2 | 8 |
| TensorE | 128 x 128 systolic array, 2.8 GHz | 2.4 GHz |
| Peak BF16 / FP32, per core | ~92 / ~23 TFLOPS | 79 / 20 TFLOPS (FP8 158) |
| HBM per chip | 32 GiB, 820 GB/s | 96 GiB, ~3 TB/s |
| SBUF per core | 24 MiB = 128 partitions x 192 KiB | 28 MiB = 128 x 224 KiB |
| PSUM per core | 2 MiB = 128 x 16 KiB, 8 banks of 512 fp32 | 2 MiB |

Matmul contract: `nc_matmul(stationary [K, M], moving [K, N]) -> stationary.T @ moving`, giving `[M, N]` in PSUM.
* Both operands contract over K, the partition dim, and K must be 128 or less.
* The stationary operand's free size M must be 128 or less. The moving operand's free size N must be 512 or less.
* The output is always fp32 in PSUM. It has to be copied PSUM to SBUF before it can be DMA'd to HBM.
* FP32 matmul costs about 4x BF16.

## The engines: what each one does, in your own words

- **TensorE**:
- **VectorE**:
- **ScalarE**:
- **GpSimdE**:
- **DMA engines**:

## The memories: what lives where, and why the partition dim is 128

- **HBM**:
- **SBUF**:
- **PSUM**:

## The layout problem for this kernel

RMSNorm reduces along D. The matmul contracts over D. On this hardware:
- Reductions along the free axis are cheap, but reductions across partitions are not.
- The matmul's contraction dim must be the partition dim.

My options for where to transpose, and their costs:

1.
2.
3.

## Questions to be able to answer

- Why does the matmul output land in PSUM rather than SBUF? What would break if it didn't?
- Why does the matmul tutorial make the left-hand side `lhsT [K, M]`?
- What does `nl.affine_range` promise the compiler that `range` doesn't?
- What can the simulator not tell you? (Performance, and SBUF/PSUM overflow.)
- Where is this kernel on the roofline for T = 1, 128 and 2048, and why?
