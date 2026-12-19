# Dev log

One row per change. Write the prediction **before** you measure, and keep the
regressions: "tried X, it was slower because Y" is great interview material.

| Date | Variant / change | Prediction | Measured (device us, T=2048 bf16) | vs previous | Why (from the profile) |
|---|---|---|---|---|---|
| | baseline (neuronx-cc) | | | | |
| | naive | 2,148–3,295 (memory-bound, 840 MiB) | | | |
| | fused | 2,066–3,213 (memory-bound, 808 MiB; ~4% faster than naive) | | | |

## Notes

### Day 1

### Day 2

### Day 3

### Day 4

### Day 5

### Day 6
