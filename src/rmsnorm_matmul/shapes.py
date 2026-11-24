"""Problem shapes for correctness tests and benchmarks.

T = tokens, D = hidden size (the contraction dim), N = output features.
For a fused QKV projection, N = D + 2 * kv_dim.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Shape:
    T: int
    D: int
    N: int
    label: str = ""

    @property
    def id(self) -> str:
        return f"T{self.T}-D{self.D}-N{self.N}"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rms_eps: float

    @property
    def qkv_out(self) -> int:
        return self.hidden + 2 * self.n_kv_heads * self.head_dim

    def qkv_shape(self, tokens: int) -> Shape:
        return Shape(tokens, self.hidden, self.qkv_out, f"{self.name} QKV, {tokens} tokens")


# Public model configs. TinyLlama is ungated on Hugging Face, so it is the
# easiest choice for the Day 6 end-to-end test.
TINYLLAMA_1_1B = ModelConfig("TinyLlama-1.1B", 2048, 32, 4, 64, 1e-5)
LLAMA_3_2_1B = ModelConfig("Llama-3.2-1B", 2048, 32, 8, 64, 1e-5)
LLAMA_3_1_8B = ModelConfig("Llama-3.1-8B", 4096, 32, 8, 128, 1e-5)

MODELS = {m.name: m for m in (TINYLLAMA_1_1B, LLAMA_3_2_1B, LLAMA_3_1_8B)}

# Day 2-3: every dim is a multiple of the tile sizes (128 partitions, 512 PSUM
# free elements), so the first kernels can assert on shape and skip masking.
# Each shape exercises one more loop than the one before it.
CORRECTNESS_SHAPES = [
    Shape(128, 128, 512, "one tile in every dim"),
    Shape(128, 512, 512, "K loop (accumulate in PSUM)"),
    Shape(256, 256, 1024, "token loop and N loop"),
    Shape(384, 1024, 1536, "all loops, odd tile counts"),
    Shape(128, 2048, 3072, "Llama-3.2-1B QKV, one token tile"),
]

# Stretch: shapes that need masking or remainder tiles.
RAGGED_SHAPES = [
    Shape(1, 256, 512, "decode, one token"),
    Shape(100, 256, 512, "T not a multiple of 128"),
    Shape(128, 384, 640, "N not a multiple of 512"),
]

PREFILL_TOKENS = [128, 256, 512, 1024, 2048, 4096]
DECODE_TOKENS = [1, 8, 32]


def bench_shapes(model: ModelConfig, tokens: list[int] | None = None) -> list[Shape]:
    return [model.qkv_shape(t) for t in (tokens or PREFILL_TOKENS)]
