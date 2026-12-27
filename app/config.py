import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RuntimeConfig:
    model_name: str = "HuggingFaceTB/SmolLM-135M-Instruct"
    dtype: str = "fp32"
    device: str = "cpu"
    budget_mib: int = 512
    max_model_len: int = 2048
    block_size: int = 16
    num_threads: int | None = None
    seed: int = 42
    max_batch_size: int = 8
    max_num_batched_tokens: int | None = None
    # Most prompt tokens computed in a step that also decodes; None never splits a prompt.
    prefill_chunk_size: int | None = 64
    enable_prefix_cache: bool = True

    def __post_init__(self) -> None:
        if self.device not in {"cpu", "cuda"}:
            raise ValueError(f"Unsupported device: {self.device}; expected cpu or cuda")
        if self.dtype not in {"fp32", "fp16", "bf16"}:
            raise ValueError(f"Unsupported dtype: {self.dtype}; expected fp32, fp16, or bf16")
        for name in ("budget_mib", "block_size", "max_model_len", "max_batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero")
        if self.max_num_batched_tokens is not None and self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be greater than zero or None")
        if self.prefill_chunk_size is not None and self.prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be greater than zero or None")
        if self.num_threads is not None and self.num_threads <= 0:
            raise ValueError("num_threads must be greater than zero or None")


def configure_runtime(config: RuntimeConfig) -> int:
    if config.device != "cpu":
        raise NotImplementedError("CUDA device support is not implemented yet")
    num_threads = config.num_threads or (os.cpu_count() or 1)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    return num_threads


def calculate_kv_blocks(model_config, dtype: torch.dtype, budget_mib: int, block_size: int) -> int:
    if budget_mib <= 0:
        raise ValueError(f"KV budget must be greater than zero, got {budget_mib} MiB")
    if block_size <= 0:
        raise ValueError(f"block_size must be greater than zero, got {block_size}")
    num_kv_heads = getattr(model_config, "num_key_value_heads", model_config.num_attention_heads)
    head_dim = getattr(model_config, "head_dim", None)
    if head_dim is None:
        head_dim = model_config.hidden_size // model_config.num_attention_heads
    bytes_per_token = (
        2 * model_config.num_hidden_layers * num_kv_heads * head_dim * dtype.itemsize
    )
    blocks = max(1, (budget_mib * 1024 * 1024) // (block_size * bytes_per_token))
    return blocks


DEFAULT_CONFIG = RuntimeConfig()
