from abc import ABC, abstractmethod
import os
from typing import Tuple, Union
import torch


def resolve_device(device: Union[str, torch.device, None] = None) -> torch.device:
    requested = device or os.getenv("LLM_DEVICE", "auto")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def resolve_dtype(dtype: Union[str, torch.dtype, None] = None) -> torch.dtype:
    requested = dtype or os.getenv("LLM_DTYPE", "auto")
    if isinstance(requested, torch.dtype):
        return requested
    requested = requested.lower()
    if requested == "auto":
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32
    aliases = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    try:
        return aliases[requested]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {requested}") from exc


class KVCacheMemoryStrategy(ABC):

    @abstractmethod
    def allocate_cache(
        self,
        total_blocks: int,
        block_size: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pass

    @property
    @abstractmethod
    def device(self) -> torch.device:
        pass


class CpuKVCacheStrategy(KVCacheMemoryStrategy):

    def __init__(self) -> None:
        self._device = torch.device("cpu")

    @property
    def device(self) -> torch.device:
        return self._device

    def allocate_cache(self, total_blocks, block_size, num_layers, num_heads, head_dim, dtype):
        shape = (num_layers, total_blocks, block_size, num_heads, head_dim)
        key_cache = torch.empty(shape, dtype=dtype)
        value_cache = torch.empty(shape, dtype=dtype)
        return key_cache, value_cache


class CudaKVCacheStrategy(KVCacheMemoryStrategy):

    def __init__(self, device_id: int = 0) -> None:
        self._device = torch.device(f"cuda:{device_id}")

    @property
    def device(self) -> torch.device:
        return self._device

    def allocate_cache(self, total_blocks, block_size, num_layers, num_heads, head_dim, dtype):
        shape = (num_layers, total_blocks, block_size, num_heads, head_dim)
        with torch.cuda._device_ctx(self._device.index):
            key_cache = torch.empty(shape, dtype=dtype, device=self._device)
            value_cache = torch.empty(shape, dtype=dtype, device=self._device)
        return key_cache, value_cache


class HipZeroCopyStrategy(KVCacheMemoryStrategy):

    def __init__(self) -> None:
        self._device = torch.device("cpu")

    @property
    def device(self) -> torch.device:
        return self._device

    def allocate_cache(self, total_blocks, block_size, num_layers, num_heads, head_dim, dtype):
        shape = (num_layers, total_blocks, block_size, num_heads, head_dim)
        key_cache = torch.empty(shape, dtype=dtype).pin_memory()
        value_cache = torch.empty(shape, dtype=dtype).pin_memory()
        return key_cache, value_cache


def _is_rocm() -> bool:
    return getattr(torch.version, "hip", None) is not None


def strategy_from_device(device: Union[str, torch.device]) -> KVCacheMemoryStrategy:
    dev = torch.device(device)
    if dev.type != "cuda":
        return CpuKVCacheStrategy()
    if _is_rocm():
        return HipZeroCopyStrategy()
    return CudaKVCacheStrategy(device_id=dev.index or 0)


def detect_strategy() -> KVCacheMemoryStrategy:
    if not torch.cuda.is_available():
        return CpuKVCacheStrategy()
    return strategy_from_device("cuda")
