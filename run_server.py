import argparse
import os
import signal
import sys

import uvicorn
from sse_starlette.sse import AppStatus

from app.api import server
from app.config import DEFAULT_CONFIG, RuntimeConfig, calculate_kv_blocks
from app.engine.llm_engine import LLMEngine
from app.memory.manager import PagedKVCacheManager
from app.memory.strategies import resolve_dtype
from app.scheduler.scheduler import Scheduler


def parse_args(argv=None) -> argparse.Namespace:
    # argparse also applies `type` to a string default, so bad env values are reported.
    parser = argparse.ArgumentParser(description="Run the LLM API server")
    parser.add_argument("--device", default=os.getenv("LLM_DEVICE", DEFAULT_CONFIG.device))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-threads", type=int, default=os.getenv("LLM_NUM_THREADS", DEFAULT_CONFIG.num_threads))
    parser.add_argument("--budget-mib", type=int, default=os.getenv("LLM_KV_BUDGET_MIB", DEFAULT_CONFIG.budget_mib))
    parser.add_argument("--max-model-len", type=int, default=os.getenv("LLM_MAX_MODEL_LEN", DEFAULT_CONFIG.max_model_len))
    parser.add_argument("--max-batch-size", type=int, default=DEFAULT_CONFIG.max_batch_size)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument(
        "--prefill-chunk-size", type=int,
        default=os.getenv("LLM_PREFILL_CHUNK_SIZE", DEFAULT_CONFIG.prefill_chunk_size),
        help="prompt tokens computed per step while other requests decode; 0 never splits a prompt",
    )
    parser.add_argument(
        "--prefix-cache", action=argparse.BooleanOptionalAction,
        default=os.getenv("LLM_PREFIX_CACHE", "1") != "0", help="reuse the KV of equal prompt prefixes",
    )
    parser.add_argument(
        "--shutdown-timeout", type=int, default=os.getenv("LLM_SHUTDOWN_TIMEOUT", 25),
        help="seconds running requests get to finish after SIGTERM; keep it below the pod's grace period",
    )
    return parser.parse_args(argv)


def runtime_config(args: argparse.Namespace) -> RuntimeConfig:
    return RuntimeConfig(
        model_name=server.MODEL_NAME,
        dtype=os.getenv("LLM_DTYPE", DEFAULT_CONFIG.dtype),
        device=args.device,
        budget_mib=args.budget_mib,
        max_model_len=args.max_model_len,
        block_size=DEFAULT_CONFIG.block_size,
        num_threads=args.num_threads,
        seed=DEFAULT_CONFIG.seed,
        max_batch_size=args.max_batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        prefill_chunk_size=args.prefill_chunk_size or None,
        enable_prefix_cache=args.prefix_cache,
    )


def build_engine(config: RuntimeConfig) -> LLMEngine:
    dtype = resolve_dtype(config.dtype)
    manager = PagedKVCacheManager.from_model_config(
        server.model.config,
        total_blocks=calculate_kv_blocks(
            server.model.config, dtype, config.budget_mib, config.block_size
        ),
        block_size=config.block_size,
        dtype=dtype,
        device=server.model_device,
        enable_prefix_cache=config.enable_prefix_cache,
    )
    scheduler = Scheduler(
        kv_cache_manager=manager,
        max_batch_size=config.max_batch_size,
        max_num_batched_tokens=config.max_num_batched_tokens or config.max_model_len,
        block_size=config.block_size,
        allocator=manager.get_allocator(),
        max_model_len=config.max_model_len,
        prefill_chunk_size=config.prefill_chunk_size,
    )
    return LLMEngine(kv_cache_manager=manager, scheduler=scheduler, model=server.model)


def serve(host: str, port: int, shutdown_timeout: int) -> None:
    # sse-starlette would cut every stream on SIGTERM; let uvicorn wait for them.
    AppStatus.disable_automatic_graceful_drain()
    uvicorn.run(app=server.app, host=host, port=port, timeout_graceful_shutdown=shutdown_timeout)


def main() -> None:
    # As PID 1 in a container the default action is to ignore SIGTERM,
    # which would delay stopping a pod that is still loading its model.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    args = parse_args()
    config = runtime_config(args)
    if not server.load_model(config):
        raise SystemExit(f"Fatal: could not load model {server.MODEL_NAME}")

    engine = build_engine(config)
    server.set_engine(engine)

    manager = engine.kv_cache_manager
    print(f"KV cache strategy: {type(manager.strategy).__name__}")
    print(f"KV cache device: {manager.device}")
    print(f"KV cache geometry: {manager.num_layers} layers, {manager.num_heads} kv heads, {manager.head_dim} head dim")

    serve(args.host, args.port, args.shutdown_timeout)


if __name__ == "__main__":
    main()
