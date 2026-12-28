import os
import sys
import json
import logging
import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sse_starlette.sse import EventSourceResponse

from app.api.detokenizer import IncrementalDetokenizer
from app.config import DEFAULT_CONFIG, RuntimeConfig, configure_runtime
from app.engine.llm_engine import LLMEngine
from app.memory.strategies import resolve_device, resolve_dtype
from app.scheduler.sequence import Sequence

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", DEFAULT_CONFIG.model_name)

REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "0"))

model = None
tokenizer = None
model_device: torch.device = torch.device("cpu")
_step_task: Optional[asyncio.Task] = None
step_event: Optional[asyncio.Event] = None
sequence_events: dict[int, asyncio.Event] = {}


def _eos_token_ids() -> Optional[List[int]]:
    """Every id that ends a reply: chat models often list more than the tokenizer's one."""
    ids = set()
    for source in (getattr(model, "generation_config", None), tokenizer):
        eos = getattr(source, "eos_token_id", None)
        if eos is not None:
            ids.update([eos] if isinstance(eos, int) else eos)
    return sorted(ids) or None


def _admit(
    prompt_tokens: List[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: Optional[int],
) -> Sequence:
    if engine is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="LLM Engine is not initialized")
    if engine.scheduler.is_full():
        engine.metrics.rejected.labels("full").inc()
        raise HTTPException(
            status_code=503,
            detail="KV cache is full; wait for running requests to finish and retry.",
        )
    deadline = (time.monotonic() + REQUEST_TIMEOUT_SECONDS) if REQUEST_TIMEOUT_SECONDS > 0 else None
    try:
        sequence = engine.add_request(
            prompt_token_ids=prompt_tokens,
            max_tokens=max_tokens,
            deadline=deadline,
            eos_token_id=_eos_token_ids(),
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
    except ValueError as exc:
        engine.metrics.rejected.labels("invalid").inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    sequence_events[sequence.seq_id] = asyncio.Event()
    step_event.set()
    return sequence


def _release(sequence: Sequence) -> None:
    """Forget a request's event, and have the engine free it if it is still active."""
    sequence_events.pop(sequence.seq_id, None)
    if not sequence.is_finished():
        sequence.abandon_requested = True
        step_event.set()


def _timed_out(sequence: Sequence) -> bool:
    if sequence.is_finished():
        return sequence.finish_reason == "timeout"
    return sequence.deadline is not None and time.monotonic() >= sequence.deadline


def _wait_seconds(sequence: Sequence) -> float:
    """How long to wait for tokens before checking the client and deadline again."""
    if sequence.deadline is None:
        return 0.5
    return min(0.5, max(0.0, sequence.deadline - time.monotonic()))


def load_model(config: RuntimeConfig = DEFAULT_CONFIG) -> bool:
    global model, tokenizer, model_device
    try:
        configure_runtime(config)
        device = resolve_device(config.device)
        dtype = resolve_dtype(config.dtype)
        logger.info(f"Loading model: {config.model_name} on {device} ({dtype})...")
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=dtype,
            trust_remote_code=True,
        )
        model = model.to(device)
        model.eval()
        model_device = device
        logger.info("Model loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False


@asynccontextmanager
async def lifespan(app_):
    global model, tokenizer, _step_task, step_event, sequence_events
    step_event = asyncio.Event()
    sequence_events = {}
    if model is None:
        if not load_model(DEFAULT_CONFIG):
            logger.error("Fatal: Could not load model on startup")
            sys.exit(1)
    if engine is not None:
        engine.model = model
        engine.update_event = None
    _step_task = asyncio.create_task(_step_loop())
    yield
    if _step_task is not None:
        _step_task.cancel()
        try:
            await _step_task
        except asyncio.CancelledError:
            pass
    if model is not None:
        del model
        model = None
    if tokenizer is not None:
        del tokenizer
        tokenizer = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Server shutdown complete.")


app = FastAPI(title="LLM Inference Engine API", lifespan=lifespan)


# The scheduler checks prompt + max_tokens against the running engine's limits.
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(default=50, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: Optional[int] = Field(default=None, ge=0, lt=2**63)


class CompletionRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: Optional[int] = Field(default=None, ge=0, lt=2**63)


engine: Optional[LLMEngine] = None


def set_engine(engine_instance: LLMEngine) -> None:
    global engine
    engine = engine_instance


async def _step_loop():
    while True:
        await step_event.wait()
        step_event.clear()
        if engine is None:
            continue
    
        try:
            engine.sweep_abandoned()
        except Exception as e:
            logger.warning(f"Sweep error: {e}")
        if not engine.has_unfinished_requests():
            continue
        try:
            result = await asyncio.to_thread(engine.step)
            for sequence in result.get("finished", []) + result.get("running", []):
                event = sequence_events.get(sequence.seq_id)
                if event is not None:
                    event.set()
        except RuntimeError as e:
            logger.warning(f"Scheduler OOM, skipping step: {e}")
        except Exception as e:
            logger.error(f"Step loop execution error: {e}")
        if engine is not None and engine.has_unfinished_requests():
            step_event.set()


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "error",
        "model": MODEL_NAME,
        "device": str(model_device),
        "engine_initialized": engine is not None,
    }


@app.get("/ready")
def ready():
    """200 only if a request sent now would be processed; /health always answers 200."""
    if model is None or engine is None or _step_task is None or _step_task.done():
        raise HTTPException(status_code=503, detail="Engine is not ready")
    return {"status": "ready"}


@app.post("/v1/completions")
async def create_completion(request: CompletionRequest, raw: Request):
    prompt_tokens = tokenizer.encode(request.prompt, add_special_tokens=True)
    sequence = _admit(prompt_tokens, request.max_tokens, request.temperature, request.top_p, request.seed)
    sequence_event = sequence_events[sequence.seq_id]

    detokenizer = IncrementalDetokenizer(tokenizer)

    def token_payloads(start: int) -> List[str]:
        # The engine thread appends a token before it marks the sequence
        # finished, so read the reason first: if it is set, the slice is complete.
        # A failed or timed-out request ends with an error event instead.
        is_finished = sequence.finish_reason in ("stop", "length")
        new_tokens = sequence.output_token_ids[start:]
        return [
            json.dumps({
                "text": detokenizer.add(token_id),
                "token_id": token_id,
                "finished": is_finished and index == len(new_tokens),
            })
            for index, token_id in enumerate(new_tokens, start=1)
        ]

    async def token_generator() -> AsyncGenerator[str, None]:
        last_yielded_count = 0
        try:
            yield ""  # consumed below, before the response starts
            while not sequence.is_finished():
                if await raw.is_disconnected():
                    sequence.abandon_requested = True
                    step_event.set()
                    yield json.dumps({"error": "client_disconnected", "finished": True})
                    return

                try:
                    await asyncio.wait_for(sequence_event.wait(), timeout=_wait_seconds(sequence))
                except asyncio.TimeoutError:
                    if not _timed_out(sequence):
                        continue
                sequence_event.clear()

                if _timed_out(sequence):
                    sequence.abandon_requested = True
                    step_event.set()
                    yield json.dumps({"error": "timeout", "finished": True})
                    return

                payloads = token_payloads(last_yielded_count)
                last_yielded_count += len(payloads)
                for payload in payloads:
                    yield payload

            # Tokens produced while the client was slow to read.
            for payload in token_payloads(last_yielded_count):
                yield payload
        finally:
            _release(sequence)

        if sequence.finish_reason == "error":
            yield json.dumps({"error": "generation_failed", "finished": True})
            return
        if sequence.finish_reason == "timeout":
            yield json.dumps({"error": "timeout", "finished": True})
            return
        yield json.dumps({"finished": True, "text": detokenizer.flush()})

    # Closing a generator that never started skips its finally, so start it here.
    stream = token_generator()
    await anext(stream)

    async def close_stream() -> None:
        await stream.aclose()

    return EventSourceResponse(stream, background=BackgroundTask(close_stream))


@app.post("/generate")
async def generate(req: GenerateRequest, raw: Request):
    prompt_tokens = tokenizer.encode(req.prompt, add_special_tokens=True)

    sequence = _admit(prompt_tokens, req.max_tokens, req.temperature, req.top_p, req.seed)
    sequence_event = sequence_events[sequence.seq_id]

    try:
        while not sequence.is_finished():
            if await raw.is_disconnected():
                sequence.abandon_requested = True
                step_event.set()
                raise HTTPException(status_code=499, detail="Client disconnected")

            try:
                await asyncio.wait_for(sequence_event.wait(), timeout=_wait_seconds(sequence))
            except asyncio.TimeoutError:
                if not _timed_out(sequence):
                    continue
            sequence_event.clear()

            if _timed_out(sequence):
                sequence.abandon_requested = True
                step_event.set()
                raise HTTPException(status_code=504, detail="Request timed out")

        if sequence.finish_reason == "error":
            raise HTTPException(status_code=500, detail="Generation failed")
        if sequence.finish_reason == "timeout":
            raise HTTPException(status_code=504, detail="Request timed out")

        generated_tokens = sequence.output_token_ids
        text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return {
            "response": text,
            "tokens_generated": len(generated_tokens),
            "prompt_tokens": len(prompt_tokens),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
    finally:
        _release(sequence)


@app.get("/metrics")
async def metrics():
    free, total, running, waiting, preemptions, hit_tokens, query_tokens = 0, 0, 0, 0, 0, 0, 0
    if engine is not None:
        manager = engine.kv_cache_manager
        allocator = engine.scheduler.allocator
        # Cached blocks that no sequence uses are evicted on demand, so they count as free.
        free = getattr(manager, "num_available_blocks", allocator.get_num_free_blocks)()
        total = allocator.get_total_blocks()
        running = len(engine.scheduler.running)
        waiting = len(engine.scheduler.waiting)
        preemptions = engine.scheduler.preemption_count
        hit_tokens = getattr(manager, "prefix_hit_tokens", 0)
        query_tokens = getattr(manager, "prefix_query_tokens", 0)

    samples = [
        ("kv_cache_free_pages_ratio", "gauge", "Free share of the KV block pool.", free / total if total else 1.0),
        ("kv_cache_active_streams", "gauge", "Sequences being generated.", running),
        ("kv_cache_preemptions_total", "counter", "Sequences preempted for lack of blocks.", preemptions),
        ("kv_cache_waiting_requests", "gauge", "Requests queued for admission.", waiting),
        ("kv_cache_total_blocks", "gauge", "Blocks in the KV pool.", total),
        ("kv_cache_free_blocks", "gauge", "Free blocks in the KV pool, evictable cached ones included.", free),
        ("kv_cache_prefix_hit_tokens_total", "counter", "Prompt tokens served from shared prefixes.", hit_tokens),
        ("kv_cache_prefix_query_tokens_total", "counter", "Prompt tokens looked up for shared prefixes.", query_tokens),
    ]
    text = "".join(
        f"# HELP {name} {description}\n# TYPE {name} {kind}\n{name} {value}\n"
        for name, kind, description, value in samples
    )
    if engine is not None:
        text += engine.metrics.render()
    return PlainTextResponse(text, media_type="text/plain; version=0.0.4")
