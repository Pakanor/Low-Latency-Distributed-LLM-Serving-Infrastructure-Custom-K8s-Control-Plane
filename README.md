# llm-infra

A small LLM inference engine built around a paged KV-cache allocator written in C++. It runs on a CPU, serves requests over HTTP, and comes with benchmarks that show when paging helps and when it does not.

**The short answer:** paging helps once KV memory is the bottleneck. With 24 requests arriving at once and 128 MiB of KV memory, the engine produced 19% more tokens per second than with worst-case reservation. When memory was plentiful, throughput was the same.

## What it does

A language model keeps keys and values (the KV cache) for every token it has seen. Reserving the maximum length for each request wastes most of that memory, because most requests are short. This project splits the memory into blocks of 16 tokens and hands them out as a sequence grows, the idea used by vLLM's PagedAttention.

```
HTTP + SSE (FastAPI)          app/api
  └─ LLMEngine                app/engine      one step = one forward pass per group
       ├─ Scheduler           app/scheduler   admission, batching, preemption
       ├─ PagedKVCacheManager app/memory      tensors, scatter and gather
       │    └─ PageAllocator  csrc/include    C++17, block ids and reference counts
       └─ paged attention     app/model       plugged into Hugging Face models
```

- **Allocator.** A thread-safe pool of block ids with a FIFO free list, reference counts and generation numbers. A stale block table cannot free a block that has since been given to someone else.
- **Batching.** Sequences of different lengths are joined into one flat batch, with no padding.
- **Preemption.** When blocks run out, the scheduler evicts a running sequence and later recomputes it. Its output does not change.
- **API.** `/v1/completions` (always streams), `/generate` (one JSON reply), `/health` and `/metrics`. Temperature, top-p, seed, stop on EOS and request timeouts are supported.

## Results

Laptop with an AMD Ryzen 3 3250U (2 cores, 4 threads, 6 GB RAM), CPU only, SmolLM-135M in fp32 with 2 threads. All figures are medians.

### The whole engine under load

The same 24 requests, 128 MiB for the KV cache, up to 512 tokens per request. Tokens per second:

| Arrival rate | Paged | Reserved up front | One at a time, unmanaged |
|---|---|---|---|
| 0.1 requests/s | 8.9 | 8.9 | 8.9 |
| 0.2 requests/s | 16.0 | 16.0 | 12.0 (2 rejected) |
| 0.4 requests/s | **21.1** | 18.9 | 12.5 (3–4 rejected) |
| All at once | **22.3** | 18.7 | 12.7 (3 rejected) |

*Reserved up front* uses the same engine but gives every request its maximum length. *One at a time* runs a separate Hugging Face cache for each request without batching, so most of its gap comes from batching, not from paging. Medians of 3 runs, or 5 for "all at once". Finished requests got identical tokens from all three.

Paging is not better at everything:

| | Paged | Reserved up front |
|---|---|---|
| Median time to first token, 0.4 requests/s | **1.5 s** | 23.1 s |
| p95 request latency, 0.4 requests/s | 92.1 s | **75.6 s** |
| p99 gap between tokens, all at once | 3.6 s | **1.6 s** |
| Tokens computed twice after preemption, all at once | 1690 | **0** |

Paging admits 2.6 times more sequences at once, but they share the same two cores. Each one then runs less evenly.

### One long sequence

Time per generated token with about 2000 tokens of context:

| | ms |
|---|---|
| Hugging Face `DynamicCache` | 97 |
| Paged, blocks consecutive in memory (read in place) | **89** |
| Paged, blocks scattered (copied each step) | 109 |

At 128 and 512 tokens the differences are within run-to-run noise.

Reading a 2000-token prompt is slower than in Hugging Face, 16.3 s against 13.7 s. The engine passes a full attention mask, which stops PyTorch from skipping the upper half of the matrix. In an experiment, using the causal flag instead brought it down to 13.9 s with identical logits. The engine does not do this yet.

### Fragmentation simulation

This is a model of memory use, not an engine measurement. The opponent is stronger here: a contiguous buffer that grows when needed, placed by best fit. Extra tokens served with 16-token blocks, median of 25 seeds, range over four length distributions:

| Offered load | Gain |
|---|---|
| 50% | 0% |
| 75% | 0.5–5.6% |
| 100% | 18.8–22.3% |

Block size matters: with 64-token blocks and Zipf-distributed lengths, paging loses by up to 4.9%.

### The allocator alone

Allocating a block takes about 18 ns in C++ and freeing one about 17 ns. Called from Python, crossing the language boundary costs more than the work itself, so a plain Python list is faster for single calls. C++ is 1.7 to 2 times faster when 64 blocks are allocated in one call.

## Quick start

Needs Python 3.13 and a C++17 compiler.

```bash
python -m venv venv && source venv/bin/activate
bash tools/ci_install.sh        # CPU-only PyTorch, pinned dependencies, C++ extension
python run_server.py --port 8000 --num-threads 2
```

The first start downloads SmolLM-135M-Instruct. Then, in another terminal:

```bash
curl -s localhost:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 20}'
```

Send the same body to `/v1/completions` to receive tokens as they are generated.

## Tests

```bash
python -m pytest -m "not hf"    # no model needed
python -m pytest -m hf          # compares the engine with Hugging Face on the real model

bash csrc/build_tests.sh --sanitize asan      # or: ubsan, tsan, none
./csrc/allocator_test && ./csrc/allocator_audit_test && ./csrc/thread_safety_test
bash tools/mutate.sh            # injects bugs and checks that the C++ tests catch them
```

CI runs the C++ tests in release mode and under ASan, UBSan and TSan, and all Python tests that need no model.

## Reproducing the measurements

Run them one at a time on an idle machine. The load test takes about 40 minutes.

```bash
python bench/make_trace.py                                        # request lengths
python bench/memory_pressure.py --output pressure.json            # add --rate 0.4 for arrivals over time
python bench/gather_cost.py --block-sizes 16                      # time per token, one sequence
bash csrc/build_tests.sh --build-type Release
./csrc/fragmentation_bench                                        # simulation
./csrc/allocator_latency_bench                                    # allocator alone
```

## Limitations

- CPU only. The GPU was not used and nothing here predicts GPU performance.
- One model, one length distribution and one memory budget were tested under load. The point where paging starts to win will move with all three.
- `share_block` exists in the allocator, but the engine does not share prefixes between requests yet.
- Under constant load, small requests can overtake a large waiting one for a long time.
- There is no control plane. `k8s/` holds basic manifests for a single server.
