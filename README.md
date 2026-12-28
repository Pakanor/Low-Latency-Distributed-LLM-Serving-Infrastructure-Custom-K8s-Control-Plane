# llm-infra

A small LLM inference engine built around a paged KV-cache allocator written in C++. It runs on a CPU, serves requests over HTTP, and comes with benchmarks that show when paging helps and when it does not.

**The short answer:** paging helps once KV memory is the bottleneck. With 24 requests arriving at once and 128 MiB of KV memory, the engine produced 36% more tokens per second than with worst-case reservation. When memory was plentiful, throughput was the same.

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
- **Preemption.** When blocks run out, the scheduler evicts the newest running sequence and later recomputes it. Its output does not change.
- **Prefix sharing.** Requests that start with the same tokens share the blocks that hold them. Finished blocks stay cached until the memory is needed.
- **Chunked prefill.** While others are generating, a long prompt is read 64 tokens per step, so it does not stall them.
- **Control plane.** A router and an autoscaler for Kubernetes, see below.
- **API.** `/v1/completions` (always streams), `/generate` (one JSON reply), `/health`, `/ready` and `/metrics`. Temperature, top-p, seed, stop on EOS and request timeouts are supported.

## Results

Laptop with an AMD Ryzen 3 3250U (2 cores, 4 threads, 6 GB RAM), CPU only, SmolLM-135M in fp32 with 2 threads. All figures are medians.

### The whole engine under load

The same 24 requests, 128 MiB for the KV cache, up to 512 tokens per request. *Reserved up front* is the same engine, but every request gets its maximum length. Medians of 3 runs; all requests got identical tokens from both.

| | Paged | Reserved up front |
|---|---|---|
| **All at once:** tokens per second | **30.8** | 22.7 |
| Median time to first token | **12.3 s** | 48.1 s |
| p95 request latency | **86.0 s** | 114.1 s |
| p99 gap between tokens | **0.65 s** | 1.12 s |
| Most sequences at once | **19** | 5 |
| **0.4 requests/s:** tokens per second | **24.4** | 21.6 |
| Median time to first token | **1.6 s** | 13.5 s |
| p95 request latency | 71.8 s | **62.3 s** |
| p99 gap between tokens | **0.61 s** | 1.11 s |

Paging is not better at everything. It admits more sequences, but they share the same two cores, so under a steady load the slowest requests take longer. In an earlier version, at 0.1 and 0.2 requests/s, throughput was the same.

Splitting prompts has a price too. Compared with the version before it, the p99 gap between tokens fell from 2.9 s to 0.65 s with all requests at once, but the median time to first token rose from 8.9 s to 12.3 s.

### Shared prefixes

16 requests at once that start with the same 128 tokens, like a system prompt:

| | Without sharing | With sharing |
|---|---|---|
| Tokens per second | 20.5 | **25.9** |
| Median time to first token | 14.7 s | **9.7 s** |
| p95 time to first token | 44.4 s | **19.0 s** |
| Preemptions | 7 | **1** |

### One long sequence

Time per generated token with about 2000 tokens of context:

| | ms |
|---|---|
| Hugging Face `DynamicCache` | 97 |
| Paged, blocks consecutive in memory (read in place) | **89** |
| Paged, blocks scattered (copied each step) | 109 |

At 128 and 512 tokens the differences are within run-to-run noise.

Reading a 2000-token prompt takes 11.0 s, the same as in Hugging Face (11.1 s, both computing logits for the last token only).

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

## Kubernetes

```
client ─ llm-router ─┬─ llm-engine pod      router: free KV, load and shared prefix decide
                     └─ llm-engine pod
         llm-autoscaler ─ reads /metrics, sets the number of engine pods (1 to 2)
```

The router (`controlplane/router.py`) sends a request to the replica with free KV memory and little load, and prefers one that has already seen the start of the prompt. The autoscaler adds a replica when requests wait or KV memory runs low for 15 s, and removes it after 5 minutes without any work. Both talk to the Kubernetes API directly, with only the permissions they need.

```bash
docker build -t llm-engine:dev . && docker build -t llm-controlplane:dev controlplane
k3d cluster create llm-infra
k3d image import -c llm-infra llm-engine:dev llm-controlplane:dev
helm install llm-infra charts/llm-infra --wait --timeout 10m
kubectl port-forward svc/llm-router 8080      # chat page and API on http://localhost:8080
kubectl port-forward svc/llm-grafana 3000     # dashboard on http://localhost:3000
```

The chart also installs Prometheus and Grafana (`--set monitoring.enabled=false` leaves them out). The dashboard shows time to first token, gaps between tokens, queue time, KV memory per replica and failures. The histograms behind it are measured in the engine, from the arrival of a request, so network time is not included.

```bash
bash tools/smoke_k8s.sh                                      # check an installation
python tools/load.py http://localhost:8080 --clients 14      # load, reports failed streams
bash tools/chaos.sh kill-pod                                 # or: slow-engine, out-of-memory
```

`.github/workflows/deploy.yml` builds both images, scans them, installs the chart on k3d and runs the smoke test with the real model. On `main` it then publishes the images to GHCR and commits their tag to `charts/llm-infra/values-ghcr.yaml`. Argo CD follows that file once `deploy/argocd/application.yaml` is applied.

The router and autoscaler were checked on a single-node k3d cluster: under 14 parallel clients the second replica was ready after 38 s, and all 104 streams finished although one engine pod was deleted while they ran.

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
python bench/memory_pressure.py --prefill-chunk 64 --prefix-cache --output pressure.json
                                                                  # add --rate 0.4 for arrivals over time
python bench/gather_cost.py --block-sizes 16                      # time per token, one sequence
bash csrc/build_tests.sh --build-type Release
./csrc/fragmentation_bench                                        # simulation
./csrc/allocator_latency_bench                                    # allocator alone
```

## Limitations

- CPU only. The GPU was not used and nothing here predicts GPU performance.
- One model, one length distribution and one memory budget were tested under load. The point where paging starts to win will move with all three.
- There is no login and no per-user limit, and Grafana is open to everyone who can reach it. Do not expose this to the internet.
- The router is a single replica and keeps its state in memory.
- Kubernetes chooses which pod to remove when scaling down. A request that arrives at that moment has about 25 s to finish.
- The autoscaler was tested with two replicas on one laptop. They share its two cores, so this shows that scaling works, not that it is faster.
