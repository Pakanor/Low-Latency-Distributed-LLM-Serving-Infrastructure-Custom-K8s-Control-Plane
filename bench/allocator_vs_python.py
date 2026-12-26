#!/usr/bin/env python3
"""Is the C++ allocator faster than a Python free list when called from Python?

Compares the pybind11 PageAllocator / SequenceBlockTable with a minimal pure-Python
equivalent (deque + refcount list), with and without threading.Lock.

What this measures: the cost a Python engine pays per call, including the call
itself. Every C++ call crosses the pybind11 binding and also releases and
re-acquires the GIL, which can cost more than the allocation. If the pure-Python
version is as fast or faster, that is a valid result: it means the allocator is not
faster *when driven one call at a time from Python*. It says nothing about calls
made from C++ (see csrc/benchmarks/allocator_latency_bench.cpp), and nothing about
memory savings, which come from paging and not from the language.

Single-threaded and uncontended. The pure-Python version covers only alloc, free,
refcounts and append; it has no swap support.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import os
import platform
import statistics
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BURST = 64
TOKENS_PER_BLOCK = 16
SEQ_TOKENS = BURST * TOKENS_PER_BLOCK


class PyAllocator:
    """deque + refcounts. Safe only if a single thread uses it."""

    def __init__(self, total_blocks: int, tokens_per_block: int):
        self.free = deque(range(total_blocks))
        self.refs = [0] * total_blocks
        self.tokens_per_block = tokens_per_block

    def allocate_block(self) -> int:
        if not self.free:
            raise RuntimeError("out of blocks")
        block = self.free.popleft()
        self.refs[block] = 1
        return block

    def free_block(self, block: int) -> None:
        if not 0 <= block < len(self.refs):
            raise IndexError(block)
        refs = self.refs[block]
        if refs <= 0:
            raise RuntimeError(f"double free of block {block}")
        self.refs[block] = refs - 1
        if refs == 1:
            self.free.append(block)

    def allocate_blocks(self, count: int) -> list[int]:
        if len(self.free) < count:
            raise RuntimeError("out of blocks")
        pop, refs = self.free.popleft, self.refs
        blocks = [pop() for _ in range(count)]
        for block in blocks:
            refs[block] = 1
        return blocks


class PyLockedAllocator(PyAllocator):
    """Same, with a lock around every operation, like the C++ mutex."""

    def __init__(self, total_blocks: int, tokens_per_block: int):
        super().__init__(total_blocks, tokens_per_block)
        self.lock = threading.Lock()

    # Bodies are repeated rather than delegated to super(): an extra Python call
    # would be charged to the lock.
    def allocate_block(self) -> int:
        with self.lock:
            if not self.free:
                raise RuntimeError("out of blocks")
            block = self.free.popleft()
            self.refs[block] = 1
            return block

    def free_block(self, block: int) -> None:
        with self.lock:
            if not 0 <= block < len(self.refs):
                raise IndexError(block)
            refs = self.refs[block]
            if refs <= 0:
                raise RuntimeError(f"double free of block {block}")
            self.refs[block] = refs - 1
            if refs == 1:
                self.free.append(block)

    def allocate_blocks(self, count: int) -> list[int]:
        with self.lock:
            return super().allocate_blocks(count)


class PyTable:
    def __init__(self, allocator: PyAllocator):
        self.allocator = allocator
        self.block_size = allocator.tokens_per_block
        self.tokens = 0
        self.blocks: list[int] = []

    def append_token(self) -> None:
        if self.tokens % self.block_size == 0:
            self.blocks.append(self.allocator.allocate_block())
        self.tokens += 1

    def release(self) -> None:
        for block in self.blocks:
            self.allocator.free_block(block)
        self.blocks.clear()
        self.tokens = 0


class Noop:
    def call(self) -> None:
        pass


now = time.perf_counter_ns


# Each workload runs at least `ops` operations and returns {op name: ns per op}.
# Clock reads surround BURST or more operations, never a single one.

def alloc_free_burst(alloc, _table, ops: int) -> dict[str, float]:
    allocate, free = alloc.allocate_block, alloc.free_block
    rounds = max(1, ops // BURST)
    span = range(BURST)
    alloc_ns = free_ns = 0
    for _ in range(rounds):
        t0 = now()
        held = [allocate() for _ in span]
        t1 = now()
        for block in held:
            free(block)
        t2 = now()
        alloc_ns += t1 - t0
        free_ns += t2 - t1
    n = rounds * BURST
    return {"allocate_block": alloc_ns / n, "free_block": free_ns / n}


def alloc_free_pair(alloc, _table, ops: int) -> dict[str, float]:
    allocate, free = alloc.allocate_block, alloc.free_block
    t0 = now()
    for _ in range(ops):
        free(allocate())
    return {"alloc_free_pair": (now() - t0) / ops}


def bulk_alloc(alloc, _table, ops: int) -> dict[str, float]:
    rounds = max(1, ops // BURST)
    total = 0
    for _ in range(rounds):
        t0 = now()
        held = alloc.allocate_blocks(BURST)
        total += now() - t0
        for block in held:
            alloc.free_block(block)
    return {f"allocate_blocks({BURST})_per_block": total / (rounds * BURST)}


def append_tokens(alloc, table_cls, ops: int) -> dict[str, float]:
    rounds = max(1, ops // SEQ_TOKENS)
    span = range(SEQ_TOKENS)
    total = 0
    for _ in range(rounds):
        table = table_cls(alloc)  # new per sequence, as in an engine
        append = table.append_token
        t0 = now()
        for _ in span:
            append()
        total += now() - t0
        table.release()
    return {f"append_token({TOKENS_PER_BLOCK}_per_block)": total / (rounds * SEQ_TOKENS)}


def call_cost(fn, ops: int) -> float:
    t0 = now()
    for _ in range(ops):
        fn()
    return (now() - t0) / ops


def check(alloc, table_cls, pool: int) -> None:
    """Every implementation must behave the same before its speed is compared."""
    held = [alloc.allocate_block() for _ in range(pool)]
    assert sorted(held) == list(range(pool)), "ids not unique"
    try:
        alloc.allocate_block()
    except RuntimeError:
        pass
    else:
        raise AssertionError("exhausted pool did not raise")
    for block in held:
        alloc.free_block(block)
    try:
        alloc.free_block(held[0])
    except RuntimeError:
        pass
    else:
        raise AssertionError("double free did not raise")
    table = table_cls(alloc)
    for _ in range(TOKENS_PER_BLOCK + 1):
        table.append_token()
    rest = alloc.allocate_blocks(pool - 2)  # the table must hold exactly 2 blocks
    for block in rest:
        alloc.free_block(block)
    table.release()


def read_line(path: str) -> str:
    try:
        return Path(path).read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return "unknown"


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="CSV with one row per op, implementation and repetition")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--ops", type=int, default=200_000, help="operations per repetition")
    ap.add_argument("--pool", type=int, default=4096)
    ap.add_argument("--quick", action="store_true", help="5 reps, 20000 ops")
    ap.add_argument("--ext-dir", type=Path, default=ROOT, help="directory holding llm_allocator_cpp*.so")
    ap.add_argument("--decode-ms", type=float,
                    help="MEASURED time of one decode step; prints append_token as a share of it")
    args = ap.parse_args()
    if args.quick:
        args.reps, args.ops = 5, 20_000
    if args.reps < 5:
        ap.error("--reps must be at least 5")
    if args.ops < SEQ_TOKENS or args.pool < 2 * BURST:
        ap.error(f"--ops must be >= {SEQ_TOKENS} and --pool >= {2 * BURST}")
    if args.decode_ms is not None and args.decode_ms <= 0:
        ap.error("--decode-ms must be positive")

    sys.path.insert(0, str(args.ext_dir.resolve()))
    import llm_allocator_cpp as ext

    so = Path(ext.__file__).resolve()
    header = ROOT / "csrc/include/page_allocator.hpp"
    stale = header.exists() and header.stat().st_mtime > so.stat().st_mtime
    meta = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu": cpu_model(),
        "governor": read_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "loadavg_at_start": read_line("/proc/loadavg"),
        "python": platform.python_version(),
        "extension": str(so),
        "extension_sha256": hashlib.sha256(so.read_bytes()).hexdigest()[:16],
        "extension_older_than_header": int(stale),
        "reps": args.reps,
        "ops": args.ops,
        "pool_blocks": args.pool,
    }
    for key, value in meta.items():
        print(f"{key}: {value}")
    if stale:
        print("*** WARNING: the extension is older than page_allocator.hpp; "
              "it does not contain the current allocator code. ***", file=sys.stderr)
    if os.getloadavg()[0] > 0.5:
        print("*** WARNING: machine is not idle; treat these numbers as a smoke test. ***", file=sys.stderr)

    impls = {
        # total_cpu_blocks=0: no host swap pool, it is not used here.
        "cpp_pybind11": (ext.PageAllocator(args.pool, TOKENS_PER_BLOCK, 1, 0), ext.SequenceBlockTable),
        "python": (PyAllocator(args.pool, TOKENS_PER_BLOCK), PyTable),
        "python_lock": (PyLockedAllocator(args.pool, TOKENS_PER_BLOCK), PyTable),
    }
    for alloc, table_cls in impls.values():
        check(alloc, table_cls, args.pool)

    workloads = (alloc_free_burst, alloc_free_pair, bulk_alloc, append_tokens)
    cpp = impls["cpp_pybind11"][0]
    floors = {
        "python": Noop().call,
        "cpp_pybind11": cpp.get_block_size,           # binding only
        "cpp_pybind11_gil_mutex": cpp.get_num_free_blocks,  # + GIL release/acquire + mutex
    }
    results: dict[tuple[str, str], list[float]] = {}

    # glibc skips atomic instructions in mutexes while a process has one thread. An
    # inference process never does, so keep a second, sleeping thread alive.
    stop = threading.Event()
    idle = threading.Thread(target=stop.wait, daemon=True)
    idle.start()
    names = list(impls)
    gc.collect()
    gc.disable()
    try:
        for rep in range(-1, args.reps):  # rep -1 is warmup
            for name in names[rep % 3:] + names[:rep % 3]:  # rotate against drift
                alloc, table_cls = impls[name]
                for workload in workloads:
                    for op, ns in workload(alloc, table_cls, args.ops).items():
                        if rep >= 0:
                            results.setdefault((op, name), []).append(ns)
            for name, fn in floors.items():
                ns = call_cost(fn, args.ops)
                if rep >= 0:
                    results.setdefault(("trivial_call", name), []).append(ns)
    finally:
        gc.enable()
        stop.set()
        idle.join()

    print("\nns per op, including the Python loop and call. Median [min-max] across repetitions.")
    print("ratio = median / cpp_pybind11 median; below 1.0 means faster than the C++ extension.")
    print("trivial_call = a call that does nothing useful, i.e. the floor for that kind of call.\n")
    print(f"{'op':32} {'impl':24} {'median':>9} {'[min-max]':>19} {'ratio':>7}")
    for (op, name), values in sorted(results.items()):
        med = statistics.median(values)
        ratio = med / statistics.median(results[(op, "cpp_pybind11")])
        spread = f"[{min(values):.1f}-{max(values):.1f}]"
        print(f"{op:32} {name:24} {med:9.1f} {spread:>19} {ratio:7.2f}")

    if args.decode_ms is not None:
        print(f"\nShare of one decode step ({args.decode_ms} ms, supplied by the caller), one append_token per sequence:")
        for (op, name), values in sorted(results.items()):
            if op.startswith("append_token"):
                print(f"  {name:24} {100 * statistics.median(values) / (args.decode_ms * 1e6):.6f} %")

    if args.out:
        with args.out.open("w", newline="") as f:
            for key, value in meta.items():
                f.write(f"# {key}={value}\n")
            writer = csv.writer(f)
            writer.writerow(["op", "impl", "rep", "ns_per_op"])
            for (op, name), values in sorted(results.items()):
                writer.writerows([op, name, i, f"{v:.3f}"] for i, v in enumerate(values))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
