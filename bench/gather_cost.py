#!/usr/bin/env python3
"""Krok 5: koszt stronicowania KV przy inferencji (POMIAR SILNIKA).

Trzy warianty, każdy w osobnym procesie (register_paged_attention trwale
przestawia _attn_implementation), rundy z losową kolejnością wariantów:

  hf          HF DynamicCache, batch=1. Uwaga: DynamicCache robi torch.cat całego
              K i V w każdej warstwie i kroku, więc to też jest kopia O(kontekst).
  paged       produkcyjna ścieżka LLMEngine.step() -> _paged_forward_group ->
              paged_attention_forward -> gather_layer_keys/values (index_select).
  paged_view  kontrola: ta sama ścieżka paged, ale gather zwraca widok puli
              (możliwe, bo bloki są fizycznie kolejne). paged - paged_view
              izoluje koszt kopii od różnic maski, flag SDPA i układu tensorów.

Dla każdej konfiguracji są dwa przebiegi tej samej generacji: "plain" (bez
żadnych wrapperów, z niego pochodzą czasy) i "instrumented" (udziały + logity).
Proces nadrzędny nie importuje torcha, żeby nie zajmować RAM.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = "HuggingFaceTB/SmolLM-135M"
MAX_MODEL_LEN = 2048
VARIANTS = ("hf", "paged", "paged_view")
MAIN_BLOCK_SIZE = 16
POOL_FACTOR = 2  # shuffled: bloki sekwencji są rozrzucone po puli 2x większej

# Ta sama polityka co bench/correctness.py (nie importujemy: plik jest w zmianie).
LOGIT_THRESHOLD = 1e-3
NEAR_TIE_MARGIN = 1e-4

# Przebieg jest niewiarygodny, jeśli proces miał major faulty albo system
# przerzucił w tym czasie co najmniej tyle stron swapu (256 stron = 1 MiB).
SWAP_PAGES_LIMIT = 256
GATHER_SHARE_LIMIT = 0.20

GATHER_CANDIDATE = (
    "index_select po blokach zamiast po tokenach w PagedKVCacheManager._gather_layer "
    "(mniej, większych kopii; działa dla dowolnego układu bloków); dla bloków "
    "fizycznie kolejnych widok bez kopii, którego efekt pokazuje paged_view. "
    "Nie zaimplementowano: wymaga zgody autora."
)


# --------------------------------------------------------------------------
# Funkcje bez torcha (proces nadrzędny + testy)
# --------------------------------------------------------------------------


def prompt_length(context: int, output_tokens: int, max_model_len: int = MAX_MODEL_LEN) -> int:
    """Długość promptu dla etykiety kontekstu, z miejscem na dekodowane tokeny."""
    length = min(context, max_model_len - output_tokens)
    if length < 1:
        raise ValueError(f"context {context} leaves no room for {output_tokens} output tokens")
    return length


def make_prompt(length: int, vocab_size: int, seed: int) -> list[int]:
    rng = random.Random(f"{seed}-{length}")
    return [rng.randrange(100, vocab_size) for _ in range(length)]


def adjacency(blocks: list[int]) -> float:
    """Odsetek par kolejnych bloków, które leżą obok siebie fizycznie."""
    if len(blocks) < 2:
        return 1.0
    return sum(b == a + 1 for a, b in zip(blocks, blocks[1:])) / (len(blocks) - 1)


def judge_tokens(
    tokens: list[int],
    reference: list[int],
    diffs: list[float] | None,
    margins: list[float] | None,
) -> dict[str, Any]:
    """Porównuje tokeny z referencją HF.

    diffs[i]: max|dlogit| w kroku i; margins[i]: logit HF tokenu HF minus logit
    HF tokenu wybranego przez wariant. Liczą się tylko kroki do pierwszej
    rozbieżności włącznie, bo dalej prefiksy są już różne.
    """
    if len(tokens) != len(reference):
        return {"status": "FAIL", "reason": f"length {len(tokens)} != {len(reference)}"}
    first = next((i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b), None)
    upto = len(tokens) if first is None else first + 1
    result: dict[str, Any] = {
        "status": "exact",
        "first_divergence": first,
        "max_logit_diff": max(diffs[:upto]) if diffs else None,
    }
    if first is None:
        return result
    result["margin"] = margins[first] if margins else None
    near = (
        diffs is not None
        and margins is not None
        and result["max_logit_diff"] <= LOGIT_THRESHOLD
        and 0 <= margins[first] <= NEAR_TIE_MARGIN
    )
    result["status"] = "near_tie" if near else "FAIL"
    return result


def is_unreliable(proc: dict[str, int]) -> bool:
    swapped = proc["pswpin"] + proc["pswpout"]
    return proc["majflt"] > 0 or proc["vmswap_growth_kb"] > 0 or swapped >= SWAP_PAGES_LIMIT


def stats(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _kv_file(path: str, keys: tuple[str, ...]) -> dict[str, int]:
    found = dict.fromkeys(keys, 0)
    for line in Path(path).read_text().splitlines():
        name, _, rest = line.replace(":", " ").partition(" ")
        if name in found:
            found[name] = int(rest.split()[0])
    return found


def cpu_state() -> dict[str, list]:
    base = Path("/sys/devices/system/cpu")
    out: dict[str, list] = {"mhz": [], "governor": []}
    for cpu in sorted(base.glob("cpu[0-9]*")):
        try:
            out["mhz"].append(int((cpu / "cpufreq/scaling_cur_freq").read_text()) // 1000)
            out["governor"].append((cpu / "cpufreq/scaling_governor").read_text().strip())
        except OSError:
            pass
    return out


def snapshot() -> dict[str, Any]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    vm = _kv_file("/proc/vmstat", ("pswpin", "pswpout"))
    status = _kv_file("/proc/self/status", ("VmSwap", "VmHWM"))
    mem = _kv_file("/proc/meminfo", ("MemAvailable",))
    return {
        "majflt": usage.ru_majflt,
        "minflt": usage.ru_minflt,
        **vm,
        "vmswap_kb": status["VmSwap"],
        "vmhwm_kb": status["VmHWM"],
        "mem_available_kb": mem["MemAvailable"],
        "loadavg_1m": os.getloadavg()[0],
        "cpu": cpu_state(),
    }


def delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    out = {k: after[k] - before[k] for k in ("majflt", "minflt", "pswpin", "pswpout")}
    out["vmswap_growth_kb"] = max(0, after["vmswap_kb"] - before["vmswap_kb"])
    out["mem_available_min_mib"] = min(before["mem_available_kb"], after["mem_available_kb"]) // 1024
    out["loadavg_1m"] = after["loadavg_1m"]
    out["mhz_before"] = before["cpu"]["mhz"]
    out["mhz_after"] = after["cpu"]["mhz"]
    out["governor"] = sorted(set(before["cpu"]["governor"] + after["cpu"]["governor"]))
    return out


# --------------------------------------------------------------------------
# Worker (jeden wariant, jedna runda, jeden model w pamięci)
# --------------------------------------------------------------------------


class Tracer:
    """Mierzy czas funkcji przez podmianę atrybutów; restore() przywraca oryginały."""

    def __init__(self) -> None:
        self.current: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.last_logits = None
        self._undo: list = []

    def patch(self, owner: Any, name: str, replacement: Any) -> None:
        had_own = name in vars(owner)
        original = vars(owner)[name] if had_own else None
        setattr(owner, name, replacement)
        self._undo.append((owner, name, had_own, original))

    def wrap(self, owner: Any, name: str, bucket: str) -> None:
        fn = getattr(owner, name)
        clock = time.perf_counter

        def timed(*args, **kwargs):
            t0 = clock()
            out = fn(*args, **kwargs)
            self.current[bucket] = self.current.get(bucket, 0.0) + clock() - t0
            self.calls[bucket] = self.calls.get(bucket, 0) + 1
            return out

        self.patch(owner, name, timed)

    def take(self) -> tuple[dict[str, float], dict[str, int]]:
        taken = (self.current, self.calls)
        self.current, self.calls = {}, {}
        return taken

    def restore(self) -> None:
        while self._undo:
            owner, name, had_own, original = self._undo.pop()
            if had_own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


def trace_model(tracer: Tracer, model: Any) -> None:
    """Punkty wspólne dla wszystkich wariantów."""
    import torch.nn.functional as F

    # Obie implementacje attention wołają F.scaled_dot_product_attention przez moduł.
    tracer.wrap(F, "scaled_dot_product_attention", "sdpa")
    for layer in model.model.layers:
        tracer.wrap(layer.mlp, "forward", "mlp")
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tracer.wrap(getattr(layer.self_attn, name), "forward", "projections")
    tracer.wrap(model.lm_head, "forward", "lm_head")


class HFDriver:
    """Greedy na HF DynamicCache; logity dla wszystkich pozycji, tak jak w paged."""

    def __init__(self, model: Any, prompt: list[int], **_: Any) -> None:
        from transformers import DynamicCache

        self.model = model
        self.cache = DynamicCache(config=model.config)
        self.pending = prompt
        self.outputs: list[int] = []
        self.last_logits = None
        self.keep_logits = False

    def instrument(self, tracer: Tracer) -> None:
        for layer in self.cache.layers:
            tracer.wrap(layer, "update", "cache_cat")
        self.keep_logits = True

    def step(self) -> None:
        import torch

        with torch.inference_mode():
            ids = torch.tensor([self.pending], dtype=torch.long)
            logits = self.model(ids, past_key_values=self.cache, use_cache=True).logits
            token = int(logits[0, -1].argmax())
        self.outputs.append(token)
        self.pending = [token]
        if self.keep_logits:
            self.last_logits = logits[0, -1]

    def tokens(self) -> list[list[int]]:
        return [self.outputs]

    def finish(self) -> dict[str, Any]:
        return {}


class PagedDriver:
    """Produkcyjny LLMEngine.step() na puli dopasowanej do jednej sekwencji."""

    def __init__(
        self,
        model: Any,
        prompt: list[int],
        output_tokens: int,
        block_size: int,
        layout: str,
        view: bool,
        seed: int,
        batch: int = 1,
    ) -> None:
        import torch

        from app.engine.llm_engine import LLMEngine
        from app.memory.manager import PagedKVCacheManager
        from app.scheduler.scheduler import Scheduler

        # +1: sekwencja nie kończy się w ostatnim kroku, więc da się odczytać jej bloki.
        max_tokens = output_tokens + 1
        needed = -(-(len(prompt) + max_tokens) // block_size) * batch
        self.manager = PagedKVCacheManager.from_model_config(
            model.config,
            total_blocks=needed * POOL_FACTOR,
            block_size=block_size,
            total_cpu_blocks=0,
            dtype=torch.float32,
            device="cpu",
        )
        self.layout = layout
        if layout == "shuffled":
            # Wolna lista allocatora jest FIFO: zwolnienie w losowej kolejności ją tasuje.
            allocator = self.manager.get_allocator()
            blocks = list(allocator.allocate_blocks(needed * POOL_FACTOR))
            random.Random(seed).shuffle(blocks)
            for block in blocks:
                allocator.free_block(block)
        if view:
            self._use_views()
        self.scheduler = Scheduler(
            kv_cache_manager=self.manager,
            max_batch_size=batch,
            max_num_batched_tokens=MAX_MODEL_LEN,
            max_model_len=MAX_MODEL_LEN + 1,
        )
        self.engine = LLMEngine(self.manager, self.scheduler, model=model)
        self.seqs = [self.engine.add_request(prompt, max_tokens=max_tokens) for _ in range(batch)]
        self.last_logits = None

    def _use_views(self) -> None:
        manager = self.manager

        def view_of(pool):
            def gather(layer_idx, slots):
                # Świeża pula FIFO: sekwencja zaczyna się w slocie 0 (sprawdza to finish()).
                flat = pool[layer_idx].view(-1, manager.num_heads, manager.head_dim)
                return flat.narrow(0, 0, slots.shape[0])

            return gather

        manager.gather_layer_keys = view_of(manager.key_cache)
        manager.gather_layer_values = view_of(manager.value_cache)

    def instrument(self, tracer: Tracer) -> None:
        import app.engine.llm_engine as engine_module
        from app.model.paged_attention import PagedStepContext

        tracer.wrap(self.manager, "gather_layer_keys", "gather")
        tracer.wrap(self.manager, "gather_layer_values", "gather")
        tracer.wrap(self.manager, "scatter_layer_kv", "scatter")
        tracer.wrap(PagedStepContext, "attention_mask", "mask")
        tracer.wrap(engine_module, "PagedStepContext", "slot_mapping")
        tracer.wrap(self.scheduler, "schedule", "scheduler")

        forward = engine_module.run_paged_forward

        def keep_logits(*args, **kwargs):
            logits = forward(*args, **kwargs)
            self.last_logits = logits[0, -1]
            return logits

        tracer.patch(engine_module, "run_paged_forward", keep_logits)

    def step(self) -> None:
        self.engine.step()

    def tokens(self) -> list[list[int]]:
        return [list(s.output_token_ids) for s in self.seqs]

    def finish(self) -> dict[str, Any]:
        per_seq = [list(s.block_table.get_physical_blocks()) for s in self.seqs]
        adjacent = min(adjacency(b) for b in per_seq)
        if len(per_seq) == 1 and self.layout == "sequential" and (adjacent != 1.0 or per_seq[0][0] != 0):
            raise RuntimeError(f"sequential layout is not contiguous: {per_seq[0][:16]}")
        if self.layout == "shuffled" and len(per_seq[0]) > 4 and adjacent > 0.5:
            raise RuntimeError(f"shuffled layout is contiguous: {per_seq[0][:16]}")
        if self.scheduler.preemption_count:
            raise RuntimeError("preemption during the measurement")
        for seq in self.seqs:
            self.scheduler.free_sequence(seq)
        return {"blocks": len(per_seq[0]), "adjacent_fraction": adjacent}


def run_pass(model, prompt, case, params, instrumented: bool) -> dict[str, Any]:
    """Jedna generacja: prefill, warmup decode, mierzone kroki decode."""
    import gc

    gc.collect()
    output_tokens = 1 + params["warmup_steps"] + params["decode_steps"]
    if case["variant"] == "hf":
        driver: Any = HFDriver(model, prompt)
    else:
        driver = PagedDriver(
            model, prompt, output_tokens, case["block_size"], case["layout"],
            view=case["variant"] == "paged_view", seed=params["seed"], batch=case["batch"],
        )
    tracer = Tracer()
    logits, step_s, parts, calls = [], [], [], {}

    def one_step() -> float:
        t0 = time.perf_counter()
        driver.step()
        elapsed = time.perf_counter() - t0
        if instrumented:
            logits.append(driver.last_logits.detach().clone())
            driver.last_logits = None
        return elapsed

    try:
        if instrumented:
            trace_model(tracer, model)
            driver.instrument(tracer)
        begin = snapshot()
        prefill_s = one_step()
        prefill_parts, _ = tracer.take()
        prefill_proc = delta(begin, snapshot())
        if any(len(t) != 1 for t in driver.tokens()):
            raise RuntimeError("prefill did not cover the whole batch in one step")
        for _ in range(params["warmup_steps"]):
            one_step()
        tracer.take()
        begin = snapshot()
        for _ in range(params["decode_steps"]):
            step_s.append(one_step())
            taken, calls = tracer.take()
            parts.append(taken)
        decode_proc = delta(begin, snapshot())
    finally:
        tracer.restore()

    tokens = driver.tokens()
    if any(len(t) != output_tokens for t in tokens):
        raise RuntimeError(f"expected {output_tokens} tokens, got {[len(t) for t in tokens]}")
    return {
        **case,
        "mode": "instrumented" if instrumented else "plain",
        "prompt_len": len(prompt),
        "prefill_s": prefill_s,
        "prefill_parts_s": prefill_parts,
        "prefill_proc": prefill_proc,
        "step_s": step_s,
        "parts_s": parts,
        "calls_per_step": calls,
        "decode_proc": decode_proc,
        "tokens": tokens,
        "logits": logits,
        **driver.finish(),
    }


def compare_to_reference(plain: dict, instrumented: dict, ref_dir: Path, create: bool) -> None:
    """Dopisuje 'check' do obu przebiegów i usuwa z nich logity i tokeny."""
    import numpy as np

    path = ref_dir / f"ctx{plain['context']}.npz"
    logits = np.stack([row.numpy() for row in instrumented.pop("logits")])
    plain.pop("logits")
    if create:
        np.savez(path, logits=logits, tokens=np.array(instrumented["tokens"][0]))
    with np.load(path) as ref:
        ref_logits, ref_tokens = ref["logits"], ref["tokens"].tolist()
    # W batchu przechwycone logity należą do ostatniej sekwencji grupy.
    own = instrumented["tokens"][-1]
    diffs = np.abs(logits - ref_logits).max(axis=1).tolist()
    margins = [float(ref_logits[i, r] - ref_logits[i, t]) for i, (r, t) in enumerate(zip(ref_tokens, own))]
    for record in (plain, instrumented):
        checks = [judge_tokens(t, ref_tokens, diffs, margins) for t in record.pop("tokens")]
        worst = max(checks, key=lambda c: ("exact", "near_tie", "FAIL").index(c["status"]))
        record["check"] = worst


def profile_ops(model, case, params, prompt) -> dict[str, Any]:
    """Które operatory ATen wykonuje jeden krok decode (dowód ścieżki, nie czas)."""
    import torch

    if case["variant"] == "hf":
        driver: Any = HFDriver(model, prompt)
    else:
        driver = PagedDriver(model, prompt, 4, case["block_size"], case["layout"],
                             view=case["variant"] == "paged_view", seed=params["seed"])
    seen: dict[str, Any] = {}
    original = torch.nn.functional.scaled_dot_product_attention

    def spy(query, key, value, attn_mask=None, **kwargs):
        seen.update(
            query_shape=list(query.shape), key_shape=list(key.shape),
            key_contiguous=key.is_contiguous(),
            mask=None if attn_mask is None else f"{attn_mask.dtype} {list(attn_mask.shape)}",
            flags={k: v for k, v in kwargs.items() if k in ("is_causal", "enable_gqa", "scale")},
        )
        return original(query, key, value, attn_mask=attn_mask, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        driver.step()
        prefill = dict(seen)
        driver.step()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            driver.step()
    finally:
        torch.nn.functional.scaled_dot_product_attention = original
    ops = {e.key: e.count for e in prof.key_averages()}
    wanted = ("index_select", "aten::cat", "scaled_dot_product", "repeat_interleave", "index_put")
    return {
        "attn_implementation": model.config._attn_implementation,
        "decode_ops": {k: v for k, v in sorted(ops.items()) if any(w in k for w in wanted)},
        "sdpa_prefill": prefill,
        "sdpa_decode": seen,
    }


def worker_cases(variant: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    cases = []
    for context in params["contexts"]:
        base = {"variant": variant, "context": context, "batch": 1}
        if variant == "hf":
            cases.append({**base, "block_size": 0, "layout": "contiguous"})
        elif variant == "paged_view":
            cases.append({**base, "block_size": MAIN_BLOCK_SIZE, "layout": "sequential"})
        else:
            for block_size in params["block_sizes"]:
                for layout in ("sequential", "shuffled"):
                    cases.append({**base, "block_size": block_size, "layout": layout})
            for batch in params["paged_batches"]:
                # Scheduler ma limit max_num_batched_tokens, a maska prefillu rośnie z (batch*ctx)^2.
                if batch * context <= MAX_MODEL_LEN:
                    cases.append({**base, "batch": batch, "block_size": MAIN_BLOCK_SIZE,
                                  "layout": "sequential"})
    return cases


def run_worker(variant: str, round_idx: int, params: dict[str, Any], out: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(params["threads"])
    torch.manual_seed(params["seed"])
    model = AutoModelForCausalLM.from_pretrained(params["model"], dtype=torch.float32)
    model.eval()
    if variant == "hf" and model.config._attn_implementation != "sdpa":
        raise RuntimeError(f"expected HF sdpa attention, got {model.config._attn_implementation}")

    vocab = model.config.vocab_size
    output_tokens = 1 + params["warmup_steps"] + params["decode_steps"]
    rng = random.Random(f"{params['seed']}-{variant}-{round_idx}")
    cases = worker_cases(variant, params)
    rng.shuffle(cases)

    # Rozgrzewka procesu (alokator pamięci, pula wątków, oneDNN), wynik odrzucony.
    warm_prompt = make_prompt(64, vocab, params["seed"] + 1)
    for instrumented in (False, True):
        run_pass(model, warm_prompt, cases[0], params, instrumented)

    ref_dir = out.parent / "ref"
    ref_dir.mkdir(exist_ok=True)
    records = []
    for case in cases:
        length = prompt_length(case["context"], output_tokens)
        prompt = make_prompt(length, vocab, params["seed"])
        order = [False, True]
        rng.shuffle(order)
        pair = {flag: run_pass(model, prompt, case, params, flag) for flag in order}
        compare_to_reference(pair[False], pair[True], ref_dir,
                             create=variant == "hf" and round_idx == 0)
        for record in (pair[False], pair[True]):
            record["round"] = round_idx
            records.append(record)

    result: dict[str, Any] = {
        "variant": variant,
        "round": round_idx,
        "torch_threads": torch.get_num_threads(),
        "attn_implementation": model.config._attn_implementation,
        "records": records,
    }
    if round_idx == 0:
        main = next(c for c in cases if c["batch"] == 1
                    and c["block_size"] in (0, MAIN_BLOCK_SIZE) and c["layout"] != "shuffled")
        result["ops"] = profile_ops(model, main, params, warm_prompt)
    result["peak_rss_mib"] = snapshot()["vmhwm_kb"] // 1024
    write_json(out, result)


# --------------------------------------------------------------------------
# Podsumowanie
# --------------------------------------------------------------------------


def case_key(record: dict[str, Any]) -> tuple:
    return tuple(record[k] for k in ("context", "batch", "variant", "block_size", "layout"))


def pass_row(record: dict[str, Any]) -> dict[str, Any]:
    proc = record["decode_proc"]
    total = sum(record["step_s"])
    row = {
        k: record[k]
        for k in ("round", "variant", "context", "prompt_len", "batch", "block_size", "layout", "mode")
    }
    row.update(
        prefill_ms=record["prefill_s"] * 1e3,
        decode_step_median_ms=statistics.median(record["step_s"]) * 1e3,
        decode_step_min_ms=min(record["step_s"]) * 1e3,
        decode_step_max_ms=max(record["step_s"]) * 1e3,
        unreliable=is_unreliable(proc),
        prefill_unreliable=is_unreliable(record["prefill_proc"]),
        token_check=record["check"]["status"],
        first_divergence=record["check"].get("first_divergence"),
        max_logit_diff=record["check"].get("max_logit_diff"),
        **{k: json.dumps(v) if isinstance(v, list) else v for k, v in proc.items()},
    )
    if record["mode"] == "instrumented":
        for bucket in sorted({b for step in record["parts_s"] for b in step}):
            row[f"share_{bucket}"] = sum(s.get(bucket, 0.0) for s in record["parts_s"]) / total
    return row


def paired(rows_a: dict[int, dict], rows_b: dict[int, dict], fn) -> dict[str, float] | None:
    """Statystyka z par (ta sama runda); preferuje rundy bez swapu."""
    common = sorted(rows_a.keys() & rows_b.keys())
    clean = [r for r in common if not (rows_a[r]["unreliable"] or rows_b[r]["unreliable"])]
    use = clean if len(clean) >= min(3, len(common)) else common
    if not use:
        return None
    return {**stats([fn(rows_a[r], rows_b[r]) for r in use]), "clean_rounds": len(clean)}


def summarize(records: list[dict[str, Any]], reps: int) -> list[dict[str, Any]]:
    passes: dict[tuple, dict[str, dict[int, dict]]] = {}
    for record in records:
        row = pass_row(record)
        passes.setdefault(case_key(record), {}).setdefault(row["mode"], {})[row["round"]] = row

    def step(row: dict) -> float:
        return row["decode_step_median_ms"]

    summary = []
    for key in sorted(passes):
        context, batch, variant, block_size, layout = key
        plain, instr = passes[key]["plain"], passes[key]["instrumented"]
        need = min(3, reps)

        def pick(rows: dict[int, dict], flag: str = "unreliable") -> tuple[list[dict], int]:
            clean = [r for r in rows.values() if not r[flag]]
            return (clean if len(clean) >= need else list(rows.values())), len(clean)

        used, clean = pick(plain)
        used_instr, clean_instr = pick(instr)
        used_prefill, clean_prefill = pick(plain, "prefill_unreliable")
        row: dict[str, Any] = {
            "context": context, "prompt_len": used[0]["prompt_len"], "batch": batch,
            "variant": variant, "block_size": block_size, "layout": layout,
            "rounds": len(plain), "clean_rounds": clean,
            "reliable": clean >= need, "shares_reliable": clean_instr >= need,
            "prefill_reliable": clean_prefill >= need,
        }
        for name, picked, column in (
            ("decode_ms", used, "decode_step_median_ms"),
            ("prefill_ms", used_prefill, "prefill_ms"),
        ):
            values = stats([r[column] for r in picked])
            row.update({f"{name}_{k}": values[k] for k in ("median", "min", "max", "std")})

        overhead = paired(instr, plain, lambda a, b: step(a) / step(b) - 1)
        row["instrumentation_overhead"] = overhead["median"] if overhead else None

        shares = sorted({k for r in used_instr for k in r if k.startswith("share_")})
        for name in shares:
            row[name] = statistics.median(r.get(name, 0.0) for r in used_instr)
        row["share_rest"] = statistics.median(
            1 - sum(r.get(name, 0.0) for name in shares) for r in used_instr
        )
        if "share_gather" in row:
            values = [r["share_gather"] for r in used_instr]
            row["share_gather_min"], row["share_gather_max"] = min(values), max(values)

        # Porównania w parach tylko dla batch=1: batching zysk to inna wielkość.
        if batch == 1 and variant != "hf":
            hf = passes.get((context, 1, "hf", 0, "contiguous"))
            ratio = paired(plain, hf["plain"], lambda a, b: step(a) / step(b)) if hf else None
            if ratio:
                row.update({f"vs_hf_{k}": ratio[k] for k in ("median", "min", "max", "clean_rounds")})
        if batch == 1 and variant == "paged":
            view = passes.get((context, 1, "paged_view", MAIN_BLOCK_SIZE, "sequential"))
            net = paired(plain, view["plain"], lambda a, b: step(a) - step(b)) if view else None
            if net:
                row.update({f"minus_view_ms_{k}": net[k] for k in ("median", "min", "max", "clean_rounds")})
                share = paired(plain, view["plain"], lambda a, b: 1 - step(b) / step(a))
                row["net_copy_share"] = share["median"]
        # Porównanie jest tyle warte, ile mniej wiarygodna z dwóch stron.
        row["comparison_reliable"] = all(
            row[k] >= need for k in ("clean_rounds", "vs_hf_clean_rounds", "minus_view_ms_clean_rounds")
            if k in row
        )
        summary.append(row)
    return summary


def print_summary(summary: list[dict[str, Any]]) -> None:
    def show(title: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        print(f"\n{title}")
        print(f"{'ctx':>5} {'variant':<10} {'bs':>3} {'layout':<10} {'bat':>3} {'decode ms (min-max)':<26}"
              f"{'prefill ms':>11} {'vs hf':>6} {'-view ms':>9} {'gather':>7} {'cat':>6} {'sdpa':>6} ok")
        for r in rows:
            decode = f"{r['decode_ms_median']:.1f} ({r['decode_ms_min']:.1f}-{r['decode_ms_max']:.1f})"
            fmt = lambda key, spec: format(r[key], spec) if r.get(key) is not None else "-"
            print(f"{r['context']:>5} {r['variant']:<10} {r['block_size']:>3} {r['layout']:<10} {r['batch']:>3} "
                  f"{decode:<26}{r['prefill_ms_median']:>11.0f} {fmt('vs_hf_median', '.2f'):>6} "
                  f"{fmt('minus_view_ms_median', '.1f'):>9} {fmt('share_gather', '.1%'):>7} "
                  f"{fmt('share_cache_cat', '.1%'):>6} {fmt('share_sdpa', '.1%'):>6} "
                  f"{'yes' if r['comparison_reliable'] else 'SWAPPED'}")

    show("POMIAR SILNIKA: decode, batch=1", [r for r in summary if r["batch"] == 1])
    show("Dodatkowo: paged z batchem (nie jest kosztem stronicowania)",
         [r for r in summary if r["batch"] > 1])


# --------------------------------------------------------------------------
# Proces nadrzędny
# --------------------------------------------------------------------------


def int_list(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, help="domyślnie bench/results/<data>_gather")
    p.add_argument("--contexts", type=int_list, default=[128, 512, 2048])
    p.add_argument("--block-sizes", type=int_list, default=[8, 16, 64])
    p.add_argument("--reps", type=int, default=5, help="liczba rund (każda = nowy proces na wariant)")
    p.add_argument("--threads", type=int, default=2, help="domyślnie 2 = rdzenie fizyczne")
    p.add_argument("--decode-steps", type=int, default=24)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--paged-batches", type=int_list, default=[],
                   help="np. 4: dodatkowy pomiar paged z batchem, raportowany osobno")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--quick", action="store_true",
                   help="smoke: konteksty 128,512 (o ile nie podano), 2 rundy, 6 kroków")
    p.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    p.add_argument("--round", type=int, default=0, help=argparse.SUPPRESS)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    given = sys.argv[1:] if argv is None else argv
    if "--quick" in given:
        parser.set_defaults(contexts=[128, 512], reps=2, decode_steps=6, warmup_steps=2)
    args = parser.parse_args(given)
    if MAIN_BLOCK_SIZE not in args.block_sizes:
        parser.error(f"--block-sizes must include {MAIN_BLOCK_SIZE} (block size of the control)")
    if min(args.reps, args.threads, args.decode_steps, *args.contexts, *args.block_sizes) < 1:
        parser.error("numeric arguments must be positive")
    if len(set(args.contexts)) != len(args.contexts):
        parser.error("--contexts must not repeat")
    return args


def main() -> int:
    args = parse_args()
    if args.worker:
        params = json.loads((args.out_dir / "params.json").read_text())
        run_worker(args.worker, args.round, params, args.out_dir / f"raw_{args.round}_{args.worker}.json")
        return 0

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.out_dir or ROOT / "bench/results" / f"{stamp}_gather").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.glob("raw_*.json")):
        print(f"[gather] {out_dir} already holds results; choose another --out-dir", file=sys.stderr)
        return 2
    params = {
        k: getattr(args, k)
        for k in ("contexts", "block_sizes", "reps", "threads", "decode_steps", "warmup_steps",
                  "paged_batches", "seed", "model", "quick")
    }
    write_json(out_dir / "params.json", params)

    env = dict(
        os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
        HF_HUB_DISABLE_PROGRESS_BARS="1", KINETO_LOG_LEVEL="5", TOKENIZERS_PARALLELISM="false",
    )
    subprocess.run([sys.executable, str(ROOT / "bench/env_info.py"), str(out_dir / "env.json")],
                   cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    before, started = snapshot(), time.time()

    rng = random.Random(args.seed)
    workers, failures = [], []
    for round_idx in range(args.reps):
        order = list(VARIANTS)
        rng.shuffle(order)
        if round_idx == 0:  # hf zapisuje referencyjne tokeny i logity
            order.sort(key=lambda v: v != "hf")
        for variant in order:
            t0 = time.time()
            code = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", variant,
                 "--round", str(round_idx), "--out-dir", str(out_dir)],
                cwd=ROOT, env=env,
            ).returncode
            print(f"[gather] round {round_idx + 1}/{args.reps} {variant}: exit {code}, "
                  f"{time.time() - t0:.0f} s", flush=True)
            if code != 0:
                failures.append(f"round {round_idx} {variant}: exit code {code}")
                if variant == "hf" and round_idx == 0:
                    print("[gather] no HF reference, stopping", file=sys.stderr)
                    return 1
                continue
            workers.append(json.loads((out_dir / f"raw_{round_idx}_{variant}.json").read_text()))

    records = [r for w in workers for r in w["records"]]
    for r in records:
        if r["check"]["status"] != "exact":
            line = f"round {r['round']} {case_key(r)} {r['mode']}: {r['check']}"
            print(f"[gather] token divergence: {line}", file=sys.stderr)
            if r["check"]["status"] == "FAIL":
                failures.append(line)

    summary = summarize(records, args.reps)
    main_rows = [r for r in summary if r["variant"] == "paged" and r["batch"] == 1]
    over = [r for r in main_rows if r["share_gather"] > GATHER_SHARE_LIMIT]
    checks = [r["check"] for r in records]
    write_csv(out_dir / "passes.csv", [pass_row(r) for r in records])
    write_csv(out_dir / "summary.csv", summary)
    write_json(out_dir / "summary.json", {
        "kind": "POMIAR SILNIKA",
        "command": [sys.executable, *sys.argv],
        "params": params,
        "env": json.loads((out_dir / "env.json").read_text()),
        "machine_before": before,
        "machine_after": snapshot(),
        "duration_s": time.time() - started,
        "peak_rss_mib": {v: max((w["peak_rss_mib"] for w in workers if w["variant"] == v), default=None)
                         for v in VARIANTS},
        "ops": {w["variant"]: w["ops"] for w in workers if "ops" in w},
        "token_check": {s: sum(c["status"] == s for c in checks) for s in ("exact", "near_tie", "FAIL")},
        "max_logit_diff": max((c["max_logit_diff"] for c in checks if c.get("max_logit_diff") is not None),
                              default=None),
        "gather_over_20_percent": [[r["context"], r["block_size"], r["layout"], r["share_gather"]] for r in over],
        "cheapest_candidate": GATHER_CANDIDATE if over else None,
        "failures": failures,
        "summary": summary,
    })
    print_summary(summary)
    if args.quick:
        print("\n[gather] --quick to smoke test, nie wynik")
    print(f"[gather] results: {out_dir}")
    if failures:
        print("[gather] FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
