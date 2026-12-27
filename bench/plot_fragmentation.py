#!/usr/bin/env python3
"""Plot the CSV written by csrc/benchmarks/fragmentation_bench.cpp (a simulation).

Lines are medians over seeds, bands are the 25th to 75th percentile.

Usage: python bench/plot_fragmentation.py [--csv PATH] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

# policy -> (label, color, marker). A policy keeps its color in every figure.
MAIN = {
    "paged_b16": ("paged, 16-token blocks", "#257de0", "o"),
    "contig_grow_ff": ("contiguous, grow by relocation", "#f47230", "s"),
    "contig_grow2x_ff": ("contiguous, grow by doubling", "#00b894", "^"),
    "contig_exact_ff_ORACLE": ("contiguous, exact length (oracle)", "#f2a600", "D"),
    "contig_max_ff": ("contiguous, reserve maximum", "#ee7fac", "v"),
}
BLOCKS = {
    "paged_b8": ("8 tokens", "#84b9f3", "o"),
    "paged_b16": ("16 tokens", "#338ced", "s"),
    "paged_b32": ("32 tokens", "#1b64be", "^"),
    "paged_b64": ("64 tokens", "#0e3d7e", "D"),
}
CONTIG = {name: style for name, style in MAIN.items() if name != "paged_b16"}


def percent(part: str, whole: str):
    return lambda r: 100.0 * float(r[part]) / float(r[whole]) if float(r[whole]) else 0.0


def external(row: dict) -> float | None:
    """Undefined (empty in the CSV) when the pool was full in every sample."""
    return 100.0 * float(row["mean_external_frag"]) if row["mean_external_frag"] else None


SERVED = ("Output tokens served\n(% of requested)", percent("output_tokens_served", "output_tokens_arrived"))
UTIL = ("Live tokens\n(% of pool)", lambda r: 100.0 * float(r["mean_utilization"]))
INTERNAL = ("Internal waste\n(% of pool)", lambda r: 100.0 * float(r["mean_internal_waste"]))
EXTERNAL = ("External fragmentation\n(1 - largest/total free, %)", external)
CONCURRENT = ("Concurrent\nsequences", lambda r: float(r["mean_concurrent"]))
REFUSED = ("Refused requests\n(% of arrivals)", percent("refused", "arrived"))
WASTED = ("Work lost to preemption\n(% of processed tokens)", percent("tokens_wasted", "tokens_processed"))
COPIED = ("Bytes copied by\nrelocation (GiB)", lambda r: float(r["bytes_copied"]) / 2**30)

# file name, title, preemption mode, policies, one row of panels per metric
FIGURES = [
    ("served_restart.png", "Tokens served, preempted requests start over", "restart", MAIN, [SERVED, CONCURRENT]),
    ("served_recompute.png", "Tokens served, preempted requests keep their output", "recompute", MAIN,
     [SERVED, CONCURRENT]),
    ("memory.png", "Where the pool goes", "restart", MAIN, [UTIL, INTERNAL]),
    ("external_fragmentation.png", "External fragmentation, contiguous only (paged is 0 by construction)", "restart",
     CONTIG, [EXTERNAL]),
    ("costs.png", "Failures and side costs", "restart", MAIN, [REFUSED, WASTED, COPIED]),
    ("block_size.png", "Paged: effect of block size", "restart", BLOCKS, [SERVED, INTERNAL]),
]


def load_rows(path: Path) -> dict:
    """Group rows as {(mode, distribution, policy): {load: [row, ...]}}."""
    groups: dict = defaultdict(lambda: defaultdict(list))
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["preempt_mode"], row["distribution"], row["policy"]][float(row["load"])].append(row)
    if not groups:
        raise ValueError("no data rows")
    return groups


def quartiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    low, mid, high = statistics.quantiles(values, n=4, method="inclusive")
    return low, mid, high


def draw(plt, groups: dict, distributions: list[str], seeds: int, figure: tuple, out_dir: Path) -> Path:
    filename, title, mode, policies, metrics = figure
    fig, axes = plt.subplots(len(metrics), len(distributions), sharex=True, sharey="row", squeeze=False,
                             figsize=(3.2 * len(distributions), 2.5 * len(metrics) + 1.5))
    for i, (ylabel, metric) in enumerate(metrics):
        for j, distribution in enumerate(distributions):
            ax = axes[i][j]
            for policy, (label, color, marker) in policies.items():
                by_load = groups[mode, distribution, policy]
                values = {x: [v for v in map(metric, by_load[x]) if v is not None] for x in sorted(by_load)}
                loads = [x for x in values if values[x]]
                stats = [quartiles(values[x]) for x in loads]
                ax.fill_between(loads, [s[0] for s in stats], [s[2] for s in stats], color=color, alpha=0.18,
                                linewidth=0)
                ax.plot(loads, [s[1] for s in stats], color=color, marker=marker, markersize=6, linewidth=2,
                        markeredgecolor="white", label=label)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if i == 0:
                ax.set_title(distribution, fontsize=10, color=INK)
            if i == len(metrics) - 1:
                ax.set_xlabel("Offered load (1.0 = pool size)", fontsize=8, color=MUTED)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle(f"{title}\nSimulation, {seeds} seeds: median and 25th-75th percentile", fontsize=11, color=INK)
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.6 / fig.get_figheight(), 1, 1))
    path = out_dir / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=Path("fragmentation_results.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("fragmentation_plots"))
    args = parser.parse_args()

    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed; no plots written. The CSV and the benchmark's text summary are complete.")
        return 0
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        groups = load_rows(args.csv)
    except (OSError, KeyError, ValueError) as error:
        print(f"cannot read {args.csv} as fragmentation_bench output: {error!r}", file=sys.stderr)
        return 1
    distributions = list(dict.fromkeys(key[1] for key in groups))
    seeds = len({r["seed"] for by_load in groups.values() for rows in by_load.values() for r in rows})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for figure in FIGURES:
        print(draw(plt, groups, distributions, seeds, figure, args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
