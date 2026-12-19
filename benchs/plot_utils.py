"""Shared plotting helpers for decode-scaling benchmarks.

Reads one or more result.json files (same schema for Kavor and vLLM scripts),
merges runs that share the same benchmark identity, and renders one combined
4-panel figure:

  (a) throughput scaling vs concurrency (decode + goodput per GPU)
  (b) throughput-latency tradeoff (per-user decode vs per-GPU decode)
  (c) per-user decode throughput (median with p10-p90 band) and TPOT
  (d) TTFT and aggregate prefill throughput
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else 0.0


def _std(values):
    values = [v for v in values if v is not None]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _fmt(v: float) -> str:
    if abs(v) >= 10000:
        return f"{v / 1000:.1f}k"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.1f}"


def _load_series(json_paths: list[str], x_stat: str) -> list[dict]:
    grouped: dict[tuple, dict] = {}
    for path in json_paths:
        data = json.loads(Path(path).read_text())
        wl = data.get("workload", {})
        key = (
            data.get("label"),
            data.get("model_name") or Path(str(data.get("model", ""))).name,
            int(data.get("tensor_parallel_size", 1)),
            int(wl.get("input_len", 0)),
            int(wl.get("output_len", 0)),
        )
        entry = grouped.get(key)
        if entry is None:
            entry = {"data": data, "runs": []}
            grouped[key] = entry
        entry["runs"].extend(data.get("runs", []))

    series = []
    for key, entry in grouped.items():
        data = entry["data"]
        runs = entry["runs"]
        by_n: dict[int, list[dict]] = {}
        for run in runs:
            by_n.setdefault(int(run["concurrency"]), []).append(run["summary"])

        ns = sorted(by_n)
        item = {
            "data": data,
            "key": key,
            "label": (
                f"{data.get('label', 'kavor')} "
                f"({data.get('model_name') or Path(str(data.get('model', ''))).name}, "
                f"TP{data.get('tensor_parallel_size', 1)})"
            ),
            "ns": ns,
        }

        def per_n(name, getter):
            means, errs = [], []
            for n in ns:
                vals = [getter(s) for s in by_n[n]]
                means.append(_mean(vals))
                errs.append(_std(vals))
            item[name] = means
            item[name + "_err"] = errs

        per_n("per_user", lambda s: s["per_user_tokens_per_s"][x_stat])
        per_n("per_user_p10", lambda s: s["per_user_tokens_per_s"].get("p10"))
        per_n("per_user_p90", lambda s: s["per_user_tokens_per_s"].get("p90"))
        per_n("decode_gpu", lambda s: s.get("decode_throughput_per_gpu"))
        per_n("goodput_gpu", lambda s: s.get("goodput_per_gpu"))
        per_n("tpot", lambda s: s.get("tpot_ms_median"))
        per_n("ttft", lambda s: s.get("ttft_s_median"))
        per_n("prefill", lambda s: s.get("prefill_throughput"))
        series.append(item)
    return series


def _title_lines(series: list[dict]) -> tuple[str, str]:
    first = series[0]["data"]
    wl = first.get("workload", {})
    model_name = first.get("model_name") or Path(str(first.get("model", ""))).name
    if len(series) == 1:
        title = (
            f"Decode Scaling — {model_name} · TP{first.get('tensor_parallel_size', 1)} "
            f"· in {int(wl.get('input_len', 0)):,} / out {int(wl.get('output_len', 0)):,}"
        )
    else:
        title = "Decode Scaling — comparison"

    cfg = first.get("config", {})
    details = []
    if cfg.get("max_model_len") is not None:
        details.append(f"max_len={cfg['max_model_len']}")
    if cfg.get("max_num_batched_tokens") is not None:
        details.append(f"batched_tokens={cfg['max_num_batched_tokens']}")
    spec = cfg.get("speculative_method", "none")
    if spec and spec != "none":
        details.append(f"spec={spec}×{cfg.get('speculative_num_tokens', 0)}")
    if cfg.get("expert_offload"):
        mode = cfg.get("expert_offload_mode", "swap")
        details.append(f"expert_offload={mode}")
    if cfg.get("language_model_only"):
        details.append("text-only")
    details.append(f"temp={wl.get('temperature')}")
    repeats = wl.get("repeats")
    if repeats:
        details.append(f"repeats={repeats}")
    return title, " · ".join(details)


def plot_scaling(json_paths: list[str], out_dir: Path,
                 x_stat: str = "median", annotate: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    series = _load_series(json_paths, x_stat)
    if not series:
        raise ValueError("no benchmark results to plot")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    })
    colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=160)
    ax_tp, ax_tradeoff, ax_user, ax_prefill = axes.flat

    for idx, s in enumerate(series):
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        ns = s["ns"]
        label = s["label"]
        ann = annotate or len(series) == 1

        # (a) throughput scaling
        ax_tp.errorbar(
            ns, s["decode_gpu"], yerr=s["decode_gpu_err"],
            color=color, marker=marker, linewidth=1.8, markersize=5,
            capsize=3, label=f"{label} — decode" if len(series) > 1 else "Decode throughput / GPU",
        )
        if any(v > 0 for v in s["goodput_gpu"]):
            ax_tp.errorbar(
                ns, s["goodput_gpu"], yerr=s["goodput_gpu_err"],
                color=color, marker=marker, linewidth=1.5, markersize=4,
                linestyle="--", alpha=0.75, capsize=3,
                label=f"{label} — goodput" if len(series) > 1 else "Goodput / GPU",
            )
        if ann:
            for x, y in zip(ns, s["decode_gpu"]):
                ax_tp.annotate(
                    _fmt(y), (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=color,
                )

        # (b) throughput-latency tradeoff
        ax_tradeoff.errorbar(
            s["per_user"], s["decode_gpu"],
            xerr=s["per_user_err"], yerr=s["decode_gpu_err"],
            color=color, marker=marker, linewidth=1.8, markersize=5,
            capsize=3, label=label,
        )
        if ann:
            for x, y, n in zip(s["per_user"], s["decode_gpu"], ns):
                ax_tradeoff.annotate(
                    f"N={n}", (x, y), textcoords="offset points",
                    xytext=(6, 5), fontsize=8, color=color,
                )

        # (c) per-user decode (median + p10-p90 band) and TPOT
        ax_user.plot(
            ns, s["per_user"], color=color, marker=marker,
            linewidth=1.8, markersize=5,
            label=(f"{label} — per-user tok/s" if len(series) > 1
                   else "Per-user decode tok/s"),
        )
        if any(v > 0 for v in s["per_user_p10"]) and any(
                v > 0 for v in s["per_user_p90"]):
            ax_user.fill_between(
                ns, s["per_user_p10"], s["per_user_p90"],
                color=color, alpha=0.12,
            )
        if ann:
            for x, y in zip(ns, s["per_user"]):
                ax_user.annotate(
                    _fmt(y), (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=color,
                )
        ax_user_r = ax_user.twinx()
        ax_user_r.plot(
            ns, s["tpot"], color=color, marker=marker, markersize=4,
            linewidth=1.3, linestyle=":", alpha=0.8,
            label=f"{label} — TPOT (ms)" if len(series) > 1 else "TPOT (ms)",
        )
        ax_user_r.set_ylabel("TPOT (ms)")
        ax_user_r.tick_params(axis="y", labelsize=9)
        ax_user_r.spines["right"].set_visible(True)
        ax_user_r.spines["right"].set_color(color)

        # (d) TTFT and aggregate prefill throughput
        ax_prefill.plot(
            ns, s["ttft"], color=color, marker=marker,
            linewidth=1.8, markersize=5,
            label=f"{label} — TTFT" if len(series) > 1 else "TTFT (s)",
        )
        if ann:
            for x, y in zip(ns, s["ttft"]):
                ax_prefill.annotate(
                    f"{y:.1f}s", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=color,
                )
        ax_prefill_r = ax_prefill.twinx()
        ax_prefill_r.plot(
            ns, s["prefill"], color=color, marker=marker, markersize=4,
            linewidth=1.3, linestyle="--", alpha=0.8,
            label=f"{label} — prefill" if len(series) > 1 else "Prefill tok/s (aggregate)",
        )
        ax_prefill_r.set_ylabel("Prefill throughput (tok/s)")
        ax_prefill_r.tick_params(axis="y", labelsize=9)
        ax_prefill_r.spines["right"].set_visible(True)
        ax_prefill_r.spines["right"].set_color(color)

    for ax in (ax_tp, ax_user, ax_prefill):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Batch size (concurrency)")
        all_ns = sorted({n for s in series for n in s["ns"]})
        ax.set_xticks(all_ns)
        ax.set_xticklabels([str(n) for n in all_ns])
        ax.grid(alpha=0.25, which="both")
        ax.set_axisbelow(True)
    ax_tp.xaxis.set_major_formatter(FuncFormatter(lambda x, _: str(int(x))))

    def _upper(field):
        return max(
            [v + e for s in series for v, e in zip(s[field], s[field + "_err"])]
            or [1.0]
        )

    ax_tp.set_title("(a) Throughput scaling")
    ax_tp.set_ylabel("Throughput per GPU (tok/s)")
    ax_tp.set_ylim(0, _upper("decode_gpu") * 1.12)
    ax_tp.legend(frameon=False, loc="best")

    ax_tradeoff.set_title("(b) Throughput–latency tradeoff")
    ax_tradeoff.set_xlabel("Per-user decode throughput (tok/s)")
    ax_tradeoff.set_ylabel("Decode throughput per GPU (tok/s)")
    ax_tradeoff.set_xlim(0, _upper("per_user") * 1.15)
    ax_tradeoff.set_ylim(0, _upper("decode_gpu") * 1.15)
    ax_tradeoff.grid(alpha=0.25)
    ax_tradeoff.set_axisbelow(True)
    if len(series) > 1:
        ax_tradeoff.legend(frameon=False, loc="best")

    ax_user.set_title("(c) Per-user decode and TPOT")
    ax_user.set_ylabel("Per-user decode throughput (tok/s)")
    ax_user.set_ylim(0, _upper("per_user_p90") * 1.12)
    ax_user_r.set_ylim(0, _upper("tpot") * 1.12)
    h1, l1 = ax_user.get_legend_handles_labels()
    h2, l2 = ax_user_r.get_legend_handles_labels()
    ax_user.legend(h1 + h2, l1 + l2, frameon=False, loc="best")

    ax_prefill.set_title("(d) Prefill throughput and TTFT")
    ax_prefill.set_ylabel("TTFT (s)")
    ax_prefill.set_ylim(0, _upper("ttft") * 1.12)
    ax_prefill_r.set_ylim(0, _upper("prefill") * 1.12)
    h1, l1 = ax_prefill.get_legend_handles_labels()
    h2, l2 = ax_prefill_r.get_legend_handles_labels()
    ax_prefill.legend(h1 + h2, l1 + l2, frameon=False, loc="best")

    title, subtitle = _title_lines(series)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.5, 0.955, subtitle, ha="center", va="top", fontsize=9,
             color="0.35")
    fig.tight_layout(rect=(0, 0, 1, 0.935))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "decode_scaling_combined.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot: {out_path}")
