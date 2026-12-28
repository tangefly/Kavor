"""Shared plotting helpers for decode-scaling benchmarks.

Reads one or more result.json files (same schema for Kavor and vLLM scripts),
merges runs that share the same benchmark identity, and renders one combined
4-panel figure:

  (a) throughput scaling vs concurrency (decode + goodput per GPU)
  (b) throughput-latency tradeoff (per-user decode vs per-GPU decode)
  (c) per-user decode throughput (median with p10-p90 band) and TPOT
  (d) TTFT and aggregate prefill throughput

也可以直接当绘图脚本用:
  python benchs/plot_utils.py results/a.json results/b.json
  python benchs/plot_utils.py results/a.json --output results/a/
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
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


def _short_series_labels(series: list[dict]) -> list[str]:
    """用 label 的公共前缀之外的部分作图例名，如 baseline / moe_offload。"""
    raw = [str(s["data"].get("label") or "run") for s in series]
    if len(raw) <= 1:
        return raw
    tokens = [label.split("_") for label in raw]
    common = 0
    while (all(len(t) > common for t in tokens)
           and len({t[common] for t in tokens}) == 1):
        common += 1
    if common == 0:
        return raw
    shortened = ["_".join(t[common:]) or "baseline" for t in tokens]
    if len(set(shortened)) != len(shortened):
        return raw
    return shortened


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
            "label": str(data.get("label") or "run"),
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
    labels = _short_series_labels(series)
    # 模型或 TP 不同时，图例补一个简短消歧后缀；相同时由总标题统一标注。
    models = {
        s["data"].get("model_name")
        or Path(str(s["data"].get("model", ""))).name
        for s in series
    }
    tps = {int(s["data"].get("tensor_parallel_size", 1)) for s in series}
    if len(series) > 1 and (len(models) > 1 or len(tps) > 1):
        for item, label in zip(series, labels):
            model = (
                item["data"].get("model_name")
                or Path(str(item["data"].get("model", ""))).name
            )
            tp = int(item["data"].get("tensor_parallel_size", 1))
            item["label"] = f"{label} · {model} TP{tp}"
    else:
        for item, label in zip(series, labels):
            item["label"] = label
    return series


def _title_lines(series: list[dict]) -> tuple[str, str]:
    models = {
        s["data"].get("model_name")
        or Path(str(s["data"].get("model", ""))).name
        for s in series
    }
    tps = {int(s["data"].get("tensor_parallel_size", 1)) for s in series}
    workloads = {
        (
            int(s["data"].get("workload", {}).get("input_len", 0)),
            int(s["data"].get("workload", {}).get("output_len", 0)),
        )
        for s in series
    }
    parts = []
    if len(models) == 1:
        parts.append(next(iter(models)))
    if len(tps) == 1:
        parts.append(f"TP{next(iter(tps))}")
    if len(workloads) == 1:
        in_len, out_len = next(iter(workloads))
        parts.append(f"in {in_len:,} / out {out_len:,}")
    title = "Decode Scaling — " + (" · ".join(parts) if parts else "comparison")

    configs = [s["data"].get("config", {}) for s in series]
    wls = [s["data"].get("workload", {}) for s in series]

    def shared(getter):
        values = [getter(cfg, wl) for cfg, wl in zip(configs, wls)]
        return values[0] if all(v == values[0] for v in values) else None

    details = []
    max_model_len = shared(lambda cfg, wl: cfg.get("max_model_len"))
    if max_model_len is not None:
        details.append(f"max_len={int(max_model_len):,}")
    batched = shared(lambda cfg, wl: cfg.get("max_num_batched_tokens"))
    if batched is not None:
        details.append(f"batched={int(batched):,}")
    spec_method = shared(lambda cfg, wl: cfg.get("speculative_method", "none"))
    if spec_method and spec_method != "none":
        spec_tokens = shared(lambda cfg, wl: cfg.get("speculative_num_tokens", 0))
        details.append(
            f"spec={spec_method}×{spec_tokens}" if spec_tokens is not None
            else f"spec={spec_method}")
    offload = shared(lambda cfg, wl: bool(cfg.get("expert_offload")))
    if offload:
        mode = shared(lambda cfg, wl: cfg.get("expert_offload_mode", "swap"))
        if mode is not None:
            details.append(f"expert_offload={mode}")
    text_only = shared(lambda cfg, wl: bool(cfg.get("language_model_only")))
    if text_only:
        details.append("text-only")
    temperature = shared(lambda cfg, wl: wl.get("temperature"))
    if temperature is not None:
        details.append(f"temp={temperature:g}")
    repeats = shared(lambda cfg, wl: wl.get("repeats"))
    if repeats:
        details.append(f"repeats={repeats}")
    return title, " · ".join(details)


def plot_scaling(json_paths: list[str], out_dir: Path,
                 x_stat: str = "median", annotate: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    series = _load_series(json_paths, x_stat)
    if not series:
        raise ValueError("no benchmark results to plot")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    })
    colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]
    markers = ["o", "s", "^", "D", "v", "P"]
    style_color = "0.4"

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.8), dpi=160)
    ax_tp, ax_tradeoff, ax_user, ax_prefill = axes.flat
    # twinx 只创建一次，避免每个 series 叠一层右轴。
    ax_user_r = ax_user.twinx()
    ax_prefill_r = ax_prefill.twinx()

    for idx, s in enumerate(series):
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]
        ns = s["ns"]
        ann = annotate or len(series) == 1

        # (a) throughput scaling
        ax_tp.errorbar(
            ns, s["decode_gpu"], yerr=s["decode_gpu_err"],
            color=color, marker=marker, linewidth=1.8, markersize=5,
            capsize=3,
        )
        if any(v > 0 for v in s["goodput_gpu"]):
            ax_tp.errorbar(
                ns, s["goodput_gpu"], yerr=s["goodput_gpu_err"],
                color=color, marker=marker, linewidth=1.5, markersize=4,
                linestyle="--", alpha=0.75, capsize=3,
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
            capsize=3,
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
        ax_user_r.plot(
            ns, s["tpot"], color=color, marker=marker, markersize=4,
            linewidth=1.3, linestyle=":", alpha=0.8,
        )

        # (d) TTFT and aggregate prefill throughput
        ax_prefill.plot(
            ns, s["ttft"], color=color, marker=marker,
            linewidth=1.8, markersize=5,
        )
        if ann:
            for x, y in zip(ns, s["ttft"]):
                ax_prefill.annotate(
                    f"{y:.1f}s", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=color,
                )
        ax_prefill_r.plot(
            ns, s["prefill"], color=color, marker=marker, markersize=4,
            linewidth=1.3, linestyle="--", alpha=0.8,
        )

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

    def _style_legend(ax, styles, labels):
        handles = [
            Line2D([0], [0], color=style_color, linewidth=lw, linestyle=ls)
            for ls, lw in styles
        ]
        ax.legend(handles, labels, frameon=True, facecolor="white",
                  edgecolor="none", framealpha=0.85, loc="best",
                  fontsize=8.5, handlelength=1.8, borderpad=0.3)

    ax_tp.set_title("(a) Throughput scaling")
    ax_tp.set_ylabel("Throughput per GPU (tok/s)")
    ax_tp.set_ylim(0, _upper("decode_gpu") * 1.12)
    _style_legend(ax_tp, [("-", 1.8), ("--", 1.5)],
                  ["Decode throughput / GPU", "Goodput / GPU"])

    ax_tradeoff.set_title("(b) Throughput–latency tradeoff")
    ax_tradeoff.set_xlabel("Per-user decode throughput (tok/s)")
    ax_tradeoff.set_ylabel("Decode throughput per GPU (tok/s)")
    ax_tradeoff.set_xlim(0, _upper("per_user") * 1.15)
    ax_tradeoff.set_ylim(0, _upper("decode_gpu") * 1.15)
    ax_tradeoff.grid(alpha=0.25)
    ax_tradeoff.set_axisbelow(True)

    ax_user.set_title("(c) Per-user decode and TPOT")
    ax_user.set_ylabel("Per-user decode throughput (tok/s)")
    ax_user.set_ylim(0, _upper("per_user_p90") * 1.12)
    ax_user_r.set_ylim(0, _upper("tpot") * 1.12)
    ax_user_r.set_ylabel("TPOT (ms)")

    ax_prefill.set_title("(d) Prefill throughput and TTFT")
    ax_prefill.set_ylabel("TTFT (s)")
    ax_prefill.set_ylim(0, _upper("ttft") * 1.12)
    ax_prefill_r.set_ylim(0, _upper("prefill") * 1.12)
    ax_prefill_r.set_ylabel("Prefill throughput (tok/s)")

    for ax_r in (ax_user_r, ax_prefill_r):
        ax_r.tick_params(axis="y", labelsize=9, colors="0.35")
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color("0.55")
        ax_r.yaxis.label.set_color("0.35")

    _style_legend(ax_user, [("-", 1.8), (":", 1.3)],
                  ["Per-user decode tok/s (L)", "TPOT ms (R)"])
    _style_legend(ax_prefill, [("-", 1.8), ("--", 1.3)],
                  ["TTFT s (L)", "Prefill tok/s (R)"])

    if len(series) > 1:
        handles = [
            Line2D([0], [0], color=colors[i % len(colors)],
                   marker=markers[i % len(markers)], linewidth=1.8, markersize=5)
            for i in range(len(series))
        ]
        fig.legend(handles, [s["label"] for s in series],
                   loc="upper center", bbox_to_anchor=(0.5, 0.925),
                   ncol=min(len(series), 4), frameon=False, fontsize=9.5,
                   handlelength=2.0, columnspacing=2.0)

    title, subtitle = _title_lines(series)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.985)
    if subtitle:
        fig.text(0.5, 0.957, subtitle, ha="center", va="top", fontsize=9,
                 color="0.35")
    fig.tight_layout(rect=(0, 0, 1, 0.895 if len(series) > 1 else 0.925))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "decode_scaling_combined.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="读取 decode_scaling 的 result.json 并画综合对比图")
    parser.add_argument("json", nargs="+", metavar="JSON",
                        help="一个或多个 result.json 路径")
    parser.add_argument("--output", "-o", metavar="DIR",
                        help="图表输出目录(默认: 单文件写其同目录，多文件写到 "
                             "benchs/results/decode_scaling_merged_<时间戳>/)")
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "results"),
                        help="多文件默认输出的 results 根目录")
    parser.add_argument("--x-stat", choices=["median", "mean"], default="median",
                        help="x 轴 per-user 速度的聚合方式")
    parser.add_argument("--annotate", action="store_true", help="图上标注并发数 N")
    args = parser.parse_args(argv)

    if args.output:
        out_dir = Path(args.output)
    elif len(args.json) == 1:
        out_dir = Path(args.json[0]).parent
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.out_dir) / f"decode_scaling_merged_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_scaling(args.json, out_dir, x_stat=args.x_stat, annotate=args.annotate)


if __name__ == "__main__":
    main()
