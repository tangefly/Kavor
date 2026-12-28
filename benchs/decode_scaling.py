"""Decode Scaling benchmark: 并发扩展曲线(per-GPU 吞吐 vs 单用户速度)。

扫描并发数 N,每个 N 全量提交 N 条等长随机请求(ignore_eos=True),prefill 优先
调度使 decode 批近似恒定,得到 steady state 下的两个指标:

  - x 轴 per-user decode tok/s: 各请求 (completion-1)/(finish-first_token) 的
    median,窗口含 prefill 对 decode 的干扰,反映真实体验(= 1/TPOT);
  - y 轴 decode tok/s per GPU: Σ(decode step tokens) / Σ(decode step 时长) / TP,
    只统计 is_prefill=False 的 step,剥离 prefill。

每个点独立跑 --repeats 次取均值(误差棒为 std)。结果落 JSON(含完整
request/step 级数据,可事后派生 goodput 等指标),并自动画 PNG 图。

用法:
  python benchs/decode_scaling.py --model /path/to/model --tp 2
  python benchs/decode_scaling.py --config benchs/configs/decode_scaling.example.yaml
  python benchs/decode_scaling.py -c base.yaml --label mtp1 --repeats 1  # CLI 覆盖配置
  python benchs/decode_scaling.py --plot-only results/a.json results/b.json  # 重画/叠加

产物按 run 归档:benchs/results/decode_scaling_{时间戳}_{label}_{模型}/ 下放
result.json + 综合图(decode_scaling_combined.png)。
"""

import argparse
import json
import random
import statistics
from datetime import datetime
from pathlib import Path

from kavor import LLM, SamplingParams

try:
    from config_utils import add_config_argument, parse_args_with_config
    from plot_utils import plot_scaling
except ImportError:  # imported as part of the benchs namespace package
    from benchs.config_utils import add_config_argument, parse_args_with_config
    from benchs.plot_utils import plot_scaling

DEFAULT_CONCURRENCY = "1,2,4,8,16,32,64,128,256"
DEFAULT_INPUT_LEN = 128 * 1024


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="模型路径(跑 sweep 时必填)")
    parser.add_argument("--label", default="kavor", help="结果标签,进 JSON 与图例")
    parser.add_argument("--tp", type=int, default=1,
                        help="tensor_parallel_size,同时是 per-GPU 归一化分母")
    parser.add_argument("--input-len", type=int, default=DEFAULT_INPUT_LEN,
                        help=f"输入 token 数,默认 {DEFAULT_INPUT_LEN}(128K)")
    parser.add_argument("--output-len", type=int, default=512)
    parser.add_argument("--concurrency", default=DEFAULT_CONCURRENCY,
                        help=f"逗号分隔的并发数列表,默认 {DEFAULT_CONCURRENCY}")
    parser.add_argument("--repeats", type=int, default=3, help="每个并发点重复次数")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="默认自动取 --input-len + --output-len")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="prefill chunk 预算,省略使用 Config 默认值")
    parser.add_argument("--decode-steps-per-prefill", type=int, default=None,
                        help="prefill/decode 公平调度步数比,省略使用 Config 默认值")
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--speculative-config", type=json.loads, default=None,
                        help='推测解码配置 JSON,例如 \'{"method":"mtp","num_speculative_tokens":2}\'')
    parser.add_argument("--expert-offload", action="store_true")
    parser.add_argument("--cpu-offload-gb", type=float, default=None)
    parser.add_argument("--expert-cache-gb", type=float, default=None)
    parser.add_argument("--max-gpu-experts", type=int, default=None)
    parser.add_argument("--expert-cache-policy", type=str, default="auto",
                        choices=("auto", "lru", "adaptive", "static"))
    parser.add_argument("--expert-offload-mode", type=str, default="swap",
                        choices=("swap", "cpu", "hybrid", "direct"))
    parser.add_argument("--expert-profile", type=str, nargs="?", const="", default=None,
                        help="热专家 profile 路径;省略 PATH 时读默认位置")
    parser.add_argument("--cpu-moe-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    parser.add_argument("--no-plot", action="store_true", help="只出 JSON,不画图")
    parser.add_argument("--annotate", action="store_true", help="图上标注并发数 N")
    parser.add_argument("--x-stat", choices=["median", "mean"], default="median",
                        help="x 轴 per-user 速度的聚合方式")
    parser.add_argument("--plot-only", nargs="+", metavar="JSON",
                        help="不跑 bench,从已有结果 JSON 重画/叠加")
    parser.add_argument("--output",
                        help="图表输出目录(默认:run 目录 / 单 JSON 同目录 / 多文件 merged 目录)")
    add_config_argument(parser)
    args = parse_args_with_config(parser, argv)
    if args.max_model_len is None:
        args.max_model_len = args.input_len + args.output_len
    return args


def _percentile(values: list[float], q: float) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(q) - 1]


def _goodput(request_stats: list[dict]) -> float | None:
    """Σ(completion−1) / (max finish − min first_token)。

    分子分母全部来自请求级时间戳,与 engine 内部计时语义无关,
    与 vllm_decode_scaling.py 的 _goodput 严格同口径(交叉验证用)。
    """
    n = sum(r["num_completion_tokens"] - 1 for r in request_stats)
    first = [r["first_token_time"] for r in request_stats
             if r.get("first_token_time") is not None]
    last = [r["finish_time"] for r in request_stats
            if r.get("finish_time") is not None]
    if n <= 0 or not first or not last:
        return None
    window = max(last) - min(first)
    return n / window if window > 0 else None


def summarize_run(request_stats: list[dict], step_stats: list[dict], tp: int) -> dict:
    """聚合一次 generate 的引擎统计(llm.request_stats / llm.step_stats)。"""
    decode_steps = [s for s in step_stats if not s["prefill"]]
    prefill_steps = [s for s in step_stats if s["prefill"]]
    decode_tokens = sum(s["tokens"] for s in decode_steps)
    decode_time = sum(s["step_time"] for s in decode_steps)
    prefill_tokens = sum(s["tokens"] for s in prefill_steps)
    prefill_time = sum(s["step_time"] for s in prefill_steps)
    goodput = _goodput(request_stats)

    per_user = []
    tpots_ms = []
    ttfts_s = []
    for r in request_stats:
        n = r["num_completion_tokens"] - 1  # 首个 token 出自 prefill
        t = r["finish_time"] - r["first_token_time"]
        if n > 0 and t > 0:
            per_user.append(n / t)
            tpots_ms.append(1000.0 * t / n)
        if r["first_token_time"] is not None:
            ttfts_s.append(r["first_token_time"] - r["arrival_time"])

    summary = {
        "num_requests": len(request_stats),
        "decode_tokens": decode_tokens,
        "decode_time": decode_time,
        "decode_throughput": decode_tokens / decode_time if decode_time else 0.0,
        "decode_throughput_per_gpu": decode_tokens / decode_time / tp if decode_time else 0.0,
        "per_user_tokens_per_s": {
            "median": statistics.median(per_user),
            "mean": statistics.mean(per_user),
            "p10": _percentile(per_user, 10),
            "p90": _percentile(per_user, 90),
        } if per_user else None,
        "tpot_ms_median": statistics.median(tpots_ms) if tpots_ms else None,
        "ttft_s_median": statistics.median(ttfts_s) if ttfts_s else None,
        # 请求级墙钟吞吐(含 prefill 干扰),交叉验证 decode_throughput;
        # 同步引擎下 step_time 即墙钟,两者应基本一致
        "goodput": goodput,
        "goodput_per_gpu": goodput / tp if goodput else None,
        "prefill_tokens": prefill_tokens,
        "prefill_time": prefill_time,
        "prefill_throughput": prefill_tokens / prefill_time if prefill_time else 0.0,
        # 一致性校验:decode step 产出的 token 总数应等于各请求 completion-1 之和
        "consistent": decode_tokens == sum(
            r["num_completion_tokens"] - 1 for r in request_stats),
    }
    return summary


def run_sweep(args) -> Path:
    import torch

    llm_kwargs = dict(
        tensor_parallel_size=args.tp,
        enforce_eager=args.enforce_eager,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        language_model_only=args.language_model_only,
        expert_offload=args.expert_offload,
        cpu_offload_gb=args.cpu_offload_gb,
        expert_cache_gb=args.expert_cache_gb,
        max_gpu_experts=args.max_gpu_experts,
        expert_cache_policy=args.expert_cache_policy,
        expert_offload_mode=args.expert_offload_mode,
        expert_profile=args.expert_profile,
        cpu_moe_threads=args.cpu_moe_threads,
        profile=True,
    )
    if args.max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.decode_steps_per_prefill is not None:
        llm_kwargs["decode_steps_per_prefill"] = args.decode_steps_per_prefill
    if args.speculative_config is not None:
        llm_kwargs["speculative_config"] = args.speculative_config
    llm = LLM(args.model, **llm_kwargs)

    # 初始化后读回生效配置。注意:引擎对 max_num_seqs 的收敛按"每序列至少
    # 1 个 KV 块 + num_state_groups 个状态块"算,对本负载过乐观——等长请求
    # 每条实际要 ceil((input+output)/block_size) 个 KV 块,超出会触发抢占
    # 重算(decode 分批 + prefill 混入),先算出负载感知的真实容量再截断。
    block = llm.config.kvcache_block_size
    kv_blocks_per_seq = -(-(args.input_len + args.output_len) // block)
    blocks_per_seq = kv_blocks_per_seq + llm.config.num_linear_state_groups
    kv_capacity = llm.config.num_kvcache_blocks // blocks_per_seq
    effective_cap = min(llm.config.max_num_seqs, kv_capacity)
    print(f"[info] sweep 上限: max_num_seqs={llm.config.max_num_seqs},"
          f" KV 容量={kv_capacity}({llm.config.num_kvcache_blocks} 块,"
          f"每条序列 {blocks_per_seq} 块),取 {effective_cap}")
    concurrencies = sorted({int(n) for n in args.concurrency.split(",")})
    dropped = [n for n in concurrencies if n > effective_cap]
    if dropped:
        print(f"[warn] 并发 {dropped} 超出上述上限,已从 sweep 中剔除"
              "(超出后 decode 会被时间片轮转/抢占,不再是单批稳态)")
        concurrencies = [n for n in concurrencies if n <= effective_cap]
    if not concurrencies:
        raise SystemExit("没有可跑的并发点")

    # warmup: 图捕获在 init 已做,这里再热一遍采样与 decode 路径(统计自清,不污染)
    llm.generate(["Warmup."] * 8,
                 SamplingParams(temperature=args.temperature, ignore_eos=True, max_tokens=16),
                 use_tqdm=False)

    runs = []
    for n in concurrencies:
        for rep in range(args.repeats):
            # 每 (N, repeat) 独立种子生成全新 prompt,避免跨 run prefix cache 命中
            rng = random.Random(f"{args.seed}-{n}-{rep}")
            prompts = [[rng.randint(0, 10000) for _ in range(args.input_len)]
                       for _ in range(n)]
            sampling_params = SamplingParams(
                temperature=args.temperature, ignore_eos=True, max_tokens=args.output_len)
            outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
            assert len(outputs) == n
            assert all(len(o["token_ids"]) == args.output_len for o in outputs)

            summary = summarize_run(llm.request_stats, llm.step_stats, args.tp)
            runs.append({
                "concurrency": n,
                "repeat": rep,
                "summary": summary,
                # 必须存快照:llm.request_stats / step_stats 是同一个 list,
                # 下一次 generate 会被 clear() 原地复用,存引用会让所有 run
                # 的归档数据都变成最后一个 run 的
                "request_stats": list(llm.request_stats),
                "step_stats": list(llm.step_stats),
            })
            per_user = summary["per_user_tokens_per_s"]
            print(f"N={n:>4} rep={rep}: "
                  f"per-user {per_user['median']:7.1f} tok/s (median, "
                  f"TPOT {summary['tpot_ms_median']:.1f} ms), "
                  f"per-GPU {summary['decode_throughput_per_gpu']:8.1f} tok/s, "
                  f"goodput {summary['goodput_per_gpu']:8.1f} tok/s/GPU, "
                  f"prefill {summary['prefill_throughput']:.0f} tok/s")
            if not summary["consistent"]:
                print(f"[warn] N={n} rep={rep}: decode step tokens 与请求侧计数不一致")

    gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    result = {
        "benchmark": "decode_scaling",
        "label": args.label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_file": args.config,
        "model": args.model,
        "model_name": Path(args.model).name,
        "tensor_parallel_size": args.tp,
        "gpus": gpu_names,
        "torch": torch.__version__,
        "config": {
            "max_num_seqs_requested": args.max_num_seqs,
            "max_num_seqs_effective": llm.config.max_num_seqs,
            "kv_capacity_for_workload": kv_capacity,
            "sweep_cap": effective_cap,
            "max_num_batched_tokens": llm.config.max_num_batched_tokens,
            "max_model_len": llm.config.max_model_len,
            "kvcache_block_size": llm.config.kvcache_block_size,
            "num_kvcache_blocks": llm.config.num_kvcache_blocks,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enforce_eager": args.enforce_eager,
            "language_model_only": llm.config.language_model_only,
            "decode_steps_per_prefill": llm.config.decode_steps_per_prefill,
            "speculative_method": llm.config.speculative_method,
            "speculative_num_tokens": llm.config.speculative_num_tokens,
            "expert_offload": llm.config.expert_offload,
            "cpu_offload_gb": llm.config.cpu_offload_gb,
            "expert_offload_mode": llm.config.expert_offload_mode,
            "expert_cache_policy": llm.config.expert_cache_policy,
            "expert_profile": llm.config.expert_profile,
        },
        "workload": {
            "input_len": args.input_len,
            "output_len": args.output_len,
            "temperature": args.temperature,
            "seed": args.seed,
            "repeats": args.repeats,
            "concurrency": concurrencies,
        },
        "runs": runs,
    }

    llm.exit()

    out_dir = Path(args.out_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / f"decode_scaling_{ts}_{args.label}_{result['model_name']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "result.json"
    json_path.write_text(json.dumps(result, indent=2))
    print(f"\nSaved results: {json_path}")
    return run_dir


def main():
    args = parse_args()
    if args.plot_only:
        if args.output:
            out_dir = Path(args.output)
        elif len(args.plot_only) == 1:
            out_dir = Path(args.plot_only[0]).parent
        else:
            out_dir = Path(args.out_dir) / (f"decode_scaling_merged_"
                                            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_scaling(args.plot_only, out_dir, x_stat=args.x_stat, annotate=args.annotate)
        return
    if not args.model:
        raise SystemExit("跑 sweep 需要 --model(或用 --plot-only 重画已有结果)")

    run_dir = run_sweep(args)
    if not args.no_plot:
        out_dir = Path(args.output) if args.output else run_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_scaling([str(run_dir / "result.json")], out_dir,
                     x_stat=args.x_stat, annotate=args.annotate)


if __name__ == "__main__":
    main()
