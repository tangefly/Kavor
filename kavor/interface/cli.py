import argparse
import json
import traceback


def _parse_pcie_frac(value: str):
    if value.lower() in ("auto", "", "none"):
        return None
    try:
        frac = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"pcie-frac must be 'auto' or 0..1, got {value!r}") from exc
    if not 0.0 <= frac <= 1.0:
        raise argparse.ArgumentTypeError("pcie-frac must be between 0 and 1")
    return frac


def add_server_args(parser: argparse.ArgumentParser):
    """serve 子命令的参数定义(vLLM 风格:模型路径为位置参数)。"""
    parser.add_argument("model", type=str, help="本地模型目录或 .gguf 文件(只接受本地路径)")
    parser.add_argument("--served-model-name", type=str, default=None)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=1)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=16384,
        help="单步调度的 token 预算;超过预算的 prompt 会自动分块 prefill")
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument(
        "--decode-steps-per-prefill", type=int, default=8,
        help="公平调度:同时有 prefill 等待与 decode 运行时,每 1 个 prefill chunk "
             "穿插执行多少个 decode step(0=关闭,恢复严格 prefill 优先)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--disable-cache", action="store_true",
        help="完全关闭缓存:不做跨请求的 prefix cache 复用(每个请求都从头 prefill),"
             "同时忽略 --enable-mm-cache")
    parser.add_argument(
        "--language-model-only", action="store_true",
        help="只运行语言模型:拒绝所有图片/视频输入,并跳过视觉塔模块与视觉权重的加载"
             "以节省显存(等价于 vLLM 的 --language-model-only)")
    parser.add_argument(
        "--enable-mm-cache", action="store_true",
        help="启用多模态 embedding 缓存:同一张图/同一段视频跨请求复用视觉塔输出")
    parser.add_argument(
        "--mm-cache-size-gb", type=float, default=1.0,
        help="mm embedding 缓存池大小(GiB),在 KV 池之前预留;0 表示不占显存")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--speculative-config", type=json.loads, default=None,
        help='推测解码配置(JSON),例如 \'{"method": "mtp", "num_speculative_tokens": 3}\'。'
             'method="mtp" 时使用 checkpoint 自带的 MTP 权重;'
             '省略 num_speculative_tokens 时使用模型默认深度')
    parser.add_argument(
        "--speculative-max-batch-size", type=int, default=1,
        help="活跃序列数超过该值时自动关闭 MTP,decode 走普通 CUDA Graph 路径;"
             "默认 1(只在单请求时用 MTP),0 表示始终开启 MTP")
    parser.add_argument(
        "--expert-offload", action="store_true",
        help="MoE 专家权重放到主机内存,GPU 只保留有限 expert cache slot。"
             "mode=direct 时 GPU 通过 UVA 直接读取 pinned host 专家并支持整模型 "
             "CUDA Graph;swap/cpu/hybrid 为 eager 模式(仍可捕获 MTP 图)")
    parser.add_argument(
        "--cpu-offload-gb", type=float, default=None,
        help="部分专家卸载:host 侧专家内存总预算(GiB,所有 TP rank 合计)。"
             "只把超出该预算的专家放到主机内存,其余专家常驻 GPU;设置后自动启用 "
             "--expert-offload")
    parser.add_argument(
        "--expert-cache-gb", type=float, default=None,
        help="GPU expert cache 预算(GiB);全量 offload 时是总 cache 预算,"
             "部分 offload 时是额外 swap cache slot 预算;省略按默认/空闲显存规划")
    parser.add_argument(
        "--max-gpu-experts", type=int, default=None,
        help="每层最多保留的 GPU 专家 slot 数")
    parser.add_argument(
        "--expert-cache-policy", type=str, default="auto",
        choices=("auto", "lru", "adaptive", "static"),
        help="GPU expert cache 替换策略:auto=direct 模式自动 adaptive、其他模式 lru;"
             "lru/static 固定放置;adaptive 按衰减热度在线晋升/交换热专家"
             "(direct 模式下支持冷热换入换出)")
    parser.add_argument(
        "--expert-profile", type=str, nargs="?", const="", default=None,
        metavar="PATH",
        help="启动热专家 profile(JSON);省略 PATH 时读取默认位置 "
             "~/.cache/kavor/expert_profiles/<模型名>-<hash>-tp<N>.json")
    parser.add_argument(
        "--expert-profile-save", type=str, nargs="?", const="", default=None,
        metavar="PATH",
        help="退出时保存按路由热度排序的专家 profile(JSON);省略 PATH 时写到"
             "默认位置 ~/.cache/kavor/expert_profiles/<模型名>-<hash>-tp<N>.json")
    parser.add_argument(
        "--expert-profile-save-every", type=int, default=256,
        help="启用 --expert-profile-save 时每隔多少个 forward step 原子保存一次 "
             "profile; 0 表示只在退出时保存")
    parser.add_argument(
        "--expert-adapt-every", type=int, default=8,
        help="adaptive 策略每多少个 forward step 做一轮热度更新/换入换出")
    parser.add_argument(
        "--expert-adapt-decay", type=float, default=0.95,
        help="adaptive 策略每轮热度衰减系数 (0,1]")
    parser.add_argument(
        "--expert-adapt-swaps", type=int, default=2,
        help="adaptive 策略每层每轮最多换入专家数")
    parser.add_argument(
        "--expert-adapt-burst-swaps", type=int, default=16,
        help="热度覆盖率低时 adaptive 每层每轮允许的批量换入上限")
    parser.add_argument(
        "--expert-adapt-margin", type=float, default=1.5,
        help="晋升专家相对被淘汰专家的热度 margin")
    parser.add_argument(
        "--expert-adapt-min-heat", type=float, default=1.0,
        help="晋升专家所需最小热度")
    parser.add_argument(
        "--pin-host-experts", action=argparse.BooleanOptionalAction, default=True,
        help="优先把 host store 固定在 pinned memory(失败自动退回 pageable)")
    parser.add_argument(
        "--expert-offload-mode", type=str, default="swap",
        choices=("swap", "cpu", "hybrid", "direct"),
        help="offloaded expert 执行方式:swap=换入 GPU;cpu=CPU 计算;"
             "hybrid=按行数/比例分流;direct=GPU UVA 零拷贝直接读 host 内存"
             "(兼容 CUDA Graph; 默认 swap)")
    parser.add_argument(
        "--cpu-moe-threads", type=int, default=None,
        help="CPU expert 计算线程数;省略按物理核数/TP 自动分配")
    parser.add_argument(
        "--pcie-frac", type=_parse_pcie_frac, default=None,
        help="hybrid 模式下走 PCIe/GPU 的 miss 专家比例(auto 或 0..1)")
    parser.add_argument(
        "--offload-deterministic", action="store_true",
        help="严格确定性模式:要求 expert-offload-mode=swap(不使用 CPU 浮点计算);"
             "direct 模式本身也保持 GPU 数值路径")
    parser.add_argument(
        "--ngram-disk-offload", dest="ngram_disk_offload", action="store_true",
        default=True,
        help="(默认) Qwen4 的 n-gram 大词表不常驻内存,查表时直接从模型目录的 "
             "safetensors 分片按行读取(走 SSD/page cache);需要 safetensors "
             "格式的 checkpoint,且服务期间模型目录保持可读、文件不要改动")
    parser.add_argument(
        "--ngram-cpu-memory", dest="ngram_disk_offload", action="store_false",
        help="Qwen4 的 n-gram 大词表常驻 CPU 内存(查表更快,但占用约 19 GiB 内存)")
    parser.add_argument(
        "--kv-offload-cpu-gb", type=float, default=0.0,
        help="KV cache host offload: CPU 内存预算(GiB,所有 TP rank 合计;0=关闭)。"
             "GPU 页池里的 prefix KV / 线性状态快照被逐出前先落到 CPU 内存,"
             "后续命中时恢复,避免长上下文重复 prefill")
    parser.add_argument(
        "--kv-offload-disk-gb", type=float, default=0.0,
        help="KV cache 磁盘二级缓存预算(GiB,所有 TP rank 合计;0=关闭)。"
             "CPU 层满时 LRU 溢出到磁盘,或未配置 CPU 层时直接从 GPU 写入磁盘")
    parser.add_argument(
        "--kv-offload-disk-dir", type=str, default=None,
        help="KV cache 磁盘缓存目录(默认 ~/.cache/kavor/kv_offload 或 "
             "$KAVOR_CACHE_DIR/kv_offload);每个 TP rank 一个临时文件,退出时删除")
    parser.add_argument(
        "--kv-offload-pin-memory", action=argparse.BooleanOptionalAction, default=True,
        help="KV offload 的 CPU 缓冲优先使用 pinned memory(失败自动退回 pageable)")
    parser.add_argument(
        "--snapshot-decode-states", action="store_true",
        help="decode 阶段也冻结线性注意力状态快照(默认关)。只在生成内容会被后续请求"
             "原样复用时才有收益(非 thinking 模式、agent 回灌完整输出);"
             "think 模型剥掉历史推理内容时开了也命中不到")
    parser.add_argument(
        "--trust-remote-code", action=argparse.BooleanOptionalAction, default=True,
        help="允许加载 config / tokenizer / processor 时执行模型目录里的自定义代码(默认开启);"
             "只加载可信来源的模型,不信任时用 --no-trust-remote-code 关闭")
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="服务端默认采样温度;省略时使用模型 generation_config.json 的值"
             "(没有则 0.0 greedy)。请求里的 temperature 优先级更高")
    parser.add_argument(
        "--top-p", type=float, default=None,
        help="服务端默认 top-p;省略时使用模型 generation_config.json")
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="服务端默认 top-k;省略时使用模型 generation_config.json")
    parser.add_argument(
        "--min-p", type=float, default=None,
        help="服务端默认 min-p;省略时使用模型 generation_config.json")
    parser.add_argument(
        "--repetition-penalty", type=float, default=None,
        help="服务端默认 repetition_penalty(默认 1.0 关闭)")
    parser.add_argument(
        "--presence-penalty", type=float, default=None,
        help="服务端默认 presence_penalty(默认 0.0 关闭)")
    parser.add_argument(
        "--frequency-penalty", type=float, default=None,
        help="服务端默认 frequency_penalty(默认 0.0 关闭)")
    parser.add_argument(
        "--mm-max-pixels", type=int, default=1280 * 28 * 28,
        help="多模态请求里每张图(视频为每帧)的像素上限,超了会等比缩小;"
             "不设上限时模型自己会用 16777216(打平正好 16384 个视觉 token,顶满 max-num-batched-tokens)")
    parser.add_argument(
        "--default-chat-template-kwargs", type=json.loads, default=None,
        help='模板的默认变量(JSON),比如 \'{"enable_thinking": true}\'。'
             '请求里的 chat_template_kwargs 优先级更高')
    parser.add_argument(
        "--enable-prompt-tokens-details", action="store_true",
        help="在 usage 里返回 prompt_tokens_details(cached_tokens 为 prefix cache "
             "命中的 prompt token 数;关闭缓存时不返回该字段)")
    

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(prog="kavor", description="Kavor CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="启动 OpenAI 兼容 API 服务")
    add_server_args(serve_parser)

    args = parser.parse_args(argv)
    if args.command == "serve":
        try:
            from kavor.interface.openai import api_server
        except ImportError as e:
            if e.name in ("fastapi", "uvicorn"):
                raise SystemExit(
                    f"serve 需要 {e.name},请执行: pip install kavor[serve]") from e
            traceback.print_exc()
            raise SystemExit(f"serve 代码导入失败: {type(e).__name__}: {e}") from e
        api_server.run(args)
    

if __name__ == "__main__":
    main()
