import argparse
import json
import traceback


def add_server_args(parser: argparse.ArgumentParser):
    """serve 子命令的参数定义(vLLM 风格:模型路径为位置参数)。"""
    parser.add_argument("model", type=str, help="本地模型目录(只接受本地路径)")
    parser.add_argument("--served-model-name", type=str, default=None)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=1)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--max-num-batched-tokens", type=int, default=16384,
        help="单步调度的 token 预算;超过预算的 prompt 会自动分块 prefill")
    parser.add_argument("--max-num-seqs", type=int, default=512)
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
        "--ngram-disk-offload", action="store_true",
        help="Qwen4 的 n-gram 大词表不常驻内存,查表时直接从模型目录的 safetensors "
             "分片按行读取(走 SSD/page cache)。适合内存较小的机器;需要 safetensors "
             "格式的 checkpoint,且服务期间模型目录保持可读、文件不要改动")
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
