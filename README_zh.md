# Kavor

[English](README.md) | **简体中文**

Kavor 是一个轻量级推理框架：从零实现大模型推理的完整链路——模型加载、KV cache 管理、连续批处理调度、采样、以及 OpenAI 兼容服务，全部手写，不依赖 vLLM 之类的推理引擎。代码量保持在可通读的规模内（约 1.1 万行 Python，其中近三成是各模型的网络结构实现）。既能作为库嵌入你自己的程序，也能一条命令拉起服务对外提供 API。

## 主要特性

* 🚀 **推理性能** - 吞吐与 vLLM 相当
* 📖 **代码即文档** - 从 attention kernel 到调度器的每一层都是手写实现，无黑盒依赖，适合精读与二次开发
* ⚡ **优化全家桶** - 前缀缓存（Prefix Caching）、张量并行（Tensor Parallelism）、CUDA Graph、Torch compile、FP8 量化（FlashInfer / Marlin / Triton 多后端自动择优）
* 🖼️ **多模态** - 支持图片与视频输入，视觉塔输出可跨请求缓存复用
* 🔌 **OpenAI 兼容** - `kavor serve` 直接提供 `/v1/chat/completions`、`/v1/models`

## 环境要求

- Linux x86_64（aarch64 也可用，但 flash-attn 需要现场编译）
- Python 3.10 – 3.13
- NVIDIA GPU（compute capability 8.0 及以上）
- PyTorch 2.14（安装时自动选择，见下文）

## 安装

直接安装：

```bash
pip install git+https://github.com/tangefly/Kavor.git
```

从源码安装（推荐，便于二次开发）：

```bash
git clone https://github.com/tangefly/Kavor.git
cd Kavor
pip install -e .
```

一条命令装齐全部依赖。构建阶段脚本会：

1. 探测目标环境的 `torch`，并读取本机 `nvcc` 与驱动版本；
2. 把 `torch` 固定为 2.14.1，并选对应的 CUDA 构建（`cu126` / `cu130`）——`nvcc` 优先，驱动版本作为硬上限；
3. 安装 `flash-attn`：[Kavor release](https://github.com/tangefly/Kavor/releases) 上有可用的 wheel 就直接用；没有就现场编译 `v2.8.3.post2` 版本的 `flash-attention`（10–30 分钟）。

全新环境下脚本会先自己装好 `torch` 再编译，所以一条 `pip install -e .` 就够。

```bash
KAVOR_TORCH_CUDA=cu126 pip install -e .   # 强制指定 CUDA 构建(cu126 / cu130 / none)
KAVOR_INSTALL_FLASH_ATTN=0 pip install -e .   # 不装 flash-attn(pip download、uv lock)
```

| 变量 | 取值 | 说明 |
| --- | --- | --- |
| `KAVOR_TORCH_CUDA` | `auto`（默认）/ `cu126` / `cu130` / `none` | 强制或跳过程序对 PyTorch CUDA 构建的选择 |
| `KAVOR_INSTALL_FLASH_ATTN` | `1`（默认）/ `0` | 是否安装 `flash-attn` |
| `KAVOR_WHEEL_CACHE` | 路径 | 现场编译产物的缓存目录（默认 `<仓库>/.cache/wheels`） |

测试与压测依赖按需安装：

```bash
pip install -e ".[test,bench]"
```

## 模型下载

Kavor 接受本地模型目录，也可以直接加载下文的 NemoChonk GGUF 文件。以下两种下载方式任选其一。

Hugging Face：

```bash
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3-0.6B --local-dir ~/models/Qwen3-0.6B
```

> `hf` 是 huggingface_hub 0.34+ 的新命令；更早的版本请用 `huggingface-cli download`，参数相同。

ModelScope（国内网络更快）：

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen3-0.6B --local_dir ~/models/Qwen3-0.6B
```

> ModelScope 上的仓库 ID 大多与 Hugging Face 一致（例如 `Qwen/Qwen3-0.6B`），少数第三方模型的组织名可能不同，以 ModelScope 站点的搜索结果为准。

## 启动方法

### 原版 NemoChonk Nano 95B 单请求 MTP

双 32 GiB 显卡有足够空闲显存时，以下纯文本配置让专家常驻 GPU，并用原版 checkpoint 自带的 MTP 草稿层加速生成。每轮最多尝试两个草稿 token。

```bash
CUDA_VISIBLE_DEVICES=0,1 kavor serve ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name nemochonk --tp 2 --host 127.0.0.1 \
  --language-model-only --gpu-memory-utilization 0.94 \
  --max-model-len 66048 --max-num-batched-tokens 2048 --max-num-seqs 2 \
  --speculative-max-batch-size 1 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
```

需要为更多 KV 缓存腾出显存时，可加 `--cpu-offload-gb 12 --expert-offload-mode direct`。短提示词可试 `num_speculative_tokens=1`，减少草稿前向次数。

`direct` 卸载用同一个专家计算内核读取 GPU 和 CPU 权重，确保专家在两者之间迁移时计算一致。NemoChonk 小批量解码会按当前请求组选定批形状，组内请求结束时继续复用该形状。填充行复用首条请求的专家，并跳过循环状态更新。`direct` 模式还会集中回传各层热度，按专家分组后的权重读取次数调整常驻专家。空闲时同时收到 4–16 路短请求，调度器会加快首批请求的合批，后续到达的请求进入原有的交错调度。

双 Ada 显卡运行原版 checkpoint、专家常驻 GPU 时，MTP2 的目标验证会把本卡的路由专家计算提前，与注意力并行。跨卡规约在注意力之后执行。

单请求贪心解码（`temperature=0`）可用 `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_vocab_size":65536,"draft_context_blocks":64}'`。草稿从 65,536 个基础候选和提示词选出的候选块中选 token，每个 TP rank 最多补 64 个 128-token 块。目标模型继续在完整词表上验证。

活跃请求超过一条时，Kavor 会切回普通解码。加速幅度取决于草稿接受率。若应用需要逐 token 复现普通贪心解码的输出，省略 `--speculative-config`。

### NemoChonk Nano 95B IQ3_S 单文件

安装 Kavor 后，直接传入 `.gguf` **文件**（不是目录）。以下配置适用于两张 32 GiB 显卡：

```bash
pip install 'gguf>=0.19.0' tiktoken
CUDA_VISIBLE_DEVICES=0,1 kavor serve ~/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --served-model-name nemochonk --tp 2 --host 127.0.0.1 \
  --max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 4
```

配置、Tekken 词表和默认采样参数直接从文件读取，无需原版模型目录。路由专家以 IQ2_XXS、IQ2_S、IQ3_XXS 或 IQ3_S 格式常驻 GPU，其余量化矩阵在加载时分块解量化为 BF16，并启用融合 INT8 GDP 投影与解码期 INT8 权重副本。GGUF 路径不支持专家卸载。调用下方接口时将 `model` 设为 `nemochonk`。

同目录下的可选 sidecar 会自动发现（可用环境变量 `KAVOR_GGUF_MMPROJ` / `KAVOR_GGUF_MTP` 指定）：

- `mmproj-*.gguf`：NemoChonk Pixtral 视觉塔、patch merger 和语言 adapter，加载后支持图片请求（OpenAI chat 接口可传 `image_url`）；加 `--language-model-only` 可跳过视觉塔以节省显存。
- `mtp-*.gguf`：NemoChonk MTP 草稿块（Q8_0 线性层 + MXFP4 路由专家），配合 `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` 开启推测解码。

### 启动 OpenAI 兼容服务

```bash
CUDA_VISIBLE_DEVICES=0,1 kavor serve ~/models/Qwen3-0.6B \
  --served-model-name Qwen3-0.6B \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8000
```

服务就绪后即可按 OpenAI 协议调用：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello, Kavor."}],
    "max_tokens": 128
  }'
```

常用参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--served-model-name` | 模型路径 | `/v1/models` 暴露的名字，请求体里的 `model` 需与之一致 |
| `--tensor-parallel-size` / `--tp` | 1 | 张量并行度 |
| `--max-model-len` | 4096 | 最大上下文长度；超过模型自身的 `max_position_embeddings` 时会被截断到后者 |
| `--max-num-seqs` | 512 | 单步最大并发序列数 |
| `--gpu-memory-utilization` | 0.9 | 可用于 KV cache 的显存比例 |
| `--disable-cache` | 关 | 完全关闭缓存:不做跨请求的 prefix cache 复用(每个请求都从头 prefill),`--enable-mm-cache` 也会被忽略 |
| `--language-model-only` | 关 | 多模态模型只运行语言模型:拒绝图片/视频输入，并跳过视觉塔模块与视觉权重加载以节省显存 |
| `--enforce-eager` | 关 | 关闭 CUDA Graph，全部走 eager 执行 |
| `--trust-remote-code` | 开 | 加载 config/tokenizer/processor 时允许执行模型目录里的自定义代码;用 `--no-trust-remote-code` 关闭 |
| `--temperature` | 模型 `generation_config.json`（没有则 0.0） | 服务端默认采样温度，0 表示 greedy；请求里的 `temperature` 优先级更高 |
| `--top-p` / `--top-k` / `--min-p` | 模型 `generation_config.json`（没有则 1.0 / 0 / 0.0） | 服务端默认截断采样参数，请求里的同名字段优先级更高 |
| `--repetition-penalty` / `--presence-penalty` / `--frequency-penalty` | 1.0 / 0.0 / 0.0 | 服务端默认重复惩罚；请求里可覆盖 |
| `--enable-prompt-tokens-details` | 关 | 在 usage 里返回 `prompt_tokens_details`（`cached_tokens` 为 prefix cache 命中的 prompt token 数）；关闭缓存时不返回该字段 |

### Python API 调用

```python
from kavor import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", tensor_parallel_size=1)
# temperature=0 走 argmax，输出完全确定；>0 时按 Gumbel-max 采样
sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
outputs = llm.generate(["Hello, Kavor."], sampling_params)
print(outputs[0]["text"])
```

接口与 vLLM 保持一致，仅 `LLM.generate` 的调用形式略有差异。更多示例见 `examples/`（纯文本、多模态、工具调用）。

OpenAI 接口还支持把 ZCode 等客户端发来的 `reasoning_effort` / `reasoning.effort`、`enable_thinking`、`thinking.type` 映射到模型 chat template 的思考控制参数（如 Qwen4 的 `reasoning_effort`: `xhigh` / `high` / `low` / `off`），`chat_template_kwargs` 优先级最高。

## 支持的模型

| 家族 | Hugging Face |
| --- | --- |
| Qwen3 | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3-VL | Qwen3-VL 系列（图片 / 视频输入） |
| Qwen3.5 / Qwen3.6 | 稠密与 MoE 版本；MoE 35B-A3B 支持 bf16 与 FP8 blockwise，TP、CUDA Graph、图文 / 视频输入 |
| Mistral | [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) |
| NemoChonk（Mistral 5 Nano） | 原生 Mistral checkpoint（`params.json` + `tekken.json`），MoE + DSA/GDP 混合架构，MTP 推测解码，图片输入 |
| ERNIE 4.5 | [ERNIE-4.5-0.3B-PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT) |
| Ouro | [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B)、[Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking)、[Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B)、[Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking) |
