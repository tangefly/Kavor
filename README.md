# Kavor

**English** | [简体中文](README_zh.md)

Kavor is a lightweight inference framework: the entire LLM serving path — model loading, KV cache management, continuous batching, sampling, and an OpenAI-compatible server — is implemented from scratch, with no dependency on an existing inference engine. The codebase stays small enough to read end to end (~11k lines of Python, nearly a third of which is per-model network definitions). Use it as a library inside your own program, or launch a service with a single command.

## Key Features

* 🚀 **Inference performance** - Throughput comparable to vLLM
* 📖 **Code as documentation** - Every layer from attention kernels to the scheduler is hand-written, with no black-box dependencies
* ⚡ **Optimization suite** - Prefix caching, Tensor Parallelism, CUDA Graph, Torch compile, and FP8 quantization with automatic kernel selection (FlashInfer / Marlin / Triton)
* 🖼️ **Multimodal** - Image and video inputs, with the vision tower output cached across requests
* 🔌 **OpenAI compatible** - `kavor serve` exposes `/v1/chat/completions` and `/v1/models`

## Requirements

- Linux x86_64 (aarch64 works too, but needs a flash-attn source build)
- Python 3.10 – 3.13
- NVIDIA GPU (compute capability 8.0 or higher)
- PyTorch 2.14 (selected automatically, see below)

## Installation

Install directly:

```bash
pip install git+https://github.com/tangefly/Kavor.git
```

Or from source (recommended if you plan to modify anything):

```bash
git clone https://github.com/tangefly/Kavor.git
cd Kavor
pip install -e .
```

One command installs everything. During the build, the script:

1. probes the target environment for `torch` and reads `nvcc` plus the driver version;
2. pins `torch` to 2.14.1 with the matching CUDA build (`cu126` or `cu130`) — `nvcc` wins and the driver version is a hard upper bound;
3. installs `flash-attn`: a usable wheel on the [Kavor release](https://github.com/tangefly/Kavor/releases) is used as is; otherwise the `flash-attention` repository at `v2.8.3.post2` is compiled on the spot (10–30 min).

In a brand-new environment the script installs `torch` itself before compiling, so a single `pip install -e .` is enough.

```bash
KAVOR_TORCH_CUDA=cu126 pip install -e .   # force a CUDA build (cu126 / cu130 / none)
KAVOR_INSTALL_FLASH_ATTN=0 pip install -e .   # leave flash-attn out (pip download, uv lock)
```

| Variable | Value | Description |
| --- | --- | --- |
| `KAVOR_TORCH_CUDA` | `auto` (default) / `cu126` / `cu130` / `none` | Force or skip the PyTorch CUDA build selection |
| `KAVOR_INSTALL_FLASH_ATTN` | `1` (default) / `0` | Whether `flash-attn` is installed |
| `KAVOR_WHEEL_CACHE` | path | Where locally compiled wheels are cached (default `<checkout>/.cache/wheels`) |

Test and benchmark dependencies are optional:

```bash
pip install -e ".[test,bench]"
```

## Model Download

Kavor accepts a local model directory or the single-file NemoChonk GGUF described below. Download the weights first using either of the following methods.

Hugging Face:

```bash
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3-0.6B --local-dir ~/models/Qwen3-0.6B
```

> `hf` is the CLI shipped with huggingface_hub 0.34+. On older versions use `huggingface-cli download` with the same flags.

ModelScope (usually faster inside mainland China):

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen3-0.6B --local_dir ~/models/Qwen3-0.6B
```

> Repository IDs on ModelScope mostly match Hugging Face (e.g. `Qwen/Qwen3-0.6B`), but a few third-party models use a different organization name — search on the ModelScope site if a download fails.

## Quick Start

### Native NemoChonk Nano 95B draft vocabulary

On two Ada GPUs with resident experts, two-draft MTP verification overlaps rank-local routed expert computation with attention. The cross-GPU reduction runs after attention.

For single-request greedy decoding (`temperature=0`) on the native checkpoint, try `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"draft_vocab_size":65536,"draft_context_blocks":64}'`. Each TP rank can add up to 64 blocks of 128 tokens from the prompt to its share of the 65,536 base candidates. Target verification uses the full vocabulary. Decode throughput depends on the draft acceptance rate.

### Single-file NemoChonk Nano 95B IQ3_S

After installing Kavor, pass the `.gguf` **file**, not its directory. Example for two 32 GiB GPUs:

```bash
pip install 'gguf>=0.19.0' tiktoken
CUDA_VISIBLE_DEVICES=0,1 kavor serve ~/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --served-model-name nemochonk --tp 2 --host 127.0.0.1 \
  --max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 4
```

The GGUF supplies the config, Tekken vocabulary and sampling defaults. No original model directory is required. Routed experts stay packed on GPU (IQ2_XXS, IQ2_S, IQ3_XXS or IQ3_S); other quantized matrices are dequantized to BF16 in chunks at load time, with fused INT8 GDP projections and decode-only INT8 weight copies. GGUF expert offload is not supported. Use `nemochonk` as the request `model` in the API example below.

Optional sidecars in the same directory are discovered automatically (override with `KAVOR_GGUF_MMPROJ` / `KAVOR_GGUF_MTP`):

- `mmproj-*.gguf`: NemoChonk Pixtral vision tower + patch merger + adapter, enabling image requests (the OpenAI chat endpoint accepts `image_url`). Pass `--language-model-only` to skip loading it and save GPU memory.
- `mtp-*.gguf`: NemoChonk MTP draft block (Q8_0 linears + MXFP4 routed experts), enabling speculative decoding: add `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`.

### Serve an OpenAI-compatible API

```bash
CUDA_VISIBLE_DEVICES=0,1 kavor serve ~/models/Qwen3-0.6B \
  --served-model-name Qwen3-0.6B \
  --tensor-parallel-size 2 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8000
```

Once the server is up, send requests with the OpenAI protocol:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello, Kavor."}],
    "max_tokens": 128
  }'
```

Common flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--served-model-name` | model path | Name exposed by `/v1/models`; the `model` field in requests must match it |
| `--tensor-parallel-size` / `--tp` | 1 | Tensor parallelism degree |
| `--max-model-len` | 4096 | Max context length; clamped to the model's own `max_position_embeddings` |
| `--max-num-seqs` | 512 | Max sequences batched per step |
| `--gpu-memory-utilization` | 0.9 | Fraction of GPU memory available for KV cache |
| `--disable-cache` | off | Disable all caching: no cross-request prefix-cache reuse (every request prefills from scratch), and `--enable-mm-cache` is ignored |
| `--language-model-only` | off | Text-only mode for multimodal checkpoints: reject image/video inputs and skip loading vision-tower modules/weights to save memory |
| `--enforce-eager` | off | Disable CUDA Graph and run in eager mode |
| `--trust-remote-code` | on | Allow custom code in the model directory when loading config/tokenizer/processor; disable with `--no-trust-remote-code` |
| `--temperature` | model `generation_config.json` (0.0 if absent) | Server-side default sampling temperature; 0 means greedy; request `temperature` overrides it |
| `--top-p` / `--top-k` / `--min-p` | model `generation_config.json` (1.0 / 0 / 0.0 if absent) | Server-side default truncation sampling params; request fields override them |
| `--repetition-penalty` / `--presence-penalty` / `--frequency-penalty` | 1.0 / 0.0 / 0.0 | Server-side default repetition penalties; request fields override them |
| `--enable-prompt-tokens-details` | off | Return `usage.prompt_tokens_details` (with `cached_tokens`, the number of prompt tokens served from the prefix cache); omitted when caching is disabled |

### Call it from Python

```python
from kavor import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-0.6B", tensor_parallel_size=1)
# temperature=0 means argmax (fully deterministic); >0 samples via Gumbel-max
sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
outputs = llm.generate(["Hello, Kavor."], sampling_params)
print(outputs[0]["text"])
```

The API mirrors vLLM's interface, with minor differences in how `LLM.generate` is called. More examples live in `examples/` (text-only, multimodal, tool calling).

The OpenAI endpoint also maps provider reasoning controls (`reasoning_effort` / `reasoning.effort`, `enable_thinking`, `thinking.type`) onto the model chat template kwargs (e.g. Qwen4 `reasoning_effort: xhigh/high/low/off`); explicit `chat_template_kwargs` take precedence.

## Supported Models

| Family | Hugging Face |
| --- | --- |
| Qwen3 | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| Qwen3-VL | Qwen3-VL family (image / video input) |
| Qwen3.5 / Qwen3.6 | Dense and MoE variants; MoE 35B-A3B in bf16 and FP8 blockwise, with TP, CUDA Graph and image / video input |
| Mistral | [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) |
| NemoChonk (Mistral 5 Nano) | Native Mistral checkpoint (`params.json` + `tekken.json`), MoE + DSA/GDP hybrid, MTP speculative decoding, image input |
| ERNIE 4.5 | [ERNIE-4.5-0.3B-PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT) |
| Ouro | [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B), [Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking), [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B), [Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking) |
