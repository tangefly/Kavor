import hashlib
import json
import os
import re
import socket
from dataclasses import dataclass, field

from kavor.models.configuration_auto import AutoConfig


def default_expert_profile_path(model: str, tensor_parallel_size: int = 1) -> str:
    """Default expert heat profile path shared by --expert-profile[-save]."""
    base = os.environ.get("KAVOR_CACHE_DIR")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "kavor")
    model_path = os.path.abspath(str(model))
    raw_name = os.path.basename(os.path.normpath(model_path)) or "model"
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("._") or "model"
    digest = hashlib.sha1(model_path.encode("utf-8")).hexdigest()[:8]
    return os.path.join(
        base, "expert_profiles",
        f"{name}-{digest}-tp{int(tensor_parallel_size)}.json")


def free_port() -> int:
    if env := os.environ.get("KAVOR_RDZV_PORT"):
        return int(env)
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def load_generation_config(model_dir: str) -> dict:
    """Read optional generation_config.json (model author's sampling defaults)."""
    path = os.path.join(model_dir, "generation_config.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def normalize_eos_token_ids(value) -> list[int]:
    """generation_config/config eos fields may be an int, list or None."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [int(v) for v in value if v is not None]
    return [int(value)]


@dataclass(slots=True)
class Config:
    model: str

    # Resolved from `model` in __post_init__ / by the engine.
    hf_config: AutoConfig | None = None
    text_config: AutoConfig | None = None
    vision_config: AutoConfig | None = None
    eos: int = -1
    eos_token_ids: tuple[int, ...] = ()
    generation_config: dict = field(default_factory=dict)

    # Batching and sequence limits.
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    # PD 未分离时的公平调度:当 waiting(prefill) 与 running(decode) 同时存在时,
    # 每调度 1 个 prefill chunk 后穿插运行 decode_steps_per_prefill 个 decode step;
    # 0 表示关闭(恢复严格 prefill 优先)。
    decode_steps_per_prefill: int = 8
    max_model_len: int = 4096

    # Text-only serving for multimodal checkpoints: disables multimodal
    # inputs and skips vision-tower module construction / weight loading,
    # mirroring vLLM's --language-model-only.
    language_model_only: bool = False

    # Tiered KV cache offload: when a cached GPU page (prefix KV or linear
    # state snapshot) is about to be reused, spill it to CPU memory / disk
    # instead of dropping it, and restore it on prefix-cache hits.
    # Budgets are total across TP ranks; 0 disables the corresponding tier.
    kv_offload_cpu_gb: float = 0.0
    kv_offload_disk_gb: float = 0.0
    kv_offload_disk_dir: str | None = None
    kv_offload_pin_memory: bool = True
    # Filled by ModelRunner after the GPU page layout is planned (per-rank).
    kv_offload_unit_bytes: int = 0
    kv_offload_cpu_units: int = 0
    kv_offload_disk_units: int = 0

    # GPU memory.
    gpu_memory_utilization: float = 0.9
    disable_cache: bool = False
    enable_mm_cache: bool = False
    mm_cache_size_gb: float = 0.5

    # KV cache.
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # 由 ModelRunner 装完模型后按模型能力置位:如果全注意力层表达不成"分页 KV +
    # causal kernel",就不建页池、不做 chunked prefill,每个 step 把整段序列重算
    # 一遍(模型侧声明 requires_kv_cache = False)。Qwen4 的 QSA 现在走分页 KV +
    # FlashInfer 稀疏 kernel,不再使用这条路径。
    disable_kv_cache: bool = False

    # Linear attention state cache.
    has_linear_attention: bool = False
    num_linear_state_groups: int = 0
    snapshot_decode_states: bool = False

    # Parallelism and distributed setup.
    tensor_parallel_size: int = 1
    rdzv_port: int = -1

    # Execution mode.
    enforce_eager: bool = False
    profile: bool = False

    # Speculative decoding (MTP first; additional methods can register through
    # kavor.spec_decode). ``speculative_config`` mirrors vLLM's dict form:
    # {"method": "mtp", "num_speculative_tokens": 3}.
    speculative_config: dict | None = None
    speculative_method: str = "none"
    speculative_num_tokens: int = 0
    speculative_draft_logit_scale: float | None = None
    speculative_draft_vocab_size: int = 0
    speculative_draft_context_blocks: int = 0
    # 并发 decode 批量上限:活跃序列数超过该值时,decode 回退到普通 CUDA Graph
    # 路径(MTP verify 会把目标模型行数放大 K+1 倍,MoE 专家去重变差反而拖慢
    # 并发吞吐);单请求/小批量保持投机解码。0 表示不自动关闭。
    speculative_max_batch_size: int = 1

    # Qwen4 PLE 的 n-gram 大码表默认放磁盘(不分配常驻表,查表时直接按行读取
    # 模型目录里的 safetensors 分片;需要模型目录在 SSD 上且服务期间不被改动)。
    # 设为 False/CLI --ngram-cpu-memory 可让码表常驻 CPU 内存换取更快查表。
    ngram_disk_offload: bool = True

    # MoE 专家 offload(P0/P1):路由专家权重先落到 host store,GPU 只保留有限
    # slot 缓存,miss 时从 host 拷回 GPU 计算(swap-only)。开启后强制 eager;
    # 与 MTP 同时开启时 MTP 同样走 eager 路径。
    expert_offload: bool = False
    # 部分专家卸载预算(GiB):所有 TP rank 合计的 host 侧专家内存上限;设置后
    # 只把超过该预算的部分专家放到 host store,其余专家仍常驻 GPU。
    # None 表示沿用全量 offload 路径(由 GPU cache 大小决定 slot)。
    cpu_offload_gb: float | None = None
    # GPU 专家缓存总预算(GiB);None 表示按空闲显存自动规划(一半 free memory)。
    expert_cache_gb: float | None = None
    # 每层最多 GPU slot 数;None 表示不额外限制(受 expert_cache_gb / 专家总数限制)。
    max_gpu_experts: int | None = None
    # auto: direct 模式自动启用 adaptive，其他模式默认 lru。
    expert_cache_policy: str = "auto"
    expert_profile: str | None = None
    # P3: 退出时把自适应/运行期学到的热专家排序写成 profile（JSON）。
    expert_profile_save: str | None = None
    # 周期性原子保存 profile 的 forward step 间隔; 0 表示只在退出时保存。
    expert_profile_save_every: int = 256
    # P3 adaptive tier knobs: 每 adapt_every 个 forward step 触发一轮热度衰减
    # 与换入换出; decay 为每轮热度衰减因子; swaps 为每层每轮最多换入专家数;
    # margin/min_heat 控制晋升门槛,避免抖动。
    expert_adapt_every: int = 8
    expert_adapt_decay: float = 0.95
    expert_adapt_swaps: int = 2
    # 热度覆盖率低于阈值时每层每轮允许的批量换入上限(快速适配新话题)。
    expert_adapt_burst_swaps: int = 16
    expert_adapt_margin: float = 1.5
    expert_adapt_min_heat: float = 1.0
    pin_host_experts: bool = True
    # offloaded expert 执行方式。swap=全部 H2D 回 GPU; cpu=全部 miss 由 CPU 计算;
    # hybrid=按行数/比例在 CPU 与 PCIe/GPU 之间分流; direct=GPU kernel 通过 UVA
    # 零拷贝直接读取 pinned host 专家(无逐层 host 同步,兼容整模型 CUDA Graph)。
    expert_offload_mode: str = "swap"
    # CPU expert 线程池线程数;None 表示按物理核数/TP 自动分配。
    cpu_moe_threads: int | None = None
    # hybrid 模式下走 PCIe/GPU 的 miss 专家比例(0..1);None 表示自动(按行数)。
    pcie_frac: float | None = None
    # 严格确定性模式:只允许 GPU swap(不使用 CPU 浮点计算)。
    offload_deterministic: bool = False

    # Model loading. 默认允许模型目录里的自定义 config / tokenizer 代码;
    # 只加载可信来源的本地模型,--no-trust-remote-code 可以关掉。
    trust_remote_code: bool = True

    def __post_init__(self):
        if not os.path.isdir(self.model) and not (
                os.path.isfile(self.model) and str(self.model).lower().endswith(".gguf")):
            raise RuntimeError(f"Model not found: {self.model}")

        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.mm_cache_size_gb >= 0, "mm_cache_size_gb must be non-negative"
        if self.decode_steps_per_prefill < 0:
            raise ValueError("decode_steps_per_prefill must be non-negative")
        if self.speculative_max_batch_size < 0:
            raise ValueError("speculative_max_batch_size must be non-negative")
        if self.kv_offload_cpu_gb < 0:
            raise ValueError("kv_offload_cpu_gb must be non-negative")
        if self.kv_offload_disk_gb < 0:
            raise ValueError("kv_offload_disk_gb must be non-negative")
        if self.kv_offload_disk_gb > 0 and not self.kv_offload_disk_dir:
            base = os.environ.get("KAVOR_CACHE_DIR")
            if not base:
                base = os.path.join(os.path.expanduser("~"), ".cache", "kavor")
            self.kv_offload_disk_dir = os.path.join(base, "kv_offload")
        if self.cpu_offload_gb is not None and self.cpu_offload_gb <= 0:
            raise ValueError("cpu_offload_gb must be positive")
        if self.cpu_offload_gb is not None and not self.expert_offload:
            # Specifying a host expert budget implies offload is wanted.
            self.expert_offload = True
        if self.expert_cache_gb is not None and self.expert_cache_gb <= 0:
            raise ValueError("expert_cache_gb must be positive")
        if self.max_gpu_experts is not None and self.max_gpu_experts <= 0:
            raise ValueError("max_gpu_experts must be positive")
        if self.expert_cache_policy not in ("auto", "lru", "adaptive", "static"):
            raise ValueError(
                f"expert_cache_policy must be auto/lru/adaptive/static, got "
                f"{self.expert_cache_policy!r}")
        if self.expert_adapt_burst_swaps < 0:
            raise ValueError("expert_adapt_burst_swaps must be non-negative")
        if self.expert_adapt_every <= 0:
            raise ValueError("expert_adapt_every must be positive")
        if self.expert_profile_save_every < 0:
            raise ValueError("expert_profile_save_every must be non-negative")
        if not 0.0 < self.expert_adapt_decay <= 1.0:
            raise ValueError("expert_adapt_decay must be in (0, 1]")
        if self.expert_adapt_swaps < 0:
            raise ValueError("expert_adapt_swaps must be non-negative")
        if self.expert_adapt_margin < 1.0:
            raise ValueError("expert_adapt_margin must be >= 1")
        if self.expert_adapt_min_heat < 0:
            raise ValueError("expert_adapt_min_heat must be non-negative")
        if self.expert_offload_mode not in ("swap", "cpu", "hybrid", "direct"):
            raise ValueError(
                f"expert_offload_mode must be swap/cpu/hybrid/direct, got "
                f"{self.expert_offload_mode!r}")
        if self.expert_cache_policy == "auto":
            self.expert_cache_policy = (
                "adaptive" if self.expert_offload_mode == "direct" else "lru")
        if self.cpu_moe_threads is not None and self.cpu_moe_threads <= 0:
            raise ValueError("cpu_moe_threads must be positive")
        if self.pcie_frac is not None and not 0.0 <= self.pcie_frac <= 1.0:
            raise ValueError("pcie_frac must be between 0 and 1")
        if self.offload_deterministic:
            if not self.expert_offload:
                raise ValueError("offload_deterministic requires expert_offload")
            if self.expert_offload_mode != "swap":
                raise ValueError(
                    "offload_deterministic requires expert_offload_mode='swap' "
                    "(CPU arithmetic differs from GPU at the last bits)")
        # Optional-value CLI flags use "" (or True from Python callers) as the
        # "use the default cache location" sentinel.
        if self.expert_profile is True or self.expert_profile == "":
            self.expert_profile = default_expert_profile_path(
                self.model, self.tensor_parallel_size)
        if self.expert_profile_save is True or self.expert_profile_save == "":
            self.expert_profile_save = default_expert_profile_path(
                self.model, self.tensor_parallel_size)
        if self.expert_profile and not os.path.isfile(self.expert_profile):
            raise ValueError(
                f"expert profile not found: {self.expert_profile} "
                "(run once with --expert-profile-save to create it)")

        self.rdzv_port = self.rdzv_port if self.rdzv_port > 0 else free_port()
        if self.disable_cache:
            # 全局关缓存:prefix cache 由 BlockManager 按此开关关闭,这里顺带
            # 关掉多模态 embedding 缓存,避免"关缓存"的语义只覆盖一半
            self.enable_mm_cache = False
        self.hf_config = AutoConfig.from_pretrained(
            self.model, trust_remote_code=self.trust_remote_code)
        if getattr(self.hf_config, "gguf_tensors", None):
            self.generation_config = self.hf_config.gguf_sampling.copy()
            if self.expert_offload:
                raise ValueError(
                    "NemoChonk GGUF requires GPU-resident experts; disable expert offload")
        else:
            self.generation_config = load_generation_config(self.model)

        if getattr(self.hf_config, "vision_config", None):
            self.text_config = self.hf_config.text_config
            self.vision_config = self.hf_config.vision_config
        else:
            self.text_config = self.hf_config

        # Text-only mode: keep text_config intact (models read text fields
        # from it) but hide the vision config from the engine, disable the
        # multimodal processor, and pass the flag to the model so it skips
        # constructing/loading the vision tower.
        if self.language_model_only:
            self.vision_config = None
        self.hf_config.language_model_only = self.language_model_only
        self.text_config.language_model_only = self.language_model_only

        max_position_embeddings = self.text_config.max_position_embeddings
        self.max_model_len = min(self.max_model_len, max_position_embeddings)

        # n-gram/PLE 词表只存在于 Qwen4 这类带 ple_layer_ids 的模型;其它模型
        # 没有这张表,直接忽略放置开关(保持默认磁盘不影响非 PLE 模型)。
        if getattr(self.text_config, "ple_layer_ids", None):
            self.text_config.ngram_disk_offload = self.ngram_disk_offload
        else:
            self.ngram_disk_offload = False
            self.text_config.ngram_disk_offload = False

        self._resolve_speculative_config()
        # Model constructors read these runtime switches from their text config.
        offload_fields = (
            "expert_offload", "cpu_offload_gb", "expert_cache_gb", "max_gpu_experts",
            "expert_cache_policy", "expert_profile", "expert_profile_save",
            "expert_profile_save_every",
            "expert_adapt_every", "expert_adapt_decay", "expert_adapt_swaps",
            "expert_adapt_burst_swaps",
            "expert_adapt_margin", "expert_adapt_min_heat",
            "pin_host_experts",
            "expert_offload_mode", "cpu_moe_threads", "pcie_frac",
            "offload_deterministic",
        )
        for config in (self.text_config, self.hf_config):
            for name in offload_fields:
                setattr(config, name, getattr(self, name))

    def _resolve_speculative_config(self):
        """Normalize speculative settings and expose them to the model loader.

        The model class constructs an MTP head only when speculation is enabled;
        keeping the resolved fields on both Config and text_config lets future
        model adapters opt in without a second config parser.
        """
        spec = dict(self.speculative_config or {})
        method = spec.pop("method", None) or spec.pop("speculative_method", None)
        num_tokens = spec.pop(
            "num_speculative_tokens", spec.pop("num_tokens", None))
        draft_scale = spec.pop("draft_logit_scale", None)
        draft_vocab_size = spec.pop("draft_vocab_size", None)
        draft_context_blocks = spec.pop("draft_context_blocks", None)
        if draft_scale is not None:
            self.speculative_draft_logit_scale = float(draft_scale)
        if draft_vocab_size is not None:
            self.speculative_draft_vocab_size = int(draft_vocab_size)
        if draft_context_blocks is not None:
            self.speculative_draft_context_blocks = int(draft_context_blocks)
        if method is not None:
            self.speculative_method = str(method).lower()
        if num_tokens is not None:
            self.speculative_num_tokens = int(num_tokens)
        if self.speculative_method in ("", "none", "off", "disabled", False):
            self.speculative_method = "none"
            self.speculative_num_tokens = 0
        elif (getattr(self.text_config, "gguf_tensors", None)
              and not getattr(self.text_config, "gguf_mtp_path", None)):
            raise ValueError(
                "NemoChonk GGUF has no MTP weights sidecar (mtp-*.gguf); "
                "disable speculative decoding")
        if self.speculative_num_tokens < 0:
            raise ValueError("num_speculative_tokens must be non-negative")
        if self.speculative_method != "none" and self.speculative_num_tokens == 0:
            # Model defaults fill this in from its own MTP metadata (e.g.
            # NemoChonk params.json mtp.depth == 3).
            default_depth = getattr(self.text_config, "mtp_depth", None)
            if default_depth:
                self.speculative_num_tokens = int(default_depth)
        if self.speculative_method == "none":
            self.speculative_num_tokens = 0
        elif self.speculative_num_tokens <= 0:
            raise ValueError(
                "speculative decoding requires num_speculative_tokens > 0")
        size = self.speculative_draft_vocab_size
        alignment = 128 * self.tensor_parallel_size
        if size:
            if (self.speculative_method != "mtp"
                    or self.text_config.model_type not in ("nemochonk", "nemochonk_text")
                    or getattr(self.text_config, "gguf_tensors", None)):
                raise ValueError("draft_vocab_size requires native NemoChonk MTP")
            if size < 0 or size > self.text_config.vocab_size or size % alignment:
                raise ValueError(
                    f"draft_vocab_size must be a multiple of {alignment} within the vocabulary")
            if size == self.text_config.vocab_size:
                size = self.speculative_draft_vocab_size = 0
        blocks = self.speculative_draft_context_blocks
        if blocks and (not size or not 0 < blocks <= self.text_config.vocab_size // alignment):
            raise ValueError("draft_context_blocks requires a shortlist and is limited by the local vocabulary")
        # Model constructors read these fields from their HF config.
        self.text_config.speculative_method = self.speculative_method
        self.text_config.speculative_num_tokens = self.speculative_num_tokens
        self.text_config.speculative_draft_vocab_size = size
        self.text_config.speculative_draft_context_blocks = blocks

    def __str__(self) -> str:
        """Flat `key=value` dump of the resolved runtime config (vLLM-style).

        The resolved HF config objects are left out: they are huge and already
        summed up by the fields below. Values that the engine refines at load
        time (kvcache_block_size, num_kvcache_blocks, max_num_seqs, ...) reflect
        those refinements once logging happens.
        """
        return (
            f"model={self.model!r}, "
            f"architectures={getattr(self.text_config, 'architectures', None)}, "
            f"dtype={self.text_config.dtype}, "
            f"tensor_parallel_size={self.tensor_parallel_size}, "
            f"max_model_len={self.max_model_len}, "
            f"max_num_batched_tokens={self.max_num_batched_tokens}, "
            f"max_num_seqs={self.max_num_seqs}, "
            f"decode_steps_per_prefill={self.decode_steps_per_prefill}, "
            f"gpu_memory_utilization={self.gpu_memory_utilization}, "
            f"kvcache_block_size={self.kvcache_block_size}, "
            f"num_kvcache_blocks={self.num_kvcache_blocks}, "
            f"has_linear_attention={self.has_linear_attention}, "
            f"num_linear_state_groups={self.num_linear_state_groups}, "
            f"snapshot_decode_states={self.snapshot_decode_states}, "
            f"disable_cache={self.disable_cache}, "
            f"disable_kv_cache={self.disable_kv_cache}, "
            f"language_model_only={self.language_model_only}, "
            f"enable_mm_cache={self.enable_mm_cache}, "
            f"mm_cache_size_gb={self.mm_cache_size_gb}, "
            f"enforce_eager={self.enforce_eager}, "
            f"profile={self.profile}, "
            f"speculative_method={self.speculative_method}, "
            f"speculative_num_tokens={self.speculative_num_tokens}, "
            f"speculative_draft_logit_scale={self.speculative_draft_logit_scale}, "
            f"speculative_draft_vocab_size={self.speculative_draft_vocab_size}, "
            f"speculative_draft_context_blocks={self.speculative_draft_context_blocks}, "
            f"speculative_max_batch_size={self.speculative_max_batch_size}, "
            f"ngram_disk_offload={self.ngram_disk_offload}, "
            f"kv_offload_cpu_gb={self.kv_offload_cpu_gb}, "
            f"kv_offload_disk_gb={self.kv_offload_disk_gb}, "
            f"kv_offload_disk_dir={self.kv_offload_disk_dir}, "
            f"kv_offload_pin_memory={self.kv_offload_pin_memory}, "
            f"expert_offload={self.expert_offload}, "
            f"cpu_offload_gb={self.cpu_offload_gb}, "
            f"expert_cache_gb={self.expert_cache_gb}, "
            f"max_gpu_experts={self.max_gpu_experts}, "
            f"expert_cache_policy={self.expert_cache_policy}, "
            f"expert_profile={self.expert_profile}, "
            f"pin_host_experts={self.pin_host_experts}, "
            f"expert_offload_mode={self.expert_offload_mode}, "
            f"cpu_moe_threads={self.cpu_moe_threads}, "
            f"pcie_frac={self.pcie_frac}, "
            f"offload_deterministic={self.offload_deterministic}, "
            f"trust_remote_code={self.trust_remote_code}, "
            f"rdzv_port={self.rdzv_port}"
        )
