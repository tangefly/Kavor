import json
import os
import socket
from dataclasses import dataclass, field

from kavor.models.configuration_auto import AutoConfig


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
    max_model_len: int = 4096

    # Text-only serving for multimodal checkpoints: disables multimodal
    # inputs and skips vision-tower module construction / weight loading,
    # mirroring vLLM's --language-model-only.
    language_model_only: bool = False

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

    # Qwen4 PLE 的 n-gram 大码表默认常驻 CPU;打开后不分配常驻表,查表时直接按行
    # 读取模型目录里的 safetensors 分片文件(需要模型目录在 SSD 上且服务期间不被改动)。
    ngram_disk_offload: bool = False

    # Model loading. 默认允许模型目录里的自定义 config / tokenizer 代码;
    # 只加载可信来源的本地模型,--no-trust-remote-code 可以关掉。
    trust_remote_code: bool = True

    def __post_init__(self):
        if not os.path.isdir(self.model):
            raise RuntimeError(f"Model not found: {self.model}")

        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.mm_cache_size_gb >= 0, "mm_cache_size_gb must be non-negative"

        self.rdzv_port = self.rdzv_port if self.rdzv_port > 0 else free_port()
        if self.disable_cache:
            # 全局关缓存:prefix cache 由 BlockManager 按此开关关闭,这里顺带
            # 关掉多模态 embedding 缓存,避免"关缓存"的语义只覆盖一半
            self.enable_mm_cache = False
        self.generation_config = load_generation_config(self.model)
        self.hf_config = AutoConfig.from_pretrained(
            self.model, trust_remote_code=self.trust_remote_code)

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

        if self.ngram_disk_offload and not getattr(self.text_config, "ple_layer_ids", None):
            raise ValueError(
                "--ngram-disk-offload 只支持带 n-gram/PLE 词表的模型(例如 Qwen4)")
        # 模型侧从 text_config 读取这个运行时开关
        self.text_config.ngram_disk_offload = self.ngram_disk_offload

        self._resolve_speculative_config()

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
        if draft_scale is not None:
            self.speculative_draft_logit_scale = float(draft_scale)
        if method is not None:
            self.speculative_method = str(method).lower()
        if num_tokens is not None:
            self.speculative_num_tokens = int(num_tokens)
        if self.speculative_method in ("", "none", "off", "disabled", False):
            self.speculative_method = "none"
            self.speculative_num_tokens = 0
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
        # Model constructors read these two fields from their hf config.
        self.text_config.speculative_method = self.speculative_method
        self.text_config.speculative_num_tokens = self.speculative_num_tokens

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
            f"ngram_disk_offload={self.ngram_disk_offload}, "
            f"trust_remote_code={self.trust_remote_code}, "
            f"rdzv_port={self.rdzv_port}"
        )
