"""NemoChonk vision tower (Pixtral-style) for Kavor.

The checkpoint's ``vision_encoder`` matches the Pixtral / Mistral Large 4
vision tower: a 14x14 stride-14 patch convolution, RMSNorm ``ln_pre``, 30
bidirectional transformer blocks with axial 2D RoPE and gated-SiLU MLPs,
then a pre-projector RMSNorm, a ``spatial_merge_size``-way patch merger and
a two-layer GELU(approximate="tanh") adapter into the text hidden size.

Weights keep the checkpoint's native naming so the generic loader in
``nemochonk.py`` can copy them one-to-one (``wq/wk/wv/wo``, ``w1/w2/w3``,
``vision_language_adapter.w_in``/``w_out``).  The text tower has no positional
encoding (NoPE/DSA + GDP), so image tokens only replace the ``[IMG]``
placeholders in the embed stream; no M-RoPE is involved.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func
from torch import nn

from kavor.kernels.layernorm import RMSNorm
from kavor.utils.mm_plan import plan_shards, visible_row_index


class VisionRMSNorm(RMSNorm):
    """RMSNorm with the same fp32 normalization path as the reference tower."""

    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            orig_dtype = x.dtype
            xf = x.float()
            var = xf.pow(2).mean(dim=-1, keepdim=True)
            xf = xf * torch.rsqrt(var + self.eps)
            return xf.to(orig_dtype) * self.weight
        return super().rms_forward(x)


def apply_vision_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Axial 2D RoPE using the checkpoint's interleaved-pair convention.

    ``q``/``k`` are ``(tokens, heads, head_dim)`` and ``cos``/``sin`` are
    ``(tokens, head_dim // 2)``.  Adjacent head-dim pairs form complex numbers;
    multiplying by ``cos + i sin`` matches the reference ``view_as_complex``
    rope (HF conversion permutes Q/K weights, the native weights are already
    in this layout).
    """
    orig_dtype = q.dtype
    cos = cos[:, None, :].float()
    sin = sin[:, None, :].float()

    def rotate(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        re, im = xf[..., 0::2], xf[..., 1::2]
        rotated = torch.stack((re * cos - im * sin, re * sin + im * cos), dim=-1)
        return rotated.flatten(-2).to(orig_dtype)

    return rotate(q), rotate(k)


class NemoChonkVisionAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        dim = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = dim // self.num_heads
        self.scaling = self.head_dim ** -0.5
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[0]
        q = self.wq(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        k = self.wk(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        v = self.wv(hidden_states).view(seq_len, self.num_heads, self.head_dim)
        q, k = apply_vision_rope(q, k, cos, sin)
        attn = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=self.scaling,
            causal=False,
        )
        return self.wo(attn.reshape(seq_len, -1).contiguous())


class NemoChonkVisionFeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()
        hidden = int(config.hidden_size)
        inter = int(config.intermediate_size)
        self.w1 = nn.Linear(hidden, inter, bias=False)
        self.w2 = nn.Linear(inter, hidden, bias=False)
        self.w3 = nn.Linear(hidden, inter, bias=False)
        self.act = getattr(config, "hidden_act", "silu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act != "silu":
            raise ValueError(f"NemoChonk vision tower expects silu FFN, got {self.act!r}")
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class NemoChonkVisionBlock(nn.Module):

    def __init__(self, config):
        super().__init__()
        hidden = int(config.hidden_size)
        eps = float(getattr(config, "norm_eps", 1e-5))
        self.attention = NemoChonkVisionAttention(config)
        self.feed_forward = NemoChonkVisionFeedForward(config)
        self.attention_norm = VisionRMSNorm(hidden, eps=eps)
        self.ffn_norm = VisionRMSNorm(hidden, eps=eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cos=cos,
            sin=sin,
        )
        return hidden_states + self.feed_forward(self.ffn_norm(hidden_states))


class NemoChonkVisionTransformerLayers(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.layers = nn.ModuleList([
            NemoChonkVisionBlock(config)
            for _ in range(int(config.num_hidden_layers))
        ])

    def forward(self, hidden_states, cu_seqlens, max_seqlen, cos, sin):
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cos=cos,
                sin=sin,
            )
        return hidden_states


class NemoChonkVisionTransformer(nn.Module):
    """Patch embedding + transformer over packed image patch rows."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden = int(config.hidden_size)
        self.patch_size = int(config.patch_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = hidden // self.num_heads
        self.num_channels = int(config.num_channels)
        self.patch_conv = nn.Conv2d(
            self.num_channels, hidden,
            kernel_size=self.patch_size, stride=self.patch_size, bias=False)
        self.ln_pre = VisionRMSNorm(hidden, eps=float(getattr(config, "norm_eps", 1e-5)))
        self.transformer = NemoChonkVisionTransformerLayers(config)
        head_dim = self.head_dim
        inv_freq = 1.0 / (
            float(getattr(config, "rope_theta", 10000.0))
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _positions_and_rope(
        self, grid_thw: torch.Tensor, device: torch.device
    ) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
        grid = grid_thw.tolist()
        rows = []
        positions = []
        for t, h, w in grid:
            if int(t) != 1:
                raise ValueError(
                    f"NemoChonk vision tower expects image grids with t=1, got {(t, h, w)}")
            h, w = int(h), int(w)
            if h <= 0 or w <= 0:
                raise ValueError(f"invalid image grid {(t, h, w)}")
            rows.append(h * w)
            h_idx, w_idx = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij",
            )
            positions.append(torch.stack((h_idx.reshape(-1), w_idx.reshape(-1)), dim=1))
        if positions:
            positions = torch.cat(positions, dim=0)
        else:
            positions = torch.zeros((0, 2), dtype=torch.long, device=device)

        inv_freq = self.inv_freq.to(device=device)
        # Same ordering as precompute_freqs_cis_2d: h uses every other base
        # frequency, w uses the others; angles are concatenated (h part, w part).
        even, odd = inv_freq[0::2], inv_freq[1::2]
        angles = torch.cat((
            positions[:, 0].float().unsqueeze(1) * even,
            positions[:, 1].float().unsqueeze(1) * odd,
        ), dim=-1)
        cos = angles.cos()
        sin = angles.sin()

        boundaries = [0]
        for row in rows:
            boundaries.append(boundaries[-1] + row)
        cu_seqlens = torch.tensor(
            boundaries, dtype=torch.int32, device=device)
        max_seqlen = max(rows) if rows else 0
        return cu_seqlens, max_seqlen, cos, sin

    def forward(
        self, patches: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """``patches`` is ``(N_patches, C * patch_size**2)`` flattened rows."""
        rows = grid_thw.prod(-1).tolist()
        if sum(rows) != patches.shape[0]:
            raise ValueError(
                f"pixel rows {patches.shape[0]} do not match grid {rows}")
        weight = self.patch_conv.weight
        x = F.linear(
            patches.to(device=weight.device, dtype=weight.dtype),
            weight.reshape(weight.shape[0], -1),
        )
        x = self.ln_pre(x)
        cu_seqlens, max_seqlen, cos, sin = self._positions_and_rope(
            grid_thw, x.device)
        if x.shape[0] == 0:
            return x
        return self.transformer(x, cu_seqlens, max_seqlen, cos, sin)


class NemoChonkPatchMerger(nn.Module):
    """Merge ``spatial_merge_size`` x ``spatial_merge_size`` patch blocks."""

    def __init__(self, config):
        super().__init__()
        hidden = int(config.hidden_size)
        self.spatial_merge_size = int(config.spatial_merge_size)
        merge_unit = self.spatial_merge_size ** 2
        self.merging_layer = nn.Linear(hidden * merge_unit, hidden, bias=False)

    def forward(self, image_features: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        merge = self.spatial_merge_size
        hws = [(int(h), int(w)) for h, w in grid_thw[:, 1:].tolist()]
        tokens_per_image = [h * w for h, w in hws]
        if sum(tokens_per_image) != image_features.shape[0]:
            raise ValueError(
                f"vision features ({image_features.shape[0]} rows) do not match "
                f"grid {hws}")
        d = image_features.shape[-1]
        merged = []
        for (h, w), image_tokens in zip(hws, image_features.split(tokens_per_image)):
            if h % merge or w % merge:
                raise ValueError(
                    f"image patch grid {h}x{w} is not divisible by spatial_merge_size={merge}")
            image_grid = image_tokens.view(h, w, d).permute(2, 0, 1).unsqueeze(0)
            grid = F.unfold(image_grid, kernel_size=merge, stride=merge)
            merged.append(grid.view(d * merge * merge, -1).t())
        return self.merging_layer(torch.cat(merged, dim=0))


class NemoChonkVisionLanguageAdapter(nn.Module):

    def __init__(self, config, text_hidden_size: int):
        super().__init__()
        hidden = int(config.hidden_size)
        bias = bool(getattr(config, "adapter_bias", False))
        self.w_in = nn.Linear(hidden, int(text_hidden_size), bias=bias)
        self.w_out = nn.Linear(int(text_hidden_size), int(text_hidden_size), bias=bias)
        self.gelu_tanh = bool(
            getattr(config, "projector_gelu_tanh_approximate", False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w_in(x)
        x = F.gelu(x, approximate="tanh" if self.gelu_tanh else "none")
        return self.w_out(x)


def project_vision_features(model, features: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
    """Pre-projector norm -> patch merger -> language adapter."""
    if getattr(model, "pre_mm_projector_norm", None) is not None:
        features = model.pre_mm_projector_norm(features)
    if getattr(model, "patch_merger", None) is not None:
        features = model.patch_merger(features, grid_thw)
    return model.vision_language_adapter(features)


def vision_embeddings_parallel(
    model, pixel_values: torch.Tensor, grid_thw: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run the vision tower on this rank's shard of images and broadcast rows.

    Matches ``MMInputAssembler.scatter_pixels_to_ranks``: ``pixel_values`` is
    this rank's local patch rows, ``grid_thw`` is the full batch grid.  Each
    rank produces the merged features for its shard, then every rank gets the
    complete feature tensor in image order.
    """
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    vision_config = model.vision_config
    merge_unit = int(vision_config.spatial_merge_size) ** 2
    rows = grid_thw.prod(-1).tolist()
    shards = plan_shards(rows, world)
    merged_tokens = [int(r) // merge_unit for r in rows]
    cum = [0]
    for count in merged_tokens:
        cum.append(cum[-1] + count)

    dtype = model.vision_encoder.patch_conv.weight.dtype
    device = pixel_values.device
    out_hidden = int(getattr(vision_config, "out_hidden_size", 0) or 0)
    if out_hidden <= 0:
        out_hidden = int(model.vision_language_adapter.w_out.out_features)
    merged_full = torch.empty(cum[-1], out_hidden, dtype=dtype, device=device)

    mine = shards[rank]
    if mine.item_end > mine.item_start:
        local_grid = grid_thw[mine.item_start:mine.item_end]
        features = model.vision_encoder(
            pixel_values.to(device=device, dtype=dtype), local_grid)
        merged = project_vision_features(model, features, local_grid)
        merged_full[cum[mine.item_start]:cum[mine.item_end]].copy_(
            merged.to(device=device, dtype=dtype))

    if world > 1:
        for src, shard in enumerate(shards):
            start, end = cum[shard.item_start], cum[shard.item_end]
            if end > start:
                dist.broadcast(merged_full[start:end], src=src)
    return merged_full, []


def select_visible_rows(
    embeds: torch.Tensor,
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
    visible_ranges: list[tuple[int, int]] | None,
) -> torch.Tensor:
    """Restrict computed features to the rows visible in this prefill chunk."""
    if visible_ranges is None:
        return embeds
    merge_unit = int(spatial_merge_size) ** 2
    rows = (grid_thw.prod(-1) // merge_unit).tolist()
    keep = visible_row_index(rows, visible_ranges)
    if keep is None:
        return embeds
    return embeds.index_select(
        0, torch.tensor(keep, dtype=torch.long, device=embeds.device))
