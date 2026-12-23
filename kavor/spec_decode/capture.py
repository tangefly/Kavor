"""Persistent buffers for GDP verify/repair replay under CUDA graphs."""

import torch


class GDPCaptureStore:
    """Layer-indexed copies of the GDP verify projections.

    Verify computes each GDP layer's raw q/k/v projection (before the causal
    conv), post-conv q/k/v, log-decay ``g`` and sigmoid ``beta``. Keeping these
    in fixed buffers lets the acceptance repair update both conv and recurrent
    state with two small Triton kernels per layer instead of re-projecting all
    32 GDP layers.
    """

    def __init__(self, num_layers: int, max_rows: int, conv_dim: int,
                 num_heads: int, num_householder: int, device,
                 mixed_width: int | None = None):
        self.num_layers = num_layers
        self.max_rows = max_rows
        self.conv_dim = conv_dim
        self.mixed_width = int(mixed_width) if mixed_width else conv_dim
        self.num_heads = num_heads
        self.num_householder = num_householder
        self.device = device
        bf16 = torch.bfloat16
        fp32 = torch.float32
        # ``mixed`` may hold the full fused qkvg projection (conv_dim + gate
        # output_dim) so the verify GEMM writes straight into it and no copy
        # is needed.  ``layer_qkvg`` exposes the full width; ``layer_mixed``
        # the leading conv_dim columns.
        self.mixed = torch.empty((num_layers, max_rows, self.mixed_width),
                                 dtype=bf16, device=device)
        self.qkv = torch.empty((num_layers, max_rows, conv_dim),
                               dtype=bf16, device=device)
        self.g = torch.empty((num_layers, max_rows, num_heads),
                             dtype=fp32, device=device)
        self.beta = torch.empty(
            (num_layers, max_rows, num_heads * num_householder),
            dtype=fp32, device=device)
        self._graphs = {}

    def capture(self, layer_idx: int, mixed: torch.Tensor,
                conv_out: torch.Tensor, g: torch.Tensor,
                beta: torch.Tensor) -> None:
        T = mixed.shape[0]
        assert T <= self.max_rows, (T, self.max_rows)
        self.mixed[layer_idx, :T, :self.conv_dim].copy_(mixed)
        self.qkv[layer_idx, :T].copy_(conv_out)
        self.g[layer_idx, :T].copy_(g)
        self.beta[layer_idx, :T].copy_(beta.reshape(T, -1))

    def layer_mixed(self, layer_idx: int, rows: int) -> torch.Tensor:
        return self.mixed[layer_idx, :rows, :self.conv_dim]

    def layer_qkvg(self, layer_idx: int, rows: int) -> torch.Tensor:
        return self.mixed[layer_idx, :rows]

    def layer_qkv(self, layer_idx: int, rows: int) -> torch.Tensor:
        return self.qkv[layer_idx, :rows]

    def layer_g(self, layer_idx: int, rows: int) -> torch.Tensor:
        return self.g[layer_idx, :rows]

    def layer_beta(self, layer_idx: int, rows: int) -> torch.Tensor:
        return self.beta[layer_idx, :rows]
