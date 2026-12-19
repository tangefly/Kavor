"""Shared interfaces for speculative decoding models and per-request state."""

from dataclasses import dataclass

import torch


@dataclass
class MTPState:
    """Target context rows that still need to be replayed into the draft KV.

    ``hidden`` [L, H] holds target final hidden states for positions
    ``start_pos .. start_pos + L - 1``; ``input_ids`` [L] holds the token
    following each hidden row (i.e. the MTP-shifted token stream). The next
    draft step runs the MTP head over this window before recursively drafting.
    """

    hidden: torch.Tensor
    input_ids: torch.Tensor
    start_pos: int


class MTPModelAdapter:
    """Thin model-facing adapter; future MTP models can subclass this.

    A model only needs to implement the standard hooks below (or subclass and
    override this adapter). Keeping this boundary small means the scheduler,
    cache reservation, rejection sampler and KV lifecycle remain shared across
    models.
    """

    def __init__(self, model):
        self.model = model

    def mtp_forward(self, hidden_states: torch.Tensor,
                    input_ids: torch.Tensor,
                    layer_idx: int = 0) -> torch.Tensor:
        return self.model.mtp_forward(hidden_states, input_ids, layer_idx)

    def mtp_prefill_kv(self, hidden_states: torch.Tensor,
                       input_ids: torch.Tensor,
                       layer_idx: int = 0) -> None:
        """Populate prompt KV caches when MTP outputs are not needed."""
        fn = getattr(self.model, "mtp_store_prefill_kv", None)
        if fn is not None:
            fn(hidden_states, input_ids, layer_idx)
            return
        self.mtp_forward(hidden_states, input_ids, layer_idx)

    def mtp_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.mtp_compute_logits(hidden_states)

    def repair_linear_state(self, captured_inputs: list[torch.Tensor],
                            row_indices: torch.Tensor) -> None:
        fn = getattr(self.model, "repair_linear_state", None)
        if fn is not None:
            fn(captured_inputs, row_indices)

    def repair_verify_state(self, capture_store, accept_counts,
                            linear_slot_ids, sequence_width: int) -> None:
        fn = getattr(self.model, "repair_linear_state_verify", None)
        if fn is not None:
            fn(capture_store, accept_counts, linear_slot_ids, sequence_width)
