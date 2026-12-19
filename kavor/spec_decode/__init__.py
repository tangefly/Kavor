"""Speculative decoding framework for Kavor.

The engine owns the model-agnostic pieces: draft/verify orchestration,
rejection sampling, target-state commit hooks, and per-request draft state.
A model opts into MTP by exposing ``mtp_forward`` / ``mtp_compute_logits``
(and optionally ``repair_linear_state`` for recurrent state) plus a depth;
future methods register through :class:`MTPModelAdapter`.
"""

from .base import MTPModelAdapter, MTPState
from .engine import SpeculativeEngine

__all__ = ["MTPModelAdapter", "MTPState", "SpeculativeEngine"]
