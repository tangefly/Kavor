"""Request admission: text prompts may chunk-prefill, multimodal prompts must fit in one step.

Regression context: ``add_request`` used to reject any prompt longer than
max_num_batched_tokens, which killed long-context text requests (e.g. an
agent's 26k-token prompt).
"""

from types import SimpleNamespace

import pytest

from kavor.engine.llm_engine import validate_prompt_length


def make_seq(prompt_len, *, max_tokens=64, multimodal=False):
    return SimpleNamespace(
        num_prompt_tokens=prompt_len,
        max_tokens=max_tokens,
        is_multimodal=multimodal,
    )


def make_config(**overrides):
    values = dict(max_num_batched_tokens=16384, max_model_len=262144)
    values.update(overrides)
    return SimpleNamespace(**values)


def test_long_text_prompt_is_allowed_and_keeps_max_tokens():
    # 26k-token text prompt with a 16k budget: the Scheduler should chunk it
    seq = make_seq(26696)
    validate_prompt_length(seq, make_config())
    assert seq.max_tokens == 64


def test_text_prompt_beyond_one_batch_budget_is_not_rejected():
    seq = make_seq(100_000)
    validate_prompt_length(seq, make_config())
    assert seq.max_tokens == 64


def test_multimodal_prompt_within_budget_is_allowed():
    seq = make_seq(16000, multimodal=True)
    validate_prompt_length(seq, make_config())


def test_oversized_multimodal_prompt_is_rejected():
    with pytest.raises(ValueError, match="multimodal prefill is not chunked"):
        validate_prompt_length(make_seq(20000, multimodal=True), make_config())


def test_prompt_must_leave_room_for_generation():
    with pytest.raises(ValueError, match="leaves no room"):
        validate_prompt_length(make_seq(262144), make_config())


def test_max_tokens_is_clamped_to_remaining_window():
    seq = make_seq(262_000, max_tokens=4096)
    validate_prompt_length(seq, make_config())
    assert seq.max_tokens == 144
