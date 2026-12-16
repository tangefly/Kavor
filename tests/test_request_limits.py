"""Request admission: prompts longer than max_num_batched_tokens are chunk-prefilled.

Regression context: ``add_request`` used to reject any prompt longer than
max_num_batched_tokens, which killed long-context requests (e.g. an agent's
26k-token prompt). The same must hold for multimodal prompts: a conversation
with a single tiny image and 60k tokens of text history is still multimodal
and must be chunk-prefilled instead of rejected.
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


def test_long_multimodal_prompt_is_not_rejected():
    # CodeFly 的长会话:6.8 万 token 文本历史 + 一张小图,不能因为带图被拒
    seq = make_seq(69341, multimodal=True)
    validate_prompt_length(seq, make_config())
    assert seq.max_tokens == 64


def test_prompt_must_leave_room_for_generation():
    with pytest.raises(ValueError, match="leaves no room"):
        validate_prompt_length(make_seq(262144), make_config())


def test_max_tokens_is_clamped_to_remaining_window():
    seq = make_seq(262_000, max_tokens=4096)
    validate_prompt_length(seq, make_config())
    assert seq.max_tokens == 144
