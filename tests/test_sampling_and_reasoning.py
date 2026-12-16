"""OpenAI 请求参数解析:模型 generation_config 默认值、reasoning 控制透传。"""

from types import SimpleNamespace

import torch

from kavor.interface.openai.api_server import (
    build_template_kwargs,
    resolve_sampling_defaults,
    to_sampling_params,
)
from kavor.interface.openai.request import ChatCompletionRequest, GenerateRequest
from kavor.interface.cli import add_server_args
from kavor.engine.model_runner import ModelRunner


def make_args(**overrides):
    values = dict(
        temperature=None, top_p=None, top_k=None, min_p=None,
        repetition_penalty=None, presence_penalty=None, frequency_penalty=None,
        max_model_len=4096, default_chat_template_kwargs=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def make_engine(gen_config):
    return SimpleNamespace(
        config=SimpleNamespace(generation_config=gen_config))


def test_sampling_defaults_come_from_generation_config():
    gen = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    defaults = resolve_sampling_defaults(make_args(), make_engine(gen))
    assert defaults["temperature"] == 1.0
    assert defaults["top_p"] == 0.95
    assert defaults["top_k"] == 20
    assert defaults["min_p"] == 0.0
    assert defaults["repetition_penalty"] == 1.0


def test_cli_values_override_generation_config():
    gen = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    args = make_args(temperature=0.0, top_p=0.8, top_k=50)
    defaults = resolve_sampling_defaults(args, make_engine(gen))
    assert defaults["temperature"] == 0.0
    assert defaults["top_p"] == 0.8
    assert defaults["top_k"] == 50


def test_do_sample_false_defaults_to_greedy():
    gen = {"do_sample": False, "temperature": 0.7, "top_p": 0.9}
    defaults = resolve_sampling_defaults(make_args(), make_engine(gen))
    assert defaults["temperature"] == 0.0
    assert defaults["top_p"] == 0.9


def test_missing_generation_config_keeps_old_defaults():
    defaults = resolve_sampling_defaults(make_args(), SimpleNamespace(config=None))
    assert defaults == {
        "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }


def test_request_sampling_params_override_defaults():
    gen = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}],
        temperature=0.0, top_p=0.8, top_k=10, min_p=0.05,
        repetition_penalty=1.1, presence_penalty=0.5,
        frequency_penalty=0.25, max_completion_tokens=123)
    params = to_sampling_params(req, make_args(), make_engine(gen))
    assert params.temperature == 0.0
    assert params.top_p == 0.8
    assert params.top_k == 10
    assert params.min_p == 0.05
    assert params.repetition_penalty == 1.1
    assert params.presence_penalty == 0.5
    assert params.frequency_penalty == 0.25
    assert params.max_tokens == 123
    assert params.has_penalties


def test_request_without_sampling_uses_generation_config():
    gen = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}])
    params = to_sampling_params(req, make_args(), make_engine(gen))
    assert params.temperature == 1.0
    assert params.top_p == 0.95
    assert params.top_k == 20
    assert not params.has_penalties


def test_async_engine_wrapper_config_is_resolved():
    gen = {"do_sample": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
    async_engine = SimpleNamespace(engine=make_engine(gen))
    defaults = resolve_sampling_defaults(make_args(), async_engine)
    assert defaults["temperature"] == 1.0
    assert defaults["top_k"] == 20


def test_generate_request_supports_sampling_fields():
    req = GenerateRequest(prompt="hi", top_p=0.8, top_k=10, min_p=0.1,
                          repetition_penalty=1.2)
    params = to_sampling_params(req, make_args(), None)
    assert params.top_p == 0.8 and params.top_k == 10
    assert params.min_p == 0.1 and params.repetition_penalty == 1.2


def test_cli_server_sampling_defaults_are_none_for_model_config():
    import argparse
    parser = argparse.ArgumentParser()
    add_server_args(parser)
    args = parser.parse_args(["model"])
    assert args.temperature is None
    assert args.top_p is None and args.top_k is None and args.min_p is None


def test_reasoning_effort_from_zcode_body():
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "enabled"}, enable_thinking=True,
        reasoning_effort="xhigh", reasoning={"effort": "xhigh"})
    assert build_template_kwargs(req, make_args()) == {
        "reasoning_effort": "xhigh"}


def test_reasoning_effort_none_maps_off():
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "disabled"}, enable_thinking=False,
        reasoning_effort="none")
    assert build_template_kwargs(req, make_args()) == {
        "reasoning_effort": "off"}


def test_enable_thinking_when_no_effort():
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}],
        enable_thinking=False)
    assert build_template_kwargs(req, make_args()) == {
        "enable_thinking": False}
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "enabled"})
    assert build_template_kwargs(req, make_args()) == {
        "enable_thinking": True}


def test_chat_template_kwargs_override_reasoning_fields():
    args = make_args(default_chat_template_kwargs={"reasoning_effort": "low"})
    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="xhigh",
        chat_template_kwargs={"reasoning_effort": "high"})
    assert build_template_kwargs(req, args) == {"reasoning_effort": "high"}


# ---------------------------------------------------------------------------
# Penalty helpers (model_runner)
# ---------------------------------------------------------------------------

def _penalty_runner(vocab_start=0):
    runner = ModelRunner.__new__(ModelRunner)
    runner.sampler = SimpleNamespace(vocab_start=vocab_start)
    runner._penalty_state = {}
    runner._penalty_step = 0
    runner.config = SimpleNamespace(max_num_seqs=8)
    return runner


def test_penalties_apply_repetition_presence_frequency_locally():
    runner = _penalty_runner(vocab_start=0)
    runner._penalty_state[1] = {
        "seen": {0, 1, 2},
        "output_counts": {1: 2, 2: 1},
        "last_seen": 0,
    }
    seq = SimpleNamespace(
        seq_id=1, repetition_penalty=1.5,
        presence_penalty=0.5, frequency_penalty=0.25)
    logits = torch.zeros(1, 4)
    runner._apply_penalties(logits, [seq])
    # token0: only repetition (0 -> 0); token1: presence .5 + freq .5 = 1.0
    # token2: presence .5 + freq .25 = .75; token3: untouched
    torch.testing.assert_close(
        logits[0], torch.tensor([0.0, -1.0, -0.75, 0.0]))


def test_penalty_state_only_updates_generated_tokens():
    runner = _penalty_runner()
    runner.config = SimpleNamespace(max_num_seqs=8)
    seq = SimpleNamespace(
        seq_id=1, token_ids=[10, 11, 12], num_prompt_tokens=2, num_tokens=3,
        num_cached_tokens=0, num_scheduled_tokens=3,
        repetition_penalty=1.2, presence_penalty=0.0,
        frequency_penalty=0.0)
    runner._refresh_penalty_state([seq], is_prefill=True)
    # intermediate prefill chunk: token is not appended by scheduler, don't count
    seq.num_cached_tokens = 0
    seq.num_scheduled_tokens = 2
    runner._update_penalty_state([seq], [99], is_prefill=True)
    assert 99 not in runner._penalty_state[1]["seen"]
    # final chunk emits token 99
    seq.num_scheduled_tokens = 3
    runner._update_penalty_state([seq], [99], is_prefill=True)
    assert 99 in runner._penalty_state[1]["seen"]
    assert runner._penalty_state[1]["output_counts"] == {12: 1, 99: 1}


def test_needs_full_vocab_sampling_rules():
    make = lambda **kw: SimpleNamespace(
        temperature=kw.get("temperature", 1.0),
        top_p=kw.get("top_p", 1.0),
        top_k=kw.get("top_k", 0))
    assert not ModelRunner._needs_full_vocab_sampling(make(top_k=20, top_p=0.95))
    assert not ModelRunner._needs_full_vocab_sampling(make(top_k=0, top_p=0.9, temperature=0.0))
    assert ModelRunner._needs_full_vocab_sampling(make(top_k=0, top_p=0.9))
    assert ModelRunner._needs_full_vocab_sampling(make(top_k=1000, top_p=1.0))
    assert not ModelRunner._needs_full_vocab_sampling(make(top_k=0, top_p=1.0, min_p=0.1))
