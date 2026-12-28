"""bench --config 支持的参数解析测试(不启动引擎)。"""

import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchs.config_utils import add_config_argument, parse_args_with_config


def _make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--label", default="kavor")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--input-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=512)
    parser.add_argument("--concurrency", default="1,2")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--speculative-config", type=json.loads, default=None)
    parser.add_argument("--expert-profile", nargs="?", const="", default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--plot-only", nargs="+")
    parser.add_argument("--output")
    add_config_argument(parser)
    return parser


def _write_config(tmp_path, text, suffix=".yaml"):
    path = tmp_path / f"bench{suffix}"
    path.write_text(text, encoding="utf-8")
    return path


def test_yaml_config_and_cli_overrides(tmp_path):
    path = _write_config(tmp_path, """
model: /models/demo
input-len: 64
tensor_parallel_size: 2
concurrency: [1, 2, 4]
repeats: 1
enforce_eager: true
no_plot: false
speculative_config:
  method: mtp
  num_speculative_tokens: 2
expert_profile: true
""")
    args = parse_args_with_config(
        _make_parser(), ["--config", str(path), "--label", "override", "--repeats", "5"])
    assert args.model == "/models/demo"
    assert args.input_len == 64
    assert args.tp == 2
    assert args.concurrency == "1,2,4"
    assert args.repeats == 5  # 命令行覆盖配置
    assert args.label == "override"
    assert args.enforce_eager is True
    assert args.no_plot is False
    assert args.speculative_config == {"method": "mtp", "num_speculative_tokens": 2}
    assert args.expert_profile == ""


def test_json_config_short_flag_and_values(tmp_path):
    path = _write_config(tmp_path, json.dumps({
        "model": "/models/demo",
        "concurrency": "1,4",
        "speculative_config": '{"method":"mtp","num_speculative_tokens":1}',
        "expert_profile": "/tmp/profile.json",
        "plot_only": ["a.json", "b.json"],
        "output": "/tmp/out",
    }), suffix=".json")
    args = parse_args_with_config(_make_parser(), [f"-c={path}"])
    assert args.model == "/models/demo"
    assert args.concurrency == "1,4"
    assert args.speculative_config == {"method": "mtp", "num_speculative_tokens": 1}
    assert args.expert_profile == "/tmp/profile.json"
    assert args.plot_only == ["a.json", "b.json"]
    assert args.output == "/tmp/out"


def test_unknown_config_key_is_rejected(tmp_path):
    path = _write_config(tmp_path, "model: /models/demo\ninput_len_typo: 1\n")
    with pytest.raises(SystemExit) as excinfo:
        parse_args_with_config(_make_parser(), ["-c", str(path)])
    message = str(excinfo.value)
    assert "input_len_typo" in message
    assert str(path) in message


def test_no_config_keeps_plain_cli(tmp_path):
    args = parse_args_with_config(_make_parser(), ["--model", "/models/demo", "--tp", "2"])
    assert args.model == "/models/demo"
    assert args.tp == 2
    assert args.config is None


def test_shipped_benchmark_configs_parse():
    from benchs import decode_scaling

    configs = ROOT / "benchs" / "configs"
    args = decode_scaling.parse_args([
        "--config", str(configs / "decode_scaling.example.yaml"),
        "--tp", "1", "--label", "cli-label",
    ])
    assert args.tp == 1
    assert args.label == "cli-label"
    assert args.input_len == 1024
    assert args.concurrency == "1,2,4,8"
    assert args.max_model_len == 1024 + 128

    nano = decode_scaling.parse_args([
        "--config", str(configs / "nemochonk_nano_95b.yaml"),
    ])
    assert nano.model.endswith("NemoChonk-Nano-95B-A7B-Preview")
    assert nano.tp == 2
    assert nano.language_model_only is True
    assert nano.input_len == 65536
    assert nano.max_model_len == nano.input_len + nano.output_len
    # speculative_config 由用户在配置文件里注释/取消注释切换，这里只校验类型。
    assert nano.speculative_config is None or isinstance(nano.speculative_config, dict)
