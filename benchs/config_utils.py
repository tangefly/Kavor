"""Shared ``--config`` support for benchmark scripts.

配置文件是 YAML / JSON mapping,键名对应命令行的长选项(下划线、连字符均可),
例如 ``input_len`` / ``input-len`` 都映射到 ``--input-len``。命令行上显式传入的
参数会覆盖配置文件中的同名项,因此可以一份基础配置 + 若干命令行覆盖跑多组实验。

用法::

    python benchs/decode_scaling.py --config benchs/configs/decode_scaling.example.yaml
    python benchs/decode_scaling.py -c base.yaml --label mtp1 --repeats 1
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path

# 配置文件里常见的别名 -> argparse dest。
CONFIG_ARG_ALIASES = {
    "tensor_parallel_size": "tp",
}


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-c", "--config", metavar="FILE",
        help="从 YAML/JSON 配置文件读取参数(命令行参数覆盖配置文件)")


def load_config(path: str | Path) -> dict:
    config_path = Path(os.path.expanduser(str(path)))
    if not config_path.is_file():
        raise SystemExit(f"配置文件不存在: {config_path}")
    suffix = config_path.suffix.lower()
    text = config_path.read_text(encoding="utf-8")
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"配置文件 {config_path} 不是合法 JSON: {exc}") from exc
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise SystemExit(
                "读取 YAML 配置需要 PyYAML: pip install pyyaml "
                "(或改用 .json 配置文件)") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise SystemExit(f"配置文件 {config_path} 不是合法 YAML: {exc}") from exc
    else:
        raise SystemExit(
            f"不支持的配置文件后缀 {suffix!r}: 请使用 .yaml / .yml / .json")
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SystemExit(
            f"配置文件 {config_path} 顶层必须是 mapping,当前是 {type(data).__name__}")
    return data


def _find_config_path(argv: list[str]) -> str | None:
    path = None
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in ("-c", "--config"):
            if i + 1 >= len(argv):
                raise SystemExit(f"命令行参数 {token} 缺少配置文件路径")
            path = argv[i + 1]
            i += 2
        elif token.startswith("--config="):
            path = token.split("=", 1)[1]
            i += 1
        elif token.startswith("-c="):
            path = token.split("=", 1)[1]
            i += 1
        else:
            i += 1
    return path


def _option_for(action: argparse.Action) -> str:
    for option in action.option_strings:
        if option.startswith("--"):
            return option
    return action.option_strings[0]


def _value_to_tokens(action: argparse.Action, key: str, value) -> list[str]:
    if value is None:
        return []
    option = _option_for(action)

    if action.nargs == 0:  # store_true / store_false
        if not isinstance(value, bool):
            raise SystemExit(
                f"配置文件参数 {key!r} 需要 true / false,当前是 {value!r}")
        return [option] if value else []

    if action.nargs == "?":  # 例如 --expert-profile [PATH]
        if value is False:
            return []
        if value is True or value == "":
            return [option]
        return [option, str(value)]

    if action.nargs in ("+", "*"):  # 例如 --plot-only JSON [JSON ...]
        values = value if isinstance(value, (list, tuple)) else [value]
        if not values:
            return []
        return [option, *(str(item) for item in values)]

    if action.dest == "speculative_config" and isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    elif action.dest == "concurrency" and isinstance(value, (list, tuple)):
        value = ",".join(str(item) for item in value)
    return [option, str(value)]


def parse_args_with_config(
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
    *,
    aliases: dict[str, str] | None = None,
) -> argparse.Namespace:
    """解析命令行 + 可选 ``--config`` 文件,命令行参数优先级最高。"""
    if argv is None:
        import sys
        argv = sys.argv[1:]
    argv = list(argv)

    config_path = _find_config_path(argv)
    if config_path is None:
        return parser.parse_args(argv)

    config = load_config(config_path)
    actions = {
        action.dest: action
        for action in parser._actions
        if action.dest not in (argparse.SUPPRESS, "help")
    }
    merged_aliases = {**CONFIG_ARG_ALIASES, **(aliases or {})}

    config_tokens: list[str] = []
    for raw_key, value in config.items():
        if not isinstance(raw_key, str):
            raise SystemExit(
                f"配置文件 {config_path} 的键必须是字符串,得到 {raw_key!r}")
        key = raw_key.strip().replace("-", "_")
        if key == "config":
            raise SystemExit(
                f"配置文件 {config_path} 不能包含 'config' 键")
        key = merged_aliases.get(key, key)
        action = actions.get(key)
        if action is None:
            close = difflib.get_close_matches(key, sorted(actions), n=3)
            hint = f" (是否想写 {' / '.join(close)}?)" if close else ""
            valid = ", ".join(sorted(k for k in actions if k != "config"))
            raise SystemExit(
                f"配置文件 {config_path} 有未知参数 {raw_key!r}{hint}\n"
                f"可用参数: {valid}")
        config_tokens.extend(_value_to_tokens(action, raw_key, value))

    # 配置文件参数在前、显式命令行参数在后:后者自然覆盖前者(包括 --plot-only
    # 这类可重复选项和 --label/--repeats 等标量选项)。
    return parser.parse_args(config_tokens + argv)
