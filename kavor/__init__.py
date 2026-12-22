import os
import sys


def _prefer_env_tools() -> None:
    """Prefer tools from the active Python env over system copies.

    FlashInfer's JIT cache records compile command hashes in ninja's log, and
    different ninja versions hash commands differently. If Kavor is launched
    without the env's bin dir first on PATH (e.g. via an absolute path to the
    env's ``kavor``), ninja falls back to a system binary and rebuilds cached
    kernels such as ``topk`` from scratch.
    """
    env_bin = os.path.dirname(sys.executable)
    if not os.path.exists(os.path.join(env_bin, "ninja")):
        return
    entries = os.environ.get("PATH", "").split(os.pathsep)
    if entries and entries[0] == env_bin:
        return
    entries = [env_bin] + [entry for entry in entries if entry and entry != env_bin]
    os.environ["PATH"] = os.pathsep.join(entries)


_prefer_env_tools()

from kavor.utils.logger import setup_logging

setup_logging()

from kavor.llm import LLM
from kavor.sampling_params import SamplingParams
