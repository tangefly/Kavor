"""Native Tekken tokenizer (Mistral v15) and chat template for Kavor.

Tekken stores a tiktoken-style byte-level BPE vocabulary (``vocab`` with
mergeable ranks) plus 1000 special tokens whose ids are their ranks (0..999);
regular vocab tokens map to ids ``1000 + rank``. Encoding uses tiktoken with
the checkpoint's regex pattern; chat rendering follows mistral-common's v15
instruct template (``[INST]``/``[SYSTEM_PROMPT]``/``[THINK]``/``[MODEL_SETTINGS]``
and ``[TOOL_CALLS]``...``[ARGS]``).

This module has no dependency on the ``mistral_common`` package (only
``tiktoken`` and the JSON file shipped with the checkpoint).
"""

import base64
import hashlib
import json
import random
import re
import string
import threading
from collections import OrderedDict
from types import SimpleNamespace

import torch

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


DEFAULT_REASONING_EFFORT = "high"
REASONING_EFFORTS = ("low", "high", "max")


def _json_dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _normalize_tool(tool: dict) -> dict:
    """OpenAI tool dict -> Mistral tool dict (mirrors Function.from_openai + dump)."""
    if not isinstance(tool, dict):
        raise ValueError(f"unsupported tool entry: {tool!r}")
    fn = dict(tool.get("function") or {})
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool function.name is required")
    description = fn.get("description")
    if description is None:
        description = ""
    parameters = fn.get("parameters")
    if parameters is None:
        parameters = {}
    # model_dump(exclude={"function": {"strict": True}}) keeps the field order
    return {
        "type": tool.get("type", "function"),
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


class TekkenTokenizer:
    """Minimal HF-tokenizer-like wrapper around a ``tekken.json`` file."""

    def __init__(self, tekken_path: str):
        if tiktoken is None:
            raise ImportError("tiktoken is required for the Tekken tokenizer")
        with open(tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data["config"]
        self.pattern = cfg["pattern"]
        self.vocab_size = int(cfg["default_vocab_size"])
        self.num_special_tokens = int(cfg["default_num_special_tokens"])
        self.version = str(cfg.get("version", "v15"))
        inner_size = self.vocab_size - self.num_special_tokens
        vocab = data["vocab"][:inner_size]
        ranks: dict[bytes, int] = {}
        for i, item in enumerate(vocab):
            if item["rank"] != i:
                raise ValueError(f"tekken vocab rank mismatch at {i}: {item['rank']}")
            ranks[base64.b64decode(item["token_bytes"])] = i
        self._init_encoding(ranks, data.get("special_tokens") or [])

    @classmethod
    def from_gguf(cls, path: str) -> "TekkenTokenizer":
        """Recover Tekken v15 byte ranks from the GGUF GPT-2 byte alphabet."""
        if tiktoken is None:
            raise ImportError("tiktoken is required for the Tekken tokenizer")
        from gguf.vocab import bytes_to_unicode

        from kavor.models.nemochonk_gguf import gguf_tokens

        tokens = gguf_tokens(path)
        self = cls.__new__(cls)
        self.version = "v15"
        self.vocab_size = len(tokens)
        self.num_special_tokens = 1000
        # tokenizer.ggml.pre = tekken-num3: split digits from the right.
        self.pattern = (
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
            r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        byte_map = {ch: b for b, ch in bytes_to_unicode().items()}
        ranks = {bytes(byte_map[ch] for ch in s): i
                 for i, s in enumerate(tokens[self.num_special_tokens:])}
        special = [{"rank": i, "token_str": s, "is_control": s not in ("[THINK]", "[/THINK]")}
                   for i, s in enumerate(tokens[:self.num_special_tokens])]
        self._init_encoding(ranks, special)
        return self

    def _init_encoding(self, ranks, special_tokens):
        self._ranks = ranks
        self._model = tiktoken.Encoding(
            name="tekken", pat_str=self.pattern, mergeable_ranks=ranks,
            special_tokens={})

        if len(special_tokens) < self.num_special_tokens:
            for i in range(len(special_tokens), self.num_special_tokens):
                special_tokens.append(
                    {"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True})
        self._special = [None] * self.num_special_tokens
        self._special_rev: dict[str, int] = {}
        self._special_is_control: dict[int, bool] = {}
        for item in special_tokens:
            rank = int(item["rank"])
            s = item["token_str"]
            self._special[rank] = s
            self._special_rev[s] = rank
            self._special_is_control[rank] = bool(item.get("is_control", True))
        self._special_re = re.compile(
            "(" + "|".join(
                re.escape(s) for s in sorted(self._special_rev, key=len, reverse=True)
            ) + ")")

        self.bos_token_id = self.get_special_token("<s>")
        self.eos_token_id = self.get_special_token("</s>")
        self.pad_token_id = self.get_special_token("<pad>")
        self.unk_token_id = self.get_special_token("<unk>")
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"
        self.all_special_tokens = [s for s in self._special if s is not None]
        self.added_tokens_decoder = {
            i: SimpleNamespace(content=s, special=True)
            for i, s in enumerate(self._special) if s is not None
        }
        self.all_special_ids = list(range(self.num_special_tokens))
        # Per-message token cache: long conversations resend the full history
        # every turn, and most messages are unchanged.  Bounded by entry count
        # and total cached tokens.
        self._msg_cache = OrderedDict()
        self._msg_cache_tokens = 0
        self._msg_cache_lock = threading.Lock()

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "TekkenTokenizer":
        import os
        return cls(os.path.join(model_dir, "tekken.json"))

    def get_special_token(self, s: str) -> int:
        return self._special_rev[s]

    def has_special_token(self, s: str) -> bool:
        return s in self._special_rev

    # ---------------- base BPE encode/decode ----------------

    def _encode_base(self, text: str) -> list[int]:
        if not text:
            return []
        return [t + self.num_special_tokens for t in self._model.encode(text)]

    def _encode_special_aware(self, text: str) -> list[int]:
        out: list[int] = []
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                out.extend(self._encode_base(text[pos:m.start()]))
            out.append(self._special_rev[m.group(1)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_base(text[pos:]))
        return out

    def encode(self, text: str, add_special_tokens: bool = True,
               bos: bool | None = None, eos: bool = False) -> list[int]:
        if bos is not None:
            add_special_tokens = bos
        ids = self._encode_special_aware(text)
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        if eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        pieces: list[str] = []
        buf: list[int] = []

        def flush():
            if buf:
                pieces.append(self._model.decode(buf))
                buf.clear()

        for tid in token_ids:
            tid = int(tid)
            if tid < 0:
                continue
            if tid < self.num_special_tokens:
                flush()
                if not skip_special_tokens:
                    s = self._special[tid]
                    if s is not None:
                        pieces.append(s)
            elif tid < self.vocab_size:
                buf.append(tid - self.num_special_tokens)
        flush()
        return "".join(pieces)

    def __call__(self, text, return_tensors: str | None = None, **kwargs):
        if isinstance(text, list):
            batch = [self._encode_special_aware(t) for t in text]
            if return_tensors == "pt":
                length = max(len(x) for x in batch)
                pad = self.pad_token_id
                padded = [x + [pad] * (length - len(x)) for x in batch]
                return {"input_ids": torch.tensor(padded, dtype=torch.long)}
            return {"input_ids": batch}
        ids = self._encode_special_aware(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    # ---------------- chat template (Mistral v15) ----------------

    def _settings_tokens(self, reasoning_effort) -> list[int]:
        effort = reasoning_effort
        if effort is None:
            effort = DEFAULT_REASONING_EFFORT
        effort = str(effort).strip().lower()
        if effort in ("xhigh", "maximum"):
            effort = "max"
        if effort not in REASONING_EFFORTS:
            effort = DEFAULT_REASONING_EFFORT
        payload = _json_dumps({"reasoning_effort": effort})
        return [
            self.get_special_token("[MODEL_SETTINGS]"),
            *self._encode_base(payload),
            self.get_special_token("[/MODEL_SETTINGS]"),
        ]

    @staticmethod
    def _content_to_chunks(content, reasoning=None):
        """Normalize message content to a list of ('text'|'think', text, closed)."""
        chunks = []
        if isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    chunks.append(("text", item, True))
                elif isinstance(item, dict):
                    ctype = item.get("type")
                    if ctype in ("text", None) and "text" in item:
                        chunks.append(("text", item.get("text") or "", True))
                    elif "text" in item and ctype is None:
                        chunks.append(("text", item.get("text") or "", True))
                    elif ctype in ("thinking", "think", "reasoning"):
                        text = item.get("thinking", item.get("text", "")) or ""
                        closed = bool(item.get("closed", True))
                        chunks.append(("think", text, closed))
                    elif ctype in ("image", "image_url", "input_image"):
                        chunks.append(("image", "", True))
                    elif ctype in ("video", "video_url", "audio", "input_audio"):
                        raise ValueError("NemoChonk 只支持图片输入,不支持视频/音频")
                    else:
                        raise ValueError(f"unsupported content chunk: {item!r}")
                else:
                    raise ValueError(f"unsupported content chunk: {item!r}")
        elif content is not None:
            chunks.append(("text", str(content), True))
        if reasoning is not None:
            # top-level reasoning_content is prepended as a closed ThinkChunk
            chunks.insert(0, ("think", str(reasoning), True))
        return chunks

    _MSG_CACHE_MAX_ENTRIES = 256
    _MSG_CACHE_MAX_TOKENS = 2_000_000

    def _message_cache_key(self, chunks, role: str) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(role.encode("utf-8"))
        h.update(str(getattr(self, "image_token_id", None)).encode("utf-8"))
        for kind, text, closed in chunks:
            h.update(kind.encode("utf-8"))
            h.update(b"\x01" if closed else b"\x00")
            h.update(str(len(text)).encode("ascii"))
            h.update(text.encode("utf-8", "surrogatepass"))
        return h.digest()

    def _chunks_tokens(self, chunks, role: str) -> list[int]:
        cache = getattr(self, "_msg_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._msg_cache = cache
            self._msg_cache_tokens = 0
            self._msg_cache_lock = threading.Lock()
        key = self._message_cache_key(chunks, role)
        with self._msg_cache_lock:
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached

        out: list[int] = []
        text_acc: list[str] = []

        def flush_text():
            if text_acc:
                text = "".join(text_acc)
                if role == "assistant":
                    text = text.rstrip(" ")
                out.extend(self._encode_base(text))
                text_acc.clear()

        for kind, text, closed in chunks:
            if kind == "text":
                text_acc.append(text)
            elif kind == "image":
                flush_text()
                out.append(self._image_placeholder_id())
            else:
                flush_text()
                out.append(self.get_special_token("[THINK]"))
                out.extend(self._encode_base(text))
                if closed:
                    out.append(self.get_special_token("[/THINK]"))
        flush_text()
        if len(out) <= self._MSG_CACHE_MAX_TOKENS:
            with self._msg_cache_lock:
                old = cache.get(key)
                if old is None:
                    cache[key] = list(out)
                    self._msg_cache_tokens += len(out)
                    while (len(cache) > self._MSG_CACHE_MAX_ENTRIES
                           or self._msg_cache_tokens > self._MSG_CACHE_MAX_TOKENS):
                        _, evicted = cache.popitem(last=False)
                        self._msg_cache_tokens -= len(evicted)
        return out

    def _image_placeholder_id(self) -> int:
        """图像块在 token ids 里先占一个 [IMG],由 processor 展开成整块网格。"""
        token_id = getattr(self, "image_token_id", None)
        if token_id is not None:
            return int(token_id)
        if self.has_special_token("[IMG]"):
            return self.get_special_token("[IMG]")
        raise ValueError("tokenizer has no [IMG] special token for image input")

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        tools: list[dict] | None = None,
        reasoning_effort=None,
        **kwargs,
    ):
        if add_generation_prompt and continue_final_message:
            raise ValueError(
                "Cannot set both add_generation_prompt and continue_final_message")
        if add_generation_prompt and messages and messages[-1].get("role") == "assistant":
            raise ValueError(
                "Cannot set add_generation_prompt=True when the last message is "
                "from the assistant; use continue_final_message instead")

        tokens: list[int] = [self.bos_token_id]
        first_user_seen = False

        for msg in messages:
            role = msg.get("role")
            if role == "developer":
                role = "system"
            content = msg.get("content")
            if role == "system":
                chunks = self._content_to_chunks(content)
                tokens.append(self.get_special_token("[SYSTEM_PROMPT]"))
                tokens.extend(self._chunks_tokens(chunks, "system"))
                tokens.append(self.get_special_token("[/SYSTEM_PROMPT]"))
            elif role == "user":
                chunks = self._content_to_chunks(content)
                # mistral-common's v15 encoder passes force_img_first=True:
                # [text, ..., image] with only text before it becomes
                # [image, text, ...] (the trailing image moves to the front).
                if (len(chunks) >= 2 and chunks[-1][0] == "image"
                        and all(kind == "text" for kind, _, _ in chunks[:-1])):
                    chunks = [chunks[-1], *chunks[:-1]]
                prefix: list[int] = []
                if not first_user_seen:
                    if tools:
                        tools_json = _json_dumps([_normalize_tool(t) for t in tools])
                        prefix.extend([
                            self.get_special_token("[AVAILABLE_TOOLS]"),
                            *self._encode_base(tools_json),
                            self.get_special_token("[/AVAILABLE_TOOLS]"),
                        ])
                    prefix.extend(self._settings_tokens(reasoning_effort))
                    first_user_seen = True
                tokens.extend(prefix)
                tokens.append(self.get_special_token("[INST]"))
                tokens.extend(self._chunks_tokens(chunks, "user"))
                tokens.append(self.get_special_token("[/INST]"))
            elif role == "assistant":
                reasoning = msg.get("reasoning_content")
                if reasoning is None:
                    reasoning = msg.get("reasoning")
                chunks = self._content_to_chunks(content, reasoning)
                tokens.extend(self._chunks_tokens(chunks, "assistant"))
                tool_calls = msg.get("tool_calls") or []
                for call in tool_calls:
                    fn = call.get("function") or call
                    name = fn.get("name") or ""
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            pass
                    tokens.append(self.get_special_token("[TOOL_CALLS]"))
                    tokens.extend(self._encode_base(str(name)))
                    tokens.append(self.get_special_token("[ARGS]"))
                    args_str = args if isinstance(args, str) else _json_dumps(args)
                    tokens.extend(self._encode_base(args_str))
                if not continue_final_message:
                    tokens.append(self.eos_token_id)
            elif role == "tool":
                chunks = self._content_to_chunks(content)
                tokens.append(self.get_special_token("[TOOL_RESULTS]"))
                tokens.extend(self._chunks_tokens(chunks, "tool"))
                tokens.append(self.get_special_token("[/TOOL_RESULTS]"))
            else:
                raise ValueError(f"unknown message role: {role!r}")

        if tokenize:
            return tokens
        return self.decode(tokens, skip_special_tokens=False)

    @staticmethod
    def random_tool_call_id() -> str:
        alphabet = string.ascii_letters + string.digits
        return "".join(random.choices(alphabet, k=9))
