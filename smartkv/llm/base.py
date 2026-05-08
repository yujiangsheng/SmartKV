"""LLM 后端抽象 + 内置轻量 tokenizer。

真实场景下 tokenizer 应来自模型本身（如 ``tiktoken`` / HF ``AutoTokenizer``
/ Ollama 的 ``/api/embeddings``）。这里给一个不依赖任何第三方包的实现，
保证示例在裸环境也能跑；用户可注入自己的 tokenizer。
"""

from __future__ import annotations

import abc
import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    cached_prefix_tokens: int = 0
    raw: dict = field(default_factory=dict)


class Tokenizer(abc.ABC):
    @abc.abstractmethod
    def encode(self, text: str) -> List[int]: ...

    @abc.abstractmethod
    def decode(self, tokens: Sequence[int]) -> str: ...


class SimpleTokenizer(Tokenizer):
    """以"词 / 标点"为单位的稳定哈希 tokenizer，足以驱动前缀匹配。"""

    _SPLIT = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}

    def _id(self, piece: str) -> int:
        tid = self._vocab.get(piece)
        if tid is None:
            tid = int.from_bytes(
                hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            self._vocab[piece] = tid
            self._inv[tid] = piece
        return tid

    def encode(self, text: str) -> List[int]:
        return [self._id(p) for p in self._SPLIT.findall(text)]

    def decode(self, tokens: Sequence[int]) -> str:
        return " ".join(self._inv.get(t, "?") for t in tokens)


class LLMBackend(abc.ABC):
    """LLM 后端接口。"""

    model_id: str
    num_layers: int  # 用于 KV cache 的 per-layer 策略
    bytes_per_token_per_layer: int = 4096  # 估算 KV 块大小用

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        cached_prefix_tokens: int = 0,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> LLMResponse: ...
