"""KV cache 的核心数据结构。

一个 KVEntry 表示某个 (model, layer, token-prefix) 上的 KV 张量块。
为了在没有真实 GPU/Tensor 后端时也可工作，张量内容用 ``bytes`` 表示
（可以是序列化的 fp16/bf16 数据）。真实集成时把 ``blob`` 替换成
GPU buffer / DLPack capsule 即可。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Sequence, Tuple


def hash_tokens(tokens: Sequence[int]) -> str:
    """对 token 序列计算稳定哈希，用作 KV 块标识的一部分。"""
    h = hashlib.blake2b(digest_size=16)
    for t in tokens:
        h.update(int(t).to_bytes(4, "little", signed=False))
    return h.hexdigest()


@dataclass(frozen=True)
class KVKey:
    """KV 缓存项的逻辑键。

    Attributes:
        model_id: 例如 ``"qwen2.5:7b"``，区分不同模型的 KV。
        layer_id: Transformer 层编号。
        prefix_hash: 该块覆盖的 token 前缀的哈希。
        block_index: 同一前缀内的块下标（支持分块 KV）。
    """

    model_id: str
    layer_id: int
    prefix_hash: str
    block_index: int = 0

    def as_str(self) -> str:
        return f"{self.model_id}|L{self.layer_id}|{self.prefix_hash}|B{self.block_index}"


@dataclass
class KVEntry:
    """一个 KV cache 块。"""

    key: KVKey
    blob: bytes
    num_tokens: int
    # 该块对应的 token 序列（仅前几十个用于调试，可为空以节省内存）
    token_sample: Tuple[int, ...] = field(default_factory=tuple)
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    hits: int = 0

    @property
    def size_bytes(self) -> int:
        return len(self.blob)

    def touch(self) -> None:
        self.last_access = time.time()
        self.hits += 1
