"""本地 Ollama 后端 (默认 ``qwen2.5``).

只依赖标准库 ``urllib`` —— 不引入额外包。Ollama 在 ``http://localhost:11434``
暴露 REST API。我们用 ``/api/generate`` 即可完成单轮推理；多轮拼接由上层
SmartKVAgent 负责（这正是 KV cache 优化的目标场景）。

如果环境变量 ``SMARTKV_OLLAMA_HOST`` 设置，则改用该地址。
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict

from smartkv.llm.base import LLMBackend, LLMResponse


class OllamaBackend(LLMBackend):
    def __init__(
        self,
        model_id: str = "qwen2.5",
        host: str | None = None,
        num_layers: int = 28,
        timeout: float = 120.0,
        bytes_per_token_per_layer: int = 4096,
    ) -> None:
        self.model_id = model_id
        self.host = host or os.environ.get("SMARTKV_OLLAMA_HOST", "http://localhost:11434")
        self.num_layers = num_layers
        self.timeout = timeout
        self.bytes_per_token_per_layer = bytes_per_token_per_layer

    # ---------------- public ----------------
    def generate(
        self,
        prompt: str,
        *,
        cached_prefix_tokens: int = 0,
        max_tokens: int = 256,
        temperature: float = 0.7,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        data = self._post("/api/generate", payload)
        text = data.get("response", "")
        return LLMResponse(
            text=text,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            cached_prefix_tokens=cached_prefix_tokens,
            raw=data,
        )

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=2.0) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False

    # ---------------- internal ----------------
    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.host + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:  # pragma: no cover
            raise RuntimeError(
                f"Ollama HTTP {e.code}: {e.read().decode('utf-8', 'ignore')}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"无法连接到 Ollama @ {self.host}: {e}. 请确认本地已启动 'ollama serve'."
            ) from e
        return json.loads(raw.decode("utf-8"))
