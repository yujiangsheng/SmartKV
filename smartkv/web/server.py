"""SmartKV Web 服务（标准库实现）。

提供：
- ``GET  /``                 : 单页前端
- ``GET  /api/models``       : 列出本地 Ollama 模型
- ``POST /api/agent/init``   : 选择模型并初始化 SmartKVAgent
- ``POST /api/chat``         : 单轮对话（自动会话级 KV cache）
- ``GET  /api/cluster``      : 当前集群/缓存状态
- ``POST /api/demo/routing`` : 跑 cluster 路由演示（无需 Ollama）
- ``POST /api/shutdown``     : 优雅退出（"退出"按钮）
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import urllib.error
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from smartkv import SmartKVAgent
from smartkv.llm.base import LLMResponse
from smartkv.llm.ollama_client import OllamaBackend
from smartkv.routing.instance import InstanceRole


# --------------------------------------------------------------------------- #
STATIC_DIR = Path(__file__).parent / "static"


class _AgentHolder:
    """线程安全地持有当前 agent 实例。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.agent: Optional[SmartKVAgent] = None
        self.model_id: Optional[str] = None
        self.ollama_host: str = os.environ.get(
            "SMARTKV_OLLAMA_HOST", "http://localhost:11434"
        )

    def init(self, model_id: str, system_prompt: Optional[str] = None) -> SmartKVAgent:
        with self._lock:
            backend = OllamaBackend(model_id=model_id, host=self.ollama_host)
            self.agent = SmartKVAgent(
                backend=backend,
                system_prompt=system_prompt
                or "你是一名资深 LLM 系统工程师，回答简洁、要点化。",
            )
            # 给一个示范的混合架构布局（让前端能看到混合策略生效）
            self.agent.strategies.register_jamba_like(
                model_id=model_id,
                num_layers=backend.num_layers,
                attn_every=4,
            )
            # 再加 prefill / decode 实例，凸显 cache-aware routing
            self.agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
            self.agent.add_instance("decode-1", role=InstanceRole.DECODE, address="rack-1")
            self.model_id = model_id
            return self.agent

    def require(self) -> SmartKVAgent:
        with self._lock:
            if self.agent is None:
                raise RuntimeError("Agent 尚未初始化，请先在前端选择模型。")
            return self.agent


HOLDER = _AgentHolder()


# --------------------------------------------------------------------------- #
def _skills_payload() -> Dict[str, Any]:
    """SmartKV 七项核心技能的可视化清单，前端用来渲染"技能徽章"。"""
    return {
        "skills": [
            {
                "id": "tiered_offload",
                "icon": "🗄️",
                "title": "分布式三层 KV Offload",
                "summary": "RAM → NVMe SSD → 分布式 FS，自动晋升/降级，突破单机容量上限。",
                "modules": ["smartkv.kv.tiers", "smartkv.kv.pool"],
            },
            {
                "id": "hybrid_strategy",
                "icon": "🧬",
                "title": "混合架构 KV 策略",
                "summary": "Full-Attn / Sliding / SSM-Mamba / MoE / Cross-Attn 5 类层独立策略。",
                "modules": ["smartkv.kv.hybrid"],
            },
            {
                "id": "cache_aware_routing",
                "icon": "🧭",
                "title": "Cache-aware Routing",
                "summary": "全局前缀树 + 评分公式，把请求送到已经持有相关前缀的实例。",
                "modules": ["smartkv.kv.prefix", "smartkv.routing.router"],
            },
            {
                "id": "multipath_transport",
                "icon": "🚀",
                "title": "多路径数据通路",
                "summary": "NVLink 多链路 + RDMA + DualPath（prefill/decode 双侧并行装载）。",
                "modules": ["smartkv.kv.transport"],
            },
            {
                "id": "long_term_memory",
                "icon": "🧠",
                "title": "长程会话记忆",
                "summary": "历史 KV 驻留多层池；同/跨 session 同前缀均可复用。",
                "modules": ["smartkv.agent"],
            },
            {
                "id": "ollama_backend",
                "icon": "🦙",
                "title": "本地 Ollama 后端",
                "summary": "默认 qwen2.5；零三方依赖，前端可热切换任意已 pull 的模型。",
                "modules": ["smartkv.llm.ollama_client"],
            },
            {
                "id": "stress_bench",
                "icon": "📈",
                "title": "压力测试器",
                "summary": "可控并发/会话/前缀复用，给出吞吐、延迟分布、命中率与带宽。",
                "modules": ["smartkv.bench"],
            },
        ]
    }


# --------------------------------------------------------------------------- #
def _list_ollama_models(host: str) -> list[dict[str, Any]]:
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=3.0) as r:
            data = json.loads(r.read().decode("utf-8"))
        models = data.get("models") or []
        return [
            {
                "name": m.get("name") or m.get("model"),
                "size": m.get("size", 0),
                "modified_at": m.get("modified_at", ""),
            }
            for m in models
        ]
    except (urllib.error.URLError, OSError, json.JSONDecodeError):
        return []


# --------------------------------------------------------------------------- #
class SmartKVHandler(BaseHTTPRequestHandler):
    server_version = "SmartKV/0.1"

    # 静音访问日志（避免刷屏；可改成 logging）
    def log_message(self, format: str, *args: Any) -> None:
        return

    # --------- 工具 ---------
    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, relpath: str) -> None:
        path = (STATIC_DIR / relpath).resolve()
        if not str(path).startswith(str(STATIC_DIR.resolve())) or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
        }.get(path.suffix, "application/octet-stream")
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    # --------- 路由 ---------
    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send_static("index.html")
            return
        if self.path.startswith("/static/"):
            self._send_static(self.path[len("/static/") :])
            return
        if self.path == "/api/skills":
            self._send_json(_skills_payload())
            return
        if self.path == "/api/models":
            models = _list_ollama_models(HOLDER.ollama_host)
            self._send_json(
                {
                    "ollama_host": HOLDER.ollama_host,
                    "available": bool(models),
                    "models": models,
                    "current_model": HOLDER.model_id,
                }
            )
            return
        if self.path == "/api/cluster":
            try:
                summary = HOLDER.require().cluster_summary()
                self._send_json({"cluster": summary, "model": HOLDER.model_id})
            except RuntimeError as e:
                self._send_json({"error": str(e)}, status=400)
            return
        if self.path == "/api/health":
            self._send_json({"ok": True, "model": HOLDER.model_id})
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/agent/init":
            return self._handle_init()
        if self.path == "/api/chat":
            return self._handle_chat()
        if self.path == "/api/demo/routing":
            return self._handle_demo_routing()
        if self.path == "/api/stress":
            return self._handle_stress()
        if self.path == "/api/shutdown":
            return self._handle_shutdown()
        self.send_error(HTTPStatus.NOT_FOUND)

    # --------- 处理器 ---------
    def _handle_init(self) -> None:
        body = self._read_json()
        model = body.get("model") or "qwen2.5"
        sysp = body.get("system_prompt")
        try:
            HOLDER.init(model_id=model, system_prompt=sysp)
            self._send_json({"ok": True, "model": model})
        except Exception as e:  # noqa: BLE001
            self._send_json({"ok": False, "error": str(e)}, status=500)

    def _handle_chat(self) -> None:
        body = self._read_json()
        session_id = body.get("session_id") or "default"
        message = body.get("message") or ""
        max_tokens = int(body.get("max_tokens", 256))
        temperature = float(body.get("temperature", 0.7))
        try:
            agent = HOLDER.require()
        except RuntimeError as e:
            self._send_json({"ok": False, "error": str(e)}, status=400)
            return
        try:
            r = agent.chat(
                session_id, message, max_tokens=max_tokens, temperature=temperature
            )
        except Exception as e:  # noqa: BLE001
            self._send_json({"ok": False, "error": str(e)}, status=500)
            return
        self._send_json(
            {
                "ok": True,
                "text": r.text,
                "routing": {
                    "instance": r.decision.instance.instance_id,
                    "score": round(r.decision.score, 4),
                    "reason": r.decision.reason,
                    "cache_hit": r.decision.cache_hit,
                },
                "kv": {
                    "cached_prefix_tokens": r.cached_tokens,
                    "new_tokens": r.new_tokens,
                    "loaded_bytes": r.bytes_loaded,
                    "transport_bw_gbps": round(r.transfer_bandwidth_gbps, 3),
                },
                "backend": {
                    "model": agent.backend.model_id,
                    "prompt_tokens": r.backend_response.prompt_tokens,
                    "completion_tokens": r.backend_response.completion_tokens,
                },
                "cluster": agent.cluster_summary(),
            }
        )

    def _handle_demo_routing(self) -> None:
        """跑一遍 cluster routing demo（用 EchoBackend，无需 Ollama）。"""
        from smartkv.llm.base import LLMBackend

        class EchoBackend(LLMBackend):
            def __init__(self) -> None:
                self.model_id = "echo-mock:1b"
                self.num_layers = 8
                self.bytes_per_token_per_layer = 1024

            def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
                text = "回声: " + prompt[-80:][::-1]
                return LLMResponse(
                    text=text,
                    prompt_tokens=len(prompt.split()),
                    completion_tokens=len(text.split()),
                    cached_prefix_tokens=cached_prefix_tokens,
                )

        demo_agent = SmartKVAgent(
            backend=EchoBackend(),
            memory_capacity_bytes=8 * 1024 * 1024,
            nvme_capacity_bytes=64 * 1024 * 1024,
        )
        demo_agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
        demo_agent.add_instance("decode-1", role=InstanceRole.DECODE, address="rack-1")
        demo_agent.strategies.register_jamba_like("echo-mock:1b", num_layers=8, attn_every=4)

        questions = [
            "为什么 KV cache 能加速 LLM 推理？",
            "在上面的基础上，请进一步谈谈混合 attention 模型的 KV 策略。",
            "再继续：cache-aware routing 如何减少跨节点传输？",
            "最后：DualPath 和 NVLink 在 KV 装载上的协同？",
        ]
        rounds = []
        for q in questions:
            r = demo_agent.chat("session-cluster", q, max_tokens=64)
            rounds.append(
                {
                    "question": q,
                    "instance": r.decision.instance.instance_id,
                    "score": round(r.decision.score, 4),
                    "reason": r.decision.reason,
                    "cached_tokens": r.cached_tokens,
                    "new_tokens": r.new_tokens,
                    "transport_bw_gbps": round(r.transfer_bandwidth_gbps, 3),
                }
            )
        cross = demo_agent.chat("session-other", questions[0], max_tokens=32)
        self._send_json(
            {
                "ok": True,
                "rounds": rounds,
                "cross_session": {
                    "instance": cross.decision.instance.instance_id,
                    "cached_tokens": cross.cached_tokens,
                },
                "cluster": demo_agent.cluster_summary(),
            }
        )

    def _handle_stress(self) -> None:
        from smartkv.bench import StressConfig, run_stress
        from smartkv.llm.base import LLMBackend, LLMResponse

        body = self._read_json()
        backend_mode = body.get("backend_mode", "current")  # "current" | "mock"
        cfg = StressConfig(
            total_requests=int(body.get("total_requests", 64)),
            concurrency=int(body.get("concurrency", 8)),
            num_sessions=int(body.get("num_sessions", 4)),
            max_tokens=int(body.get("max_tokens", 32)),
            temperature=float(body.get("temperature", 0.7)),
        )

        if backend_mode == "mock":
            # 不走真实 LLM，便于纯压 KV/路由/传输
            class _MockBackend(LLMBackend):
                def __init__(self) -> None:
                    self.model_id = "mock-stress:1b"
                    self.num_layers = 4                       # 调小：减小单 token KV 体积
                    self.bytes_per_token_per_layer = 128      # 调小：让工作集更易驻留 RAM

                def generate(self, prompt, *, cached_prefix_tokens=0, max_tokens=256, temperature=0.7):
                    # 让回答稳定可预测：长度固定、不依赖 prompt 末尾，
                    # 这样下一轮拼出的会话历史也是确定的，前缀树命中率更高。
                    return LLMResponse(
                        text="(mock-ack)",
                        prompt_tokens=len(prompt.split()),
                        completion_tokens=2,
                        cached_prefix_tokens=cached_prefix_tokens,
                    )

            stress_agent = SmartKVAgent(
                backend=_MockBackend(),
                memory_capacity_bytes=256 * 1024 * 1024,      # 8 MB → 256 MB（贴近真实部署比例）
                nvme_capacity_bytes=2 * 1024 * 1024 * 1024,   # 64 MB → 2 GB
            )
            from smartkv.routing.instance import InstanceRole
            from smartkv.kv.hybrid import LayerStrategy, LayerKind
            stress_agent.add_instance("prefill-1", role=InstanceRole.PREFILL, address="rack-1")
            stress_agent.add_instance("decode-1", role=InstanceRole.DECODE, address="rack-1")
            # 压测专用策略：避免使用 SSM/Mamba（其 spill_tier=memory 会丢弃数据），
            # 让所有层都是 full-attention 且 spill 终点是 distributed（容量极大）。
            # - 偶数层：preferred=memory, spill=nvme         → RAM 热 + NVMe 兜底
            # - 奇数层：preferred=nvme,   spill=distributed  → NVMe 热 + 分布式兜底
            # 这样 3 个 tier 都会被填充，bytes_loaded 也能稳定统计。
            mem_first = LayerStrategy(
                kind=LayerKind.FULL_ATTENTION, block_tokens=64,
                preferred_tier="memory", spill_tier="nvme", shareable=True,
            )
            nvme_first = LayerStrategy(
                kind=LayerKind.FULL_ATTENTION, block_tokens=64,
                preferred_tier="nvme", spill_tier="distributed", shareable=True,
            )
            for layer in range(_MockBackend().num_layers):
                stress_agent.strategies.set_layer(
                    "mock-stress:1b", layer,
                    mem_first if layer % 2 == 0 else nvme_first,
                )
        else:
            try:
                stress_agent = HOLDER.require()
            except RuntimeError as e:
                self._send_json({"ok": False, "error": str(e)}, status=400)
                return

        try:
            result = run_stress(stress_agent, cfg)
        except Exception as e:  # noqa: BLE001
            self._send_json({"ok": False, "error": str(e)}, status=500)
            return
        self._send_json({"ok": True, "backend_mode": backend_mode, "result": result.to_dict()})

    def _handle_shutdown(self) -> None:
        self._send_json({"ok": True, "message": "服务正在退出..."})
        # 在另一个线程触发 shutdown，否则会自死锁
        srv = self.server

        def _stop() -> None:
            try:
                srv.shutdown()
            finally:
                pass

        threading.Thread(target=_stop, daemon=True).start()


# --------------------------------------------------------------------------- #
class SmartKVWebServer(ThreadingHTTPServer):
    daemon_threads = True


def run(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    open_browser: bool = True,
    ollama_host: Optional[str] = None,
) -> None:
    if ollama_host:
        HOLDER.ollama_host = ollama_host
    server = SmartKVWebServer((host, port), SmartKVHandler)
    url = f"http://{host}:{port}/"
    print(f"[SmartKV] Web 控制台已启动: {url}")
    print("[SmartKV] 在页面上点击「退出服务」按钮可随时停止；命令行 Ctrl+C 同样可终止。")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SmartKV] 收到 Ctrl+C，正在关闭...")
        server.shutdown()
    finally:
        server.server_close()
        print("[SmartKV] 已退出。")


def _main() -> None:
    p = argparse.ArgumentParser(description="SmartKV Web Console")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="不要自动打开浏览器")
    p.add_argument(
        "--ollama-host",
        default=None,
        help="Ollama 服务地址（默认 http://localhost:11434 或 $SMARTKV_OLLAMA_HOST）",
    )
    args = p.parse_args()
    run(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        ollama_host=args.ollama_host,
    )


if __name__ == "__main__":
    _main()
