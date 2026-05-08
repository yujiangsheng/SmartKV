"""SmartKV 的 Web 演示前端（基于标准库 http.server，无第三方依赖）。

入口：``python -m smartkv.web``
"""

from smartkv.web.server import SmartKVWebServer, run

__all__ = ["SmartKVWebServer", "run"]
