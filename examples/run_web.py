"""一键启动 SmartKV Web 控制台。

用法：
    python examples/run_web.py
    python examples/run_web.py --port 9000 --no-browser
"""

from smartkv.web.server import _main

if __name__ == "__main__":
    _main()
