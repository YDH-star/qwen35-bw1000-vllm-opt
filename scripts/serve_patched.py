#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""带 pad patch 的 vLLM 启动入口。

用法与 `vllm` 命令完全一致，只是多了一层 patch：

    python scripts/serve_patched.py serve <model> --served-model-name ... --port 8000

原理：`vllm serve` 的 CLI 入口是 `vllm.entrypoints.cli.main:main`，这里先 import
patch 模块（替换 `UnquantizedLinearMethod.apply`），再调同一个 main()。
两者在同一个进程里，patch 才会生效 —— 用 subprocess 调 `vllm` 是无效的。

不加这个入口时，服务行为和原来完全一样（patch 不存在）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kernels.vllm_patch  # noqa: F401,E402  必须在 vLLM 引擎创建前执行

from vllm.entrypoints.cli.main import main  # noqa: E402

if __name__ == "__main__":
    main()
