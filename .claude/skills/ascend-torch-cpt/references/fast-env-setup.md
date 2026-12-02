# 快速环境搭建（镜像测速 + CPU torch + wheelhouse）

> 适用：本技能任何需要新建 venv / 补装 torch、torch_npu、transformers、peft 的 CPT 任务。
> 脚本：`scripts/env_setup.py.tmpl`（纯标准库，可用系统 python 直接运行）。
> 实测环境：910B3，CANN 9.0.1，2026-12-02。

## 为什么需要

官方 PyPI 在国内常只有 3–5 MB/s；PyPI 默认 aarch64 `torch` 是 CUDA build（420 MB），
会强拉 `cuda-toolkit` / `nvidia-*` 约 **2.8 GB**，NPU 机器上完全无用。一次裸装实测 31 min。

注意：**只给 CUDA build 加 `--no-deps` 不行**——`import torch` 会 `_preload_cuda_deps`
找 `libcublasLt.so`，缺 nvidia 包直接 `ValueError`。正确做法是装 **CPU wheel**；
这一点与 pitfalls #40 / #43 的结论一致（`+cpu` 仅表示无 CUDA kernels，NPU 后端由
`torch_npu` 注册，不影响训练）。

## 三步策略

1. **镜像实测测速**：对候选镜像做 16 MB Range GET（不是 ping/TTFB），选吞吐最高者。
   实测波动很大，必须每次实测：

   | 镜像 | 实测速度 | 备注 |
   |---|---:|---|
   | 清华 TUNA | 6.8–49.8 MB/s | 首选 |
   | 华为云 | 12–30 MB/s | 次选，`torch_npu` 完整 |
   | 阿里云 | 0.7–8 MB/s | 波动大，`torch_npu` 常 404 |
   | 官方 PyPI | 0.03–4.3 MB/s | 仅兜底（不参与测速） |

2. **torch 用 PyTorch 官方 CPU wheel**：`torch==X+cpu`
   （`--index-url https://download.pytorch.org/whl/cpu --no-deps`，约 148 MB，零 nvidia）。
   `2.10.0 / 2.11.0 / 2.12.0` 均有 cp312 aarch64 CPU wheel。
   `torch_npu` 仍从 fast mirror 装；`peft` / `accelerate` 也加 `--no-deps`
   （它们硬依赖 torch，正常解析会把 nvidia 轮子又拉回来）。再补 torch 运行时小依赖：
   `filelock typing-extensions "setuptools<82" sympy networkx jinja2 fsspec`。

3. **wheelhouse 离线复用**：首次 `--save-wheels` 缓存到 `../wheelhouse`（约 288 MB），
   后续同机多模型 `--offline` 秒装。

## 命令

```bash
# 首次（按 CANN ↔ torch_npu 版本表传版本，例如 CANN 9.0.0 用 2.10.0）
python scripts/env_setup.py --venv .venv \
    --torch 2.11.0 --torch-npu 2.11.0 \
    --packages "transformers==5.16.1 accelerate matplotlib sentencepiece protobuf decorator scipy attrs psutil" \
    --wheelhouse ../wheelhouse --save-wheels \
    --cann-env /data/cann9/Ascend/cann/set_env.sh   # 可选；不传则自动探测

# 后续离线
python scripts/env_setup.py --venv .venv --wheelhouse ../wheelhouse --offline
```

- 若目标范式需要额外依赖（`timm`、`diffusers`、`datasets` 等），继续用
  `pip install --no-deps` 单独装，避免覆盖 torch（pitfalls #114 / #117）。
- 脚本会 source CANN `set_env.sh` 后验证 `torch_npu` 导入（`transformers` 5.x 在 import
  时会探测 torch_npu，未 source CANN 会报 `libhccl.so` 缺失）。

## 实测耗时

| 路径 | 总耗时 | 说明 |
|---|---:|---|
| 优化前（官方 PyPI 裸装） | 31 min | CUDA torch + 2.8 GB nvidia |
| 冷装（含首次 `--save-wheels`） | **3.7 min** | 219.7 s |
| 冷装（不存 wheel） | ~2.7 min | — |
| wheelhouse 离线装 | **1.6 min** | 95.3 s，含建 venv 与 NPU 验证 |

venv 体积 1.4 GB（原 CUDA 方案 5.0 GB，零 nvidia 包）。耗时明细写入 `logs/env_setup.json`。

## 与其它文档的关系

- CPU build 与 NPU 无关：pitfalls #40；按 CPU index 装 torch：pitfalls #43。
- 额外依赖不要覆盖 torch：pitfalls #114（timm）/ #117（diffusers）。
- 本文对应的新坑汇总见 pitfalls #163。
