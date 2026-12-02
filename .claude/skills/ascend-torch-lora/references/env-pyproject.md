# uv pyproject 模板（ascend extra）

> 复用 [[uv-env-setup]] 的规范。CANN 9.0.0 配 torch 2.10.0 + torch-npu 2.10.0。把以下存为工作目录的 `pyproject.toml`，`uv sync --extra ascend` 即可。

## 快速安装（推荐，实测 31 min → 冷装 3.7 min / 离线 1.6 min）

不要默认用官方 PyPI 裸装。910B3 实测（2026-12-02，16 MB Range GET）：

| 镜像 | 实测速度 | 备注 |
|---|---:|---|
| 清华 TUNA `https://pypi.tuna.tsinghua.edu.cn/simple` | **49.8 MB/s** | 首选完整同步源 |
| 华为云 `https://repo.huaweicloud.com/repository/pypi/simple` | 12.2 MB/s | 次选，含 torch_npu |
| 阿里云 `https://mirrors.aliyun.com/pypi/simple` | 8.2 MB/s | torch_npu 可能 404（不全） |
| 官方 `https://pypi.org/simple` | 4.3 MB/s | 仅兜底 |

关键优化：

1. **torch 优先装 PyTorch 官方 CPU wheel**：`torch==2.11.0+cpu`
   （`--index-url https://download.pytorch.org/whl/cpu --no-deps`），**148 MB、零 nvidia 依赖**。
   已实测 `torch 2.11.0+cpu + torch_npu 2.11.0` 在 910B3 上 `torch.npu.is_available()=True`、
   NPU matmul 正常。注意 PyPI 默认 aarch64 torch 是 CUDA build（420 MB），且**光加
   `--no-deps` 不够**——该 build 在 `import torch` 时会 `_preload_cuda_deps` 找
   `libcublasLt.so`，缺 nvidia 包直接 `ValueError`。所以要么用 `+cpu` wheel，要么老实装回
   ~2.8 GB nvidia 依赖。
2. **`peft`/`accelerate` 用 `--no-deps`**：二者硬依赖 torch，正常解析会展开 torch 的 METADATA
   把 nvidia 轮子又拉回来；它们其余依赖已被 transformers/torch deps 覆盖。
3. torch 真正需要的运行时小依赖仍需手动补：`filelock typing-extensions "setuptools<82"
   sympy networkx jinja2 fsspec`。
4. **wheelhouse 本地缓存**：首次 `--save-wheels` 把 wheel 落到 `../wheelhouse`，之后
   `--offline` 秒装，适合多模型批量复跑。

```bash
python scripts/env_setup.py --venv .venv \
    --torch 2.11.0 --torch-npu 2.11.0 \
    --packages "transformers==5.16.1 peft==0.20.0 accelerate matplotlib sentencepiece protobuf decorator scipy attrs psutil" \
    --wheelhouse ../wheelhouse --save-wheels
# 后续离线复用
python scripts/env_setup.py --venv .venv --wheelhouse ../wheelhouse --offline
```

选源逻辑：本地 wheelhouse 命中 → 离线；否则对候选镜像做 16 MB Range 实测（不是 ping/TTFB），
选吞吐最高者；全部 <0.5 MB/s 时回退官方。耗时明细写入 `logs/env_setup.json`。

**实测（2026-12-02，910B3，全新 venv、禁用 pip 缓存）**：

| 路径 | 总耗时 | 拆解 |
|---|---:|---|
| 冷装（含 `--save-wheels`） | **219.7 s（3.7 min）** | venv 4.7 + 测速 4.5 + torch 7.7 + deps 16.5 + rest 50.2 + peft/accel 2.7 + 存 wheel 59.9 + 验证 12.7 |
| 冷装（不存 wheel） | ~160 s（2.7 min） | 同上减去存 wheel |
| wheelhouse 离线装 | **95.3 s（1.6 min）** | 建 venv 4.7 + 安装 60 + 验证 12.7 |

镜像实测波动较大（同一台机：TUNA 6.8–50 MB/s、华为 12–30、阿里云 0.7–8、官方 0.03–4.3），
所以必须**每次实测**而不是写死。wheelhouse 288 MB，venv 1.4 GB（原 CUDA 方案 5.0 GB、无一个 nvidia 包）。

```toml
[project]
name = "<model-name>-lora-sft"
version = "0.1.0"
description = "LoRA SFT on Ascend NPU"
requires-python = ">=3.10, <3.13"
dependencies = [
    "transformers>=4.57.0",   # 须支持目标模型 model_type; qwen3_5 需 >=5.16.1
    "peft>=0.11.0",
    "accelerate>=1.0.0",
    "datasets>=2.14.0",
    "matplotlib>=3.8.0",
    "huggingface-hub>=0.20.0",
    "sentencepiece>=0.1.99",
    "protobuf>=3.20.0",
]

[project.optional-dependencies]
# CANN 9.0.0 配套: torch 2.10.0 + torch-npu 2.10.0 (含 FlashAttention 内核)
# 8.3.RC1 及更早 CANN 无 FA 编译内核(headers 有 .o 无), F.scaled_dot_product_attention 会报错
ascend = ["torch==2.10.0", "torch-npu==2.10.0"]

[tool.uv]
index-strategy = "unsafe-best-match"
python-install-mirror = "https://ghfast.top/github.com/astral-sh/python-build-standalone/releases/download"

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[[tool.uv.index]]
name = "pypi-tuna"
url = "https://pypi.tuna.tsinghua.edu.cn/simple"
explicit = false

[[tool.uv.index]]
name = "ascend-repo"
url = "https://repo.huaweicloud.com/repository/pypi/simple"
explicit = true

[tool.uv.sources]
# torch 走 PyTorch 官方完整 wheel(绝不要用 ascend-repo 的 torch, 是残缺 stub)
torch = [{ index = "pytorch-cpu", extra = "ascend" }]
# torch-npu 走华为 ascend-repo(torch_npu 官方发布渠道)
torch-npu = [{ index = "ascend-repo", extra = "ascend" }]
```

## CANN ↔ torch_npu ↔ PyTorch 版本映射（摘自 torch_npu wheel METADATA）

| CANN | torch-npu | PyTorch | 备注 |
|---|---|---|---|
| **9.0.0（推荐）** | **2.10.0** | **2.10.0** | FA 内核齐全；910C/910B/950 通用 |
| 8.5.0 | 2.10.0rc2 / 2.9.0 | 2.10.0 / 2.9.0 | 次新 |
| 8.3.RC1 | 2.8.0 / 2.7.1 / 2.6.0 | 同 | ⚠️ 无 FA 编译内核 |

> 950 系列需 torch_npu ≥ 2.12.0（torch 2.12.0）。详见 [[ascend-torch-cpt]] pitfalls #42-45。

## 安装提速

- `download.pytorch.org` 国内约 193KB/s（torch ~139MB 需 ~12min）。太慢则把 torch 的 index 换成 `pypi-tuna`（~450KB/s，镜像完整 torch wheel）。
- 跨文件系统（cache 在 `/root/.cache/uv`、venv 在 `/mnt/...`）hardlink 失败退化为 full copy，torch 解压 ~900MB 复制 5+ 分钟。设 `UV_LINK_MODE=copy` 抑制警告。耐心等 `.venv` 增长。
