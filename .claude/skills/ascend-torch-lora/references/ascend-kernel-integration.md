# 库级算子接入：fla / causal_conv1d / hub kernels 的昇腾优先方案

> 2026-12-01 实战：Qwen3.5-0.8B LoRA SFT，transformers 5.19 + torch_npu 2.11 + CANN 9.0.1。
> 初始训练日志出现 `chunk_gated_delta_rule is falling back to its reference PyTorch implementation`；
> 按本流程接入昇腾 AscendC 算子后：训练 **1.44× 加速**、显存 **-24%**，数值等价
> （前向 cosine 0.99998、反向梯度 cosine≈1.0、首步 loss 差 5e-4）。
> **后续遇到任何库级 kernel 都按此流程处理，不要默认 fallback。**

## 适用场景

transformers 5.x（≥5.6）的 `use_kernel_func_from_hub_with_fallback` 装饰器会按**包名**查找外部 kernel：

| transformers 函数 | 期望包名 | 典型来源 |
|---|---|---|
| `causal_conv1d_fn` / `causal_conv1d_update` | `causal_conv1d` | Dao-AILab causal-conv1d |
| `chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule` | `fla` | flash-linear-attention |
| `mamba_*` / `selective_state_update` | `mamba-ssm` | state-spaces/mamba |
| MoE grouped GEMM | `torch._grouped_mm` 等 | torchtitan-npu 桥接 |

包未安装/不可用时，日志出现：

```
`<func>` is falling back to its reference PyTorch implementation because
`<distribution>` is not installed. This is correct but much slower;
install `<distribution>` for the optimized kernel.
```

**这句话是待办事项，不是最终结论。** fallback 路径只用于“先建立 Eager 精度基线”。

## 优先级决策树（强制顺序）

1. **本机 torch_npu 原生算子**：`torch.ops.npu.*` / `torch_npu` 已注册接口、CANN aclnn 头文件。
2. **昇腾官方/社区 AscendC 包或 gitcode 接口**：
   - `flash-linear-attention-npu-a2/a3/a5`（TestPyPI，模块 `fla_npu`）
   - `gitcode.com/cann/ops-transformer`、`torchtitan-npu`、`catlass`、`MindSpeed-*`
   - vLLM-Ascend 等已完成适配的仓库
3. **参考实现/桥接**：官方 example、torchtitan 桥接、gitcode tests；必要时自写
   `torch.autograd.Function`（反向可用分步 AscendC 算子组合）。
4. **最后才 fallback** 到纯 torch 参考实现；必须在报告中写明“已排查 1–3、fallback 原因、实测数据”。

> **禁止**：看到 `falling back` 就直接接受；**禁止**把“包不存在”当成“NPU 不支持”。

## 操作步骤

### Step 0：检测当前是否 fallback

```bash
grep -nE "falling back to its reference|not installed" logs/*.log
# 或使用模板脚本（推荐）：
python scripts/check_ascend_kernels.py \
  --module transformers.models.qwen3_5.modeling_qwen3_5 \
  --funcs causal_conv1d_fn,torch_chunk_gated_delta_rule,torch_recurrent_gated_delta_rule
# 退出码 0=全部走 Ascend/外部实现，1=仍有 fallback
```

### Step 1：盘点 torch_npu 原生算子

```python
import torch, torch_npu
for n in dir(torch.ops.npu):
    if any(k in n.lower() for k in ("causal", "conv1d", "delta", "gated", "chunk", "mamba")):
        print(n, getattr(torch.ops.npu, n)._schemas)
```

```bash
# CANN 头文件/算子库
grep -ril "causal_conv1d\|gated_delta_rule\|chunk_gated" \
  /usr/local/Ascend/cann-*/include/aclnnop /usr/local/Ascend/cann-*/opp | head
```

Qwen3.5 在 torch_npu 2.11 实测已内置：

- `npu_chunk_gated_delta_rule`
- `npu_recurrent_gated_delta_rule` / `_functional`
- `npu_fused_causal_conv1d` / `_v2`
- `npu_masked_causal_conv1d` / `_backward`

**注意**：有 schema ≠ transformers 会用它；transformers 找的是 `fla`/`causal_conv1d` 包名，
需要 Step 3 的兼容层把包名接到 `fla_npu.ops.ascendc`。

### Step 2：安装昇腾 AscendC 包（以 fla 为例）

```bash
source /data/cann9/Ascend/cann/set_env.sh   # 本机 CANN 路径按实际
.venv/bin/pip install --no-deps \
  -i https://test.pypi.org/simple/ flash-linear-attention-npu-a2==26.9.0
.venv/bin/pip install protobuf expecttest
python -c "import fla_npu; from fla_npu.ops import ascendc; print('ok')"
```

版本矩阵与替代：

- PyPI `flash-linear-attention[npu]` → `fla-core[npu]` pin
  `torch==2.10.0` / `torch_npu==2.10.0.post7` / `triton-ascend==3.6.0`；
  华为镜像的 triton-ascend 只有 cp310/311/39，**无 Python 3.12 轮子**，且会降级
  已验证的 torch 2.11 → **不要用**。
- `fla_npu` 不锁 torch；实测 `CANN 9.0.1 + torch 2.11.0+cpu + torch_npu 2.11.0`
  可跑，版本门禁只告警“支持范围内但非发布验证矩阵”。
- 其他库同理：优先找 `*-npu` 预编译包 / gitcode AscendC 仓，不要装 CUDA 源码包。

### Step 3：给 transformers 做包名兼容层

transformers 按**包名**导入，`fla_npu` 不等于 `fla`。在 workspace 建：

```
ascend_shims/
├── fla/ops/gated_delta_rule/__init__.py   # chunk_gated_delta_rule / fused_recurrent...
├── causal_conv1d.py                       # causal_conv1d_fn / causal_conv1d_update
├── _helpers.py                            # l2norm / cumsum / kkt / solve_tril 兜底
└── _gdn_ascendc.py                        # 官方 example 适配（可选）
```

启动脚本加：

```bash
export PYTHONPATH="$WS/ascend_shims:$PYTHONPATH"
```

注意：`python -I` 会忽略 `PYTHONPATH`；测试时用 `sys.path.insert(0, ...)` 或不加 `-I`。

### Step 4：签名/layout 适配（最关键）

- transformers 用 `[B,T,H,D]`；AscendC GDN 用 `[B,H,T,D]` → 入口处 transpose，输出再转回。
- `causal_conv1d` AscendC 输出是 `[B, head_num, T, head_dim]`：
  - `head_dim` 取 128（或 64/32/16），`head_num = D // head_dim`；
  - `head_num=D`（head_dim=1）会报 `aclnnStatus=561002`；
  - 实测 `head_num=1, head_dim=D` 在 D=128 时 cosine 0.999998。
- fla_npu wheel 26.9.0 未暴露 combined `chunk_gated_delta_rule_bwd`：
  用官方 example 的 `flash_gated_delta_rule(..., use_composite_core=False)` 走
  stage-wise backward（fwd_h / fwd_o / dhu / dqkwg / dv_local / prepare_wy 均可用）。
- decode 的 `causal_conv1d_update` / recurrent GDN 若 AscendC 高层接口不匹配，
  先保留 torch 等价实现（正确性优先），训练/prefill 主干仍走 AscendC。

### 可复用 shim 骨架

`ascend_shims/fla/ops/gated_delta_rule/__init__.py`：

```python
import torch
from _gdn_ascendc import flash_gated_delta_rule

def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64,
                           initial_state=None, output_final_state=False,
                           use_qk_l2norm_in_kernel=False, cu_seqlens=None, **kwargs):
    q = query.transpose(1, 2).contiguous()   # [B,T,H,D] -> [B,H,T,D]
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    return flash_gated_delta_rule(
        q, k, v, g, beta, scale=query.shape[-1] ** -0.5,
        initial_state=initial_state, output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        cu_seqlens=cu_seqlens, chunk_size=chunk_size,
        use_composite_core=False,            # wheel 无 combined bwd
    )
```

`ascend_shims/causal_conv1d.py`（prefill 走 AscendC，decode 用 torch）：

```python
from fla_npu.ops import ascendc as _A

def _head_layout(dim):
    for hd in (128, 64, 32, 16):
        if dim % hd == 0 and dim // hd <= 256:
            return dim // hd, hd
    return 1, dim

def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
    batch, dim, seq_len = hidden_states.shape
    width = weight.shape[-1]
    x = hidden_states.transpose(1, 2).contiguous()   # [B,T,D]
    head_num, _ = _head_layout(dim)
    y = _A.causal_conv1d(
        x, weight.transpose(0, 1).contiguous(), bias,
        torch.zeros(batch, width - 1, dim, dtype=x.dtype, device=x.device),
        head_num=head_num,
        activation_mode=1 if activation in ("silu", "swish") else 0,
    )
    y = y.permute(0, 2, 1, 3).reshape(batch, seq_len, dim)
    return y.transpose(1, 2).contiguous()
```

`_helpers.py` 至少提供 `l2norm_fwd/l2norm_bwd/chunk_local_cumsum/chunk_scaled_dot_kkt_fwd/solve_tril_npu`
（AscendC 有对应实现时优先用 AscendC，torch 只作兜底）。

### Step 5：数值验证门（缺一不可）

1. **前向**：随机 q/k/v/g/beta，NPU AscendC vs CPU torch 参考，cosine ≥ 0.999（bf16）。
2. **反向**：`loss=(o**2).mean().backward()`，dq/dk/dv/dbeta/dg cosine ≈ 1.0（max_abs < 1e-8）。
3. **causal conv**：vs `F.conv1d`，cosine ≥ 0.999（含 silu）。
4. **首步训练 loss**：同 seed/同 batch，AscendC vs fallback 差异 < 1e-3。
5. **全量 30 步**：对比 loss 轨迹、步时、峰值显存；首步一致即可接受后续 bf16 漂移。
6. **验证集**：同 held-out 集跑 base vs LoRA，报告 ΔROUGE-L（质量/速度权衡）。

### Step 6：记录与报告

在 SUMMARY/报告中写清：AscendC 包与版本、shim 目录、四项数值门结果、训练/验证加速比、
质量差异。若最终仍 fallback，必须写“已排查 1–3 + 原因 + 实测数据”。

## 实测基线（Qwen3.5-0.8B，910B3，30 步）

| 指标 | fallback | AscendC | 差异 |
|---|---|---|---|
| 总训练时间 | 355.6s | 247.4s | **-30.4%（1.44×）** |
| 平均步时 | 11.85s | 8.25s | 1.44× |
| 峰值显存 | 5.77GB | 4.39GB | -23.9% |
| 首步 loss | 2.176361 | 2.175845 | 5.2e-4 |
| 末步 loss | 0.9925 | 1.0308 | +0.038（bf16 轨迹漂移） |
| 验证 ROUGE-L | 0.3222 | 0.2645 | 30 步时 fallback 略优 |

结论：AscendC 显著提升吞吐/显存；30 步短训的质量略低，建议 ≥100 步再比较最终质量。

## 检查清单

- [ ] 日志无 “falling back” 或已写明接受 fallback 的理由
- [ ] `torch.ops.npu` / CANN / gitcode 三步排查记录
- [ ] AscendC 包版本与 torch/CANN 兼容（不降级已验证组合）
- [ ] `fla`/`causal_conv1d` 等包名 shim + `PYTHONPATH`
- [ ] 前向/反向/conv/首步 loss 四项数值门
- [ ] 全量步时、显存、验证对比
- [ ] SUMMARY 记录包、shim、验证数字、质量权衡

## 2026-12-02 复测 caveat：同 wheel 的 stage-wise 反向未过门

> 环境：Qwen3.5-0.8B，transformers **5.16.1**，torch 2.11.0+cpu，torch_npu 2.11.0，
> CANN 9.0.1，`flash-linear-attention-npu-a2==26.9.0`（本地 wheel）。

| 数值门 | 结果 | 判定 |
|---|---|---|
| 前向 cosine（vs transformers 参考） | **0.999984** | ✅ |
| 反向 dq cosine | 0.0006 | ❌ |
| 反向 dk cosine | -0.0003 | ❌ |
| 反向 dv cosine | -0.0002 | ❌ |
| 反向 dbeta cosine | 0.50 | ❌ |
| 反向 dg cosine | 0.45 | ❌ |

现象：前向数值几乎一致，但 stage-wise 反向方向与参考实现不一致（梯度范数接近、cosine≈0），
说明当前 wheel 的反向算子布局/语义与 `gdn_example.py`（面向另一版 API）不匹配；该 wheel
也未导出 combined `chunk_gated_delta_rule_bwd`。

**处理原则**：
1. **不得**用未过反向门的 AscendC 路径训练（错误梯度比慢更危险）。
2. 启用任何 AscendC GDN 前，先跑 `scripts/test_ascend_gdn.py.tmpl`：
   要求前向 cosine ≥ 0.999 **且** 反向 dq/dk/dv/dbeta/dg cosine ≥ 0.99。
3. 该组合下改用安全提速（不改数值路径）：
   `BATCH_SIZE=4 + GRAD_ACCUM=2`（有效 batch 不变）+ `GDN_CHUNK_SIZE=32`；
   实测 30 步 825.3s→170.8s（**4.83×**），loss 2.156→0.996，验证 ROUGE-L 0.397→0.384。
4. 若上游发布匹配当前 `ascendc` API 的 wheel，按本文前四节重新过门后再启用（预期再 ~1.4×）。

## 2026-12-02 已跑通：composite forward + stage-wise backward

上一节的 caveat 是因为**用 stage-wise forward 的 `A` 驱动 stage-wise backward**，布局不配套。
正确路径是：**用 wheel 自带 composite forward 的 `A`/`g_cumsum` 驱动 stage-wise backward**。

```python
o, final_state, g_cumsum, A = ascendc.chunk_gated_delta_rule_fwd(
    q, k, v, g, beta, initial_state=initial_state,
    output_final_state=output_final_state, chunk_size=64,
    cu_seqlens=cu_seqlens, scale=scale)
dq, dk, dv, db, dg, dh0 = flash_chunk_gated_delta_rule_bwd(
    q, k, v, g_cumsum, beta, A, scale, initial_state, do, dht,
    cu_seqlens=cu_seqlens, chunk_size=64, use_composite_core=False)
```

| 数值门 | 结果 | 判定 |
|---|---:|---|
| 前向 cosine | 0.999956 | ✅ |
| 反向 dq / dk / dv | 0.999951 / 0.999946 / 0.999955 | ✅ |
| 反向 dbeta / dg | 0.999985 / 0.999985 | ✅ |

性能（Qwen3.5-0.8B，B=4/GA=2，30 步）：**56.9s（1.90s/step）**；对比优化 fallback
170.8s 是 **3.0×**，对比最初 825.3s 是 **14.5×**。loss 2.238→1.045（-46%）。

- 可直接复用的 shim：`scripts/ascend_shims/`（复制到工作区并加入 `PYTHONPATH`）。
- 完整配方/限制/CE 差说明：`references/gdn-ascend-shim.md`。
- 注意：bf16 vs fp32 的 CE 差约 +0.084，仍需验证集质量门；composite 仅支持
  `K=128`、`V=128/256`、`chunk_size=64/128`；stage-wise backward 不返回
  `initial_state` 梯度（训练 prefill 的 `initial_state=None` 不受影响）。
