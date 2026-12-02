# Qwen3.5 GDN 的 AscendC 训练 shim（composite forward + stage-wise backward）

> 2026-12-02 实测：Qwen3.5-0.8B LoRA SFT，910B3，CANN 9.0.1，torch/torch_npu 2.11.0，
> transformers 5.16.1，`flash-linear-attention-npu-a2==26.9.0`（本地 wheel）。

## 1. 核心结论

当前 wheel 的 **combined `chunk_gated_delta_rule_bwd` 不存在**，只能 stage-wise 反向。
但 **stage-wise 前向产出的 `A` 与当前 wheel 的反向算子不配套**：用它做反向时
`dq/dk/dv` cosine≈0，或在 `aclnnChunkBwdDvLocal` 报 `aclnnStatus=161001`。

**正确做法**：用 wheel 自带的 **composite forward** 生成 `o / g_cumsum / A`，再用
**stage-wise backward** 反传。composite forward 的 `A`（`[B,Hv,T,chunk]`, bf16）和
`g_cumsum`（`[B,T,Hv]`, fp32）正是当前反向算子期望的布局。

```python
o, final_state, g_cumsum, A = ascendc.chunk_gated_delta_rule_fwd(
    q, k, v, g, beta,
    initial_state=initial_state,
    output_final_state=output_final_state,
    chunk_size=64,          # composite 仅支持 64/128
    cu_seqlens=cu_seqlens,
    scale=scale,
)
# backward:
dq, dk, dv, db, dg, dh0 = flash_chunk_gated_delta_rule_bwd(
    q, k, v, g_cumsum, beta, A, scale, initial_state, do, dht,
    cu_seqlens=cu_seqlens, chunk_size=64, use_composite_core=False,
)
```

shim 模板已随 skill 提供：

```
scripts/ascend_shims/
├── _triton_stub.py.tmpl          # fla_npu.ops.triton 的 pure-torch stub（wheel 不带 triton）
├── causal_conv1d.py.tmpl         # F.conv1d 参考实现（conv 开销小，保正确性）
└── fla/
    ├── __init__.py.tmpl          # 注入 stub + 导出 chunk/fused_recurrent
    ├── _gdn_autograd.py.tmpl     # composite fwd + stage-wise bwd 的 autograd.Function
    └── _gdn_ascendc.py.tmpl      # 上游 example 的 stage-wise 反向实现（已适配缺失符号）
```

## 2. 启用方式

```bash
WS=/path/to/your-lora-ws
cp -r <skill>/scripts/ascend_shims "$WS/ascend_shims"
# 去掉 .tmpl 后缀
find "$WS/ascend_shims" -name '*.tmpl' -exec sh -c 'mv "$1" "${1%.tmpl}"' _ {} \;
export PYTHONPATH="$WS/ascend_shims:${PYTHONPATH}"
export GDN_CHUNK_SIZE=0     # shim 内部固定 composite chunk_size=64
# 然后正常启动 scripts/lora_train.py（BATCH_SIZE/GRAD_ACCUM 可继续调）
```

> `GDN_CHUNK_SIZE=32` 只对 fallback 参考实现有效；AscendC composite 只支持 64/128，
> shim 会自动把非 64/128 的取值纠正为 64。

## 3. 数值门（缺一不可）

| 项目 | 结果（2026-12-02） | 判定 |
|---|---:|---|
| 前向 cosine | **0.999956** | ✅ |
| 反向 dq cosine | **0.999951** | ✅ |
| 反向 dk cosine | **0.999946** | ✅ |
| 反向 dv cosine | **0.999955** | ✅ |
| 反向 dbeta cosine | **0.999985** | ✅ |
| 反向 dg cosine | **0.999985** | ✅ |

注意：composite forward 与 stage-wise backward 必须**分别验证**；只过前向不代表反向可用。
使用 `scripts/test_ascend_gdn.py.tmpl` 复验（它按 transformers 参考实现对比）。

### 已知数值差

shim 内部为 bf16，transformers 参考实现内部为 fp32。固定 batch、同一权重下：

| 指标 | 参考 fp32 | shim bf16 | 差异 |
|---|---:|---:|---:|
| CE loss | 2.2369 | 2.3210 | **+0.084** |
| logits cosine | — | — | 0.985 |

这是 bf16 vs fp32 的固有差异，不是 shim 逻辑错误（前向/反向 cosine 均 ≥0.9999）。
**结论**：可用于训练提速，但必须用验证集质量门确认；对数值等价要求极高的场景保留 fallback。

## 4. 实测性能（Qwen3.5-0.8B，30 步，B=4/GA=2）

| 配置 | 30 步耗时 | 步时 | 相对原始 |
|---|---:|---:|---:|
| 原始 fallback（B=1/GA=8, chunk64） | 825.3s | 27.51s | 1.0× |
| 优化 fallback（B=4/GA=2, chunk32） | 170.8s | 5.69s | 4.83× |
| **AscendC shim（B=4/GA=2, composite fwd）** | **56.9s** | **1.90s** | **14.5×**（对优化 fallback 3.0×） |

显存峰值 13.58GB；loss 2.238→1.045（首5/末5 -46.0%），与 fallback 轨迹基本一致。

### 质量验证（同一 2 条 held-out，12 个 assistant 轮）

| 模型 | ROUGE-L F1 | 字符重叠 |
|---|---:|---:|
| base | 0.1755 | 0.1461 |
| **shim LoRA** | **0.3903** | **0.3209** |
| fallback LoRA（对照） | 0.3838–0.3971 | 0.3196–0.3212 |

shim 与 fallback 的 ROUGE-L 差异 **<0.01**，质量基本不变；Δ ROUGE-L **+0.2148**，
仍显著优于 base。bf16 vs fp32 的 CE 差（+0.084）未造成可观测的质量退化。

## 5. 限制

- composite forward 仅支持 `K=128`、`V=128/256`、`chunk_size=64/128`；其它形状自动回退
  transformers 参考实现。
- stage-wise backward 不返回 `initial_state` 的梯度（`dh0=None`）；训练 prefill 的
  `initial_state=None` 场景不受影响。带 KV cache 的 decode 不使用该 shim。
- `causal_conv1d` 仍走 `F.conv1d` 参考实现（开销小）；如后续 wheel 提供可用的 conv
  AscendC 接口，可再替换。
- 依赖 `fla_npu 26.9.0` 的 raw op 名称；换 wheel 版本后必须重跑数值门。
