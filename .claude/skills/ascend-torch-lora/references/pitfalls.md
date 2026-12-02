# LoRA SFT 踩坑全集（昇腾 NPU）

> 2026-08-28 在 Ascend910 + CANN 9.0.0 + torch 2.10 + torch_npu 2.10 + transformers 5.16.1 + peft 0.20，对 Qwen3.5-0.8B（混合 linear+full attention 多模态架构）做 LoRA SFT 实战踩中。每条都会在同类模型/同类环境重复出现，务必逐条规避。

## #1 CANN 默认 `latest` 软链常指向 8.3.RC1（无 FlashAttention 编译内核）

**症状**：attention 模型训练/推理报 `Cannot find binary for op FlashAttentionScore` / `FlashAttention` 找不到 .o。
**根因**：`/usr/local/Ascend/ascend-toolkit/latest` 常指向 8.3.RC1；其 OPP 里 FlashAttention 只有头文件、无编译好的 .o 内核二进制。对所有 head 配置都缺。
**解决**：
```bash
# 优先 source 9.0.0 (含 FA 内核); 不要无脑 source latest
if [ -f /usr/local/Ascend/cann-9.0.0/set_env.sh ]; then
  source /usr/local/Ascend/cann-9.0.0/set_env.sh
elif [ -f /usr/local/Ascend/ascend-toolkit/latest/set_env.sh ]; then
  source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
fi
```
枚举已装 CANN：`ls /usr/local/Ascend/ascend-toolkit/ /usr/local/Ascend/`。
**绕过**：`attn_implementation="eager"`（纯 torch 算子 softmax+matmul，无 FA 内核依赖，NPU 可用，稍慢）。CANN 8.3.RC1 也能靠 eager 跑通。

## #2 `device_count` 返回值不算数，必须实测 set_device + matmul

**症状**：`torch.npu.device_count()` 返回 N，但 `set_device` 或算子执行失败。
**根因**：新芯片（Ascend950 系列）torch_npu 太旧不识别；或 CANN 环境未 source。
**解决**：env_probe 必实测：
```python
import torch, torch_npu
torch.npu.set_device(0)
print(float((torch.randn(4,4,device='npu:0') @ torch.randn(4,4,device='npu:0')).sum()))
```
以 `torch.npu.is_available()` 为 NPU 可用判据（不是 device_count）。950 系列需 torch_npu ≥ 2.12.0。

## #3 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` + 手动 `import torch_npu`

**症状**：不设此变量，import torch 后 `torch.npu` 不存在或崩。
**根因**：torch_npu autoload 在某些环境崩溃。
**解决**：环境变量（import torch 前设）`TORCH_DEVICE_BACKEND_AUTOLOAD=0`，然后代码里显式 `import torch_npu` 注册后端。

## #4 `apply_chat_template(tokenize=True)` 返回 BatchEncoding（dict），`len()` 是键数不是 token 数

**症状**：用 `len(tok.apply_chat_template(msgs, tokenize=True))` 拿"token 数"，结果恒为 2，导致 assistant label 区间全错（span [2,2) 无效），全部样本被 skip。
**根因**：`tokenize=True`（无 return_dict）在较新 transformers 返回 `BatchEncoding`（含 `input_ids`/`attention_mask` 两键），`len()` = 键数 2。
**解决**：取 token 数用 `seg['input_ids']`（再 `len`）；或直接用 `tokenize=False` 拿字符串再 `tok(...)`，规避歧义。字符偏移法见 label-masking.md。

## #5 Qwen3.5 的 `return_assistant_tokens_mask=True` 返回 assistant_masks 全 0

**症状**：用标准 `return_assistant_tokens_mask=True` 做 SFT label 掩码，结果 mask 全 0，label token = 0，全部样本 skip（同 #4 似的静默失败）。
**根因**：Qwen3.5 的 chat template（jinja）未正确实现 assistant mask 分支，返回全 0。其它模型（Llama-3 等）通常正常，但不能假设。
**解决**：**先试 `return_assistant_tokens_mask`，若 `int(am.sum()) == 0` 则 fallback 字符偏移法**（见 label-masking.md）。务必自检 `n_label > 0` 否则训练前就发现。

## #6 `NpuFusedAdamW.zero_grad(set_to_none=True)` 报错

**症状**：`ValueError: set_to_none is not supported in fused optimizers`。
**解决**：`opt.zero_grad(set_to_none=False)`。融合优化器内部用 TypedStorage 管理，不支持置 None。会有 `TypedStorage is deprecated` 的 UserWarning，无害。

## #7 uv sync 在跨文件系统时 hardlink 失败退化为 full copy，torch 复制要 5 分钟

**症状**：`uv sync` 卡在 `Resolved ... in 1ms` 后长时间无新输出；`.venv` 不增长；看似进程挂死。
**根因**：uv cache 在 `/root/.cache/uv`（fs A），venv 在 `/mnt/model/...`（fs B），跨 fs hardlink 不支持，退化为 full copy。torch 解压后 ~900MB，复制 5+ 分钟，期间无输出。
**解决**：`export UV_LINK_MODE=copy` 抑制警告并接受；或把 venv 与 cache 放同 fs。耐心等，看 `.venv` 大小增长判断存活。**好消息**：venv 目录 `mv` 到同 fs 另一位置后，python `sys.prefix` 会自动更新，venv 仍可用（无需重建）。

## #8 增量前缀法（encode(msgs[:i])）在部分 chat template 上边界不对齐

**症状**：用"编码前缀取长度差"求 assistant 区间，结果 label 里混入 user token（如 `<|im_start|>user\n嗯`）。
**根因**：某些 chat template（含 Qwen3.5）在"末轮是 assistant（终止态）"和"末轮是 user（中间态）"时，对尾部 `<|im_end|>\n` 的处理不一致，前缀 token 序列不是完整序列的真前缀，边界漂移。
**解决**：**改用字符偏移法**（渲染全字符串 + token offset 映射 + find assistant 块），见 label-masking.md。此法不依赖前缀一致性，最稳健。

## #9 transformers 版本不够 → `qwen3_5` 等 model_type 不被识别

**症状**：`KeyError: qwen3_5` 或 `AutoModelForCausalLM` 找不到对应类。
**根因**：新模型架构需对应 transformers 版本。Qwen3.5（qwen3_5）需 ≥ 5.16.1（其 config 标 `transformers_version: 4.57.0.dev0`，但正式支持在 5.x）。
**解决**：装足够新的 transformers（`transformers>=5.16.1` 或 git HEAD）。加载前 `AutoConfig.from_pretrained` 看 `model_type` 是否被 `_mapping` 识别。

## #10 多模态模型用 `AutoModelForCausalLM` 加载即得文本头（纯文本 SFT 无需图像）

**现象**：Qwen3.5-VL / Qwen2-VL 等多模态模型，`AutoModelForCausalLM.from_pretrained` 加载后 top children = `model`/`lm_head`，无 vision tower——直接当文本 LM 训即可，纯文本对话 SFT 不需要 image input。
**注意**：`dtype=torch.bfloat16`（transformers 5.x `torch_dtype` 已 deprecated，用 `dtype`）。`attn_implementation="eager"` 兼容性最好。

## #11 ASCEND_RT_VISIBLE_DEVICES 不要默认写死 0 号

**症状**：0 号卡被别的进程占满，训练 OOM 或排队。
**解决**：先 `npu-smi info` 看 HBM 占用，把 `ASCEND_RT_VISIBLE_DEVICES` 设到空闲/低占用卡。visible device 对应芯片序号。

## #12 chat template 要求至少一个 user（前缀无 user 会报 "No user query"）

**症状**：增量编码 `msgs[:1]`（仅 system）时 `TemplateError: No user query found`。
**解决**：不要编码 system-only 前缀。字符偏移法只编码完整对话一次，天然规避。

## #13 大模型(>=13B)单卡 64GB 放不下训练，须多 die 切分

**症状**：27B（bf16 权重 54GB）在单张 64GB HBM 卡上 OOM（`Tried to allocate ... 60.45 GiB already allocated; 61.27 GiB total`）。即使梯度检查点 + seq 1024 也 OOM——权重+LoRA 优化器状态+激活就 >61GB。
**根因**：单卡 64GB 减去 54GB 权重仅剩 ~7GB，LoRA AdamW fp32 状态（120M×12B≈1.4GB）+ 激活（seq 1024 grad-ckpt ~3GB）+ 碎片即超。
**解决**：`DEVICE_MAP=auto` + `MAX_MEMORY="0:16GiB;1:16GiB;2:16GiB;3:16GiB"` 强制跨 4 die 切分（每 die ~13.5GB 权重，留 ~50GB 激活空间）。`ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`。**注意 device_map="auto" 默认不切**——模型能塞进单卡时它全塞 die0，大模型必须配 MAX_MEMORY 强制分散。单卡放得下的小模型不用这套。

## #14 device_map 多 die 训练触发 GE 图引擎，需 CANN 依赖 decorator + scipy

**症状**：device_map 多 die 加载/前向报 `Environment_Error_Import_Python_Module_Failed(EC0010): No module named 'decorator'` / `No module named 'scipy'`，级联 `GEInitializeV2 failed` / `InitTbeFunc failed`。
**根因**：device_map 走 accelerate 的 pipeline hooks，触发 torch_npu 图引擎(GE)/TBE 编译器初始化，它们 `import decorator`、`import scipy`。单卡 eager 不触发 GE（故小模型没事）。
**解决**：`uv pip install decorator scipy psutil attrs`（venv 里装）。这些是 CANN GE 的隐式 python 依赖，torch_npu 不声明。

## #15 多 die device_map 时必须用 AdamW，不能用 NpuFusedAdamW

**症状**：device_map 切分后 LoRA 参数跨多 die，NpuFusedAdamW（融合优化器）只支持单设备参数，报错。
**解决**：device_map 模式用 `torch.optim.AdamW`（非融合，稍慢但跨设备可用）。模板已自动：`if DEVICE_MAP: opt=AdamW else: NpuFusedAdamW`。

## #16 device_map + peft 训练须 `enable_input_require_grads()`

**症状**：device_map + gradient_checkpointing 下 backward 报输入无 grad / 不更新。
**解决**：`get_peft_model` 后调 `model.enable_input_require_grads()`（grad ckpt 冻结了输入 grad，peft 需要重开）。`gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`。

## #17 OOM 后设备 507033 "Failed to start device"：先杀残留进程

**症状**：OOM 后重跑报 `SetDevice error 507033 / Failed to start device`。
**根因**：上一个 OOM 进程没释放干净，设备处于不健康态。
**解决**：`pkill -9 -f scripts/lora_train.py`，`npu-smi info` 确认 HBM 回到 ~3GB/die 再重跑。

## #18 极长输出数据集（如 CoT，中位 6585 token）验证时 max_new 与 GT 长度差大，绝对 ROUGE 必低

**症状**：hint-tuning-1k 数据 GT 中位 6585 token，validate 用 max_new=200 生成，base/LoRA 的绝对 ROUGE-L 都 <0.12。
**根因**：生成只 ~200 token 却与 6000+ token GT 比，重叠天然极小。不代表微调无效。
**判据**：看**相对 Δ + 样例格式**。27B 例：base ROUGE 0.092→LoRA 0.114（+25%），且 LoRA 学会了 `timent`/`intuition` 推理标记格式（base 用英文 meta-preamble），格式学习信号明确。长输出版本微调该看格式/风格匹配，不是字面 ROUGE 绝对值。

## #19 FSDP2 大模型 LoRA 训练 OOM 的两个真根因（expandable_segments + 缺 model.train()）

> 2026-08-29 27B/Qwen3.5 实测定位。曾误判为"torch_npu fully_shard 不实现真分片"——**错误**，
> 严格逐阶段显存测量推翻了它：fully_shard 分片完全正常（848 层参数全变 DTensor，4-die 每 rank shard 11.34GB，前向 peak 17.8GB）。真根因是下面两个，均可修。

**根因①（环境混杂变量）：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 破坏 FSDP2 all-gather buffer 复用。**
- 症状：逐层 fully_shard 后前向 OOM，每卡 resident ~60GB（≈全模型 54GB），看起来像"没分片"。
- 根因：expandable_segments 分配器使 FSDP2 逐层 all-gather 的输出 buffer 无法跨层复用回收，64 层的 buffer 累积 ≈ 全模型大小。
- 解决：**FSDP2 训练禁用 expandable_segments**，用系统默认或 `max_split_size_mb:256`：
```python
if "expandable_segments" in os.environ.get("PYTORCH_NPU_ALLOC_CONF", ""):
    os.environ["PYTORCH_NPU_ALLOC_CONF"] = "max_split_size_mb:256"
```
（注意 expandable_segments 对单卡/device_map 路径无害且有益，只与 FSDP2 的 buffer 复用冲突。）

**根因②：没调 `model.train()` → transformers 的 gradient_checkpointing 被跳过。**
- 症状：修掉①后静态显存正常（16.28GB=11.3 分片+5 顶层），但首个前向仍 OOM（涨到 ~59GB）。
- 根因：transformers 各模型的 GC 只在 `self.training=True` 时生效；`from_pretrained` 默认 eval 模式。
  无 GC 时 seq2048 全层激活 ~43GB——**FSDP2 是数据并行，每卡过全模型 → 43GB 全压单卡**；
  device_map 流水线版没炸是因为激活被流水线分摊到各卡（43/4≈11GB/卡），同样的 bug 被 topology 掩盖了。
- 解决：训练循环前 `model.train()`（同时验证 `gradient_checkpointing` flag 生效）。

**FSDP2 可用配置（27B 实测跑通）**：
- 加载：bf16 CPU `low_cpu_mem_usage=True`（**不** `.to(dev)`；init_empty_weights/meta-init 反而不行——Qwen3.5 VL 的 state_dict 键与 meta 模型键零重叠灌不进）
- 分片：**只逐层 `fully_shard(layer)`，不切顶层**（顶层会在前向一次性 all-gather 整模型 54GB buffer）；顶层 embed/lm_head/norm(~5GB) 手动 `.to(dev)`
- `mp_policy=MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=bf16)`，`reshard_after_forward=True`
- 优化器 `torch.optim.AdamW`（NpuFusedAdamW 与 FSDP2 不兼容）；`model.enable_input_require_grads()`（peft+GC 必需）
- **`model.train()`**；环境不带 expandable_segments
- 保存 adapter：只取 `requires_grad` 参数，DTensor 用 `.full_tensor()` 聚合（**集合通信，所有 rank 都要执行**，放 `if is_main` 里会挂死）；peft 的 save_pretrained 对 DTensor state 会炸（"invalid python storage"），手动存
- 启动：`python -m torch.distributed.run --nproc_per_node=N`（torchrun 脚本的 shebang 在 venv 被移动后失效，用 `python -m` 稳）

**实测（27B, seq2048, grad-ckpt, 150 步）**：4-die FSDP2 = 12.59s/step（有效 batch=4）→ **3.15 s/样本**；4-die device_map = 6.87s/step（batch=1）→ 6.87 s/样本。**FSDP2 每样本提速 2.18×**，且同 wall-clock 看 4× 样本。

## #20 device_map 流水线也要 model.train()；多卡两路线选型

**device_map 流水线同样缺 `model.train()`**（GC 没生效被流水线分摊掩盖）。补上 train() 后 GC 生效，可支持更大 micro-batch（此前 bs=2 OOM 的边缘问题部分源于此）。

**多卡路线选型（27B 实测）**：
| 路线 | 每样本耗时 | 特点 |
|---|---|---|
| device_map 流水线（4-die） | 6.87s | 简单稳，激活分摊各卡；mb=1 时有流水线气泡，mb≥2 提速 27% |
| **FSDP2 数据并行（4-die）** | **3.15s（2.18×）** | 每卡过全模型但 GC 后显存 ~25GB 富余；每层 all-gather/reduce-scatter 通信被 HCCS 掩盖 |
| FSDP2（8-die） | 实测见运行记录 | shard 6.75GB/卡，有效 batch=8 |

两路线都可用；大模型吞吐优先 FSDP2（按 pitfalls #19 配置），稳妥/简单优先 device_map。

## #21 MoE 模型 LoRA 实测（Qwen3.6-35B-A3B, 2026-08-29）：融合路由专家挂不上 LoRA

**实测结论**（16 卡 FSDP2, 2 步 probe + 完整探针）：
- **兼容性 ✅**：`qwen3_5_moe` 在 transformers 5.16.1 可加载（Qwen3_5MoeConfig）；FSDP2 逐层分片正常（40 层 1310 DTensor 参数）；训练跑通、loss 正常下降（1.93→1.79）。
- **关键限制：融合实现的 256 路由专家不是 `nn.Linear`，peft 的 target_modules 按名匹配挂不上**。实测 adapter 只覆盖 `linear_attn`(300 张量) + `self_attn`(80) + `mlp`=共享专家(240)，共 **21.2M 可训练参数**（若能挂上路由专家应 ~250M）。即 LoRA 只适配注意力+共享专家，路由专家不动——对风格/格式类 SFT 通常够用（共享专家承担了 FFN 适配），知识注入任务需知悉此限制。
- **显存**：权重按总参数（35.95B→71.9GB，所有专家驻留）；激活按 top-k 有效中间维（256 专家 top-8 × 512 + shared 512 = 4608）。实测 9.25GB/rank(16卡) vs 公式预测 14.8GB（公式偏保守 37%，安全向）。
- **步时陷阱（probe 稳态修正的由来）**：首步含 NPU 算子编译（38~210s），稳态仅 18~21s/step——**ETA 必须用末步增量（稳态），不能用平均值**（平均法曾把 45min 高估成 285min）。probe 已改为稳态口径。
- **瞬时不稳定**：16-rank 大模型运行后紧接重跑可能报 driver 级 OOM（`aclnnMm` 207001, "Failed to apply for memory"），卡显存却基本干净——等 30s 重试即可（同 #17 变体）。

## #22 MoE 训练慢的根因与稠密专家补丁（Qwen3.6-35B-A3B 14卡实测, 2026-08-31）：-34% 步时且数学等价

**症状**：35B MoE LoRA 每步 19.5s，但每步仅 ~290 token/rank，吞吐 ~15 tok/s/rank——远低于算力应有水平。

**分相实测定位**（计时探针 fwd/bwd/opt/comm）：fwd 40% + bwd(含 GC 重算) 58% + opt/comm 2%。
**根因是 transformers 对 qwen3_5_moe 的 eager 专家分发 = Python 逐专家 for 循环**（`Qwen3_5MoeExperts.forward` 里 `for expert_idx in expert_hit:`）：短序列下 290 token×top-8 命中散布 ~180 个专家，40 层 × ~180 迭代 × ~10 个小算子（one_hot/where/gather/linear×2/act/mul/index_add）≈ **每前向 7 万+ 微小内核**，反向再翻倍——纯调度开销，算力闲置。

**修复：稠密专家 monkey-patch（数学等价）**——每 MoE 层用 2 次批量 bmm 一次算全部 256 专家，再按 top-k 权重 gather，未选中的结果丢弃：
```python
def patch_dense_moe():
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    def dense_forward(self, hidden_states, top_k_index, top_k_weights):
        T, H = hidden_states.shape; E = self.num_experts
        x = hidden_states.unsqueeze(0).expand(E, T, H)
        gu = torch.matmul(x, self.gate_up_proj.transpose(1, 2))   # (E,T,2I)
        gate, up = gu.chunk(2, dim=-1); h = self.act_fn(gate) * up
        y = torch.matmul(h, self.down_proj.transpose(1, 2)).permute(1, 0, 2)  # (T,E,H)
        y_sel = y.gather(1, top_k_index.unsqueeze(-1).expand(-1, -1, H))
        return ((y_sel * top_k_weights.unsqueeze(-1)).sum(dim=1)).to(hidden_states.dtype)
    M.Qwen3_5MoeExperts.forward = dense_forward
```
- **等价性验证法**：同种子同数据跑 4 步对照，eager vs dense 的 loss 差应在 bf16 内核舍入级（实测 0.3~0.5%）。
- **效果**：步时 20.5→13.5s（-34%），显存 10.3→12.0GB。成品脚本：`lora-ws/Qwen3.6-35B-A3B-lora/scripts/lora_train_fsdp_fast.py`（含补丁 + 右填充批处理）。

**同轮实测排除的"想当然"方案**：
- ❌ **关 GC 反而更慢**（20.5→31.2s）：全激活保留致 NPU 分配器碎片化（峰值 10.3→20.9GB），小张量分配变慢。MoE 小 batch 下 GC 开着既省显存又快。
- ❌ `reshard_after_forward=False`：40 层全聚合 35GB+稠密激活 > 61GB 必 OOM。
- ❌ transformers 的 `experts_implementation="batched_mm"`：物化 S 份专家权重（200token×top8 → ~60GB）。
- ✅ `BATCH_SIZE=4`（右填充，pad label=-100）：25.3s/步处理 4 样本 = **3.25× 吞吐**（显存 18GB）；代价是有效 batch ×4，训练动力学有变。

**方法论**：优化前先用分相计时探针定位（fwd/bwd/opt/comm 各占多少），别按直觉改——GC 直觉上该关、实测该开。探针模板：`lora-ws/Qwen3.6-35B-A3B-lora/scripts/step_probe.py`。

## #23 grouped GEMM 正解（npu_grouped_matmul）：NPU 有此内核，长序列/省显存路线（2026-09-01）

**纠正 #22 的旧结论**："grouped_mm 依赖 CUDA，NPU 无此内核"——**错**。按 npu-op-discovery.md 三步法排查后：
- torch_npu 2.10 **已内置 `torch_npu.npu_grouped_matmul`**（CANN grouped GEMM，bf16/A2 训练系列/group_type=0 M 轴分组/最多 1024 组），前向与手写循环**逐位一致**；本机 CANN 9.0.0 的 aclnn 头文件 26 个 grouped 变体 + 36 个 moe 变体（含 10 个 _grad）
- 它本身无反向注册（二进制确认），但有两条等价补法：① 照抄 `cann/torchtitan-npu` 的 `aten::_grouped_mm` PrivateUse1 桥接（反向由 PyTorch 核心公式提供，本机实测 dx/dw 逐位一致）；② LoRA 冻结权重只需 dx=dy@W_native，自写 ~15 行 autograd.Function 直调（tmpl 的 MOE_IMPL=gmm 已内置）
- **等价性**：训练 step1 loss 偏差 5e-6、4 步轨迹 ≤0.84%、微观 dx 逐位一致
- **性能反转**：单层全 T 碾压（T=290: 10ms vs dense 27ms），但真实训练（短序列+多进程）里分发链小算子（argsort/bincount/cumsum×40 层×3 遍）开销放大 → 17.4s vs dense 13.5s；bs=4 打平且**显存省 30%**（12.8 vs 18.1GB，中间结果 ∝ topK×T 而非 E×T）
- **选型**：短序列（T≲500）用 dense；长序列（T≥1024）/大 batch/显存受限用 gmm。详见 references/moe-optimization.md
- gmm 三个调用坑：x/w 包 List；group_list=前缀和累计（空组允许重复）；group_type=0 须 split_item=2/3。FSDP2 下权重先 `.to_local()`；转置视图权重可直接传（勿物化连续副本，全量 64GB）

## #24 报"昇腾不支持 X"之前：三步算子发现法（2026-09-01 方法论沉淀）

**教训**：#22 曾断言"NPU 无 grouped GEMM 内核"，次日按系统法排查即推翻。PyTorch/CUDA 的函数在昇腾上几乎都有对应物，只是名字/入口不同。**下"不可行"结论前必须走完**：
1. **盘点本机**：`ls /usr/local/Ascend/cann-*/aarch64-linux/include/aclnnop/ | grep -i 关键词`（CANN 算子全集）；torch_npu 的 `utils/custom_ops.py`（Python 层注册）；`strings libtorch_npu.so | grep 算子名`（二进制 schema/autograd 确认）；`_op_plugin_docs.py`（文档+示例）
2. **搜官方仓** gitcode.com/cann：ops-transformer（算子源码+grad）、**torchtitan-npu**（训练桥接，组织页列表看不到，要从 recipes 引用里挖）、catlass（昇腾 CUTLASS）、cann-recipes-train（端到端配方）
3. **文档+案例落地**：官方无反向时用前向组合法（grouped GEMM 的 dx/dW 都能由前向表达）；写最小用例实测前向+反向，别只看文档

结论输出必须写明排查范围（查了哪些接口面/哪些仓库/实测数据/适用边界）。**完整操作手册：references/npu-op-discovery.md**

## #25 多卡训练环境三坑 + 等价性验证判读（2026-08-29~09-01）

1. **torchrun 端口占用**：任务被杀后 `EADDRINUSE ... master_port` → 换端口重跑（29791→29792…）。
2. **强杀进程后 HCCL 瞬断**：`Communication_Error_Ranktable_Detect(EI0015): No rank can connect to the root node`——kill -9 残留与新启动竞争。处理：确认 `npu-smi` 显存回基线（~3GB/die）+ 无残留进程后重试即可，非硬件故障。
3. **个别芯片"中毒"致全组挂死**：多卡训练在 barrier/首个集合通信无限挂死，或 `RunAicpuKfcResInitV2 aicpu execute failed`，伴随**全卡 HBM 假膨胀到 ~64GB 而 torch 峰值正常**（是 HCCL 缓冲+挂死重试累积的表象）。根因：某芯片被其它进程驻留/被强杀泄漏污染（任一芯片坏→全组挂）。定位：错误消息里的 `device(chipId:X, dieId:Y)`，**device N ↔ chipId N/2、dieId N%2**；修复：`ASCEND_RT_VISIBLE_DEVICES` 排除该芯片两个 die，world_size 相应减少。误判教训：别被 npu-smi 显示宿主机 PID 而 ps 是沙箱 PID 的现象带偏（PID namespace 差异是正常的）。
4. **等价性验证判读**：训练脚本若未固定 `torch.manual_seed`，LoRA A 矩阵每次运行随机初始化——**lora_B 初始为 0 → step1 loss 跨运行必然（几乎）一致，step2+ 必然有小幅随机偏差（~0.5-2%）**。这是正常重跑差异，勿误判为"改动引入了不等价"；判定等价看 step1 逐位 + 多步轨迹是否在噪声带内重合。

## #26 原始语料任务化切分的「前缀截断信息间隙」（2026-09-10，4 模型批量实测）

**场景**：把原始语料（维基/代码/文章）切成「前缀→续写」SFT 任务时，若把 prefix 截断到 cap 而 GT 续写从**未截断前缀的末尾**开始，就产生模型不可见的间隙——模型看到的上文与它要续写的目标之间隔了一段看不见的内容。

**实测危害**：codeparrot **83.7%** / wikitext **53.1%** / wiki-zh **37.4%** 样本带间隙；模型被迫学「凭文件开头猜中段」→ 生成时跳段（给 Ansible YAML 前缀却输出后面的 def main()），Qwen2.5-Coder 首轮 held-out ROUGE **-0.21**（看似 LoRA 训坏了，实为数据 bug）。

**修复（三件套，已内置 `scripts/corpus_to_sft.py.tmpl`）**：
1. **切点受 prefix_cap 约束**：目标切点窗口（如 25%~45%）越过 cap 时，改在 `[cap×0.55, cap]` 内找句/行边界；
2. **前缀不做事后截断**（所见即所续）；目标（续写文本）尾部截断无害——模型只是学会较短完成；
3. **切分器内置自检**：`assert 所有 prefix ≤ cap×1.15`（代码按行切时末行超长先回退一行，仍超则丢弃该样本）。

修复后同协议重训：Coder ROUGE 转正 **+0.025**，3 模型 val CE 全部改善（Coder 1.086→0.976）。**任何「前缀→续写」构造都必须过这个自检。**

## #27 validate.py 对预切分验证文件被 SAMPLE_RATIO 静默抽半（2026-09-10）

`VAL_SRC` 传**预切分好的 held-out 文件**（如 10 条 val10.jsonl）时，模板默认 `SAMPLE_RATIO=0.5` 会把其中一半抽成 "used"，**10 条只评 5 条且无任何提示**——结果看起来完全正常，只有 `n_records=5` 才露馅（本轮连续两轮验证都中招，结果数字一模一样才发现）。

**修复（模板已改）**：源文件 `total ≤ N_VAL×2` 时自动视为预切分验证集，忽略 SAMPLE_RATIO 全量使用并打印提示；`SRC=全量数据集` 的老用法（total 远大于 N_VAL）不受影响。手工调用旧版模板时显式 `SAMPLE_RATIO=0.0`。

## #28 多工作区顺序批处理的 env.sh 泄漏（2026-09-10）

循环 `source` 不同工作区的 env.sh 时，前一工作区 `export` 的变量会**残留到后续迭代**（后者的 env.sh 若不设置该变量就继承脏值）。本轮实例：OLMoE 的 `ASSISTANT_START='Assistant: '` 残留 → Coder/SmolLM2（ChatML 模型）渲染里找不到该标记 → **val_loss n=0 静默空结果**（mean_ce=0.000000 打印出来还像「极好」）。

**修复**：批处理循环体必须用**子 shell 隔离** `( cd <ws>; source ./env.sh; <cmd> )`；或每个 env.sh 对所有可被别的工作区覆盖的变量显式写默认值（含 unset 语义做不到，就别依赖继承）。

## #29 validate.py 的输出路径硬编码——对照实验验证会覆盖主结果（2026-09-10）

`OUT_JSON` 固定为 `outputs/validation_results.json`。跑备选超参的对照验证（`ADAPTER_DIR` 指到别处）时会**把主配置的验证结果覆盖掉**（本轮 Qwen3 主验证被 alt 覆盖，靠日志才恢复，多花一轮重验）。

**修复（模板已改）**：`OUT_JSON`/`OUT_MD` 支持环境变量覆盖；对照实验统一 `OUT_JSON=$WS/outputs/validation_alt_<tag>.json`。

## #30 无 chat template 的模型：注入简单 User/Assistant 模板（2026-09-10，OLMoE-0924 实测）

OLMoE-1B-7B-0924（instruct 模型）**不带 chat_template**，vocab 里连 `<|im_start|>` 都没有，eos=`<|endoftext|>`，`apply_chat_template` 直接报错。

**修复（lora_train.py.tmpl 已内置）**：tokenizer 加载后 `if tok.chat_template is None:` 注入
`"{%- for message in messages %}{{ message['role'] | capitalize }}: {{ message['content'] }}{{ eos_token }}{%- endfor %}{%- if add_generation_prompt %}Assistant: {%- endif %}"`
并配 `ASSISTANT_START='Assistant: '` / `ASSISTANT_END='<|endoftext|>'`（字符偏移掩码用）。训练与验证**必须注入同一模板**（validate.py.tmpl 已同步）；生成以 eos 停止正常。base vs LoRA 在同格式下对比公平。实测 OLMoE LoRA 后 CE -20.9%、ROUGE +0.013。

## #31 base 模型模板与 eos 不一致：生成停不住（2026-09-10，Qwen2.5-Coder 实测）

Qwen2.5-Coder **base** 自带 ChatML 模板（assistant 轮以 `<|im_end|>` 收尾），但 `tokenizer.eos_token` 是 `<|endoftext|>`——`generate(eos_token_id=tok.eos_token_id)` 会一直生成到 max_new_tokens，长输出污染 ROUGE。

**修复（模板已改）**：`VAL_EOS_ID` 环境变量显式指定停止 token（如 `VAL_EOS_ID=151645` 即 `<|im_end|>`）。给 base 模型做生成验证前先核对「模板收尾 token vs eos_token」是否一致。

## #32 Qwen3 系思考块泄漏进指标（2026-09-10）

Qwen3 生成时默认进思考模式输出 `<think>...</think>`；`<think>` 是**普通 token**，`skip_special_tokens=True` 不会剥掉，ROUGE 被 think 文本污染（base 写长 think、LoRA 学了空 think，两边口径还不一致）。

**修复（validate.py.tmpl 已改，三处）**：① `apply_chat_template(..., enable_thinking=False)`（不识别该 kwarg 的模板 TypeError 兜底回退）；② 指标计算前正则剥离 `<think>.*?</think>`（base/LoRA 同口径）；③ 训练渲染的 assistant 轮自带空 `<think>\n\n</think>\n\n` 前缀属于该模板格式的一部分，不影响字符偏移掩码，无需处理。

## #33 CE 择优判据与生成质量可能背离：贪心重复退化 + 对照方法论（2026-09-10）

4 模型 sweep（64 条 held-out assistant CE 判据）一致选 lr=2e-4/r=32；但 Qwen3-1.7B + 中文维基续写 **CE -26.7%（PPL 36.7→14.1）的同时贪心 ROUGE 持平（-0.003）**，个别样本重复循环（同一句百科条目名 ×N）——CE 判据偏好尖锐分布，分布磨得过锐在贪心解码下易陷入循环。

**判读方法论**：
- **开放式续写任务 ROUGE 天然低且噪声大**（本轮 base 也仅 0.16），CE/PPL 是主证据，报告必须双证据（CE + 生成指标）；
- 怀疑超参过锐时，用备选配置跑**完整对照**（60 步 sweep 看不出来），本轮 lr=1e-4/r=16 完整 200 步对照 ΔR-L=-0.019 更差 → 维持主配置；
- 生成验证必须逐条看 10 条的 per-sample 表——重复退化会直接暴露在样本级，均值会掩盖它。

## #34 切分时「源文件有序 + 索引排序」导致 probe 子集偏斜（2026-09-10，5 模型实测）

从池内采样后若**保持索引升序**写盘，而源数据集本身按类别排序（imdb train 前 12500 全负例、后 12500 全正例），则 `train.jsonl` 前 N 条（= probe_train.jsonl）会**全部落在同一类别**（实测 probe 800 条全是 label 0）——sweep 在偏斜数据上择优，判据失真且无报错。

**修复**：训练样本写盘前必须洗牌（`random.Random(43).shuffle(train_recs)`）；对有标签任务在训练器自检里打印**前 N 条标签分布**（本轮 `cls 标签分布: {0: 800}` 一眼暴露）。任何「取前 N 条当 probe/子集」的切片都先问一句：源文件是有序的吗？

## #35 M2M100/NLLB 的 text_target 编码缺 tgt_lang：labels 带错语言码头（2026-09-10）

`tok.src_lang = "eng_Latn"` 后用 `tok(text_target=中文)` 生成标签，**标签首 token 是 eng_Latn（源语言码）而不是 zho_Hans**——训练目标与生成时 `forced_bos_token_id=zho_Hans` 的分布不一致，CE 偏高且不收敛。

**修复**：编码目标句前必须 `tok.tgt_lang = "zho_Hans"`（M2M100Tokenizer 特性：text_target 用 tgt_lang 决定语言码头）。验证方法：打印 `tok.convert_ids_to_tokens(tok(text_target="中文").input_ids[:3])`，首 token 应为目标语言码。

## #36 seq2seq 的 generate() 返回不含源前缀——不能按源长度切片（2026-09-10）

encoder-decoder 模型 `generate()` **只返回解码器输出 token**（不带 encoder 输入前缀），而 CausalLM 习惯是 `gen[0][input_len:]` 去掉 prompt——照搬到 seq2seq 会把整段译文切掉。本轮实测：nllb 译文全空（ROUGE 0.0095 的假象），修复后 base 实际 0.4867。

**修复**：seq2seq 直接 `tok.decode(gen[0], skip_special_tokens=True)`（语言码头是 special token 会被自动剥掉）。诊断特征：**CE 正常但生成全空** → 优先怀疑切片/解码而不是模型。

## #37 PubMedQA 等结构化列是 parquet struct 还原的 dict，不是字符串（2026-09-11）

`pd.read_parquet` 读 PubMedQA 的 `context` 列得到的是 **dict**（`{'contexts': array([...]), 'labels': ...}`），
不是字符串 repr——对它 `eval()`/`ast.literal_eval` 全失败且静默丢光数据（实测首切分 0 条可用）。
判别：`type(ctx)` 是 dict 直接 `ctx["contexts"]`；是 str 才需要 `eval(str, {"array": np.array, "dtype": object})`。
写 loader 时先 print 一条的实际类型再定解析路径。

## #38 hls-burn-scars 类「台账文件数」含水分：AppleDouble + mask 标注（2026-09-11）

台账标 3233 个文件，实际 **6 波段影像仅 804 张**：tar 里另有 ~1608 个 macOS AppleDouble 元数据条目
（`._*`，GNU tar 报 `LIBARCHIVE.xattr` warning 并跳过，无害）+ 804 张单波段 mask 标注（`*.mask.tif`）。
切分/加载必须按 `*_merged.tif` 过滤；影像与 mask 在同一目录按后缀区分。pgrep 自匹配会把死掉的 tar 误报成
「还在解压」（检查用记录 PID 查 /proc，别 pgrep 模式串）。

## #39 timm 安装拖带 torch 升级 → torch_npu 断链（共享 venv 最大风险，2026-09-11）

`uv pip install timm`（默认解析依赖）把 venv 的 torch 2.10.0 拖到 **2.14.0** + torchvision 0.29，
torch-npu 2.10 立即 `undefined symbol: torch::autograd::deleteNode` 断链——而该 venv 是多个批次共用的。
**修复**：`uv pip install "torch==2.10.0" "torchvision==0.25.0" --index-url https://download.pytorch.org/whl/cpu`
显式 pin 回滚（timm 1.0.29 硬依赖 torchvision.ops，必须装 torch 配套版本而非卸载）。
**纪律：往共享 venv 装任何新包，先确认它不会动 torch/torch-npu（`--no-deps` 或与 torch 一起 pin），
装完立即 `import torch, torch_npu; torch.npu.is_available()` 回归验证。**

## #40 mim 范式无 tokenizer + NPU/CPU 张量混比（2026-09-11）

① mim（Prithvi MAE 等纯视觉模型）没有 tokenizer——val/validate 脚本若无条件
`AutoTokenizer.from_pretrained(MODEL_DIR)` 会把模型目录误判成 timm_wrapper 而崩；与训练器一样加
`tok = None if PARADIGM == "mim" else ...` 守卫（保存 tokenizer 同理）。
② mlm 验证的 device 坑：`logits[pos]`（NPU）索引结果与 CPU labels 比较报 device mismatch——
`preds = logits[pos.to(logits.device)].argmax(-1).cpu()` 后再比。
③ MIM/MAE 的 mask 在 forward 内部随机生成：验证（base vs LoRA 对比）前必须
`torch.manual_seed(i); torch.npu.manual_seed_all(i)` 固定，否则双方掩码不同不可比。MLM 验证同理用
**确定性掩码**（per-record seed 的 Generator）。

## #41 切分器写相对路径：cwd 变化后图像全打不开，生成式范式还**静默 0 样本**（2026-09-11，多模态批次）

切分器（make_split 类）往 jsonl 写图像路径时若用相对路径，而训练器/验证器 `cd` 到工作区目录后运行，
图像全部打不开。**三种范式的失败形态完全不同**：
- vlm：`Image.open` 直接 FileNotFoundError（显性，好排查）；
- diffusion/video：预编码循环里 `try/except` 跳过坏样本 → **0 样本缓存静默生成**，训练在空池上跑或
  缓存文件里 `samples=[]`，无任何报错（隐性，最危险——曾整轮 sweep 白跑）。

**修复**：切分产物一律 `os.path.abspath()` 写绝对路径；预编码函数结尾加
`assert out, "预编码 0 样本——检查 image 路径"`（两个模板已内置）。
**通用教训**：任何「try/except 跳过坏样本」的批处理循环，结尾必须 assert 产出数 > 0（或 ≥ 预期比例），
否则静默清空比崩溃更贵。

## #42 就地改文件必须「临时文件 + os.replace 原子替换」——open(f,'w') 先截断（2026-09-11，数据截断事故）

修 bug 的脚本用 `lines = open(f).read(); open(f, 'w')` 就地改写：`open(f,'w')` **先截断文件**再执行后续
处理，后续代码抛 NameError 崩溃 → **flickr train.jsonl 被清空**（数据事故，靠重切恢复）。

**修复（纪律）**：
1. 就地改文件必须「写临时文件 → `os.replace(tmp, f)` 原子替换」——中途崩溃原文件完好；
2. 修复脚本崩溃后**第一件事是核对目标文件是否已损坏**（`wc -l` / 首行内容），不要直接重跑修复逻辑；
3. 重要切分产物（train.jsonl 等）生成后顺手备份或落 split_meta.json 索引（可无损重建）。

## #43 Qwen2.5-VL 类多模态批处理三坑：pixel_values concat / [0] 切片 / 字符偏移法失效（2026-09-11）

① **pixel_values 必须 `torch.cat(dim=0)` 不是 `torch.stack`**：processor 返回的 pixel_values 是
`[patch数, 1176]`（每图 patch 数可不同），stack 要求同形会直接报错；`image_grid_thw` 同样 cat。
② **per-example `pixel_values[0]` 切片错**：取到的是**首行 patch**（`[1176]`）不是整图（`[256,1176]`）→
视觉塔报 `shape '[0,4,-1]' is invalid`。**诊断特征：视觉 token 数异常小**（只剩 2 个）。
③ **字符偏移掩码法对 processor 渲染失效**：processor 会把 `<|image_pad|>` 按 grid 展开成成百上千个
token，渲染字符串的字符 offset 与最终 input_ids 不再对齐——labels 改用 **token-id 序列定位**：
把 `<|fim_suffix|><|im_end|>` 为止（训练目标含收尾符，生成才停得住）。

## #44 多模态数据格式两坑：字符串化列表列 / 视频 VAE 维度序（2026-09-11）

① **CSV 的 caption 列可能是字符串化列表**（flickr30k 的 raw 列 = `'["caption", ...]'`）：
须 `json.loads` 后取首元素；只 `strip('"')` 洗不干净——残留的 `["` 会进训练文本，污染 loss 与
sweep 判据（本轮 vlm 首轮 sweep 即因此失真，修复解析后重新确认复验）。写 loader 先 print 一条
原始值再定解析路径（同 #37 的 dict 列教训：**先看类型再解析**）。
② **Wan 视频 VAE 输入维度序 `[B,C=3,T=1,H,W]`**：单帧当 T=1 视频编码，
`permute(2,0,1).unsqueeze(0).unsqueeze(2)`——unsqueeze 顺序错（先 2 后 0）会把 T 维塞错位置，报
`expected 3 channels got 1`。视频类 VAE 都有显式时间维，喂图前先核对维度约定。

## #45 模型内新头 × peft × 融合优化器三件套（2026-09-18，cat5/cat6 六模型新头范式实测）

任务头需新初始化的模型（类别数不匹配重初始化 classifier/class_embed、或外置 Linear 头）+ LoRA 时：
① **`get_peft_model` 冻结所有非 LoRA 参数**——之前设好 `requires_grad=True` 的模型内新头被静默冻结
（LoRA run 实际在训"骨干适配随机头"；layoutlmv3 曾以此拿到 F1 0.83——机制成立但非设计意图）。
② head-only 基线模式（LORA_DISABLE=1）下 `trainable = [requires_grad 参数] + head_params` 会**重复**
包含头参数（同一 Parameter 进优化器两次，更新动力学异常）。
③ **NpuFusedAdamW 拒收纯 bf16 参数组**：head-only run 的 trainable 只剩 bf16 头 →
`TypeError: Fused optimizer's parameters must be either float32 or float16` **首步 opt.step() 即崩**
（layoutlmv3 head-only 因此静默失败，validate 的 base 侧退化成未训随机头）。
**修复三件套（模板已内置）**：peft 包装后对 head_params **重新 `requires_grad=True`**；trainable
**按 id 去重**；模型内头统一 **`.float()`**（autocast 下 fp32 头正常参与 bf16 前向，梯度落 fp32 主权重）。
外置头（不在 model.parameters() 里的 nn.Linear）天然免疫 ①③。

## #46 新头重初始化只动 Linear，绝不动 LayerNorm——特征湮灭致 CE 恒机会水平（2026-09-18，AST 事故）

`ASTMLPHead = LayerNorm → Dropout → dense(Linear)`。按「`classifier` 名字匹配 + dim==2 randn / dim==1
zero_」的通用重初始化把 **layernorm.weight（dim==1）清零** → 头输入恒 0 → logits 恒等于 dense.bias=0 →
**CE 恒 ln(50)=3.91 且 dense.weight 梯度恒 0**（∂L/∂W = grad_out ⊗ input，input=0）。
**诊断特征**：loss 钉死在 ln(类别数) 小数点后不动、各超参组合 val loss 全同。**修复**：按名字后缀精确
重初始化（只动 `dense.weight`/`dense.bias`），layernorm 等保持预训练权重仅放开 requires_grad。
**纪律（入场券）**：新头范式必须先跑**单批过拟合测试**（1 批 × 20-30 步 @ lr=1e-3，loss 应显著下降；
AST 修复后 3.95→1.12/20步）再进 sweep——本坑曾浪费两轮完整 sweep。loss 恒 ln(类别数) 的排查三选一：
头被冻结（#45）/ 头梯度为 0（本条）/ 特征湮灭（本条）。

## #47 LoRA 候选名撞任务头 + strict=False 静默加载失败（2026-09-18，AST 假退化）

LoRA 目标候选并集里的 **`dense` 撞上 `classifier.dense`**（任务头本体）→ 头被 peft 包裹成
lora.Linear → 保存 head.pt 时键名变 `classifier.dense.base_layer.weight` → validate 用
`load_state_dict(hs, strict=False)` **静默跳过全部键** → LoRA 侧用"新随机头+adapter"评估 →
**假退化**（hit 0.7→0.0、CE 高于机会水平，看似 LoRA 训坏了）。
**修复三件**：① 有新头的范式从 LoRA 候选**排除撞名项**（audio_cls 排除 `dense`；头本来就该直训）；
② 头保存键名规范化（`.base_layer.`→`.`）并过滤 `lora_` 键；③ **`strict=False` 加载后必须校验
命中数>0**（missing/unexpected 打印或计数断言）——本坑两轮 sweep+一轮 validate 全部被污染才发现。

## #48 transformers 5.x WhisperFeatureExtractor 的 max_length 是采样点语义（2026-09-18）

`fe(auds, padding="max_length", max_length=3000)` 在 5.x **不再**把 mel pad 到 3000 帧，而是把音频
当 3000 **采样点**处理（→18 mel 帧）→ Whisper 报 `expects the mel input features to be of length
3000, but found 18`。**修复（版本无关）**：逐条提 mel（不传 max_length），手动
`m[:, :3000]` + `np.pad(m, ((0,0),(0,3000-T)))` 到 3000 帧再 stack。给 FE/processor 传"看起来对"的
参数前先小样本打印输出 shape——5.x 对 4.x 的参数语义有多处静默变化。

## #49 SpeechT5 5.x 四连坑（2026-09-18，tts 范式）

① **reduction_factor=2 要求偶数帧**：奇数帧 labels（603）报 `size of tensor a (603) must match b (602)`
——谱截偶（`spec[:-1] if T%2`）。② **`use_guided_attention_loss` 默认开且 attention_mask=None 崩**
（`'bool' object has no attribute 'sum'`）——config 关掉 + 显式传全 1 attention_mask。
③ **SpectrogramLoss 的 BCE pos_weight 停留 CPU**：criterion 在 forward 内现建、buffer 不随模型上 NPU →
device mismatch——monkey-patch 把 `bce_criterion.pos_weight` 搬到 `logits.device`（模板内置）。
④ **提 mel 用 `audio_target=` 而非 `audio=`**：`fe(audio=...)` 返回归一化波形、`fe(audio_target=...)`
返回 log-mel 谱，**两者键名都叫 `input_values`**——拿错在 decoder prenet 报
`mat1 and mat2 shapes cannot be multiplied (0x154481 and 80x256)`。另：labels-only 调用
（decoder_input_values=None 时 5.x 自动 shift），手传 decoder_input_values 反而帧数错。

## #50 sweep 判据被实现 bug 污染：确认复验与作废重跑（2026-09-18）

sweep 的意义是「**在最终训练配置下**比较超参」——训练器实现有 bug 时（#45 冻头、#46 特征湮灭、
#47 假退化），sweep 的 val loss 排序反映的是 bug 动力学，择优无效。两种处置：
① **确认复验**（bug 不影响排序方向时）：rtdetr/layoutlmv3 首轮冻头 sweep 与修复后复验选出**同一组合**
（2e-4/r32），且复验 val 大幅下移（165.6→97.9）→ 正式 run 用修复版配置有效（沿 cat4-vlm 数据修复
先例）。② **作废重跑**（判据完全失真时）：AST 两轮 sweep（恒 3.9062=ln50 / val 高于机会水平）全作废，
修复后第三轮正常学习（1.42-3.77）才用于择优——**不要用可疑 sweep 的排序将就**。
附带教训：validate 脚本的范式→指标映射字典（LOWER_BETTER 类）新增范式时**漏键会 KeyError 崩在
验证阶段**（训练全白等）——写完新分支先对全部 PARADIGM 值做键完整性自检。

## #51 venv 解释器与 site-packages 生命周期分离：uv python 目录跨会话丢失（2026-09-18）

uv 建的 venv，`bin/python` 是指向 `~/.local/share/uv/python/cpython-3.12-*/bin/python3.12` 的符号链接；
venv 本体在 /mnt（共享盘）、解释器在 /root（本地盘）——**/root 被清理后所有 venv 同时断链**
（`No such file or directory`），而 site-packages 完好。**修复（零依赖重装，勿重建 venv）**：
`pip install uv -i <镜像>` + `UV_PYTHON_INSTALL_MIRROR=https://gh-proxy.com/https://github.com/astral-sh/python-build-standalone/releases/download uv python install 3.12`
装回**原路径**，符号链接自动复原，torch/torch_npu 全套已验证依赖原样恢复（比重建快两个数量级、
无 #39 拖 torch 升级风险）。恢复后必跑：版本核对 + NPU matmul 健康检查。诊断入口：
`ls -la .venv/bin/python`（看悬空指向）+ `cat .venv/pyvenv.cfg`（home 字段）。



## #52 transformers 5.x 键名重构："加载成功但全随机"双杀（2026-09-20，v2 台账 GOT-OCR/Qwen3-ASR remap 实战）

**症状**：老归档 ckpt 加载进 5.x 新类，`load_state_dict(strict=False)` 无报错"成功"，但模型输出全随机
（OCR 乱码/转写不可读）。**根因**：5.x 重构了键名前缀——GOT：`model.layers.*`→`model.language_model.*`、
`vision_tower_high`→`vision_tower`；Qwen3-ASR：`thinker.*`→`model.*` + projector 改名。strict=False 下
新旧键零重叠 → 全部 missing 被静默忽略 → 权重仍是随机初始化。
**修复（双门，缺一不可）**：
1. **数值门**：remap 后 missing=0 且 unexpected=0（不是"尽量少"）；
2. **功能门**：零样本真实推理可读（OCR 能出文字 / ASR 能转写清晰样本）——数值门防漏键，功能门防形状巧合。
**remap 方法**：规则映射（前缀替换表）为主 + shape 匹配兜底（同形状分桶内 sorted 对位，与多模态
shape-remap 同款）。实战：GOT 472/472、Qwen3-ASR 708/708 张量全命中。
**配套 config 迁移**：5.x 不识别老 config 嵌套字段——Qwen3-ASR 的 `thinker_config.*` 需字段级迁移扁平化
（否则 projector 维度落默认 3584 ≠ ckpt 2048，形状错配让 remap 白做）；`audio_config.model_type`
同步改名（`qwen3_asr_audio_encoder`→`qwen3_asr_encoder`）。
**预防**：与 #47（strict=False 静默不加载）同族——任何 strict=False 加载必须核对返回的
missing/unexpected 键数，并抽查若干键确认真实命中。

## #53 自定义 chat 模板角色被静默滤空 → loss 恒 ln2（2026-09-20，Qwen3-Reranker）

**症状**：训练 loss 从头到尾恒 ln2≈0.693（或其它常数），与输入数据完全无关。
**根因**：模型自带 chat 模板用非标准角色——Qwen3-Reranker 模板以 `selectattr("role","equalto","query")`/
`"document"` 提取内容，通用 `{"role":"user"}` 消息被 **selectattr 静默滤空** → 所有输入渲染成同一段
86 token 文本 → 模型只学到先验分布，CE=二分类先验熵 ln2。
**诊断特征**：loss 与输入无关恒定 → **打印渲染后文本**（apply_chat_template 输出），不同样本渲染相同即实锤。
**修复**：按模板期望的角色构造 messages（query/document 而非 user/assistant）；凡用自定义模板的模型，
入训前先渲染 1 条样本人工检查内容确实进入了 prompt。与 #30（无模板注入）同族。
**实战**：修复后 Qwen3-Reranker margin -0.28→+5.93、MRR 0.633→0.742。

## #54 Qwen3ASRProcessor 语义三坑（2026-09-20，thinker 风格 ASR 实战）

1. `proc(text=纯文本, audio=...)` 返回**裸 token**（无 chat 模板、无音频占位展开）——训练/评测输入
   必须走规范路径：`proc.apply_chat_template(含 audio 的 conversation, return_dict=True)`；
2. **labels 掩码=prompt token 长度截断**（prompt 段 -100，只对转写段计 loss）——音频占位展开后
   字符偏移不可靠，改用 token 计数定位；
3. `apply_transcription_request` 有 continue_final_message 兼容 bug（transformers 5.16），**不可用**——
   手工构造 conversation。
实战：Qwen3-ASR-1.7B（remap 见 #52），base/LoRA 同用自定义指令 prompt 口径，CER 0.1385→0.0080（-94%；
base 零样本 CER 在该口径下偏高 0.139，报告如实写明）。

## #55 GroundingDino 三坑（2026-09-20，开放词汇检测 det_grounded 变体）

1. **`get_input_embeddings` 未实现** → peft 包装直接崩。修复：给模型类补丁该方法
   （返回 `self.text_backbone.embeddings` 即可满足 peft 检查）；
2. **labels 是 list[dict]**（COCO 格式）：batch 搬 NPU 时内部张量必须**逐个搬**——只搬顶层图像，
   匈牙利匹配里 cdist 混 device 崩；
3. **post_process 短语解析不稳定**：开放词汇 text label 被整串 prompt 解析成单一标签 → 标签空间爆炸。
   评测改用**类别无关 F1@IoU**（只匹配框、忽略标签文本）+ 低分数阈值（THR=0.1——该系模型 base
   分数上限仅 ~0.15，通用 0.3 阈值下全空）。
实战：grounding-dino-base，类别无关 F1 0.288→0.358（+24%），R 0.508→0.649。

## #56 接口细节四连坑（2026-09-20/21，v2 台账）

1. **SD3Transformer2DModel.forward 位置参数序** = `(hidden_states, encoder_hidden_states,
   pooled_projections, timestep)`——与 SDXL UNet 的调用签名不同；**一律全 kwargs 调用**
   （位置传参错序时 FM loss 仍会"正常"下降，属静默错误）；
2. **Qwen3-VL 需 `mm_token_type_ids`**（M-RoPE 新接口，Qwen2.5-VL 无此键）：processor 输出 dict
   全键透传，别手挑 input_ids/attention_mask/pixel_values 三件套；
3. **DINOv3 类名 `DINOv3ViTModel`**（大小写敏感）——`hasattr(transformers,'Dinov3ViTModel')=False`
   会误判"transformers 不支持"；类名不确定时枚举 `dir(transformers)` 模糊匹配再下结论；
4. **DebertaV2ForTokenClassification 5.x 构造器不收 num_labels kwarg** → 先写 `config.num_labels=K`
   再构造（与 #52 的 config 迁移同族：5.x 把更多构造语义收进 config）。

## #57 DepthPro 高分辨率 eager OOM 与融合优化器禁令（2026-09-20，depth 范式 v2 实战）

- DepthPro 原生 1536×1536 输入 + eager 注意力（无 FA 路径），**batch=2 即 OOM**（60GB+）→
  **BATCH=1**（53GB 峰值通过）；高分辨率回归模型不要硬上 batch，用 GRAD_ACCUM 凑有效 batch；
- **禁 NpuFusedAdamW**（OPTIM=adamw）：CPT v2 批次已实证该模型族融合优化器崩，depth/视觉回归
  一律 plain AdamW；
- 闭式 scale+shift 对齐口径同 vision-ts depth 范式（视差空间 loss、深度空间指标）。
实战：δ1 0.908→0.966、AbsRel 0.093→0.054（-42%）、RMSE -35%。

## #58 数据集归档名与实际内容不符：dinov3-imagenette 实为 tiny-imagenet 200 类（2026-09-20，CPT v2 同坑二次实证）

归档名带 "imagenette"（10 类），实际内容是 **tiny-imagenet 200 类**。按归档名写 N_CLASSES=10 →
标签 0-199 落进 10 类头——**NPU 的 CE 不检查越界**（CUDA 会 device-side assert，NPU 静默算出假 loss），
训练全程 loss"正常"但学到的是垃圾。
**预防（切分前强制）**：扫描数据集实际标签空间（`max(label)+1` 与类别目录数），N_CLASSES 取**实际值**
并写入 split_meta.json；归档名/台账名一律不作为类别数依据。

## #59 sweep/official 驱动三 bug + 链式驱动变量自测（2026-09-20，v2 批量驱动实战）

1. **best.json 路径不一致**：official 驱动读固定路径，sweep_mm RERUN 时输出目录带时间戳 → 读到旧
   择优结果。修复：sweep 输出目录与驱动读取路径统一为同一变量；
2. **validate 非 nh 范式漏传 LORA_RUN_DIR** → head-only 协议的双侧目录加载失效。修复：驱动参数表
   按范式逐项自检（与 #50 漏键同族：新增分支先跑参数完整性断言）；
3. **mlm 验证 preds/truth 混 device**（preds NPU、truth CPU）→ 对比崩或指标失真。修复：指标计算
   入口统一 `.cpu()`；
4. **链式驱动（train→convert→validate→报告）变量解析必须自测**：实战案例——`sed` 未剥 `confirm_`
   前缀直接进 `float()` 崩在链条最后一步（训练数小时白等报告）。链脚本写完后先用 mock 值全链
   dry-run 一遍再上真任务。

## #60 FSDP2 adapter 保存非 peft 标准格式：`.default.` 中缀必须转换（2026-09-20/21，35B/80B 实战）

FSDP2 训练器保存的是 `adapter_lora_state.pt`（`requires_grad` 参数 raw gather + `DTensor.full_tensor()`），
键名含 peft active-adapter 中缀 `.default.`（如 `...q_proj.lora_A.default.weight`），
**PeftModel.from_pretrained 无法直接加载**。
**修复**（convert_fsdp_adapter.py 模式，早期批实证键名规则）：① 键名 `.default.`→`.`；
② `safetensors.save_file(..., metadata={"format":"pt"})` 存为 `adapter_model.safetensors`；
③ 目录需配套 `adapter_config.json`（r/alpha/target_modules 与训练一致）；④ 转换后校验：PeftModel
包装的 trainable 参数量=训练时（防静默丢键，#47/#52 同族）。
实战：35B（21.2M）/80B（7.7M）adapter 均转换后才能做 CE 双证据评估与合并。

## #61 80B MoE FSDP2 三连坑：peft 后缀撞名 / dense OOM / dropout 硬约束（2026-09-21，Qwen3-Coder-Next 74B 实战）

1. **peft ParamWrapper 后缀匹配误包融合专家**：融合专家权重是裸参数 `gate_up_proj`（尾部撞 LoRA 候选
   `up_proj`）与 `down_proj`（直接同名）→ target_modules 后缀匹配把 512 专家权重全部包成可训练，
   **trainable 虚报 3.4B**（优化器态 41GB，未冻结必 OOM）。修复：包装后**事后冻结**名字含
   `.experts.` 的全部参数；且开训前用 **meta 设备 30 秒预验证** trainable 名单（数量+名称抽查，
   应=纯 LoRA 量级，实战 7.7M）；
2. **dense 补丁在超大 MoE 直接 OOM**：中间张量 ∝ E×T（512 专家×长序列，experts 冻结后仍 OOM）→
   **DENSE_CHUNK=128 序列分块**（token 维切 128 块逐块 bmm 再拼回，数学恒等——3 步轨迹差 ≤1.3%，
   bf16 bmm 舍入级；显存降为 ∝ E×chunk；步时 105-140s→73-80s，-30%）；
3. **LORA_DROPOUT 必须 0**：peft 在 ParamWrapper（FSDP2 DTensor 参数包装）路径明示禁止
   lora_dropout>0，非 0 构造即报错；200 步量级本无正则需求，直接写死 0。
实战：FP8→bf16 反量化 74B，200 步 @73s/步 8 卡 FSDP2，train loss 1.034→0.519，CE 双证据 -39.6%。
详见 references/moe-optimization.md §7。

## #62 pkill 宽模式误杀兄弟进程（2026-09-20，并行批量运维实战 ×2）

同机多工作区并行铺卡时（多个 workspace 跑同名驱动脚本），`pkill -f <脚本名>` 类宽模式会把**所有
同 cmdline 的兄弟工作区进程一并杀死**（实战 ×2：另一批次的 sweep 被误杀）。
**正确做法**：杀进程前按 `/proc/<PID>/cwd`（readlink 后匹配目标工作区绝对路径）定位 PID 列表再逐个
kill；或让驱动脚本 cmdline 自带工作区唯一标识、pkill 模式带上该标识。误杀后对应批次的 sweep/official
进度必须全量复核（不要假设"杀之前刚好停在断点"）。

## #63 PyPI `flash-linear-attention[npu]` 不可用：pin torch 2.10 / triton-ascend 3.6.0，无 py312（2026-12-01，Qwen3.5-0.8B 实战）

**症状**：`pip install "flash-linear-attention[npu]"` 试图把 torch 降到 2.10.0、torch_npu 降到
2.10.0.post7，并安装 `triton-ascend==3.6.0`；华为镜像的 triton-ascend 只有 cp310/311/39，
**Python 3.12 无轮子**，安装失败或被迫降级已验证的 torch 2.11。
**根因**：`fla-core[npu]` 的 extra 是固定版本矩阵，不兼容本机 CANN 9.0.1 + torch 2.11 组合。
**解决**：改用 TestPyPI 的专用 AscendC 预编译包（不锁 torch）：
```bash
source /data/cann9/Ascend/cann/set_env.sh
.venv/bin/pip install --no-deps \
  -i https://test.pypi.org/simple/ flash-linear-attention-npu-a2==26.9.0
.venv/bin/pip install protobuf expecttest
python -c "import fla_npu; from fla_npu.ops import ascendc; print('ok')"
```
其他库同理：优先 `*-npu` 预编译包 / gitcode AscendC 仓，不装 CUDA 源码包。

## #64 `fla_npu` 已装但 transformers 仍 fallback：需要包名 shim（2026-12-01，Qwen3.5-0.8B 实战）

**症状**：`import fla_npu` 成功，但训练日志仍打印
`chunk_gated_delta_rule is falling back ... flash-linear-attention is not installed`。
**根因**：transformers 5.x 的 `use_kernel_func_from_hub_with_fallback` 按**包名**找
`fla` / `causal_conv1d`，而 AscendC 包名是 `fla_npu`。
**解决**：在 workspace 建 `ascend_shims/`，提供同名模块（`fla/ops/gated_delta_rule`、
`causal_conv1d.py`）转发到 `fla_npu.ops.ascendc`，并 `export PYTHONPATH=$WS/ascend_shims:$PYTHONPATH`。
用 `scripts/check_ascend_kernels.py` 验证（退出码 0）。注意 `python -I` 会忽略 PYTHONPATH。

## #65 fla_npu 26.9.0 wheel 缺 combined GDN backward：用 `use_composite_core=False` 走 stage-wise（2026-12-01）

**症状**：按官方 main 分支 example 导入时报 `cannot import name 'causal_conv1d_fn' /
'chunk_gated_delta_rule_bwd' from fla_npu.ops.ascendc`；或 combined bwd 未实现。
**根因**：wheel 26.9.0 暴露的是 `npu_*` 分步算子（fwd_h / fwd_o / dhu / dqkwg / dv_local /
prepare_wy / recompute_w_u），没有 combined `chunk_gated_delta_rule_bwd`；main 分支 example
对应更新版本的 API。
**解决**：① 给 `ascendc` 补别名（`causal_conv1d_fn`→`npu_causal_conv1d` 等）；② combined bwd
用 stub 占位；③ 调用 `flash_gated_delta_rule(..., use_composite_core=False)`，全部走 wheel
已有的分步 AscendC 算子。实测前向 cosine 0.99998、反向梯度 cosine≈1.0。

## #66 AscendC causal_conv1d 的 head layout：head_dim=128、head_num=D//128；head_num=D 报 561002（2026-12-01）

**症状**：`aclnnCausalConv1dGetWorkspaceSize failed with aclnnStatus=561002`。
**根因**：AscendC conv 输出是 `[B, head_num, T, head_dim]`，要求 head_dim 为受支持的
64/128/256；直接传 `head_num=D` 会得到 head_dim=1，触发参数错误。
**解决**：`head_dim=128`（D%128==0 时）、`head_num=D//128`；输出
`permute(0,2,1,3).reshape(B,T,D)` 还原。实测 D=128（head_num=1）vs `F.conv1d`
cosine 0.999998（silu 0.999995）。

## #67 `python -I` 忽略 PYTHONPATH，shim 导入测试误报 ModuleNotFoundError（2026-12-01）

**症状**：已 `export PYTHONPATH=$WS/ascend_shims`，但 `python -I` 下仍
`ModuleNotFoundError: No module named 'fla'`。
**根因**：`-I` 隔离环境变量与用户 site，PYTHONPATH 不生效。
**解决**：测试脚本内 `sys.path.insert(0, shim_dir)`，或用不带 `-I` 的解释器；训练/验证
启动脚本（`run_train.sh`/`run_validate.sh`）不要加 `-I`。

## #68 AscendC 与 fallback 的 30 步 loss/验证差异：用首步 loss + 梯度等价做门，不要用末步 loss 判正确性（2026-12-01）

**症状**：AscendC 训练更快（1.44×），但末步 loss 略高（0.9925→1.0308），30 步验证
ROUGE-L 也略低（0.3222→0.2645）。
**根因**：bf16 下不同 kernel 的累加顺序/规约方式不同；LoRA 对微小梯度差异敏感，轨迹
逐步分叉。首步 loss 几乎一致（差 5e-4），反向梯度 cosine≈1.0，说明实现正确。
**解决**：数值门用 **前向 cosine、反向梯度 cosine、首步 loss**；末步 loss 差异只作为
“优化轨迹差异”报告，不作为实现错误。质量敏感场景增加步数（≥100）或使用 fallback
adapter；吞吐优先用 AscendC。报告同时给出速度与质量两组数据。

## #69 `fla_npu` 版本门禁警告：CANN 9.0.1 + torch 2.11 “支持范围内但非发布验证矩阵”（2026-12-01）

**症状**：`import fla_npu` 时 RuntimeWarning：
`environment (CANN 9.0.1, torch 2.11.0+cpu) is inside the supported range but not in the
release-validated matrix`。
**根因**：wheel 的 `_guard.py` 版本矩阵未收录该组合。
**解决**：非致命；先跑小算子数值测试（前向/反向/conv），通过即可用。若需严格验证矩阵，
按官方要求对齐 CANN/torch_npu 版本，不要为了消警告降级已验证的 torch 2.11。

## #70 官方 PyPI 裸装 + CUDA 依赖 = 30 min 白等：镜像测速 + CPU wheel + `--no-deps`（2026-12-02）

**症状**：`pip install torch==2.11.0 torch_npu==2.11.0 transformers peft ...` 从官方 PyPI
安装耗时 31 min，其中大头是 `nvidia-cudnn-cu13` / `cuda-toolkit` 等 ~2.8 GB wheel。
**根因**：① 官方 PyPI 国内实测仅 4.3 MB/s，而完整国内镜像（清华 TUNA）达 49.8 MB/s；
② aarch64 `torch` wheel 的 METADATA 强依赖整套 CUDA 运行时，NPU 机器装了也不用。
**解决**：
1. 用 `scripts/env_setup.py`（对镜像做 16 MB Range **实测测速**，不是 ping；选最快完整源，
   官方兜底）；
2. **torch 优先装官方 CPU wheel**：`pip install -i https://download.pytorch.org/whl/cpu
   --no-deps torch==2.11.0+cpu`（148 MB，零 nvidia；实测与 torch_npu 2.11.0 在 910B3 上正常）。
   ⚠️ 只给 PyPI 的 CUDA build 加 `--no-deps` 不行：`import torch` 时
   `_preload_cuda_deps` 找不到 `libcublasLt.so` 会直接 `ValueError`；
3. `peft`/`accelerate` 也用 `--no-deps`（否则会顺带解析 torch 依赖把 nvidia 拉回来）；
   再补 torch 运行时小依赖 `filelock typing-extensions "setuptools<82" sympy networkx jinja2 fsspec`；
4. `--save-wheels` 落 wheelhouse，后续 `--offline` 秒装。
实测 31 min → 冷装 3.7 min / 离线 1.6 min。注意阿里云镜像对 `torch_npu` 可能 404（同步不全），华为云/TUNA 更稳。

## #71 30 步训练 27.5s/step 的根因不是"没用 NPU"：库级 GDN fallback + eager 小算子调度；安全提速用 micro-batch + chunk32（2026-12-02，Qwen3.5-0.8B/910B3）

**症状**：0.8B 模型 30 步训练 825s（27.5s/step），用户怀疑没有使用昇腾 NPU 接口。
**排查**：
1. NPU **确实在用**：`torch.npu.is_available()` True、matmul 在 `npu:0`、`NpuFusedAdamW`、
   bf16 autocast、峰值显存正常。
2. 慢在库级算子 fallback：transformers 5.16.1 的 Qwen3.5 GDN 因未安装 `fla`/`causal_conv1d`
   走纯 PyTorch 参考实现（float32 + 64 次 Python 循环 + 逐 chunk 循环，18 个线性注意力层）。
3. `torch_npu.npu_chunk_gated_delta_rule` 官方文档标注**仅推理场景**且约束 `L_i ≤ 8`，
   **不能替代训练 prefill**。
4. 单微步剖析（T≈270，B=1）：forward 1.11s + backward 1.64s = 2.76s，其中 GDN 0.80s（29%）；
   batch 1→4 步时 2.76→2.89s（几乎不变）→ 瓶颈是 **eager 小算子调度开销**，不是 NPU 算力。
   `attn_implementation="sdpa"` 无收益（2.76s）。
5. `fla_npu 26.9.0` stage-wise 路径复测：前向 cosine 0.99998，但反向 dq/dk/dv cosine≈0、
   dbeta/dg≈0.5 —— **未过反向数值门**，不可用于训练（与 #65/#68 的加速结论不矛盾，
   但说明不同 transformers/wheel 组合必须逐次复验；启用前按 references/ascend-kernel-integration.md
   的四道数值门检查）。
**解决**（安全、语义不变）：
- `BATCH_SIZE=4` + `GRAD_ACCUM=2`（有效 batch 仍为 8），摊薄 eager 调度开销；
- `GDN_CHUNK_SIZE=32`（短序列比 64 快约 15%，数学等价）；
- 实测 30 步 **825.3s → 170.8s（4.83×）**、5.69s/step；loss 2.156→0.996（首5/末5 -46%），
  与旧版轨迹一致；同 held-out ROUGE-L 0.397→0.384（基本不变）。
- `scripts/lora_train.py.tmpl` 已支持 `BATCH_SIZE>1` 与 `GDN_CHUNK_SIZE`；
  `scripts/bench_step.py.tmpl` 可做单步 forward/backward/GDN 占比剖析。
**注意**：增大 micro-batch 时保持 `BATCH_SIZE × GRAD_ACCUM` 不变；batch=4 在 0.8B 上峰值显存
约 18.8GB，更大模型按显存调整。不要用"未过反向门"的 AscendC 路径换速度。

## #72 Qwen3.5 GDN AscendC shim：必须用 composite forward 的 A/g_cumsum 驱动 stage-wise backward（2026-12-02，Qwen3.5-0.8B/910B3）

**症状**：`fla_npu 26.9.0` 无 combined GDN backward，只能用 stage-wise 反向。但用
**stage-wise 前向**产出的 `A` 做反向时，`dq/dk/dv` cosine≈0（范数接近、方向错误），
或在 `aclnnChunkBwdDvLocal` 报 `aclnnStatus=161001`。
**根因**：当前 wheel 的 stage-wise 前向与反向算子对 `A` 的布局/语义不配套；composite
forward（`ascendc.chunk_gated_delta_rule_fwd`）返回的 `A [B,Hv,T,chunk]`（bf16）与
`g_cumsum [B,T,Hv]`（fp32）才是反向算子期望的输入。
**解决**：
1. 前向用 composite：`o, final_state, g_cumsum, A = chunk_gated_delta_rule_fwd(...)`；
2. 反向用 stage-wise：`flash_chunk_gated_delta_rule_bwd(..., g_cumsum, beta, A, ..., use_composite_core=False)`；
3. 分进程做数值门（避免参考实现与 AscendC 同进程的内存/流干扰）：
   前向 cosine **0.999956**、反向 dq **0.999951** / dk **0.999946** / dv **0.999955** /
   dbeta **0.999985** / dg **0.999985**；
4. shim 模板见 `scripts/ascend_shims/`，完整说明见 `references/gdn-ascend-shim.md`。
**效果**：Qwen3.5-0.8B、B=4/GA=2、30 步 **56.9s（1.90s/step）**；对比优化 fallback
170.8s 是 **3.0×**，对比最初 825.3s 是 **14.5×**；loss 2.238→1.045（-46%）。
**Caveat**：
- shim 内部 bf16、参考实现内部 fp32，固定 batch 下 CE 差约 **+0.084**（logits cos 0.985）；
  前向/反向 cosine 虽 ≥0.9999，仍必须用验证集质量门确认后再采纳；
- composite 仅支持 `K=128`、`V=128/256`、`chunk_size=64/128`；
- stage-wise backward 不返回 `initial_state` 梯度（训练 prefill 的 `initial_state=None` 不受影响）；
- `GDN_CHUNK_SIZE` 只影响 fallback，shim 内部固定 chunk=64。

**质量验证**：同一 2 条 held-out（12 轮）shim LoRA ROUGE-L **0.3903** / 重叠 0.3209；
fallback LoRA 为 0.3838–0.3971 / 0.3196–0.3212，差异 <0.01；Δ ROUGE-L +0.2148。
bf16 vs fp32 的 CE 差（+0.084）未造成可观测质量退化，质量门通过。
