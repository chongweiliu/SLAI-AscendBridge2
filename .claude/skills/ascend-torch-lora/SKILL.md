---
name: ascend-torch-lora
description: 在华为昇腾 NPU（Ascend 910/910B/910C/950 等）上，用 PyTorch + torch_npu + peft 对任意 HuggingFace CausalLM（含多模态模型的文本头，如 Qwen3/3.5、Qwen2、Llama、GLM、Mistral 等）做 LoRA 监督微调（SFT / instruction tuning）的端到端技能。用户只需给出【模型权重路径】+【对话/指令数据集路径】即可启动：自动探测环境/依赖、数据自动转 chat 格式并对 assistant 轮做 loss 掩掩、自动发现 LoRA 目标模块、**自动选路（route_select：按模型大小+空闲卡自动决策单卡/FSDP2 数据并行/device_map 流水线，超参按模型尺寸/步数自动择优，精度优先性能自动最优）**、bf16 autocast + grad-ckpt + cosine 调度、**MoE 模型训练提速（MOE_IMPL=dense/gmm 数学等价补丁，短序列 -34% 步时 / 长序列 3-8×）**、报"昇腾不支持某算子"前的三步算子发现法（本机 CANN/torch_npu 接口 → gitcode.com/cann/AscendC 包 → 文档案例），**transformers 5.x 库级 kernel（fla/causal_conv1d/mamba-ssm）优先接昇腾 AscendC（fla_npu 等）并用包名 shim 接入，最后才接受 fallback；含 Qwen3.5 GDN 的 composite forward + stage-wise backward 训练 shim（实测 1.90s/step）**、默认产出 loss 曲线图+公网可访问直链（catbox.moe/0x0.st/uguu.se 顺序尝试，外网全不通则降级表格）、概要总结、base vs LoRA 验证对比（ROUGE-L/字符重叠/生成长度）。只要用户要在昇腾上"LoRA 微调/SFT/指令微调/对话微调"某模型（含 MoE 模型如 Qwen3.6-A3B/DeepSeek 系），或提到 NPU + LoRA + 对话数据 + loss 曲线 + 验证，或 MoE 训练慢要提速，就应使用本技能——即使用户没明说"skill"。本技能基于 PyTorch + torch_npu + peft（不是 CUDA/deepspeed/unsloth）。非 CausalLM 模型（BERT 类 encoder/双塔嵌入/重排器/seq2seq 翻译/token 分类/MLM 掩码重建/MAE 视觉）的七范式 LoRA 亦支持（embed/seq2seq/rerank/cls/ner/mlm/mim，lora_train_task.py.tmpl，见 non-causal-lm-paradigms.md）。多模态与生成式模型（VLM 图像描述/视觉指令 SFT、文生图扩散模型 UNet LoRA、视频生成 DiT LoRA）的三范式亦支持（vlm/diffusion/video，lora_train_multimodal.py.tmpl，见 multimodal-paradigms.md）。视觉时序与语音音频模型（图像分类/目标检测 DETR/文档版面 NER/单目深度估计/时序预测/ASR 语音识别/音频分类/TTS 语音合成）的八范式亦支持（img_cls/det/layout_ner/depth/forecast/asr/audio_cls/tts，lora_train_vision_ts.py.tmpl 与 lora_train_speech.py.tmpl，见 vision-ts-paradigms.md 与 speech-audio-paradigms.md，含 head-only 基线协议）。与 [[ascend-torch-cpt]]（继续预训练，喂原始语料）区分：本技能是 SFT，喂的是 chat/指令对话数据并只对 assistant 回复算 loss。
---

# Ascend NPU LoRA 监督微调（SFT）技能

## 这是什么

把一个 HF 模型 + 一份对话/指令数据集，在昇腾 NPU 上端到端跑一遍 LoRA SFT，并产出：训练脚本、loss 曲线（含公网直链）、LoRA adapter 权重、概要总结、base vs LoRA 验证对比。

**适用模型类（一类，不是某一个）**：HuggingFace CausalLM 架构的文本生成模型。包括：
- 纯文本 decoder-only LM（Qwen2/Qwen3、Llama、GLM、Mistral、DeepSeek、Yi 等）
- 多模态模型的**文本语言头**（如 Qwen3.5-VL 的 `Qwen3_5ForConditionalGeneration` 用 `AutoModelForCausalLM` 加载即得文本 LM；Qwen2-VL/Qwen2.5-VL 同理）。纯文本 SFT 时不需要图像输入，加载文本头即可。

**与 CPT 的区别（务必分清，选错技能会白跑）**：
| 维度 | ascend-torch-cpt（继续预训练） | ascend-torch-lora（本技能，SFT） |
|---|---|---|
| 数据 | 原始语料（纯文本/文档） | 对话/指令（chat messages：user/assistant 多轮） |
| loss | 全 token 算 next-token CE | **只对 assistant 回复 token 算 loss**，user/system 掩 -100 |
| 训练对象 | backbone 全量或 LoRA | **LoRA 适配器**（冻结 base） |
| 评估 | PPL/acc/F1 | base vs LoRA 生成对比（ROUGE-L/字符重叠/长度） |
| 典型场景 | 喂领域语料再训一轮 | 教会模型按某风格/任务对话 |

用户给的是"对话数据"且要"LoRA"→ 用本技能；给的是"原始语料"要"继续预训练"→ 用 [[ascend-torch-cpt]]。

## 输入（用户给路径即可启动）
- **模型权重路径**（必填）：HF 目录（含 config.json/safetensors/tokenizer）。如 `/mnt/model/Qwen3.5-0.8B`。本地没有则从 modelscope / hf-mirror 下载（设 `HF_ENDPOINT=https://hf-mirror.com`）。
- **对话数据集路径**（必填）：jsonl/json/parquet/csv 均可。每条需含多轮对话字段。`prepare_data.py.tmpl` 默认认 `{"dialogue":[{"student":...,"teacher":...}]}` 或 `{"messages":[{"role":"user","content":...},{"role":"assistant","content":...}]}` 两种格式自动识别；其它格式按 `references/label-masking.md` 的占位约定改 2 个解析函数即可。**给的若是原始语料**（维基/文章/代码/偏好对），先用 `scripts/corpus_to_sft.py.tmpl` 任务化转 chat（4 种已验证范式 + 30%/held-out 切分协议，见 references/raw-corpus-to-sft.md）。
- 可选：步数/轮次（epochs 与 steps 二选一，未给默认 150 步）、seq_len、batch、lr/lora_r 等超参（未给则由 `route_select.py` 按模型大小/步数/数据量自动择优，见 references/hyperparam-selection.md）、抽样比例（如取 50% 多轮）、用卡上限（--max-cards）、小模型是否多卡扩吞吐（--scale-up）。**单卡还是多卡、FSDP2 还是流水线由选路器按模型大小+空闲卡自动决定**，用户无需指定。
- 工作目录：统一建在 **SLAI-AscendBridge2 仓库根目录下的 `lora-ws/` 内**（无则新建）。每个模型一个子目录 **`lora-ws/<模型名>-lora/`**（模型名取权重路径最后一段，如 `/mnt/model/Qwen3.5-0.8B` → `lora-ws/Qwen3.5-0.8B-lora/`）。所有脚本与产物统一归档于此，不散落到仓库根或其他位置。

## 默认产出
- **loss 曲线 png + 公网直链**：上传顺序 catbox.moe → 0x0.st → uguu.se（见 `scripts/plot_loss.py.tmpl`）；外网全不通则降级表格展示（逐 step / 每 10 步 + 首末 10 步均值 + min）。本地 png 与 `loss.jsonl`/`loss_raw.json` 始终保存。临时直链会过期，长期以本地为准。
- **LoRA adapter 权重**：`adapter_model.safetensors` + `adapter_config.json` + tokenizer，可直接 `PeftModel.from_pretrained` 加载推理。
- **验证报告**：`validation_results.json` + `validation_report.md`（base vs LoRA 对比）。
- **概要总结**：`SUMMARY.md`（配置/超参/loss 表/结论）。

## 端到端流程（7 步 + 4b 算子加速）

### 1. 环境探测与搭建
- NPU/CANN：`npu-smi info`、`source /usr/local/Ascend/cann-9.0.0/set_env.sh`（**不要用 latest，它常指向 8.3.RC1 无 FA 内核**，详见 references/pitfalls.md #1）。
- torch/torch_npu/transformers/peft 版本：CANN 9.0.0 配 torch 2.10.0 + torch_npu 2.10.0；transformers 版本须支持目标模型的 `model_type`（如 qwen3_5 需 ≥5.16.1）。
- **建独立 venv（推荐 `env_setup.py`，实测冷装 3.7 min（不存 wheel ~2.7）、离线 1.6 min；不要直接用官方 PyPI 裸装）**：
  ```bash
  python scripts/env_setup.py --venv .venv \
      --torch 2.11.0 --torch-npu 2.11.0 \
      --packages "transformers==5.16.1 peft==0.20.0 accelerate matplotlib sentencepiece protobuf decorator scipy attrs psutil" \
      --wheelhouse ../wheelhouse --save-wheels \
      --cann-env /data/cann9/Ascend/cann/set_env.sh   # 可选：source 后验证 torch_npu 导入
  ```
  三个关键点：① **镜像 Range 实测测速选最快完整源**（实测清华 TUNA 49.8 MB/s vs 官方 4.3，快 11 倍）；② **torch 优先装 PyTorch 官方 CPU wheel** `torch==2.11.0+cpu`（`download.pytorch.org/whl/cpu`，148 MB、零 nvidia 依赖，已实测与 torch_npu 2.11.0 在 NPU 上正常跑 matmul）；PyPI 的 aarch64 torch 是 CUDA build（420 MB），会强拉 ~2.8 GB `nvidia-cuda-*`，仅在无 CPU wheel 时兜底；**`peft`/`accelerate` 也必须 `--no-deps`**（它们硬依赖 torch，正常解析会把 nvidia 轮子又拉回来）；③ **wheelhouse 本地缓存**，下次 `--offline` 秒装；官方 PyPI 只做测速失败兜底。脚本会自动探测 CANN `set_env.sh`（`transformers` 5.x import 时会探测 torch_npu，未 source CANN 会报 `libhccl.so` 缺失）。实测（910B3，2026-12-02）：裸装官方源 31 min → 本脚本**冷装 3.7 min**（含首次 wheelhouse 缓存；不加 `--save-wheels` 约 2.7 min）、**离线装 1.6 min**；venv 从 5.0 GB 降到 1.4 GB。
  也可选 `uv sync --extra ascend`（pyproject 见 `references/env-pyproject.md` / [[uv-env-setup]]）。
- 必设环境变量：`TORCH_DEVICE_BACKEND_AUTOLOAD=0`（规避 autoload 崩，手动 import torch_npu）、`TASK_QUEUE_ENABLE=1`、`ASCEND_RT_VISIBLE_DEVICES=<空闲卡>`（由第 2 步选路器给出，不默认写死 0 号）。`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（单卡/流水线用；**FSDP2 路线脚本会自动禁用**，它破坏 all-gather buffer 复用，pitfalls #19）。
- 健康检查：`torch.npu.is_available()` + `torch.npu.set_device(0)` + 一次 `x@x` matmul（device_count 不算数，pitfalls #2）。

### 2. 自动选路与超参（`route_select.py.tmpl`）——精度优先，性能自动最优
```bash
python scripts/route_select.py --model-dir <模型> --seq-len 2048 [--steps N | --epochs E --data train.jsonl] [--max-cards K] [--scale-up] [--probe --ws-dir <ws>]
```
选路器读**模型参数量/层数/hidden/vocab（safetensors+config）+ npu-smi 空闲卡 + seq/steps/数据量**，输出：
- **路线决策**（按"精度安全前提下性能最优"排序）：
  ① 单卡放得下（权重+LoRA优化器+激活 ≤ 0.85×HBM）→ **single_card**（零通信最快迭代；`--scale-up` 可改多卡扩吞吐）
  ② 单卡放不下 → **FSDP2 数据并行，用满空闲卡**（HCCS 下实测 device_map 的 2.2-4.7×/样本；`--max-cards` 限卡数）
  ③ FSDP2 激活也放不下（超大 seq）→ **device_map 流水线**（激活也分摊，兜底）
- **显存估算**（27B/seq2048 实测对照校准过）
- **自动超参**（模型尺寸/步数/数据量感知，规则见 references/hyperparam-selection.md）：LR（<1B→2e-4, 1-30B→1e-4, >30B→5e-5）、r=16/alpha=32、warmup=10%×步数、grad_accum 凑有效 batch≈8、epochs↔steps 换算
- **可直接复制的 export 启动块**（含 ASCEND_RT_VISIBLE_DEVICES 与对应启动命令）
- **`--probe`（强烈推荐）**：自动跑 2 步试训（输出隔离到 ws/probe_run/ 不污染正式产物），一次性完成：
  ① **兼容性实测**（含 MoE——架构能否跑通、loss 是否合理，替代"理论支持"）
  ② **显存校准**：实测峰值 vs 公式预测，偏差落盘遥测账本 `outputs/route_calibration.jsonl`（积累越多尺寸越准）
  ③ **ETA 外推**：用**末步增量（稳态步时）**×总步数——首步含 NPU 算子编译（可达数倍步时），平均法会高估 ETA 数倍（实测 45min 被均法报成 285min）
**精度优先的保证**：三条路线的训练数值配置完全一致（bf16 autocast + grad-ckpt + eager + cosine），路线只影响并行方式不影响精度；训练前标签自检 + 训练后 base vs LoRA 验证门为强制步骤（见核心原则）。

### 3. 数据准备（`prepare_data.py.tmpl`；原始语料用 `corpus_to_sft.py.tmpl`）
- 抽样（如取 50% 多轮）：固定 seed 可复现。
- 转 chat messages：`[{"role":"system","content":...}, {"role":"user","content":student}, {"role":"assistant","content":teacher}, ...]`。
- **原始语料（维基/文章/代码/偏好对）**：`corpus_to_sft.py.tmpl` 一条命令任务化（4 种范式）并产出 train/probe/val_loss/val10 四份文件 + 索引审计（30% 池 + held-out 严格不相交）；**切点受 prefix_cap 约束 + 前缀不截断 + 内置无间隙自检**（pitfalls #26：间隙曾致 83.7% 样本不可学、模型跳段生成）。
- **loss 掩掩（核心，详见 references/label-masking.md）**：只对 assistant 回复 token 算 loss，user/system 标 -100。用**字符偏移映射法**（稳健，不依赖 chat template 实现）：① `apply_chat_template(tokenize=False)` 渲染全字符串；② `tok(rendered, return_offsets_mapping=True, add_special_tokens=False)` 拿 token→字符映射；③ 在字符串中 find assistant 块的起止特殊标记（如 `<|im_start|>assistant\n` ... `<|im_end|>\n`）得字符区间；④ token 的 offset 落在任一 assistant 区间即为 label token。**优先试 `return_assistant_tokens_mask=True`，但若返回全 0（如 Qwen3.5 的 bug）则用字符偏移法兜底。**

### 4. 训练脚本（`lora_train.py.tmpl` / `lora_train_fsdp.py.tmpl`，由第 2 步选定）
- 加载：`AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, attn_implementation="eager")`。eager attention 在 NPU 纯 torch 算子可用，无 FA 内核依赖（CANN 8.3.RC1 也能跑，只是慢）。若 CANN 9.0.0 + 模型支持可试 sdpa。
- **MoE 模型提速开关（fsdp 模板）**：`MOE_IMPL=eager|dense|gmm`（默认 eager）。dense=稠密 bmm 补丁（短序列 T≲500 最快，实测 -34% 步时）；gmm=npu_grouped_matmul 分发（长序列 T≥1024 单层 3-8×、显存省 30%）。两者数学等价，选型与等价性验证协议见 references/moe-optimization.md。
- **LoRA 目标自动发现**：扫 `model.named_modules()`，取所有 `nn.Linear` 的末名，与候选 `[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj, ...]` 交集作为 target_modules。混合注意力架构（如 Qwen3.5 的 gated delta network）还会命中 `in_proj_qkv/in_proj_a/in_proj_b/in_proj_z/out_proj` 等——自动发现可覆盖，无需手填。
- 优化器：**`NpuFusedAdamW`**（昇腾融合优化器），`zero_grad(set_to_none=False)`（True 会报错，pitfalls #5）。
- 精度：bf16 autocast（`torch.autocast("npu", dtype=torch.bfloat16)`）。base 冻结，只 LoRA 参数 `requires_grad`。
- 调度：cosine + warmup。逐 step 记录 loss 到 `loss.jsonl`。
- `use_cache=False`（训练时）。
- **大模型(≥13B)多卡训练，两条路线都已实测跑通（27B/Qwen3.5）**：
  - **路线A：FSDP2 数据并行（吞吐优先，实测 2.18× 提速/样本）**——用 `scripts/lora_train_fsdp.py.tmpl`，`python -m torch.distributed.run --nproc_per_node=N` 启动。**必须**：① 禁用 `expandable_segments`（它破坏 FSDP2 all-gather buffer 复用致假 OOM，pitfalls #19 根因①）；② 训练前 `model.train()`（否则 GC 被跳过、全层激活压单卡，pitfalls #19 根因②）；③ 只逐层 `fully_shard` 不切顶层 + 顶层参数手动上 NPU；④ `torch.optim.AdamW`；⑤ adapter 保存用 `requires_grad` 参数 + `DTensor.full_tensor()`（所有 rank 都要执行，集合通信）；⑥ 保存的 raw state 键含 `.default.` 中缀**非 peft 标准格式**，PeftModel 加载前必须转换（pitfalls #60）；⑦ MoE 模型包装后**事后冻结 `.experts.`**（peft 后缀撞名会误包融合专家，trainable 虚报，pitfalls #61）+ `LORA_DROPOUT=0`。27B 4-die 实测：3.15s/样本；35B/74B MoE 实测见 references/moe-optimization.md §6-7。
  - **路线B：device_map 流水线（稳妥简单）**——`DEVICE_MAP=auto` + `MAX_MEMORY="0:16GiB;1:16GiB;2:16GiB;3:16GiB"`（强制切分，auto 默认不切）+ `GRADIENT_CHECKPOINTING=1` + **`model.train()`**。AdamW（pitfalls #15）+ 装 CANN GE 依赖 `decorator scipy`（pitfalls #14）。mb≥2 填流水线再提速 27%（pitfalls #20）。27B 4-die 实测：6.87s/样本。
  - 选型：吞吐优先路线A（HCCS 快互联下通信被计算掩盖）；求稳/不想管分布式细节用路线B。详见 pitfalls #13-20。

### 4b. 库级算子加速（fla / causal_conv1d / hub kernels）——优先 Ascend，不默认 fallback

训练日志出现 `... falling back to its reference PyTorch implementation because <pkg> is not installed`
时，**不要直接接受 fallback**；按下面顺序把库级 kernel 接到昇腾：

1. **本机 torch_npu 原生**：盘点 `torch.ops.npu.*`（如 `npu_chunk_gated_delta_rule`、
   `npu_fused_causal_conv1d`、`npu_masked_causal_conv1d`）与 CANN aclnn 头文件。
2. **昇腾 AscendC 包 / gitcode**：优先 `flash-linear-attention-npu-a2/a3/a5`（TestPyPI，模块
   `fla_npu`）、`gitcode.com/cann/ops-transformer`、`torchtitan-npu`、MindSpeed、vLLM-Ascend。
   **不要装 PyPI 的 CUDA 源码包**：`fla-core[npu]` pin torch 2.10/triton-ascend 3.6.0，
   而 triton-ascend 无 py312 轮子，会降级已验证的 torch 2.11。
3. **包名兼容层**：transformers 按包名找 `fla` / `causal_conv1d`。在 `ascend_shims/` 下提供
   同名模块，把 `chunk_gated_delta_rule` / `causal_conv1d_fn` 等接到 `fla_npu.ops.ascendc`，
   并把 `ascend_shims` 加进 `PYTHONPATH`（`python -I` 会忽略 PYTHONPATH）。
4. **签名/layout 适配**：transpose `[B,T,H,D] ↔ [B,H,T,D]`；causal_conv1d 输出
   `[B,head_num,T,head_dim]`，`head_dim=128`、`head_num=D//128`（`head_num=D` 报 561002）；
   wheel 无 combined GDN backward 时用 `use_composite_core=False` 走 stage-wise。
5. **数值门 + 全量对比**：前向 cosine ≥0.999、反向梯度 cosine≈1.0、conv cosine ≥0.999、
   首步 loss 差 <1e-3；再跑全量对比步时/显存/验证 ROUGE-L。**只有 1–3 都不可用才 fallback，
   且必须在 SUMMARY 写明排查范围与原因。**

训练前用脚本做 readiness gate：

```bash
python scripts/check_ascend_kernels.py \
  --module transformers.models.qwen3_5.modeling_qwen3_5 \
  --funcs causal_conv1d_fn,torch_chunk_gated_delta_rule,torch_recurrent_gated_delta_rule
```

实测（Qwen3.5-0.8B，30 步）：训练 355.6s→247.4s（1.44×）、显存 5.77→4.39GB；首步 loss
差 5e-4，末步 loss 0.9925→1.0308（bf16 轨迹漂移），30 步验证 ROUGE-L 0.3222→0.2645
（短训质量略低，建议 ≥100 步再比较）。完整操作见 `references/ascend-kernel-integration.md`。

> **2026-12-02 复测 caveat（Qwen3.5-0.8B / transformers 5.16.1 / wheel 26.9.0）**：
> 前向 cosine 0.99998，但 stage-wise 反向 dq/dk/dv cosine≈0、dbeta/dg≈0.5，**未过反向门**，
> 不可用于训练。该组合下改用安全提速：`BATCH_SIZE=4 + GRAD_ACCUM=2`（有效 batch 不变）
> `+ GDN_CHUNK_SIZE=32`，30 步 825.3s→170.8s（4.83×），loss/验证基本不变（pitfalls #71）。
> 任何 AscendC 路径启用前都必须用 `scripts/test_ascend_gdn.py.tmpl` 复验反向 cosine。
>
> **2026-12-02 已跑通（同 wheel）**：关键是**用 composite forward 的 `A`/`g_cumsum`
> 驱动 stage-wise backward**（用 stage-wise forward 的 A 会导致反向 cos≈0/161001）。
> shim 数值门：前向 0.999956，反向 dq/dk/dv/dbeta/dg 均 ≥0.99994；30 步 **56.9s
> （1.90s/step）**，对优化 fallback **3.0×**、对最初 **14.5×**。模板在
> `scripts/ascend_shims/`，完整说明见 `references/gdn-ascend-shim.md`。
> 质量门：同一 2 条 held-out 的 LoRA ROUGE-L **0.3903**（fallback 0.3838–0.3971，
> 差异 <0.01）；bf16 vs fp32 的 CE 差约 +0.084 未造成可观测质量退化。

### 5. 绘制 loss 曲线（`plot_loss.py.tmpl`）
- matplotlib 画 loss + smoothed + LR 双轴。
- 上传 catbox.moe → 0x0.st → uguu.se 拿公网直链。

### 6. 验证（`validate.py.tmpl`，base vs LoRA 对比）
- **默认只跑 1–3 条**（`N_VAL=3`）看趋势即可，控制在 ~8 min 内：生成是逐轮串行，实测（910B3）3 条/18 轮 ×2 模型 **307 s（5.1 min，含加载 5.4 min）**；8 条/46 轮 ×2 模型 813 s（13.7 min）。需要统计显著性时才显式调大 `N_VAL`；`VAL_MAX_NEW` 默认 64（回复普遍 <60 字，调大会显著拉长 base 侧耗时）。脚本在首条后打印 ETA，超预算就降 `N_VAL`。
- 从**未参与训练**的数据中选 N 条（复现训练抽样 seed 求补集，再另取 seed 选 N）；**预切分好的验证文件**（≤N_VAL×2 条）模板自动全量使用，不会被 SAMPLE_RATIO 静默抽半（pitfalls #27）。
- **teacher-forced 多轮**：逐 assistant 轮，用 GT 的 student/assistant 历史 + 当前 student 作上下文，`add_generation_prompt=True` 生成 teacher，与 GT 对比。
- 指标：char-level ROUGE-L F1（LCS）、字符重叠（Jaccard multiset）、生成长度。三者互补（详见 references/eval-metrics.md）。
- base 与 LoRA 各跑一遍，算 Δ。
- **生成口径三注意**（pitfalls #31/#32/#30）：base 模型「模板收尾 token ≠ eos」时 `VAL_EOS_ID` 显式指定停止符；Qwen3 系自动 `enable_thinking=False` 且指标剥离 `<think>` 块；无模板模型自动注入 User/Assistant 模板（与训练一致）。
- **对照实验**（备选超参验证）必须 `OUT_JSON` 指独立文件，否则覆盖主结果（pitfalls #29）。
- **超参择优**：两阶段 sweep（lr×3 @ r16 → 最优 lr 下 r∈{8,32}，各 60 步）以 64 条 held-out assistant CE 为判据，协议与 4 模型实测数据见 references/hyperparam-selection.md；CE 与生成质量可能背离，开放式任务报告双证据（pitfalls #33）。**35B+ 大模型/开放式续写终判用 `scripts/val_ce_big.py.tmpl` 补 CE 双证据**（64 条 held-out、device_map 多卡，协议见 references/eval-metrics.md；35B/80B 实测 CE 为主判据）；35B+ 的 sweep 可降级为**确认双组合**（成本考量，见 hyperparam-selection.md）。

### 7. 概要总结
- `SUMMARY.md`：环境/模型/数据/LoRA 配置/超参/loss 表/结论。

## 核心原则（务必内化）

1. **先 Eager 基线，再谈融合。** NpuFusedAdamW 等融合路径只在 Eager 单卡 loss 正常后才上。不要没基线就归因到融合层。
2. **只对 assistant token 算 loss。** SFT 的本质——user/system 不参与梯度。mask 做错等于在做 CPT，loss 看似下降但学错东西。**用字符偏移法验证 label token 数 > 0 且不含 user token**（见 references/label-masking.md 的自检片段）。
3. **CANN 必须用 9.0.0+（或 8.5.0+）。** latest 软链常指向 8.3.RC1（无 FA 编译内核），attention 模型会报 "Cannot find binary for op FlashAttentionScore"。eager 可绕过但慢。
4. **`torch_npu` 必须 `import` 才注册 NPU 后端**（autoload=0 时）。以 `torch.npu.is_available()` 为准，不要看 device_count。
5. **NpuFusedAdamW 的 `zero_grad(set_to_none=False)`**；否则报 "set_to_none is not supported in fused optimizers"。
6. **`apply_chat_template(tokenize=True)` 返回 BatchEncoding（dict），`len()` 是键数（通常 2）不是 token 数。** 取 token 数用 `seg['input_ids']`（pitfalls #4）。
7. **精度优先于速度。** 若怀疑融合/量化改变数值，先用验证集 ROUGE-L/生成样例校验 base 一致性再接受加速。
8. **MoE 模型训练慢先查专家分发，优化前必须分相实测。** transformers 的 MoE eager 实现是 Python 逐专家循环（短序列下纯调度开销，每前向 7万+ 微小内核）。两条数学等价补丁：`MOE_IMPL=dense`（短序列 -34% 步时）/ `MOE_IMPL=gmm`（grouped GEMM，长序列 3-8×/省显存 30%），见 references/moe-optimization.md。优化决策靠分相计时探针（fwd/bwd/opt/comm），不靠直觉——GC 直觉上该关、实测该开。
9. **报"昇腾不支持 X"之前，先走三步算子发现法**（见 references/npu-op-discovery.md）：① 盘点本机 CANN 注册接口（aclnnop 头文件 / torch_npu custom_ops / 二进制 schema）→ ② 搜 https://gitcode.com/cann 官方仓（ops-transformer / torchtitan-npu / catlass / cann-recipes-train）→ ③ 结合文档与参考案例写最小用例实测。PyTorch/CUDA 的函数在昇腾上几乎都有对应物；"NPU 无此内核"绝大多数时候只是"没找到入口"（grouped GEMM 曾被误判，次日即推翻）。结论必须写明排查范围与实测数据。
10. **改动训练数值路径后必须做等价性验证**（三层）：微观 dx/dw 对照 → 同种子 step1 loss 近逐位 → 多步轨迹在噪声带内重合。注意 LoRA A 随机初始化导致 step2+ 天然有 ~0.5-2% 重跑偏差，勿误判（pitfalls #25）。
11. **「前缀→续写」类任务化切分必须无信息间隙。** 切点受 prefix_cap 约束 + 前缀不做事后截断（所见即所续），切分器内置 `prefix ≤ cap×1.15` 自检（pitfalls #26：间隙曾致 codeparrot 83.7% 样本不可学、模型跳段生成、ROUGE -0.21，修复后转正）。
12. **验证与批处理防三坑**：预切分验证文件全量使用（#27）；多工作区顺序批处理用子 shell 隔离 env（#28）；对照实验 OUT_JSON 指独立文件（#29）。生成验证口径：base 模板/eos 不一致用 VAL_EOS_ID（#31）、思考块剥离（#32）、无模板模型一致注入（#30）；CE 择优与生成质量可能背离，开放式任务双证据（#33）。
13. **多模态范式四纪律**（vlm/diffusion/video，见 references/multimodal-paradigms.md）：① 切分/提取产物一律**绝对路径**，且 try/except 批处理循环结尾 assert 产出数>0（#41：生成式范式会静默 0 样本）；② 就地改文件必须**临时文件+os.replace 原子替换**（#42：截断事故清空过 train.jsonl）；③ 生成式验证必须**固定随机性**（per-sample seed 的噪声/时间步，base/LoRA 严格可比，同 mlm/mim 固定掩码原则）；④ 重编码成本高的模态（VAE latents/文本嵌入/mel 谱）用**预编码缓存**（key=数据文件哈希、路径不随 OUT_DIR 变），sweep 各组合复用。评测口径有限制时（如 Wan 零文本嵌入=「无条件去噪」非完整 T2V、tts 无 vocoder=mel 域非波形）报告必须如实记录，不得夸大结论。
14. **新头范式五纪律**（img_cls/det/layout_ner/audio_cls，见 references/vision-ts-paradigms.md）：① 任务头新初始化时 base 侧=**head-only 基线**（冻结骨干只训头，与 LoRA run 同 HEAD_SEED/步数/lr），对比回答"LoRA 是否优于线性探针"；② `get_peft_model` 会冻结模型内新头——包装后**重新 requires_grad=True + trainable 按 id 去重**，且模型内头 **`.float()`**（NpuFusedAdamW 拒纯 bf16 参数组）（#45）；③ 头重初始化**只动 Linear 绝不动 LayerNorm**（清零 layernorm 会特征湮灭→CE 恒 ln(类别数)）（#46）；④ LoRA 候选名防**撞任务头**（'dense' vs classifier.dense→head.pt 键名 base_layer.*→strict=False 静默不加载假退化），strict=False 加载后必须校验命中数>0（#47）；⑤ 进 sweep 前先跑**单批过拟合测试**（1 批×20-30 步@lr1e-3 loss 应显著下降）；sweep 判据被实现 bug 污染时确认复验或作废重跑（#50）。

15. **库级 kernel 默认走 Ascend，fallback 是最后手段。** 训练日志出现 "falling back to its reference PyTorch implementation" 时，按"torch_npu 原生 → AscendC 包/gitcode → 参考桥接 → 才 fallback"顺序处理（见 references/npu-op-discovery.md 与 references/ascend-kernel-integration.md）。包名兼容层（`fla`/`causal_conv1d`）是 transformers 5.x 的关键；接入后必须过前向/反向/conv/首步 loss 四道数值门。禁止静默接受 fallback，禁止把"包不存在"当成"NPU 不支持"。
16. **fallback 确认后先做单步剖析，再决定优化路径。** 用 `scripts/bench_step.py.tmpl` 测 forward/backward/GDN 占比；若增大 micro-batch 时步时几乎不变，说明瓶颈是 eager 小算子调度而非算力，优先在 `BATCH_SIZE×GRAD_ACCUM` 不变的前提下增大 micro-batch（短序列常见 4~8），并可用 `GDN_CHUNK_SIZE=32` 缩短参考实现循环。不要为追 AscendC 而使用未过反向数值门的路径（前向 cos≥0.999 且反向 cos≥0.99 才可训练）。Qwen3.5 GDN 的正确 AscendC 训练路径是 **composite forward 的 `A`/`g_cumsum` + stage-wise backward**（见 `references/gdn-ascend-shim.md`），模板在 `scripts/ascend_shims/`；启用后仍需用验证集质量门确认 bf16 vs fp32 的 CE 差（实测约 +0.084）。

## 通用性矩阵（适用范围）

| 模型/场景 | 支持度 | 说明 |
|---|---|---|
| HF CausalLM 纯文本（Qwen2/3/3.5、Llama-2/3、GLM、Mistral、DeepSeek、Yi 等） | ✅ 完整验证 | 0.8B（单卡）~27B（FSDP2 8-die）两端实测 |
| 多模态模型文本头（Qwen3.5-VL / Qwen2-VL 系） | ✅ 验证 | `AutoModelForCausalLM` 加载即文本头，纯文本 SFT 无需图像（pitfalls #10） |
| 混合注意力（gated delta / linear attention） | ✅ 验证 | LoRA 目标自动发现含 in_proj_* 系列 |
| 混合线性注意力/GDN 库级 kernel（Qwen3.5，fla/causal_conv1d） | ✅ 实测（2026-12-01/02，910B3） | `flash-linear-attention-npu-a2==26.9.0`；**正确训练路径 = composite forward 的 A/g_cumsum + stage-wise backward**（`scripts/ascend_shims/`，见 references/gdn-ascend-shim.md）：前向 0.999956、反向 ≥0.99994，30 步 **1.90s/step**（对优化 fallback 3.0×、对最初 14.5×）。⚠️ 直接用 stage-wise forward 的 A 反向会 cos≈0/161001（pitfalls #72）；bf16 vs fp32 CE 差约 +0.084；质量门 held-out ROUGE-L **0.3903**（fallback 0.384–0.397，差 <0.01） |
| MoE 模型 | ✅ 实测（Qwen3.6-35B-A3B, 14卡FSDP2；OLMoE-1B-7B-0924 单卡） | 跑通且 loss 正常；**限制**：融合路由专家非 nn.Linear 挂不上 LoRA，仅注意力+共享专家被适配（21.2M 参数），见 pitfalls #21；**训练提速**：`MOE_IMPL=dense/gmm` 数学等价补丁（-34% 步时 / 长序列 3-8×），见 moe-optimization.md；OLMoE 实测 CE -20.9%/ROUGE +0.013（#30） |
| 无原生 chat template 的模型（OLMoE-0924 等） | ✅ 实测 | 训练/验证一致注入 User/Assistant 模板 + ASSISTANT_START/END env（#30，模板已内置注入） |
| 原始语料任务化（维基/文章/代码/偏好对 → SFT） | ✅ 实测（4 数据集） | `corpus_to_sft.py.tmpl` 4 种范式 + 无间隙切分自检 + 30%/held-out 协议，见 raw-corpus-to-sft.md（#26） |
| 数据格式：messages / dialogue(student-teacher) / Alpaca | ✅ 验证 | prepare_data 三格式自动识别 |
| chat 模板：ChatML / Llama-3 / Llama-2 / Mistral / DeepSeek | ✅ | 定界符表见 label-masking.md，可 env 覆盖 |
| QLoRA / 量化基座 | ❌ 不支持 | 后续可扩展（NPU 量化路线另议） |
| 非 CausalLM 七范式（embed 双塔嵌入 / seq2seq 翻译 / rerank 重排 / cls 分类 / ner 实体识别 / mlm 掩码重建 / mim MAE 视觉） | ✅ 实测（2026-09-10/11 两批九模型：bge-m3/nllb-200/bge-reranker/distilbert/bert-NER/ClinicalBERT/ChemBERTa/esm2/Prithvi） | `scripts/lora_train_task.py.tmpl` 按 `PARADIGM` 切换，LoRA 目标跨架构自动发现（含 timm Block 的 qkv/proj）；详见 references/non-causal-lm-paradigms.md（含两类「无提升」的正确结论：数据量不足过拟合 / 完美饱和）；其余非 CausalLM 任务仍超范围 |
| 多模态三范式：vlm 视觉语言 SFT（Qwen2-VL/2.5-VL 系）/ diffusion 文生图（SDXL/UNet 系）/ video 视频生成（Wan DiT 系） | ✅ 实测（2026-09-11 台账第 4 大类三模型，3/3 改善：Qwen2.5-VL-3B ROUGE-L 0.531→0.593、SDXL 固定噪声 MSE -47.6%、Wan2.1 MSE -55.4%；2026-09-18 以 skill 模板全量重跑复现，SDXL/Wan 逐位一致） | `scripts/lora_train_multimodal.py.tmpl` + `scripts/validate_multimodal.py.tmpl` 按 `PARADIGM` 切换；预编码缓存（sweep 复用）+ peft 后缀匹配 attention + 固定噪声验证；详见 references/multimodal-paradigms.md（含 Wan 零文本嵌入口径限制、pixel_values concat 等 #41-#44） |
| 视觉时序五范式：img_cls 图像分类（ViT/DINO 系）/ det 目标检测（RT-DETR 系）/ layout_ner 版面 token 分类（LayoutLMv3 系）/ depth 单目深度（Depth-Anything 系）/ forecast 时序预测（TimesFm 系） | ✅ 实测（2026-09-18 台账第 5 大类五模型，5/5 改善：layoutlmv3 F1 0.52→0.85、DAv2 AbsRel -44%、dinov2 CE -40%、rtdetr 预算内改善、timesfm 近同源小幅） | `scripts/lora_train_vision_ts.py.tmpl` + `scripts/validate_vision_ts.py.tmpl` 按 `PARADIGM` 切换；**head-only 基线协议**（新头范式 base 侧=冻骨干只训头）+ 对齐式回归 loss + MASE；详见 references/vision-ts-paradigms.md（含 peft 冻头/bf16 优化器/头重初始化三坑 #45-#47） |
| 语音音频三范式：asr 语音识别（Whisper 系）/ audio_cls 音频分类（AST 系）/ tts 语音合成（SpeechT5 系） | ✅ 实测（2026-09-18 台账第 6 大类三模型，3/3 改善：whisper CER -51%、AST top1 7/10→10/10 CE -91.5%、speecht5 mel MSE -37%） | `scripts/lora_train_speech.py.tmpl` + `scripts/validate_speech.py.tmpl` 按 `PARADIGM` 切换；mel 预编码缓存 + batch1×grad_accum（变长谱）+ CER 双侧规范化；详见 references/speech-audio-paradigms.md（含 transformers 5.x 语音栈五坑 #48-#49） |

## 何时用本技能 vs 其它

- **CPT（原始语料继续预训练）** → [[ascend-torch-cpt]]
- **全量微调（不冻结 base，显存够、要彻底改行为）** → 改 `lora_train.py.tmpl` 去掉 peft、放开 `requires_grad`（注意 64GB 单卡全量训 7B+ 仍吃力，优先 DDP/FSDP2，见 [[ascend-torch-cpt]] 的并行策略）
- **RL 后训练（GRPO/RLHF）** → [[ascend-torch-cpt]] 的 `references/text-lm-rl.md`（RL 范式与 SFT 不同，先有 SFT/全量基线再上 RL）
- **推理优化（不训练，只加速推理）** → [[torch-npu-optimization]]

## 文件清单
- `scripts/env_setup.py.tmpl` — 镜像实测测速 + `--no-deps` 快速安装 + wheelhouse 离线复用（纯标准库；实测 31 min → 冷装 3.7 min / 离线 1.6 min）
- `scripts/route_select.py.tmpl` — 自动选路器：模型大小+空闲卡+seq/steps → 单卡/FSDP2/device_map + 显存估算 + 自动超参 + export 启动块（纯标准库，无需 torch）
- `scripts/prepare_data.py.tmpl` — 数据抽样 + 转 chat + loss 掩掩（字符偏移法）
- `scripts/corpus_to_sft.py.tmpl` — 原始语料（维基/文章/代码/偏好对）任务化切分器：4 种范式 + 无间隙自检 + 30%/held-out 协议（2026-09-10 四数据集实战）
- `scripts/lora_train.py.tmpl` — LoRA SFT 训练（自动发现目标、NpuFusedAdamW、bf16、loss 记录、无模板模型自动注入 chat template）
- `scripts/lora_train_task.py.tmpl` — 非 CausalLM 七范式 LoRA 训练器（embed/seq2seq/rerank/cls/ner/mlm/mim，PARADIGM 环境变量切换；两批九模型实战验证）
- `scripts/lora_train_multimodal.py.tmpl` — 多模态三范式 LoRA 训练器（vlm/diffusion/video，PARADIGM 环境变量切换；预编码缓存 + shape-remap 加载 + 文件头适配点注释；台账第 4 大类三模型实战验证）
- `scripts/validate_multimodal.py.tmpl` — 多模态三范式 base vs LoRA 验证（vlm 贪心生成 vs 多参考取 max ROUGE-L / diffusion、video 固定噪声 MSE；OUT_JSON 可覆盖）
- `scripts/lora_train_vision_ts.py.tmpl` — 视觉时序五范式 LoRA 训练器（img_cls/det/layout_ner/depth/forecast，PARADIGM 切换；LORA_DISABLE=1 head-only 基线模式 + FP32 开关 + HEAD_SEED；台账第 5 大类五模型实战验证）
- `scripts/validate_vision_ts.py.tmpl` — 视觉时序五范式 base vs LoRA 验证（top1+CE / F1@IoU0.5 / 实体F1 / AbsRel+δ1+RMSE / MASE+MAE；BASE_RUN_DIR/LORA_RUN_DIR 双侧头加载）
- `scripts/lora_train_speech.py.tmpl` — 语音音频三范式 LoRA 训练器（asr/audio_cls/tts，PARADIGM 切换；mel 预编码缓存 + batch1×GRAD_ACCUM + transformers 5.x 语音栈修复内置；台账第 6 大类三模型实战验证）
- `scripts/validate_speech.py.tmpl` — 语音音频三范式 base vs LoRA 验证（CER+ROUGE-L / top1+CE / teacher-forced mel MSE）
- `scripts/lora_train_fsdp.py.tmpl` — 大模型 FSDP2 数据并行训练（27B 实测 2.18×/样本；含 expandable_segments 禁用与 train() 两个关键修复；MoE 可选 dense/gmm 等价提速补丁 + batch>1 右填充；超大 MoE 加 DENSE_CHUNK 分块 + experts 事后冻结，pitfalls #61；adapter 保存后需转 peft 格式，pitfalls #60）
- `scripts/plot_loss.py.tmpl` — loss 曲线 + 公网上传
- `scripts/validate.py.tmpl` — base vs LoRA teacher-forced 多轮验证（预切分文件全量用/思考块剥离/VAL_EOS_ID/OUT_JSON 可覆盖/无模板注入）
- `scripts/val_ce_big.py.tmpl` — 大模型(35B+) base vs LoRA held-out CE 双证据（device_map 多卡 + MAX_MEMORY 强制切分；开放式续写终判主证据，协议见 references/eval-metrics.md，35B/80B 实测）
- `scripts/run_env.sh.tmpl` — 环境变量与 CANN source
- `scripts/run_train_shim.sh.tmpl` — AscendC GDN shim 一键启动（复制 `scripts/ascend_shims/`、设置 `PYTHONPATH`、B=4/GA=2、`GDN_CHUNK_SIZE=0`）
- `scripts/check_ascend_kernels.py.tmpl` — 库级 kernel readiness gate：检查 transformers 实际解析到 `fla`/`causal_conv1d`/`mamba-ssm` 等外部实现还是 torch fallback；可 `--list-npu-ops` 盘点本机 `torch.ops.npu` 候选
- `scripts/bench_step.py.tmpl` — 单步性能剖析：forward/backward/GDN 累计占比、batch/chunk 对比；fallback 确认后先用它判断瓶颈（eager 调度 vs 算力）再决定 micro-batch 调优
- `scripts/test_ascend_gdn.py.tmpl` — AscendC GDN shim 数值门（前向 cosine + 反向 dq/dk/dv/dbeta/dg cosine）；反向未过门不得用于训练
- `references/pitfalls.md` — 踩坑全集（72 条，避免重复浪费时间；#63-#72 为库级 AscendC 算子接入、fallback 性能调优与 GDN 训练 shim）
- `references/moe-optimization.md` — MoE 训练提速双路线（dense/gmm 补丁代码、选型表、等价性验证协议、已试错清单）
- `references/npu-op-discovery.md` — 三步算子发现法（本机 CANN 接口盘点 → gitcode.com/cann 搜索 → 文档案例落地；报"不支持"前的强制排查流程）
- `references/ascend-kernel-integration.md` — 库级 kernel（fla/causal_conv1d/mamba-ssm）昇腾优先接入全流程：torch_npu 盘点 → AscendC 包/gitcode → 包名兼容层/shims → 数值门 → 训练/验证对比；含 Qwen3.5 实测基线、可复用 shim 骨架，以及 2026-12-02 复测“前向过、反向未过门”的 caveat 与安全 fallback 提速方案
- `references/gdn-ascend-shim.md` — Qwen3.5 GDN 的 AscendC 训练 shim 完整配方：**composite forward 的 A/g_cumsum 驱动 stage-wise backward**、数值门（前向 0.999956 / 反向 ≥0.99994）、30 步 1.90s/step、bf16 vs fp32 CE 差 +0.084 的处理与限制
- `scripts/ascend_shims/` — 可复用 shim 模板（`fla/` 包名兼容层、`_gdn_autograd`、`_gdn_ascendc`、`causal_conv1d`、`_triton_stub`）；复制到工作区 `ascend_shims/` 并加入 `PYTHONPATH` 即启用
- `references/label-masking.md` — loss 掩掩三种方法 + 自检
- `references/hyperparam-selection.md` — LoRA 超参自动选择规则（LR 按模型尺寸/warmup=10%步数/有效batch≈8/显存估算公式）+ sweep 择优协议与 4 模型实测数据
- `references/eval-metrics.md` — ROUGE-L/字符重叠/长度 三指标意义与选择
- `references/raw-corpus-to-sft.md` — 原始语料→SFT 任务化（4 范式表、30%/held-out 切分协议、验证注意）
- `references/non-causal-lm-paradigms.md` — 非 CausalLM 七范式（embed/seq2seq/rerank/cls/ner/mlm/mim：数据格式、loss、LoRA 目标跨架构发现、验证指标、固定掩码协议、两类「无提升」的正确结论）
- `references/multimodal-paradigms.md` — 多模态三范式（vlm/diffusion/video：数据格式、LoRA 目标两打法、预编码缓存、固定噪声验证、按图切分防泄漏、实测结果与口径限制如 Wan 零文本嵌入）
- `references/vision-ts-paradigms.md` — 视觉时序五范式（img_cls/det/layout_ner/depth/forecast：head-only 基线协议、模型内新头×peft×融合优化器三件套、对齐式回归 loss、MASE、FP32 精度选择、det 预算内改善的诚实结论范式）
- `references/speech-audio-paradigms.md` — 语音音频三范式（asr/audio_cls/tts：transformers 5.x 语音栈五坑、mel 预编码缓存、batch1×grad_accum、CER 双侧规范化、speaker 零向量与 mel 域口径）
- `references/env-pyproject.md` — uv pyproject 模板（ascend extra）
