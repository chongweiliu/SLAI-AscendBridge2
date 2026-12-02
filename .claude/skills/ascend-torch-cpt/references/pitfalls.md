# 踩坑清单（必读，避免重犯）

按“症状→根因→解法”记录本类任务在昇腾 NPU 上反复出现的问题。脚本模板已规避多数，但新模型/新环境仍可能复现。

## 1. torch_npu 导入即崩 / autoload 报错
- **症状**：`import torch_npu` 后 RuntimeError: Failed to load the backend extension: torch_npu。
- **根因**：torch 在 init 时自动 autoload 设备后端，torch_npu 的 autoload 路径与某些 CANN/torch 版本组合下失败。
- **解法**：设 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，再 `import torch_npu` 手动注册。所有脚本/env 入口都加。

## 2. 多模态 checkpoint 键前缀不匹配
- **症状**：`Qwen3_5ForCausalLM`（文本头）load_state_dict 全 miss；ckpt 键是 `model.language_model.*` + `model.visual.*` + `mtp.*`。
- **根因**：多模态模型 ckpt 含 vision/mtp，文本头只需 `model.*`。
- **解法**：strip `model.language_model.` 前缀→`model.`；丢弃 `visual`/`mtp` 键；`strict=False`；`tie_word_embeddings=True` 时 lm_head 缺失正常，调 `model.tie_weights()`。详见 multimodal-remap.md。

## 3. 线性注意力 torch fallback 激活显存爆炸（58GB OOM）
- **症状**：小模型(0.8B) bs=32 seq=320 单卡 OOM 到 58GB。
- **根因**：hybrid 线性注意力(Qwen3.5/GatedDeltaNet)缺 flash-linear-attention/causal-conv1d 快速核，torch fallback 把中间注意力张量完整物化。
- **解法**：①**首选**接昇腾 AscendC fla/causal_conv1d（`flash-linear-attention-npu-a2`，见 references/ascend-kernel-integration.md 与 #156-#162），从源头消除 fallback 物化；②开梯度检查点（`use_reentrant=False`）压激活峰值作为兜底；③不要靠降 batch_size（保有效 batch）。

## 4. 纯 bf16 前向数值崩（NLL 为负/NaN）
- **症状**：模型 `.to(bfloat16)` 后纯前向，PPL=0.01、NLL=-4.5（不可能）或 NaN。
- **根因**：混合线性注意力内部 `.float()` cast 与 bf16 权重相互作用产生异常。
- **解法**：模型 fp32 主权重 + `torch.autocast("npu", dtype=bfloat16)` 前向（与训练一致）。**不要** `model.to(bfloat16)` 后裸跑。

## 5. NLL 公式漏取负
- **症状**：评估 NLL 为负值（如 -4.5），PPL<1。
- **根因**：`log_softmax` 输出 ≤0 是 log-prob；NLL 需取负。
- **解法**：`nll = float(-tgt_lp.mean())`；PPL=`exp(min(nll,20))`。

## 6. NpuFusedAdamW 不支持 set_to_none
- **症状**：`zero_grad(set_to_none=True)` 抛 `ValueError: set_to_none is not supported in fused optimizers`。
- **解法**：`optim.zero_grad(set_to_none=False)`。

## 7. NpuFusedAdamW + DDP gradient_as_bucket_view 冲突
- **症状**：优化器 step 抛 `AclNN_Parameter_Error: X and Y cannot broadcast`。
- **根因**：梯度是 DDP bucket 视图，融合优化器 fuse 时 shape 不匹配。
- **解法**：`DDP(..., gradient_as_bucket_view=False)`（让每参数独立 .grad）。

## 8. 融合优化器显存紧张 OOM（aclnnInplaceAdd alloc failed）
- **症状**：`optim.step()` 时 OOM 207001（融合缓冲+DDP bucket 顶到上限）。
- **解法**：降 per-rank batch（如 32→16）+ `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` 减碎片。

## 9. torchair 图模式：缺 GE converter 长尾
- **症状**：`NotImplementedError: torch.ops.aten.X ge_converter is not implemented!`。
- **根因**：torchair 对部分 aten op 是空 stub。Qwen3.5 线性注意力实际缺：`softplus`、`eye`、`softplus_backward`（+ dynamic=True 时 `constant_pad_nd` 的 tensor-pad 分支）。
- **解法**：用 `ge.Softplus`/`ge.Eye` 原生算子 + `grad_output*ge.Sigmoid(self)` 注册 converter（见 fusion-api.md）。`register_fx_node_ge_converter` 覆盖 stub。`dynamic=False` 可规避 constant_pad_nd 的 tensor-pad 分支。

## 10. torchair 图模式：full_attention SDPA→npu_fusion_attention_v3 无 AscendIR
- **症状**：`Failed to converter npu.npu_fusion_attention_v3.default to AscendIR`。
- **解法**：图模式时把 full_attention 设 `attn_implementation="eager"`（手动 bmm+softmax，全部 op 有 converter）；线性注意力层不受影响。Eager 训练不需要改（SDPA 自动路由 NPU fusion）。

## 11. torchair 依赖缺失致 GE 初始化失败
- **症状**：`Failed to initialize GE ... No module named 'scipy'/'pkg_resources'`。
- **根因**：GE Python 侧依赖未补齐；setuptools≥82 移除 pkg_resources。
- **解法**：装 protobuf/scipy/attrs/decorator/cloudpickle/ml_dtypes/tornado；`setuptools<82`。

## 12. huggingface.co 不可达 / pip 慢
- **症状**：下载/安装超时。
- **解法**：模型用 modelscope 或 hf-mirror.com（git clone+git-lfs）；pip 用 `mirrors.aliyun.com/pypi/simple` 或 `pypi.tuna.tsinghua.edu.cn/simple`；大包(scipy)后台装。

## 13. 单 CPU 核环境
- **症状**：`nproc`=1，数据加载/编译慢。
- **解法**：不用 DataLoader 多 worker；语料小直接整表载入；图模式编译会很长（单核 GE 构建），短训练别用图模式。

## 14. 0x0.st / catbox.moe 公网上传常不可用
- **症状**：上传 FAILED。
- **解法**：依次试 catbox.moe → 0x0.st → uguu.se（`curl -F files[]=@png https://uguu.se/upload.php`，返回 JSON url）。uguu.se 通常可用。

## 15. 用户给的模型/语料路径不存在
- **症状**：`/mnt/host-model/X`、`/mnt/share/...` 等 ls 报 No such file。
- **解法**：`find` 搜本机可用副本，**显式告知**用户改用了哪个路径。不要静默改路径。

## 17. FSDP2 `fully_shard` 参数名不同
- **症状**：`fully_shard() got an unexpected keyword argument 'mixed_precision'`。
- **根因**：`mixed_precision`/`sharding_strategy` 是 FSDP1 的 `FullyShardedDataParallel` 参数；FSDP2 的 `fully_shard` 用 `mp_policy=MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=bf16)` + `reshard_after_forward=True`。
- **解法**：`from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy`（从 fsdp 导入，非 .wrap）。

## 18. NpuFusedAdamW 与 FSDP2 不兼容
- **症状**：`optim.step()` 报 `UnsupportedOperatorException: npu.get_npu_format.default`（无 fake impl）。
- **根因**：FSDP2 内部用 meta/fake tensor，融合优化器要 `npu.get_npu_format` 真实算子，无 fake impl。
- **解法**：FSDP2 下用 `torch.optim.AdamW`。融合路径靠 SDPA→npu fusion attention + TASK_QUEUE（bf16 靠 MixedPrecisionPolicy），不要强用融合优化器。

## 19. FSDP2 卡数不足会 OOM
- **症状**：9B 模型 2 卡 `optim.step()` OOM（~72GB/卡）。
- **根因**：每卡 = 参数×16字节/N（fp32 master+m+v+grad）。9B/2卡=4.5B×16=72GB > 65GB。
- **解法**：先算 `params×16/N ≤ free×0.85` 定卡数。9B 需 ≥8 卡（~18GB/卡）。smoke 别用 2 卡测 9B。

## 20. FSDP2 保存 ckpt 得到的是分片不是全量
- **症状**：`torch.save(model.state_dict())` 存出的 9B ckpt 只有 2.1GB（本应 ~17GB），后续加载 eval 报缺键/形状不对。
- **根因**：FSDP2（fully_shard）的 `model.state_dict()` 返回的是 **DTensor 分片**（每 rank 只含 1/N 本地 shard，但 `.shape` 仍显示全局形状，具迷惑性）。直接 save 只存了 rank0 的 1/8。
- **解法**：每个 DTensor 参数调 `.full_tensor()` 聚合全量（collective，需所有 rank 一起调）再存：
```python
from torch.distributed._tensor import DTensor
sd = model.state_dict()
full = {}
for k, v in sd.items():
    ft = v.full_tensor() if isinstance(v, DTensor) else v
    if r == 0:
        full[k] = ft.detach().cpu().to(torch.bfloat16)   # 转 bf16 减半(9B 36GB→18GB)
    del ft
if r == 0:
    torch.save(full, ckpt_path)
```
- 备选：用 `torch.distributed.checkpoint`（DCP）做分片 checkpoint，但要单卡 eval 时仍需聚合，故 full_tensor 更省事。

## 21. torch.load 默认 weights_only=True 拒载 NPU optimizer state
- **症状**：resume 时 `torch.load(ckpt_path)` 报 `_pickle.UnpicklingError: Weights only load failed... Unsupported global: torch_npu.utils.storage._rebuild_npu_tensor`。
- **根因**：torch 2.6+ 把 `torch.load` 默认 `weights_only` 从 False 改成 True；resume ckpt 的 optimizer state 含 NPU tensor（`_rebuild_npu_tensor`），不在默认 allowlist，被拒载。
- **解法**：resume 分支用 `torch.load(ck_path, map_location="cpu", weights_only=False)`。本地自存的可信 ckpt，安全。**只对 model 权重 ckpt（`cpt_model_state.pt`，纯 CPU tensor）则不受影响**——只有含 NPU optimizer state 的 resume ckpt 需要。
- 已在 cpt_train.py.tmpl / cpt_fsdp.py.tmpl resume 分支 + resume.md 修复（smoke 验证：resume 从 step3 续到 step5 正常）。

## 16. Qwen3.5 是 hybrid linear/full attention
- **症状**：比标准模型慢、编译图大。
- **根因**：chunked delta rule 有 Python 嵌套循环，Dynamo 展开成巨图；torch fallback 慢。
- **解法**：接受 Eager 较慢；图模式仅长训练/推理用；真正解法是等上游 NPU 原生线性注意力算子。

## 22. `nproc` 误报单核（OMP_NUM_THREADS=1）
- **症状**：`nproc` 返回 1，误以为单核，怪 CPU。
- **根因**：环境里 `OMP_NUM_THREADS=1`，coreutils 的 `nproc` 会受 `OMP_NUM_THREADS`/`OMP_THREAD_LIMIT` 影响取最小值。
- **解法**：用 `nproc --all` / `lscpu` / `os.cpu_count()` / `os.sched_getaffinity(0)` 查真实核数。实战：机器实际 640 核（8 NUMA × 80），CPU 并非瓶颈，别被 `nproc`=1 误导。

## 23. HCCL 卡间互联慢（RoCE 未配置）→ FSDP2 通信成为主瓶颈
- **症状**：FSDP2 训练 50s/step，但 torch_npu.profiler 显示 HcclAllGather+HcclReduceScatter 占 ~97%，计算只占 ~3%。
- **根因**：卡间 RoCE IP 未配置（`hccn_tool -i <devid> -ip -g` 报 "no ip was preset"），HCCL 走慢速 PCIe（实测 ~2.16GB/s；正常 HCCS/RoCE 应 25-100GB/s）。
- **解法**：**选并行策略前先探测卡间互联**。`hccn_tool -i <devid> -ip -g` 看是否配了 RoCE IP；若通信带宽 ~GB/s 级（远低于 25GB/s），FSDP2 会通信-bound，改走模型并行（#24）。

## 24. 卡间互联慢时用朴素模型并行（device_map="auto"）替代 FSDP2
- **症状**：FSDP2 通信-bound 慢（见 #23）。
- **根因**：FSDP2 每步 all-gather 参数 + reduce-scatter 梯度，搬运 ~108GB 数据；互联慢时通信成为瓶颈。而模型并行拆层后参数各归其卡，无 all-gather。
- **解法**：`AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float32, device_map="auto")` 自动把层拆到多卡，优化器直接放 NPU。实测 12B/4 卡从 50s/step 降到 ~5.5s/step（8.3×）。**单进程即可**：`.to(device)` 可微分，autograd 自动跨卡回传梯度，无需手写 P2P。显存 = 参数×16/N（12B/4卡 ≈ 48GB/卡，fp32 参数 12GB + m/v 24GB + 激活）。optimizer 用默认 `torch.optim.AdamW`（`foreach=True` 对多 device 参数可能不兼容，用默认 False）。见 references/parallel-strategy.md「模型并行」节。

## 25. bf16 权重 + 小 lr → 更新被精度吞掉（训练不前进）
- **症状**：用 bf16 权重 + lr 5e-6，loss 几乎不动。
- **根因**：bf16 相对精度 ~0.4%（~4e-3），lr 5e-6 的更新量远小于权重分辨率，加不到权重上。fp16 同理（~5e-4 仍不够）。
- **解法**：CPT 小 lr（≤1e-5）必须 **fp32 主权重**。device_map 用 `torch_dtype=torch.float32`；单卡用 fp32 主权重 + bf16 autocast。

## 26. 单卡 + CPU-offload 优化器反而更慢（别这么干）
- **症状**：把 fp32 主权重 + AdamW 放 CPU 省显存，结果 ~60s/step 比 FSDP2 还慢。
- **根因**：CPU AdamW over 12B fp32 要 ~42s/step（CPU 内存带宽 ~7GB/s 慢，`foreach=True` 也只降到 ~32s）；copy-back `master[n].to(device, bf16)` 若先传 fp32 再 cast 会传 48GB 而非 24GB（~10s）。
- **解法**：12B 全参训练别用 CPU-offload 优化器，用模型并行（#24）把优化器放 NPU。若必须 CPU-offload：`foreach=True` + 先在 CPU cast 成 bf16 再传（`master[n].to(torch.bfloat16).to(device)`）。

## 27. torch_npu.profiler 无 key_averages，用 operator_details.csv 解析
- **症状**：`prof.key_averages()` 报 `'profile' object has no attribute 'key_averages'`。
- **根因**：torch_npu 的 profiler 实现与 CUDA 不同。
- **解法**：`on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(logdir)` 落盘，解析 `<rank>_ascend_pt/ASCEND_PROFILER_OUTPUT/operator_details.csv`（列 Name / Device Self Duration(us) / Host Total Duration 等），按 Device Self Duration 聚合找 top 算子。

## 28. transformers 5.x apply_chat_template 返回 BatchEncoding 不是 list
- **症状**：`len(tok.apply_chat_template(msgs, tokenize=True))` 返回 2（以为是 2 个 token）。
- **根因**：transformers 5.x 返回 `BatchEncoding`（dict 含 input_ids/attention_mask），`len()` 是键数。
- **解法**：取 `ids["input_ids"]` 再 `tolist()`（模板已处理，新代码注意）。

## 29. mem_get_info 返回值语义混乱（负 free 是假象）
- **症状**：`torch_npu.npu.mem_get_info(i)` 返回的 free 可能为负，误判卡满了。
- **根因**：返回值语义与 CUDA 不同/含 reserved 内存，与真实可分配量不符。
- **解法**：以**实际分配测试**为准（`torch.empty(N, device='npu:i')` 逐级试 10/30/50GB），不要依赖 mem_get_info 的 free 判断卡是否可用。

## 30. 多模态模型（Gemma4Unified 等）文本 CPT 的注意点
- **症状**：`AutoModelForCausalLM` 加载多模态模型，vision/audio 塔无梯度；FSDP2 逐层分片找错层路径。
- **根因**：Gemma4Unified 文本塔在 `model.model.language_model`（48 层 `layers`），vision/audio 塔（`embed_vision`/`embed_audio`）很小且文本 CPT 无梯度；`lm_head.weight` 与 `embed_tokens.weight` 是 tied（同一 tensor）。
- **解法**：文本 CPT 全参训练即可（vision/audio 塔 grad=None，AdamW 自动跳过），或 freeze `embed_vision`/`embed_audio`。FSDP2/模型并行取层路径是 `model.model.language_model.layers`，不是 `model.model.layers`。

## 31. eval 阶段 fp32 加载 12B 单卡 OOM → 用 bf16 加载评估
- **症状**：eval 时 `from_pretrained(torch_dtype=float32)` + `.to('npu')` OOM。
- **根因**：fp32 权重 48GB + 激活超单卡 61GB。
- **解法**：eval 用 bf16 加载（24GB）。标准 attention 模型（Gemma4 sliding/full）无纯 bf16 数值问题（pitfalls #4 仅针对线性注意力）。

## 32. kill -9 后 NPU 显存残留
- **症状**：kill -9 训练进程后立刻重跑，`model.to(device)` OOM（"2.5GB reserved, 76MB free"），但 ps 无残留进程。
- **根因**：SIGKILL 不让进程清理 NPU 显存，driver 异步回收有延迟。
- **解法**：kill 后 `sleep` 几秒 + `torch.npu.empty_cache()` 再重跑；或改用 SIGTERM 优雅退出。**正常退出的多卡训练也复现**：8 卡 FSDP2 `rc=0` 退出后数秒内跑单卡评估仍 OOM（card 仅剩几百 MB free，无残留进程），driver 回收延迟同样存在——多卡训练后跑单卡评估前先 `npu-smi` 确认卡空闲（或 `torch.empty(40GB, device='npu:0')` 实测）再开评估。

## 33. prepare_data 多卡未设 WORLD_SIZE → 训练内循环重复采样
- **症状**：DDP/FSDP2 N 卡训练，`prepare_data` 只产出 `NUM_STEPS×BATCH_SIZE×1` 块（远少于 `×N`），DistributedSampler 把少量块分到 N 卡、每卡仅 1/N 块，`step%nb` 在 200 步内循环 N× 重复采样同一批。
- **根因**：`prepare_data.py` 的 `WORLD_SIZE` 默认 1；`run_env.sh` 历史上不导出它。多卡场景 need 算少。
- **解法**：多卡训练前 `export WORLD_SIZE=N` 再跑 `prepare_data`（`run_env.sh.tmpl` 已加 `WORLD_SIZE=${WORLD_SIZE:-1}` 旋钮）。脚本在 `WORLD_SIZE==1` 时打印 hint 提醒。单卡不受影响。

## 34. FSDP2 日志名 `step_loss_fsdp.jsonl` 与 plot 模板不匹配
- **症状**：`plot_loss.py` 报 `step_loss.jsonl`/`step_loss_ddp.jsonl` No such file，因为 FSDP2 训练写 `step_loss_fsdp.jsonl`，而 plot 模板只认无后缀或 `_ddp`。
- **解法**：`plot_loss.py.tmpl` 已改为自动探测（依次试 `_ddp`/`_fsdp`/无后缀 + glob 兜底），无需手动 cp/symlink。注意：若手动建符号链接，`ln -sf` 目标相对路径以**链接所在目录**解析，写成 `ln -sf logs/step_loss_fsdp.jsonl logs/step_loss.jsonl` 会指向 `logs/logs/...`（dangling）；要么用 `cp`，要么目标写文件名 `ln -sf step_loss_fsdp.jsonl logs/step_loss.jsonl`。

## 35. smoke 的 s/step 严重高估正式训练用时
- **症状**：2 步 smoke 显示 26s/step，据此估 200 步需 ~90min；实际正式跑稳态 3s/step，200 步仅 10min。
- **根因**：`s/step = 累计耗时/(step+1)` 把首次 import(~90s)+多卡加载模型+FSDP2/DDP 初始化全摊进前几步，步数少时 s/step 虚高；步数多了初始化被摊薄。
- **解法**：smoke 的 s/step **不可直接外推**正式训练用时。预估取正式 run 稳态步（累计平均越往后越准），或 `总耗时/NUM_STEPS`；用时表阶段 7 预估等正式 run 跑出稳态后再回填校准。

## 36. 多模态 tie=False 模型重映射须保留 lm_head.weight
- **症状**：照搬 tie=True 模型（如 0.8B）的重映射逻辑（依赖 `tie_weights()` 补 lm_head），到 tie=False 模型（如 9B）时 lm_head 真缺失 → 输出层随机，loss/评估异常。
- **根因**：同族不同规格模型 tie 配置不同；tie=False 时 lm_head 是 ckpt 里独立的顶层张量。
- **解法**：重映射前 `cat config.json` 看 `tie_word_embeddings`。tie=False 时**保留** ckpt 顶层 `lm_head.weight`（不 strip、不 drop），验证 `miss_lm_head=0`；tie=True 时 lm_head 缺失正常，调 `model.tie_weights()`。多模态 remap 见 references/multimodal-remap.md。

## 37. eval 载 `cpt_model_state.pt` 也需 `weights_only=False`（扩展 #21）
- **症状**：eval 阶段 `torch.load("cpt_model_state.pt")` 报 `UnpicklingError: Unsupported global: getattr was not an allowed global`。
- **根因**：#21 只说了 resume ckpt（含 NPU optimizer state）需 `weights_only=False`，并断言"model 权重 ckpt（`cpt_model_state.pt`，纯 CPU tensor）不受影响"——**该断言过强**。部分架构（如 Qwen3.5 文本头）的 `model.state_dict()` 含非纯-tensor 全局（`getattr` 等），torch 2.6+ 默认 `weights_only=True` 同样拒载。
- **解法**：eval 载 **任何本地自存的 cpt ckpt**（含 `cpt_model_state.pt`）一律 `torch.load(..., map_location='cpu', weights_only=False)`。本地自存可信，安全。`eval_cpt.py.tmpl` 已改。#21 的"纯 CPU tensor 不受影响"仅在 state_dict 确为纯 tensor 时成立，不能假设。

## 38. hf-mirror 大文件 Xet 401 → 用 ModelScope 或禁 Xet
- **症状**：用 `hf`（新版 huggingface_hub）/ `huggingface-cli` 从 `hf-mirror.com` 拉大文件（safetensors/分片），报 `RuntimeError: CAS Client Error: HTTP 401 Unauthorized, domain: cas-server.xethub.hf.co`；小文件正常。
- **根因**：新版 `hf` 默认走 Xet 后端做大文件重组，经 `cas-server.xethub.hf.co` 鉴权，hf-mirror 不代理该 Xet 鉴权域 → 401。ModelScope 的 file resolve 是普通 HTTP 直链，无此问题且国内更快。
- **解法**（按优先）：① 大权重文件优先 **ModelScope** `https://www.modelscope.cn/models/<id>/resolve/master/<file>`（`wget -c` 即可，国内 ~20MB/s，比 hf-mirror 美区 CDN ~0.8MB/s 快 ~25×）；② 必须用 hf-mirror 时设 `HF_HUB_DISABLE_XET=1`（或 `huggingface_hub<0.30`）回退普通 HTTP LFS；③ `git clone` + `git-lfs` 从 hf-mirror 整仓克隆也绕开单文件 Xet。校验：下完比对 `model.safetensors.index.json` 元数据字节数。

## 39. 系统 torchaudio .so 符号错配，链式挡住 transformers 多模态文本头导入
- **症状**：`from transformers.models.<mm>_xxx import XxxForCausalLM`（多模态模型的文本头类）报 `OSError: torchaudio/lib/_torchaudio.abi3.so: undefined symbol: torch_library_impl`；而 `from transformers import AutoModelForCausalLM` 正常。
- **根因**：共享镜像里系统 torchaudio 按另一个 torch 版本编译，符号不匹配；transformers 多模态模型模块链式触发 `import torchaudio` 即崩（grep 源码未必直接引用，是间接加载）。纯文本 LM 不触发。
- **解法（首选正式版，默认）**：装与当前 torch ABI 匹配的正式版 torchaudio（见 #43 对应表与命令），`import` 即正常，**无需打桩**。系统 site-packages 只读时 `pip install --user torchaudio==<匹配版>`，用户 site 优先级高于系统，直接覆盖坏包。装完 `python -c "import torchaudio,torchvision; from transformers.models.qwen3_5 import Qwen3_5ForCausalLM"` 验证导入链不崩。
- **解法（fallback 打桩，最后手段）**：**仅当 ≥3 次尝试安装匹配正式版仍失败**（torch 太新无配套 release、离线无 mirror、aarch64 无 wheel 等）才用桩。模板**默认不打桩**——`cpt_train.py.tmpl`/`eval_cpt.py.tmpl` 顶部默认 `import torchaudio, torchvision` 走正式版；只有显式 `export STUB_MM_FALLBACK=1` 时才装桩 finder（并打印 WARN 提示优先装正式版）。桩代码见下（同时拦 torchaudio 和 torchvision，torchvision 需带 `__getattr__` sentinel 的 `_StubModule`）：
```python
import sys, types, importlib.abc, importlib.machinery
class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torchaudio' or fullname.startswith('torchaudio.'):
            return importlib.machinery.ModuleSpec(fullname, self)
    def create_module(self, spec): return types.ModuleType(spec.name)
    def exec_module(self, module): module.__version__ = '0.0.0'; module.__file__ = '<stub>'
sys.meta_path.insert(0, _StubFinder())
```
注意：桩模块必须带 `ModuleSpec`（仅设 `sys.modules['torchaudio']=ModuleType(...)` 会因 `__spec__ is None` 再报 `ValueError`）；torchvision 需更强的桩——`from torchvision.io import ImageReadMode` 要取属性，空 `ModuleType` 会 `ImportError`，需 `__getattr__` 返回 sentinel 的 `_StubModule`（完整代码见 #43）。模板 `cpt_train.py.tmpl`/`eval_cpt.py.tmpl` 顶部默认 `import torchaudio, torchvision` 走正式版；**仅 `export STUB_MM_FALLBACK=1`（≥3 次装正式版失败后）才装桩并打 WARN**。同模式适用于 soundfile/librosa 等其它坏掉的音频可选依赖。

## 40. torch 是 `+cpu` build 不代表没 NPU
- **症状**：`torch.__version__ == '2.8.0+cpu'`，误以为该机器无 NPU 支持或装错 torch。
- **根因**：昇腾镜像常用 `torch==2.8.0+cpu`（无 CUDA 扩展）配 `torch_npu`——NPU 后端由 `torch_npu` 在 import 时注册，不依赖 torch 的 CUDA build。`+cpu` 仅表示无 CUDA kernels，对 NPU 训练无影响。
- **解法**：以 `torch.npu.is_available()` / `torch.npu.device_count()` 为准判断 NPU 可用性，别被 `+cpu` 后缀误导。版本匹配只需 `torch_npu` 版本与 `torch` 主次版本对齐（如 torch 2.8.0 ↔ torch_npu 2.8.0.post4）。

## 41. `set_env.sh` 路径可能不存在 / CANN env 已注入 base
- **症状**：`source /usr/local/Ascend/ascend-toolkit/set_env.sh` 报 `No such file or directory`；或该机器 `LD_LIBRARY_PATH`/`ASCEND_TOOLKIT_HOME` 已在 base profile 注入，根本不需要 source。
- **根因**：不同镜像 CANN 安装路径不同（有的是 `ascend-toolkit/set_env.sh`，有的只有 `driver/`，有的 env 已在 `/etc/profile` 注入）。
- **解法**：`run_env.sh` 里对 `set_env.sh` 做 `[ -f ]` 条件 source，不存在则跳过（env_probe 阶段先 `python -c "import torch_npu; print(torch.npu.is_available())"` 验证 env 是否已就绪）。不要硬 source。

## 42. torch_npu 不支持新芯片 soc（Ascend950 系列：950PR/950DT）→ 升级 torch+torch_npu
- **症状**：`torch.npu.set_device(0)` / `torch.npu._lazy_init()` 报 `RuntimeError: Unsupported soc version: Ascend950PR 9579` 或 `Ascend950DT xxxx`（950 系列两款之一，或其它新型号）；CANN 版本被判 `"X is invalid or not supported yet"`。`device_count()`/`get_device_name()` 可能能返回（不触发 lazy_init），误导以为 NPU 可用，但真正初始化/算子执行即崩。
- **根因**：镜像预装的 `torch_npu` 版本太旧，C++ 层 soc 版本映射表里没有 950 系列芯片。Ascend950 系列（**950PR 与 950DT 两款**，2026 年新芯片，CANN 9.0.0-beta.2 已支持，`platform_config` 下有 `Ascend950PR_*.ini` 与 `Ascend950DT_*.ini`）在 `torch_npu 2.7.1.post2.dev` 里都不识别——两款同根因、同解法。
- **解法**：升级到支持 950 系列的 torch_npu 新版本（与 torch 配套）。**950PR 已实测可行组合**：`pip install torch==2.12.0 torch_npu==2.12.0`（torch_npu 2.12 识别 950PR，matmul 正常，HBM free 131.8GB）。**950DT** 同属 950 系列、同 CANN 9.0.0-beta，预期同方案（torch2.12+torch_npu2.12）适用，但**需在 950DT 实机验证** `set_device`+一次 `x@x` matmul 后才算确认。注意 torch_npu wheel 对 torch 精确 pin（`torch_npu==2.12.0` 要求 `torch==2.12.0`），pip 会一并升级 torch（默认拉 CUDA 版 nvidia 依赖数 GB；纯 NPU 机器想省可加 `--index-url https://download.pytorch.org/whl/cpu` 装 torch CPU build，`==2.12.0` 仍匹配 `2.12.0+cpu`）。升级后务必 `python -c "import torch,torch_npu; torch.npu.set_device(0); x=torch.randn(8,8,device='npu:0'); print((x@x).sum().item())"` 实测算子可执行（别只看 device_count）。
- **判定要点**：`device_count()` 返回 >0 ≠ NPU 可用；必须 `set_device` + 真实算子能跑通才算。旧 torch_npu + 950 系列芯片（950PR 或 950DT）必中此坑。env_probe 记 `torch_npu.__version__` + `npu-smi info -t board -i 0`（Chip Name，匹配 `Ascend950(PR|DT)` 即 950 系列，都需检查 soc 支持）。

## 43. torchvision 也与 torch ABI 错配（扩展 #39，不只 torchaudio）
- **症状**：升级 torch（如 2.12）后，`from transformers.models.<mm>_xxx import XxxForCausalLM` 报 `RuntimeError: operator torchvision::nms does not exist` 或 torchvision `.so undefined symbol`；而 `from transformers import AutoTokenizer` 正常。导入链：多模态文本头 → `modeling_utils` → `loss_utils` → `image_transforms` → `image_utils` → `from torchvision.io import ...` 即崩。
- **根因**：同 #39，系统 torchvision 按旧 torch 编译，符号/算子注册不匹配；transformers 多模态模型模块间接 `import torchvision`。#39 只覆盖 torchaudio，**torchvision 是同一类坑但常被漏**。
- **解法（首选正式库，默认）**：装匹配当前 torch 的正式版 torchvision/torchaudio，import 即正常，无需打桩。**torch 2.8.0+cpu 实测可行组合（2026-08-24，aarch64 Ascend910）**：`pip install --user torchaudio==2.8.0`（华为云 mirror 有 cp311 manylinux aarch64 wheel，自动 pin `torch==2.8.0`，与 `2.8.0+cpu` ABI 对齐），torchvision 0.23.0 已预装匹配。原坏包是 `torchaudio 2.11.0+cpu`（太新，引用 torch 2.11 符号 `torch_library_impl`，torch 2.8 无此符号 → undefined symbol）——典型"装新了"而非"装旧了"。torch 2.12.x 实测组合：`pip install torchvision==0.27.1`（自动带 +cu130，匹配 torch 2.12.1+cu130）+ `torchaudio==2.11.0`（华为 mirror 最新；虽版本号对应 torch 2.11，实测与 torch 2.12.1 import 兼容）。torchvision 版本对应表：torch 2.8↔torchvision 0.23.x、torch 2.12↔0.27.x、torch 2.11↔0.26.x、torch 2.10↔0.25.x（torchaudio 版本号则与 torch 主版本对齐：torchaudio 2.8.0↔torch 2.8、2.12.0↔torch 2.12）。装完 `python -c "import torch,torchvision,torchaudio; from transformers.models.qwen3_5 import Qwen3_5ForCausalLM"` 验证导入链不崩。注意 torch_npu 与 torch patch 版本：torchvision 0.27.1 会拉 torch 到 2.12.1，torch_npu 2.12.0（pin torch==2.12.0）实测仍兼容 2.12.1（950PR matmul 正常），但若 torch_npu 报 ABI 错则固定 torch==2.12.0 + 装匹配 0.27.0。**判断"装新了 vs 装旧了"**：报 `undefined symbol: <某 torch 符号>` 多半是 torchaudio/torchvision 比当前 torch 新（引用了新 torch 才有的符号）；装匹配主版本号即可。
- **解法（fallback 打桩）**：**仅当 ≥3 次尝试安装匹配正式版仍失败**（torch 太新还没配套 release、离线无 mirror、aarch64 无 wheel 等）才用桩。模板 `cpt_train.py.tmpl`/`eval_cpt.py.tmpl` 顶部**默认 `import torchaudio, torchvision` 走正式版（不打桩）**；只有显式 `export STUB_MM_FALLBACK=1` 时才装下面的 stub finder（同时拦 torchaudio **和** torchvision），并打印 `[WARN] STUB_MM_FALLBACK=1` 提示优先装正式版。torchvision 需更强的桩——`from torchvision.io import ImageReadMode` 要取属性，空 `ModuleType` 会 `ImportError`，需 `__getattr__` 返回 sentinel 的 `_StubModule`：
```python
class _Any:
    def __call__(self, *a, **k): return _Any()
    def __getattr__(self, n): return _Any()
_SENT = _Any()
class _StubModule(types.ModuleType):
    def __getattr__(self, name): return _SENT
class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torchaudio' or fullname.startswith('torchaudio.') \
           or fullname == 'torchvision' or fullname.startswith('torchvision.'):
            return importlib.machinery.ModuleSpec(fullname, self)
    def create_module(self, spec): return _StubModule(spec.name)
    def exec_module(self, module): module.__version__ = '0.0.0'; module.__file__ = '<stub>'
sys.meta_path.insert(0, _StubFinder())
```
模板 `cpt_train.py.tmpl`/`eval_cpt.py.tmpl` 顶部默认 `import torchaudio, torchvision` 走正式版；`STUB_MM_FALLBACK=1`（≥3 次装正式版失败后）才装上述桩 finder 并打 WARN。**默认优先正式库，stub 仅兜底且必须显式开启。**

## 44. 容器内存限制 + torch.load 大 ckpt 到 CPU → OOM SIGKILL(137)（静默死）
- **症状**：eval/加载阶段 `torch.load(ckpt, map_location='cpu')` 一个大 state（如 4B fp32 = 16.8GB），叠加已建的 fp32 模型（16GB），进程被 `SIGKILL`（exit 137），**无任何 traceback/错误输出**（日志突然断在加载那行）。系统 `free -g` 显示 hundreds of GB available，看似不该 OOM。
- **根因**：容器（K8s/Docker）环境的 cgroup 内存限制远小于宿主机视图（`free -g` 的 total 是宿主机，容器实际 limit 可能仅 24-32GB）；且 `/sys/fs/cgroup/memory.max` 可能不在标准路径或无权限读，查不到真实 limit。CPU 峰值 = 模型(16GB) + torch.load 的 state(16.8GB) + load_state_dict 复制 ≈ 32-49GB，超 cgroup limit → OOM killer 发 SIGKILL，python 来不及打印异常。
- **解法**：别把大 state 一次性 load 到 CPU。改用 **`torch.load(ckpt, map_location='npu:0', weights_only=False)`** 把张量直接加载到 NPU（HBM 通常 32-128GB free，够），再 `load_state_dict` 跨设备 in-place copy 到 CPU 模型（逐参数 copy，CPU 只持模型本身 16GB，峰值≈16GB < limit）。即：`model = XxxForCausalLM(tc)`(CPU fp32) → `sd = torch.load(CKPT, map_location='npu:0')` → `model.load_state_dict(sd, strict=False)`(NPU→CPU copy) → `model.to(device)`。NPU 侧 16GB，CPU 侧 16GB，互不叠加。
- **判定要点**：exit 137 + 无 traceback + 大 ckpt 加载 = 强烈暗示容器 OOM。查 cgroup limit：`cat /sys/fs/cgroup/memory.max`(v2) 或 `memory.limit_in_bytes`(v1)，不在标准路径则 `free -g` 不可信。训练时 `torch.save` 大 ckpt 不受影响（流式写盘，内存峰值低）；只有 `torch.load` 反序列化会峰值翻倍。

## 45. meta 模型 + assign + to_empty 路线的两个陷阱（#44 的错误尝试）
- **症状 A**：为省 CPU 内存用 `with torch.device('meta'): model=XxxForCausalLM(tc)` + `load_state_dict(sd, assign=True)` + `model.to_empty(device=device)`，结果模型输出全是随机（NLL=ln(vocab_size)、ppl=vocab_size、acc=0），等于没加载权重。
- **根因 A**：`to_empty(device)` 会把**所有**未初始化 tensor（含 `assign` 刚赋入的真实权重）重新 materialize 成未初始化的 empty，覆盖了真实数据。assign 后**不能**再调 to_empty。
- **症状 B**：去掉 to_empty 后，前向崩 `NotImplementedError: Cannot copy out of meta tensor; no data!`（在 RoPE `self.inv_freq`）。
- **根因 B**：`inv_freq` 等 non-persistent buffer（`persistent=False`，不在 `state_dict`）在 meta 建模时被跳过初始化，`assign` 只覆盖 state_dict 里的键，这些 buffer 仍是 meta tensor，前向取值即崩。
- **解法**：大模型 eval 加载**不要走 meta 路线**，直接用 #44 的"正常建 fp32 CPU 模型 + `map_location='npu'` 加载 + 跨设备 copy"——inv_freq 正常初始化、权重正确、CPU 峰值低。meta+assign 仅在确信无 non-persistent buffer 且不用 to_empty 时才可，风险高不推荐。

## 46. 多模态 remap 在 CPU 三份叠加 → OOM 137（#44 的 remap 变体，最隐蔽）
- **症状**：多模态→文本头 remap（`REMAP=1` 路径）一启动即 `SIGKILL`（exit 137），日志只停在 import/`LD_PRELOAD` 那行，**连 `[remap]` 打印都没到**就被杀，无 traceback。`free -h` 显示 754GB available，NPU HBM 也几乎全空——两边都"看起来不该 OOM"，极具迷惑性。
- **根因**：remap 路径在 CPU 上同时持有**三份**大对象（比 #44 的两份更狠）：
  1. 文本头模型 `XxxForCausalLM(tc).to(torch.float32)`：4.2B × 4B = **16.8GB**
  2. `load_file(shard, device='cpu')` 全分片加载到 CPU（bf16）：**9.3GB**
  3. remap 时 `v.to(torch.float32)` 把命中的权重再转一份 fp32 到 `sd` 字典：**16.8GB**
  - 峰值 ≈ 43GB。容器（K8s/Docker）cgroup 限制常远小于宿主视图（本机 `free` 显示 754GB，但 `cat /sys/fs/cgroup/memory.max` = **32GB**），43GB > 32GB → OOM killer 发 SIGKILL，python 来不及打印。
- **与 #44 的区别**：#44 是 `torch.load` 单个 ckpt + CPU 模型（两份）；本条是 **remap 路径的三份叠加**（模型 + 多分片 ckpt + dtype 转换副本），且常发生在"我以为 remap 只是复制几个 tensor"时，三份峰值更易被忽略。`free` 误导性在此条最严重——宿主 754GB 让人完全不设防。
- **解法**：整个 remap 搬到 **NPU** 上做（HBM 128GB 绰绰有余），CPU 不留任何大副本：
  ```python
  with torch.device(device):              # 模型直接在 NPU 上构造，不占 CPU
      model = XxxForCausalLM(tc)
  model = model.to(torch.float32)        # NPU 上转 fp32
  for f in shard_files:
      shard = load_file(path/f, device=device)   # 分片直加载到 NPU
      sd = {nk: v.to(torch.float32) for ...命中的重映射键...}
      model.load_state_dict(sd, strict=False)     # partial：仅本片 key 写入
      loaded_keys.update(sd.keys())
      del shard, sd; torch.npu.empty_cache()
  model.tie_weights()  # tie=True 时绑 lm_head
  ```
  关键三点：①`with torch.device(device)` 让模型构造落在 NPU（不是 CPU 建完再 `.to(device)`，那一步 CPU 仍持 16.8GB）；②`load_file(device=device)` 分片直加载 NPU，不在 CPU 暂存全量 ckpt；③逐分片 `load_state_dict(strict=False)` 累积写入 + 立即 `del + empty_cache`，NPU 峰值≈模型(16.8GB)+单分片(~5GB)，CPU 峰值≈0。
- **eval 同理**：加载 `cpt_model_state.pt`（16.8GB fp32 全量 state_dict）用 `torch.load(CKPT, map_location='npu:0', weights_only=False)`，别 `map_location='cpu'`；NPU 上建模型 + NPU 上 load，再 `load_state_dict`。
- **判定要点**：exit 137 + 无 traceback + remap/load_model 阶段即死 + `free` 显示充足 = **第一时间查 cgroup**：`cat /sys/fs/cgroup/memory.max`(v2) / `memory.limit_in_bytes`(v1)。**永远先 `cat /sys/fs/cgroup/memory.max`，不要信 `free`。** 950PR 机器实测：cgroup=32GB，宿主=754GB，Qwen3.5-4B remap 三份 43GB 必中此坑。本条已验证解法（搬 NPU 后 smoke 一次通过，200 步训练正常）。

## 47. MLX(Apple Silicon) 格式扩散模型 → NPU 无法加载，换同源 PyTorch 基座
- **症状**：用户给 `FastVideo/FastMetal-1.3B-QAD` 等模型，`ls` 看到 `mlx_dit.json`/`mlx_dit.safetensors`（而非 `config.json`+标准 safetensors），README/library_name 标 `mlx`，tags 含 `int8/quantization/apple-silicon`。直接当 diffusers/transformers 加载失败或加载到错误架构。
- **根因**：MLX 是 Apple Silicon 专有格式（`format_version`+`_class_name` 的 json + MLX 约定 safetensors），torch_npu/torch 无法用标准 `from_pretrained` 加载；且常带 int8 量化，权重无法直接塞回 fp16/fp32 PyTorch 模型。
- **解法**：找**同源 PyTorch 基座**。FastMetal 是 `FastWan2.1-T2V-1.3B-Diffusers` 的 MLX 量化版 → 改用该 PyTorch 基座的 `transformer/`（`WanTransformer3DModel` 标准 diffusers 加载）。判定基座：看模型的 `BaseModel`/`base_model` 字段或 README "based on"。**FastMetal 特定 finetune 权重(MLX)无法继承**，须在 README 注明用同源 PyTorch 基座替换。
- **判定要点**：出现 `mlx_*.json/safetensors` 或 `library_name=mlx` → MLX。阶段 0 范式判定时必查此点（核心原则 10），否则后续全错。

## 48. hf_hub snapshot_download 在 flaky 连接上对大文件死亡螺旋 → 改 wget -c
- **症状**：`snapshot_download` 下一个 >2GB 文件，`.incomplete` 长到 ~4.98GB 后**突然回到 52MB 从头重下**，反复如此，永远下不完；日志 `Fetching N files` 进度卡在某个文件，ETA 飙到 1 小时+。
- **根因**：hf_hub 下载到 `.incomplete`，flaky 连接中断后**校验失败即丢弃整个文件从头重下**（不复用已下字节）。大文件 + flaky = 死亡螺旋。与 #38(Xet 401)不同：这是普通 LFS 连接中断重下。
- **解法**：停 hf_hub，改 **`wget -c --tries=0 --timeout=30 --retry-connrefused --waitretry=3 -q <url> -O <path>`**——`-c` 断点续传，连接断从断点续，不重头；`--tries=0` 无限重试。大文件分片可并行多 wget（各分片独立 `-c`）。`wget` 通常已装（无 aria2c 时用 wget）。URL 用 `https://hf-mirror.com/<repo>/resolve/main/<path>`。
- **判定要点**：`.incomplete` 大小忽大忽小（从 GB 回到 MB）= 确认死亡螺旋，立即换 wget -c。

## 49. 扩散 VAE 编码输入 layout [B,C,T,H,W]，不是 [B,T,C,H,W]
- **症状**：`vae.encode(video)` 报 `RuntimeError: expected input to have 3 channels, but got 21 channels`（21=T 被当成 channels）。
- **根因**：decord `get_batch` 返回 `[T,H,W,3]`，转 tensor 后常见误成 `[B,T,C,H,W]`；Wan/diffusers VAE 的 conv3d 权重是 `[out,C,kt,kh,kw]`，要求输入 dim1 = C。
- **解法**：`[T,3,H,W]` → `permute(1,0,2,3).unsqueeze(0)` 得 `[1,3,T,H,W]`（视频）。图片同理 `[1,3,H,W]`。VAE 编码全在 NPU 上做（CPU 撞 cgroup 32GB，#44/#46）。
- **判定要点**："got T channels, expected 3" → layout 错，permute 成 [B,C,T,H,W]。

## 50. text_encoder 巨大(11-23GB) → 预计算缓存 embedding 后释放 / 零嵌入兜底
- **症状**：扩散模型的 text_encoder（UMT5-XXL 等）下载 11GB+ 耗时极长（flaky 下几十分钟到 1 小时+），阻塞训练启动；或加载占满显存。
- **根因**：T2V/T2I 的条件编码器本身是另一个大模型（UMT5-XXL ~5.7B），与 DiT 同量级，下载/加载成本高。
- **解法（三选一，按优先级）**：
  1. **预计算+缓存+释放**（首选）：编码完全部 caption → cache emb 到磁盘 → `del text_encoder; empty_cache()` → 训练只用缓存 emb，省 11GB 显存、不再依赖 TE。
  2. **换同族 bf16 版**：基座 text_encoder 常是 fp32(23GB)，同族量化版(如 FastMetal 的 text_encoder bf16 ~12GB)省一半，下载/加载都快。
  3. **零嵌入近似无条件兜底**（TE 完全不可得时）：`torch.zeros(1,L,D)` 作 text emb，DiT 流匹配 velocity 预测仍正常学习视频分布，loss 正常下降；代价是无文本条件对齐，**须 README 注明**。TE 可后台继续下载，就绪后重跑带真实 caption 版。
- **判定要点**：TE 下载 ETA > 训练+评估总时长 → 用方案 2/3 不阻塞；TE 分片不全(`len(shards)<5`)→ 自动退零嵌入（`prepare_generative_data.py.tmpl` 已内置此判定）。

## 51. 扩散 DiT forward 返回 tensor|dict 兼容 + 组件分离 smoke 顺序
- **症状A**：`out = transformer(...)` 后 `out.sample` 报错（tensor 无 .sample）或 `out[0]` 把 `[1,16,...]` 索引成 `[16,...]` 丢 batch 维 → 后续 loss/shape 全错。
- **根因A**：diffusers 不同版本/不同 Transformer 类的 forward 返回类型不一致——可能直接是 tensor，可能是 dict(`out['sample']`)，可能是 dataclass(`out.sample`)。
- **解法A**：`out = dit(hidden_states=, timestep=, encoder_hidden_states=, return_dict=True); if isinstance(out,dict): pred=out['sample']; elif hasattr(out,'sample'): pred=out.sample; else: pred=out`。**绝不**无脑 `out[0]`。
- **症状B**：直接合练 2 步报 NPU 算子错（3D conv / 某 attention 算子不支持/fallback），不知是 DiT 还是 VAE 的问题。
- **根因B**：扩散 pipeline 有 VAE(3D conv 重)+DiT(attention)+text_encoder 三个独立大组件，NPU 算子支持问题可能出在任一处，合练时定位难。
- **解法B**：**先单组件 dummy smoke**：①DiT 前向反向用 `dummy latent [1,C,Tl,Hl,Wl]` + `dummy emb [1,L,D]`；②VAE encode 用 `dummy [1,3,T,H,W]`。各自通过再合练。早抓算子问题（如 Wan DiT attention + VAE 3D conv 在 950PR 实测都通过）。
- **判定要点**：扩散 CPT 的 smoke 必须组件级，不能跳到合练。

## 52. 扩散 VAE latent 归一化符号：`(raw-mean)/latents_std` 除，不是乘（910 回归发现）
- **症状**：流匹配训练 loss 虚高 ~10×（如 910 上 loss 21 vs 同 convention 950PR 的 1.63），但 loss 仍下降、CPT 似"有效"。
- **根因**：`AutoencoderKLWan.encode().latent_dist.sample()` 返回 **raw latent（无自动归一化）**。diffusers Wan pipeline 的 decode 是 `raw = stored * config.latents_std + config.latents_mean`，故 DiT 原生 latent 空间 = `stored = (raw - latents_mean) / latents_std`（**除**，单位方差）。若误写成 `*(latents_std)`（乘），latent 放大 std² 倍 → velocity target 同比放大 → MSE 虚高 ~std⁴（std~2 → ~16×）。raw 不归一化虽能跑（loss ~var(lat)+1），但与预训练 DiT 期望 scale 不对齐、CPT ckpt 不能直接进原 pipeline 生成。
- **解法**：prepare 阶段 `lat = vae.encode(v).latent_dist.sample(); lat = (lat - latents_mean) / latents_std`（**除**），`latents_mean/std/z_dim` 读自 `vae.config`。eval 生成时 `vae.decode(lat)` 前先逆归一化 `lat = lat*latents_std + latents_mean`。`prepare_generative_data.py.tmpl` 默认 `LATENT_NORM=1` 开启；`=0` 存 raw（原 950PR 方式）。
- **判定要点**：同 convention 下 loss 量级比正常高一个数量级 → 查归一化符号（乘 vs 除）。

## 53. UMT5 必须用 UMT5EncoderModel，不要用 T5EncoderModel（910 回归发现）
- **症状**：用 `T5EncoderModel.from_pretrained(text_encoder_dir)` 加载 UMT5，`LOAD REPORT` 报 `encoder.block.{1..23}.layer.0.SelfAttention.relative_attention_bias.weight | UNEXPECTED`，embedding 静默退化（loss 仍跑但文本条件不对齐）。
- **根因**：UMT5 在**每层** block 都有 `relative_attention_bias`（universal 多语言机制），而 T5 只在 block 0 有；用 T5EncoderModel 加载会把 block1-23 的偏置当 UNEXPECTED 丢弃。
- **解法**：`from transformers import UMT5EncoderModel; te = UMT5EncoderModel.from_pretrained(...)`（每层都有偏置，正确加载，无 UNEXPECTED）。CLIP 走 CLIPTextModel。`prepare_generative_data.py.tmpl` 已改用 UMT5EncoderModel。
- **判定要点**：UMT5 加载时 `LOAD REPORT` 出现 `block.{1..23}.relative_attention_bias UNEXPECTED` → 用错了类。

## 54. transformers 5.x + `_keep_in_fp32_modules` 的 DiT，`from_pretrained` 崩（910 回归发现）
- **症状**：`WanTransformer3DModel.from_pretrained(dir, torch_dtype=float32)` 报 `ValueError: low_cpu_mem_usage cannot be False when keep_in_fp32_modules is True`；加 `low_cpu_mem_usage=True` 也救不回。
- **根因**：WanTransformer3DModel 有 `_keep_in_fp32_modules = ["rope","time_embedder","scale_shift_table","norm1","norm2","norm3"]`；transformers 5.15.1 的检查要求 `low_cpu_mem_usage=True` 才能启用 keep_in_fp32，但该 kwarg 被前置逻辑吞掉/不生效。950PR（torch 2.12 + 另一版 transformers）未触发此检查。
- **解法**：回退到 `from_config` + 手动 `load_state_dict` 绕开该机制：
  ```python
  cfg = json.load(open(f"{BK}/config.json"))
  dit = WanTransformer3DModel.from_config(cfg, torch_dtype=torch.float32)
  sd = load_file(f"{BK}/diffusion_pytorch_model.safetensors")
  dit.load_state_dict(sd, strict=False)  # miss=0 正常(unexp 是非持久 buffer/rope freqs)
  ```
  `cpt_diffusion.py.tmpl`/`eval_diffusion.py.tmpl` 的 `load_backbone` 已内置 `try from_pretrained; except → from_config` 回退。
- **判定要点**：报错信息含 `keep_in_fp32_modules`/`low_cpu_mem_usage` → 走 from_config 回退。跨 910/910C/950 都须带此 fallback。

> 注：WanTransformer3DModel 不支持 `gradient_checkpointing_enable`（小 latent 如 `[1,16,4,32,56]` 在 64GB+ 卡上无需）；模板 `load_backbone` 已 `try/except` 仅防崩，每次跑打一行 `[gc]` 噪声可忽略。

## 55. libgomp TLS 冲突：sklearn + torch_npu（音频-LLM/processor 间接 import sklearn）
- **症状**：`import AutoProcessor`/`Qwen2AudioForConditionalGeneration`（或任何触发 transformers generation 模块）时报 `ImportError: .../scikit_learn.libs/libgomp-*.so: cannot allocate memory in static TLS block`。
- **根因**：transformers 5.x 的 `generation/candidate_generator` `from sklearn.metrics import roc_curve` 间接 import sklearn；sklearn 的 libgomp 在 torch_npu 的 OMP 已填满静态 TLS 后 dlopen 失败。librosa 也走同 libgomp（同症）。
- **解法**：脚本顶部**先 `import sklearn`**（让 libgomp 早入静态 TLS）再 `import torch, torch_npu`。无需 LD_PRELOAD。`librosa` 非必需时跳过（音频-LLM 用 soundfile 读 flac→numpy→processor 算 mel 即可，mel 用 numpy/scipy，MLS/fleurs 16k 无需重采样）。
- **判定要点**：报错栈含 `candidate_generator`/`sklearn`/`libgomp`/`static TLS` → import 顺序问题。

## 56. Qwen2-Audio processor kwarg 是 `audio=`（单数），返回 `input_features`/`feature_attention_mask`
- **症状**：`proc(text=, audios=[arr], ...)` 打印 `Keyword argument 'audios' is not a valid argument for this processor and will be ignored`，返回只有 `input_ids`+`attention_mask`（无 mel/audio_features）→ 后续 forward 报 audio 维度错。
- **根因**：Qwen2AudioProcessor.__call__ 的参数名是 **`audio=`（单数）**，不是 `audios=`；返回 key 是 `input_features`(mel `[B,128,~3000]`) + `feature_attention_mask`，**不是 `audio_features`**。
- **解法**：`proc(text=[full,...], audio=[arr,...], padding=True, return_tensors="pt", sampling_rate=16000)`；取 `inp.input_features` + `inp.feature_attention_mask`。
- **判定要点**：processor 返回无 mel / "audios ignored" warning → kwarg 名错。

## 57. Qwen2-Audio model forward 须传 `input_features` + `feature_attention_mask`
- **症状**：`model(input_ids=, attention_mask=, input_features=af, labels=)` 报 `AttributeError: 'NoneType' object has no attribute 'to'`（在 modeling_qwen2_audio forward 的 `feature_attention_mask.to(target_device)`）。
- **根因**：Qwen2AudioModel.forward 需要 `input_features` **和** `feature_attention_mask`（音频 mel 的 valid mask，audio_tower 用它忽略 padding 帧）；只传 input_features → feature_attention_mask=None。
- **解法**：`model(input_ids=ids, attention_mask=am, input_features=af, feature_attention_mask=fam, labels=labels)`。
- **判定要点**：forward 报 NoneType.to 在 `feature_attention_mask` 行 → 漏传。

## 58. audio 特殊 token 必须 mask in labels（漏则 loss 虚高 ~8×）
- **症状**：bs=1 loss ~1.2 正常，bs≥2(批量+padding) loss 突涨到 ~10（同模型同数据）。
- **根因**：`<|audio_bos|>`/`<|AUDIO|>`(重复)/`<|audio_eos|>` 是**条件输入 token**（被 audio embedding 替换），不该作为预测目标。批量 padding 时这些 audio token 可能落到 prompt-mask 区之外（pinp 与 inp 的 audio token 展开/padding 位置错位），漏进 labels → loss 计算在"预测 audio token"上 → 虚高。
- **解法**：显式 mask：`tok=proc.tokenizer; aids={tok.convert_tokens_to_ids(t) for t in ["<|audio_bos|>","<|AUDIO|>","<|audio_eos|>"]}; for a in aids: if a is not None and a>=0: labels[ids==a]=-100`。叠加 prompt 段 mask + pad mask。
- **判定要点**：bs1 正常、bs2 loss 飙升一个数量级 → 查 audio token 是否在 labels。

## 59. 模型并行 device_map="auto" 不自动分卡 + 2卡 visible + freeze 勿用类名"Audio"
- **症状A**：`device_map="auto"` 加载后 `first param device=npu:0, device_map=npu:0`（全在单卡），训练时全量 CPT 单卡 OOM。
- **根因A**：device_map="auto" 只在模型**单卡装不下**时才分卡；7B bf16=16.6GB<64GB → auto 全放 card0，无切分。
- **解法A**：`max_memory={0:"18GB",1:"42GB"}`（cap card0 模型量）强制切分到 npu:0,npu:1，模型+optim+grad 随切分摊两卡。
- **症状B**：`ASCEND_RT_VISIBLE_DEVICES=0,1` 没生效，只看到 card0（"Device 1 not available"）。
- **根因B**：run_env.sh 默认 `ASCEND_RT_VISIBLE_DEVICES=0`（单卡）；脚本内 `os.environ.setdefault` 不覆盖已设值；CANN 在进程启动时读 env。
- **解法B**：shell 里 `source run_env.sh` 后 `export ASCEND_RT_VISIBLE_DEVICES=0,1` 再启动 python（覆盖，且 CANN 启动时读到）。
- **症状C**：freeze 后 `trainable=0`（全冻）。
- **根因C**：用 `"Audio" in type(m).__name__` 匹配，误中顶层 `Qwen2AudioForConditionalGeneration`/`Qwen2AudioModel`（都含 "Audio"）→ 冻结全部。
- **解法C**：按**子模块路径名**匹配 `"audio_tower" in n or "multi_modal_projector" in n`（只冻真正的音频塔+投影器）。
- **判定要点**：device_map 只列 npu:0 / Device 1 not available / trainable=0 → 分别查 max_memory / VISIBLE_DEVICES / freeze 匹配方式。

## 60. 7B 全量 CPT 2×64GB: DDP bf16 OOM, fp32 master OOM; 模型并行 bf16 fits
- **症状**：7B(Qwen2-Audio) 全量 CPT 在 2×910C(64GB) 上：DDP bf16 master `optim.step` 处 OOM（59.5/61GB）；fp32 master model-parallel 也 OOM。
- **根因**：7.755B 可训 LLM 全量：bf16 master(权重16.6+AdamW m,v 31+grad 15.5)=63GB/card(DDP 每卡复制)>61GB 可用→OOM ~2GB；fp32 master(权重33+AdamW 62+grad 31)=126GB total>2×61=122→OOM ~4GB。
- **解法**：**模型并行 device_map+max_memory 强制 2 卡切分 + bf16 master**——模型+optim+grad 随切分摊两卡 ~31GB/card fits。bf16 master 有精度吞小更新风险(#25)，但 7B + lr2e-5 + 标准attention 实测有效(held-out CE 降82%)。要 fp32 master 需 ≥3 卡或 FSDP2 分片。
- **判定要点**：7B 全量 CPT 在 2×64GB DDP OOM → 改模型并行 device_map+max_memory(bf16)；仍要 fp32 master → 加卡或 FSDP2。

> 注：音频-LLM 全流程见 `references/audio-llm-cpt.md`。GGUF/MLX 音频模型(如 OmniAudio)换同源 PyTorch 基座(#47)。

## 61. 训练 loss 趋近 0 = 过拟合红旗（数据量不足多 epoch 循环）（MOSS CPT 实证）
- **症状**：CPT 训练 loss 降到 ~0.01-0.05（near-0），但 held-out CE/loss 几乎不改善（-3% 甚至正 delta）。
- **根因**：数据量太少 + 步数多 → epoch 过多 → 模型**记忆训练样本**（train_loss→0）但未学到可泛化模式。训练 loss 大降 ≠ 训练有效。
- **实证**：MOSS 0.9B + AISHELL-4，8 会议 × 200 步(25 epoch)→train_loss 0.012(过拟合)、held-out -3%；50 会议 × 300 步(6 epoch)→train_loss 0.110(健康)、held-out -87%。**扩数据(8→50)比加步数更有效**——数据量是泛化的关键杠杆，非步数。
- **解法**：①train_loss < 0.05 且 held-out 不改善 → 停止加步，**扩数据**；②train_loss 降到 0.1-0.5 + held-out 持续改善 = 健康收敛；③优先扩数据再加步（小数据多步=白烧算力）。
- **判定要点**：train_loss near-0 + held-out delta 小/正 → 过拟合，扩数据。
- **caveat**：上述 MOSS 对比同时改了数据量(8→50)和步数(200→300)，非严格受控实验。推断"数据为主因"的依据是 train_loss 从 0.012→0.110 **升高**（纯加步只会降 train_loss，不会升），故数据扩容是主因——但严格结论需固定步数变数据量的受控实验。

## 62. held-out 评估须用独立 test split，非同源不同段（MOSS CPT 实证）
- **症状**：用"同源数据不同段"（如同一会议 120-180s 段）作 held-out → 评估结果不干净，低估/高估泛化。
- **根因**：同源不同段仍共享说话人/声学/主题分布 → 非真正独立；模型过拟合到该源后，"held-out" 段也被记忆或不被学到，指标失真。
- **解法**：held-out 用**独立 test split**（完全不同会议/样本），训练完全未见过。MOSS 实证：同源不同段 held-out -3%（误导），test 独立会议 held-out -87%（真实泛化）。
- **判定要点**：held-out delta 与训练 loss 不匹配（train→0 但 held-out 不动）→ 查 held-out 是否独立；换 test split 重评。

## 63. 音频-LLM forward API 未标准化——各模型 forward kwarg + processor 返回键不同（MOSS vs Qwen2-Audio 实证）
- **症状**：用 Qwen2-Audio 的 forward kwarg（`input_features` + `feature_attention_mask`）跑 MOSS → 报 NoneType.to 或维度错。
- **根因**：音频-LLM 的 forward 签名 + processor 返回键**未跨模型标准化**：Qwen2-Audio forward 用 `input_features`+`feature_attention_mask`；MOSS 用 `input_features`+`audio_feature_lengths`（无 `feature_attention_mask`）。audio token 名也不同（Qwen2-Audio `<|audio_bos|>/<|AUDIO|>/<|audio_eos|>` vs MOSS `<|audio_start|>/<|audio_pad|>/<|audio_end|>`）。
- **解法**：①audio token 发现**可通用**（`discover_audio_token_ids` 按名含 "audio" 抓所有模型 ✓）；②forward kwarg **自动探测通用**——`cpt_audio_llm.py.tmpl` 用 `inspect.signature(model.forward)` 探测 forward 参数，从 `("feature_attention_mask","audio_feature_lengths")` 中取 forward 接受 + processor 返回的那个，通过 `**audio_kwargs` 动态传（不再写死 Qwen2-Audio 的 `feature_attention_mask`）。换音频-LLM 无需改模板 forward 调用。③若 forward 接受其它 mask kwarg 名，扩展 `("feature_attention_mask","audio_feature_lengths", ...)` 列表。
- **判定要点**：跨音频-LLM 报 forward kwarg / NoneType.to → 查该模型 forward 签名 + processor 返回键。

## 64. 长音频数据集分段——CPT 取前 N 秒段，非整会长音频（AISHELL-4 实证）
- **症状**：会议/长音频数据集（AISHELL-4 15-32min/会议）整条喂训练 → mel 巨大 + context 极长 → 慢/OOM。
- **解法**：取每条前 N 秒段（60-120s）做 CPT 样本（`soundfile.read(fl, start=0, frames=N*sr)`）；标注同步截到该段（`parse_textgrid(tg, max_sec=N)` 只取 <N 秒的 interval）。MOSS 等支持长音频的模型 CPT 用短段即可学转写模式，不必整条。
- **判定要点**：长音频（>5min）数据集 → 分段，非整条。

## 65. 多通道音频取 ch0（AISHELL-4 等 mic array）
- **症状**：`soundfile.read` 返回 `shape=(N, 8)`（多通道），直接传 processor 报 channel 维错或 mel 算错。
- **解法**：`arr,sr=sf.read(fl, ...); if arr.ndim>1: arr=arr[:,0]`（取第 0 通道）。AISHELL-4 是 8 通道 mic array，取 ch0 = 近场主麦克风，与 16k 单声道训练期望一致。
- **判定要点**：`arr.ndim>1` → 取 `[:,0]`。

## 66. 标注格式转换——TextGrid/RTTM/JSON → 模型输出格式 transcript（AISHELL-4 实证）
- **症状**：数据集标注不是纯文本 transcript（AISHELL-4 用 Praat TextGrid IntervalTier + RTTM），无法直接当训练 target。
- **解法**：解析标注 → 转模型输出格式。TextGrid：解析 IntervalTier（每 speaker tier 的 `[xmin,xmax,text]`），按 xmin 排序，speaker 映射 `[S01]/[S02]`（首见序），格式化 `[Sxx] HH:MM:SS,mmm text`，去 `<sil>` 标记。RTTM（`SPEAKER file 1 onset dur ... spk`）类似。目标格式对齐模型输出（如 MOSS 输出 `[S01] 时间戳 文本`）。
- **判定要点**：数据标注非纯文本 → 写转换器（TextGrid/RTTM/JSON → model-output-format）。

> 注：#61/#62 是**通用**规律（适用于文本 LM / 扩散 / 音频-LLM 所有 CPT 范式），#63-66 是音频-LLM 特有。数据规模 vs 泛化规律详见 `references/audio-llm-cpt.md`「数据规模 vs 泛化」节。

## 67. NpuFusedAdamW 不支持 `set_to_none=True`（CONFLUX CPT 实证）
- **症状**：`opt.zero_grad(set_to_none=True)` 报 `ValueError: set_to_none is not supported in fused optimizers`。
- **根因**：torch_npu 的融合优化器（NpuFusedAdamW/NpuFusedSGD 等）不支持 `set_to_none=True`（与标准 torch.optim.AdamW 的默认行为不同）。
- **解法**：用 `opt.zero_grad(set_to_none=False)` 或 `opt.zero_grad()`（默认 False）。模板 `cpt_train.py.tmpl`/`cpt_diffusion.py.tmpl` 已用 `set_to_none=False`。
- **判定要点**：fused optimizer 报 set_to_none 错 → 改 False。

## 68. 损坏/截断的压缩数据文件致 EOFError 崩溃（CONFLUX CPT 实证）
- **症状**：`nib.load(file).get_fdata()` 报 `EOFError: Compressed file ended before the end-of-stream marker`，训练数据加载中途崩溃。
- **根因**：flaky mirror 下载的大文件(.nii.gz/.tar.gz 等)可能截断（下载中断 + 续传不完整），gzip 解压时 EOF。文件 size 可能 >=8MB 但内容截断。
- **解法**：数据加载包 try/except，跳过损坏文件继续。`prepare_data*.py` 加 `try: vol=load(file) except: print('SKIP corrupt'); continue`。
- **判定要点**：`EOFError` + gzip 文件 → 下载截断，跳过该文件。

## 69. ⚠️ 扩散 RL 奖励分类器 OOD 泛化 > 训练数据量（CONFLUX GRPO 实证，重要）
- **症状**：奖励分类器从 299→2000 样本训练(6.7×)，但 GRPO faithfulness 未改善(v2 -0.057 ≈ v3 -0.069)。
- **根因**：奖励分类器在**真实 latent** 上训练，但 GRPO 需要它在**生成(OOD) latent** 上给准奖励。生成 latent 的分布与真实 latent 有偏移 → 分类器在 OOD 上预测不准 → 奖励信号失真 → GRPO 被误导。**更多真实数据只提升分类器在真实分布上的表现，不改善对生成分布的泛化**。
- **解法**：①奖励分类器在**生成 latent** 上训练/微调（先用参考策略生成一批 latent + 真实标签 → 训分类器）；②用**image-space 独立评判分类器**（在 decoded 生成体上评判，论文方法，避免 latent 空间 OOD）；③接受小规模 demo 的限制，说明需论文级数据量(200K+) + 完整 Flow-GRPO。
- **判定要点**：GRPO reward 不改善 + 增加分类器数据量不改善 → 瓶颈在 OOD 泛化不在数据量。

## 70. ⚠️ 扩散 GRPO 必须 KL-to-参考策略正则（CONFLUX GRPO 实证，重要）
- **症状**：GRPO 无 KL 正则 → DiT 策略漂移 → faithfulness 劣化(base 0.84→0.72, Δ=-0.104)。
- **根因**：扩散 RL 的策略梯度通过可微采样轨迹反传，无约束时 DiT 会往 reward hack 方向漂移，偏离参考策略过远 → 生成质量劣化。
- **解法**：加 KL-to-参考策略正则项。实用近似：`loss = -(advantage.detach() * reward).mean() + β * mean(||v_policy - v_ref||²)`（采样轨迹上加速度预测 L2，β=0.5）。实测：有 KL → 劣化从 -0.104 降到 -0.057（**改善 45%**），KL 有界(0.02-0.05)。
- **判定要点**：GRPO faithfulness 下降 + 无 KL 正则 → 加 KL 项(β=0.1-1.0)。

## 71. 跨数据集标签不匹配（CONFLUX CPT 实证）
- **症状**：下载 CT-RATE(390 样本)想用于 CONFLUX 奖励分类器训练，但 CT-RATE 的标签(DICOM 参数+自有异常标签)≠ CONFLUX 的 18 findings → 无法训 CONFLUX 奖励分类器。
- **根因**：不同数据集的标签空间(label space)可能不同——CONFLUX 有 18 个特定 finding 标签，CT-RATE 有 DICOM 扫描参数 + 自己的异常标签，不能直接映射。
- **解法**：下载跨数据集前先查其 metadata 列名 + 标签定义，验证与目标模型的标签空间兼容。不兼容时：①只用该数据做 CPT 增强(不需要标签，只需真实 latent)；②用该数据训独立评判分类器(用其自己的标签，作论文的 independent judge)。
- **判定要点**：跨数据集标签不匹配 → 不能训目标模型特定的奖励分类器，只能做 CPT 增强/独立评判。

## 72. 奖励分类器循环泄露（CONFLUX GRPO 实证）
- **症状**：用 CPT 训练数据训奖励分类器 → 分类器记住了 CPT 数据的分布 → 评判生成体时失真。
- **根因**：奖励分类器 + CPT 用同一批数据 → 循环泄露。论文明确要求用**独立 held-out 分类器**做评判。
- **解法**：①独立 split——奖励分类器训练集 / judge held-out / GRPO 条件 三者不重叠；②论文方法：用**独立 image-space 分类器**(在 decoded real volumes 上训，从不作奖励)做最终评判；③奖励分类器自己也要独立 split(train/judge)。
- **判定要点**：reward 分类器训练数据 == CPT 训练数据 → 循环，须独立 split。

> 注：#67-68 是通用数据加载/优化器坑（适用所有 CPT 范式）；#69-72 是扩散 RL 后训练特有。

## 73. 文本 LM RL 的 KL 用 token log-prob 比率，不用速度 L2（与扩散 RL 不可混用）
- **症状**：文本 LM RL 用扩散 RL 的速度 L2 KL → KL 计算无意义（文本 LM 无速度场）→ 正则失效/报错。
- **根因**：文本 LM 的策略是离散 token 分布，KL 须在 token log-prob 空间计算；扩散 RL 的策略是连续速度场，KL 在速度空间计算。两者数学上不等价。
- **解法**：文本 LM RL 用 `KL = mean(log_prob_policy - log_prob_ref)`（token log-prob 比率），或 PPO-style clip `ratio=exp(log_ratio); clamp(ratio,1-ε,1+ε)`。扩散 RL 用 `KL ≈ mean(‖v_policy-v_ref‖²)`。**不可混用**。
- **判定要点**：模型是 CausalLM → KL 用 log-prob 比率；模型是 DiT/U-Net → KL 用速度 L2。

## 74. 文本 LM reward 是偏好模型/规则，不用 latent 分类器
- **症状**：文本 LM RL 用扩散 RL 的 latent-space 分类器作 reward → 无法计算（文本 LM 无 latent）→ 报错/无意义。
- **根因**：文本 LM 的 reward 是对**完整文本回复**打分（偏好模型/规则），不是对 latent 打分。扩散 RL 的 reward 是对生成 latent/image 的 faithfulness 分类器。两种 reward 在不同空间。
- **解法**：文本 LM RL 用偏好 reward model（human preference 训的打分模型）或规则 reward（数学正确性、代码执行、格式合规）。扩散 RL 用 latent/image 分类器。
- **判定要点**：reward 是对"文本回复"还是"生成 latent/image" → 前者用偏好模型，后者用分类器。

## 75. GRPO group 采样：文本 LM 采 G 个不同回复，不用 G 个不同噪声
- **症状**：文本 LM GRPO 用扩散的"不同噪声 z0"采样 → 无法应用（文本 LM 无 z0）→ 报错。
- **根因**：GRPO 的 group = 同一 prompt 下采 G 个**不同样本**。文本 LM 的"不同"来自 temperature>0 的随机 token 采样；扩散的"不同"来自不同初始噪声 z0。
- **解法**：文本 LM：`for g in range(G): response = model.generate(prompt, do_sample=True, temperature=0.7)` 采 G 个不同回复。扩散：`z0 = randn(G, ...)` 采 G 个不同噪声。
- **判定要点**：group 采样方式 → 文本 LM 用 temperature 采样，扩散用不同噪声。

## 76. 音频 LLM RL = 文本 LM RL（token 级），仅语音生成走扩散 RL
- **症状**：对音频 LLM（audio→text 转写模型）套扩散 RL → 策略不匹配（转写模型生成 token 不是去噪）→ 报错/无意义。
- **根因**：音频 LLM（如 Qwen2-Audio/MOSS）的 policy 是 language_model 的 token 分布，audio 是固定输入上下文。RL 在 token 级（同文本 LM），不在去噪/latent 级。仅当模型是**语音生成**（text→audio, diffusion-based）时才走扩散 RL。
- **解法**：音频 LLM RL → 用文本 LM RL 范式（token log-prob 策略梯度 + WER/偏好奖励 + log-prob KL）。冻结 audio_tower+projector，训 language_model。
- **判定要点**：模型"生成什么" → 生成 token(转写)走文本 LM RL，生成 audio(语音合成)走扩散 RL。

> 注：#73-76 是文本 LM / 音频 LLM RL 后训练特有，与扩散 RL（#69-72）是不同范式，不可混用。

## 77. FSDP2 与 `expandable_segments:True` 不兼容：all-gather buffer 累积致假性"未分片"OOM

- **症状**：`fully_shard` 逐层分片后训练前向 OOM，每卡 resident ≈ 全模型大小（如 27B → 60GB/卡），表象极像"FSDP2 没分片/每卡全量副本"；多加卡也不缓解（每卡同样 OOM）。
- **根因**：本 skill 的 `run_env.sh.tmpl` 按惯例 `export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（对单卡/NpuFusedAdamW 减碎片有益）。但 expandable_segments 分配器使 FSDP2 **逐层 all-gather 的输出 buffer 无法跨层复用回收**——64 层的 buffer 累积 ≈ 全模型大小，叠加在正常 shard（~参数/N）之上 → OOM。它是**混杂变量**：曾据此误判"torch_npu fully_shard 不实现真分片"，后经逐阶段显存测量推翻（分片本身完全正常：848 层参数全 DTensor，27B 4-die 每 rank shard 11.34GB，无 expandable_segments 时前向 peak 17.8GB）。
- **解法**：FSDP2 训练**禁用 expandable_segments**（cpt_fsdp.py.tmpl 已加守卫：检测到即改 `max_split_size_mb:256`，必须在 import torch 前生效）。单卡/DDP/融合优化器路径不受影响，仍可用 expandable_segments。
- **连带修正**：cpt_fsdp 的显存预算"每卡 ≈ 参数×16字节/N + 激活"在 expandable_segments 生效时**偏乐观**（漏算 buffer 累积 ≈ 全模型大小）；历史上"FSDP2 卡数不足会 OOM / 通信-bound 慢"的观察可能部分被此混杂变量污染（memory 压力会改变 reshard 行为）。在 expandable_segments 关闭后重新标定卡数阈值与吞吐再下结论。
- **同源坑（对照）**：ascend-torch-lora skill 的 pitfalls #19/#20 记录了同一问题在 LoRA SFT 上的完整定位过程（含第二个根因：漏调 `model.train()` 致 GC 被跳过——cpt_fsdp 有 `model.train()`，此坑不在 CPT）。

## 78. ⚠️ `torch.utils.checkpoint` 多区域包裹反传 → vector core 异常 507035（ProteinMPNN CPT 实证，重要）
- **症状**：训练数百~数千步后崩 `EE9999 ... vector core execution is abnormal (507035)` / `npuSynchronizeDevice` 失败；**同一 batch 确定性复现**（重启后崩在同一批）；Python 堆栈只有设备同步错误，无算子名。
- **根因**：torch_npu 2.10 + CANN 8.3.RC1 下，模型里**多个 checkpoint 区域**（如 encoder 和 decoder 都用 `torch.utils.checkpoint.checkpoint` 包裹）的反传组合在特定 batch 触发 vector core 异常。实测二分：**双侧 ckpt 崩、只保留任一侧 OK、完全去 ckpt OK**；与 `use_reentrant` True/False、`preserve_rng_state` 均无关；forward 单独跑正常、无 ckpt 的 fwd+bwd 正常。
- **解法**：显存装得下就**去掉 checkpoint 直调 layer**（实测 64GB 卡装 1.66M~亿级参数模型的 no-ckpt 激活峰值 ~16GB，且省重算还提速 ~15%）；显存紧张时只保留**单侧/单个** checkpoint 区域（勿多区域同时包裹）。
- **判定要点**：确定性崩溃（同批必崩）+ 模型含 ≥2 个 checkpoint 区域 + 507035 → 按"双侧→单侧→无"二分 ckpt。

## 79. 确定性 NPU 崩溃的标准定位法：批次插桩 + 离线单批复现 + 分阶段二分（ProteinMPNN CPT 实证，方法论）
- **适用**：`UNKNOWN application exception`/EE9999 类异步设备错误——错误在 sync 时才浮出，日志回溯**没有 Python 层堆栈**，无法直接看崩在哪。
- **四步法**：
  1. **批次插桩**：每步训练前把 batch 形状/样本 ID 先 append 到**本地盘**日志（`/root/xx.log`，勿写网络 FS——网络 FS 每步 open/close 会拖慢训练）再执行；崩溃后日志最后一行 = 凶手批。
  2. **离线单批复现**：写独立 repro 脚本（model+权重+单批 fwd/bwd）只跑该批。能复现 = 与累积内存状态无关，可快速二分；不能复现 = 内存/状态累积类问题（转向 plog 查 OOM/fragmentation）。
  3. **分阶段二分**：把模型 forward 拆 phase（特征→encoder→完整 forward→loss→backward）逐段跑，找崩的最小片段。
  4. **配置矩阵二分**：对可疑机制开关做矩阵（ckpt 双侧/单侧/无、reentrant、RNG state、autocast on/off）。
- **要点**：每个实验用**独立进程**（EE9999 后进程和设备上下文已死，进程内无法恢复）；同 seed 的批次顺序可离线重建（确定性分组函数复制到分析脚本里即可反查崩溃批的形状/内容）。

## 80. 变长 batch（每批 tensor shape 不同）必须 expandable_segments，否则渐进劣化（ProteinMPNN CPT 实证）
- **症状**：训练**越跑越慢**（s/step 从 0.37 单调劣化到 5+，ETA 爆炸），不崩；`/root/ascend/log/debug/plog/` 里大量 `207001 out of memory` 的 700MB~1.2GB 大块申请失败重试。
- **根因**：无 `expandable_segments` 的 caching allocator 对每个新 shape 分配新块；batch 形状高度变化（如变长序列 padding 到各批不同 L_max）时碎片化，大块申请反复 free/retry（重试风暴本身吃掉时间）。
- **解法**：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（run_env 模板已默认；**FSDP2 例外**必须关，见 #77）。变长 batch 场景这是**必需项**而非可选项。
- **判定要点**：s/step **渐进**劣化（非恒定慢）+ plog 有 207001 → expandable_segments 没开；区别于"恒定慢"（数据管线/IO 问题）与"确定性崩"（#78/#79 路径）。

## 81. torch 2.10+ `torch.load` 默认 `weights_only=True`，自产 numpy 缓存 UnpicklingError（ProteinMPNN CPT 实证）
- **症状**：`_pickle.UnpicklingError: Unsupported global: numpy.core.multiarray._reconstruct was not an allowed global by default`。
- **根因**：新版 torch 把 `torch.load` 默认改为 `weights_only=True`（安全沙箱），任何含 numpy 数组的自产缓存/预处理产物都无法反序列化。
- **解法**：对**自己生成的可信缓存**显式 `torch.load(path, map_location="cpu", weights_only=False)`；下载的第三方权重仍走默认（保持安全）。
- **判定要点**：报 `Unsupported global: numpy` → 加 `weights_only=False`。

## 82. ⚠️ CPT 照抄基座"从零训练"的优化器调度会发散（ProteinMPNN CPT 实证，重要）
- **症状**：从已收敛 checkpoint 出发 CPT，**train loss 不降反升**（train ppl 与 valid ppl **双升**），不是过拟合（过拟合 = train 降 valid 升）。
- **根因**：官方 release 的训练脚本/论文配置按**从零初始化**设计（如 NoamOpt factor=2/warmup=4000，峰值 lr 2.8e-3；或大 warmup 大峰值调度）。从收敛点出发，大 lr 把模型推离收敛盆地，Adam 二阶矩冷启动放大扰动。
- **解法**：CPT 的峰值 lr 按从零配置降 **~4–10×**（实测 NoamOpt factor 2→0.25 即 8×、warmup 4000→500 后正常收敛：train ppl 5.19→4.96 单调降）；warmup 按 CPT 总步数缩短（~5–10%）。保留调度结构只调 factor/warmup，便于对照。超参总原则见 hyperparam-selection.md（CPT 基线 1e-5 量级）。
- **判定要点**：CPT 前几轮 train loss 持续上升 → 先降 lr（factor/峰值）再看别的；发现晚已发散时，丢弃该 run 从原 ckpt 重启，勿在发散点上续救。

## 83. 基座自带 per-epoch 数据重建管线在 NPU/慢 FS 上不可用 → 一次性并行预处理缓存（ProteinMPNN CPT 实证）
- **症状**：官方训练代码每 epoch 重建数据（重采样/重组装 + 逐条解析），单轮数据构建 30–60min **远超**训练本身（数分钟），整体被数据构建绑架。
- **根因**（三因子叠加）：① spawn DataLoader 每个 worker 重 import torch（慢启动 10s+/worker）；② 逐条后处理（格式转换/过滤）在单进程串行；③ 几十万小文件随机 IO 慢。
- **解法**：**fork `multiprocessing.Pool(N)` 一次性预处理**——worker 内完成"原始数据→模型输入 tensor"全链路转换，返回 numpy 数组（IPC 友好，勿返回 Python list 嵌套大对象），主进程落盘 `.pt` 缓存；训练每 epoch 只做分组/洗牌（秒级加载）。实测 21088 组装体 20s 建完缓存（1300+/s），后续 epoch 零构建成本。两个细节：大 dict 用 **fork 继承全局变量**传 worker（勿 pickle 进 initargs，64 worker×15MB 白传）；加载缓存要 `weights_only=False`（#81）。
- **代价与边界**：缓存固定了每 epoch 的采样（失去官方 per-epoch 重采样多样性）——短程 CPT（≤10 epoch）可接受，**必须在 README/notes 声明**；长训练或依赖重采样的任务不适用。
- **判定要点**：数据构建时间 > 单 epoch 训练时间 → 立即转一次性缓存模式。

## 84. Keras/TF checkpoint → PyTorch 迁移：pickle 变量序 ≠ 层构建序（ProteinBERT CPT 实证）
- **症状**：官方 Keras/TF 模型的 `.pkl` 权重 dump（如 ProteinBERT `full_go_epoch_*.pkl` = `(n_annotations, model_weights:list[np.ndarray], optimizer_weights)`）按源码层构建序映射进 PyTorch 后，模型"半工作"：干净位输出正常但整体质量下降，或首层形状直接对不上（首权重是 `dense-global-input (8943,512)` 而非 embedding `(26,128)`）。
- **根因**：TF2 functional model 的变量跟踪顺序由 checkpoint tracking 机制决定，**不保证代码构建序**——实测 ProteinBERT 序为 `[dense-global-input(k,b), embedding, 6×block(代码序), output-seq(k,b), output-annotations(k,b)]`（输入侧 Dense 反常排在 Embedding 前，输出侧仍代码序）。`get_weights()`（图序）与 `model.variables`（tracking 序）也可能不同。
- **解法**：①先 `pickle.load` dump 全部权重形状（纯 numpy 元组**无需安装 TF**）；②按假设布局做**逐个严格形状序列匹配**（数量+形状全对才继续，任何不匹配立即报错拒绝加载）；③布局对不上时按"反常识排序"假设重排再验。三步后在 NPU 上跑语义 sanity（见 #85/#86）确认。
- **判定要点**：首层形状即对不上 = 变量序假设错了，dump 全序列找规律，不要硬猜。

## 85. 同形权重映射歧义：形状校验有盲区，必须交换消融（ProteinBERT CPT 实证，方法论）
- **症状**：形状序列 145/145 全匹配，但加载后模型质量可疑（如污染位恢复率远低于预期）——narrow/wide conv（同 `(9,128,128)+(128,)`）、global-dense1/dense2（同 `(512,512)+(512,)`）、LayerNorm gamma/beta（同 `(N,)`）**无法靠形状区分**。
- **根因**：形状校验只能排除"错形"，排除不了"同形错位"。
- **解法**（组合拳，缺一不可）：
  1. **数值判定 gamma/beta**：训练好的 LN gamma 均值 ~0.1–1.3 且基本全正、beta 均值 ~0——但**手动按布局核对**，勿用"相邻同形向量自动配对"统计（会把上一层的 bias 与下一层 gamma 误配对，ProteinBERT 实测 24 对里误配出 7:17 的假结论）。
  2. **交换消融**：把可疑同形对交换加载后跑同一语义测试——错误映射会**全面崩溃**（conv 交换：干净位置信 0.968→0.915、恢复率 12.9%→8.0%；dense1/dense2 交换：位置预测准确 100%→0%），正确映射在所有指标上显著胜出。
  3. **干净位置信度**是最佳健康指标：正确加载的预训练 LM 对未污染位置真 token 的平均概率 ~0.97；<0.9 即映射或数值有错。
- **判定要点**：同形层存在的迁移，形状全对≠映射对；一轮交换消融（每个组合一次前向，分钟级）即可铁证。

## 86. 替换噪声（非掩码）MLM 的恢复率天花板 ~11%——勿按掩码 MLM 预期误判（ProteinBERT CPT 实证）
- **症状**：权重映射验证时，被噪声污染位置的恢复率仅 ~11%，远低于 BERT 掩码 MLM 常见的 50%+，疑似权重加载失败。
- **根因**：ProteinBERT 原生 MLM 是 **5% 均匀替换噪声 + 全位置 CE（非 PAD 加权）**，不是掩码——模型不知道哪些位被污染，且 95% 位是干净的，**贝叶斯最优去噪器以"照抄"为主**，只修复上下文明显不合理的污染。替换噪声恢复率天花板天然低，与掩码 MLM 不可比。
- **解法**：映射健康判定标准用三条件：①污染位恢复率 > 2× 随机基线（1/vocab，如 26 词表 ~3.8%）；②干净位保持 ≥99%；③干净位真 token 置信度 >0.9。三者全满足即 PASS，勿把 11% 当失败。
- **判定要点**：训练前 sanity 与训练后评估都要**先弄清基座的噪声协议**（掩码 vs 替换 vs span），恢复率预期差一个数量级；PPL/NLL 才是跨协议可比的域内适应指标（ProteinBERT 域内 ~0.26 nats/token）。

## 87. NpuFusedAdamW 跨阶段重建优化器 → 首个 backward 必崩 saved-tensor version 冲突（ProteinBERT CPT 实证）
- **症状**：分阶段训练（Phase A 冻结 backbone+优化器1 → Phase B 解冻+**新建**优化器2）后，Phase B **首个 backward** 报 `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation ... AsStridedBackward0, at version 3; expected version 2`（ERR99999）。单优化器全程不复现。
- **根因**：NpuFusedAdamW 惰性初始化 state 与参数的 in-place 交互，在"参数已被前一个融合优化器更新过 + requires_grad 冻结/解冻切换"后，与 autograd 保存的张量版本计数冲突（torch_npu 2.10 + CANN 8.3RC1 实测）。
- **解法**：分阶段（freeze/unfreeze 切换、重建优化器）训练脚本直接用 plain `torch.optim.AdamW`；小模型（<100M、总训练分钟级）融合优化器本就无收益。零梯度仍按 #6 用 `set_to_none=False`。
- **判定要点**：报错出现在"第二个优化器的第一次 backward"且张量是前阶段已训练过的参数 → 换 plain AdamW 即愈，不要去改模型结构。

## 88. 慢源大文件下载：小分块+断点续传追加 ≫ 大分块整块重试（ProteinBERT CPT 实证）
- **症状**：Zenodo/慢速源 191MB 权重，16 路 × 12MB 分块并行下载，单流 ~6KB/s–100KB/s 且连接常超时——分块**超时即整块作废重来**，数小时下不完；hf-mirror 同日宕机（连 /etc/hosts 固定 IP 都不通）。
- **根因**：大分块策略下，一次连接中断就丢掉该分块全部已传字节；慢源上长连接存活时间 << 分块传输时间。
- **解法**：**64 路 × ~3MB 小分块 + 分块内断点续传追加**：每分块记已收字节数 `have`，重试时 `curl -r $((start+have))-$end >> chunk` 只补尾部；全部分块完成后拼接 + **md5 对比源站元数据**（Zenodo API 的 `files[].checksum`）终检。实测把"数小时"压到 ~20min。配套：GitHub 代码用 `raw.githubusercontent.com` 逐文件+重试循环（git clone/codeload 当日极慢不可用）；`api.github.com` 匿名限流时别依赖。
- **运维脚枪**：清理下载进程时 `pkill -f "xxx"` 会匹配**执行命令自己命令行里的匹配串**而自杀（连犯两次）——先 `ps aux | grep` 查 PID 再按数字 kill；写下载脚本时把 PID 落盘。
- **判定要点**：分块下载进度条反复归零（chunk try 次数增加但 have 不涨）= 在整块重试，改小分块+续传追加。
- **配套模板**：`scripts/robust_download.sh.tmpl` 的 `get` 模式已内置全部要点（64 路×3MB、分块续传追加、size/md5 终检、Range 不支持自动回退单流、60s 心跳行），实测通过（断点续传+字节级一致）。

## 89. 网络源当日可用性漂移：开工先做"源探测矩阵"，多源降级链取权重/数据（ProteinBERT CPT 实证）
- **症状**：按历史经验直接用 hf-mirror（甚至 /etc/hosts 已固定其 IP）却连接失败 000 超时；huggingface.co 直连 000；`api.github.com` 报 "API rate limit exceeded for <IP>"。不同源当日可用性差异巨大（本次实测：modelscope / github.com / zenodo / raw.githubusercontent 可达，hf-mirror 与 huggingface.co 全挂，git clone / codeload 极慢 ~30KB/s）。
- **根因**：国内出口对这些源的可达性**逐日漂移**（hf-mirror 单节点宕机、网络波动、CDN 分流），历史经验只证明"曾经可用"，不证明"今天可用"。
- **解法**：阶段 2 **第一步**先并行探测全部候选源（每个 `curl -s -o /dev/null -w "%{http_code}" --max-time 10 <url>`，30s 出结果），建立**当日可用源清单**后再定下载路线，不要按默认顺序盲试。权重多源降级链：**本地 → ModelScope（`resolve/master/<file>` 直链）→ Zenodo（论文/工具作者常把权重归档于此；`https://zenodo.org/api/records/<id>` 返回 files[].size+checksum，先拿清单规划分块再下载+md5 终检）→ hf-mirror（`HF_HUB_DISABLE_XET=1`，#38）→ GitHub release/media（三级降级见 #90）**。大文件分块参数见 #88（小分块+断点续传追加）。
- **判定要点**：curl 000（连接失败）≠ 404（源可达但路径不存在）——前者换源，后者换路径/**仓库名**（仓库名猜错要多候选探测，如 `proteinbert` 实为 `protein_bert`，github.com 404 但换名即 200）。
- **配套模板**：`scripts/robust_download.sh.tmpl` 的 `probe` 模式一键输出 8 个常用源的当日可达性矩阵表（code+耗时+换源/换名判定）。

## 90. GitHub 代码/数据获取三级降级 + 截断 tarball 部分解压抢救（ProteinBERT CPT 实证）
- **症状**：`git clone` GitHub 仓库 2min 超时挂死；codeload tarball 下到 ~3MB 超时截断（`gzip -t` 报 unexpected end of file）；raw.githubusercontent.com 单文件时成时败（同一分钟内 2/3 请求 40s 超时）。
- **根因**：git 协议与 codeload 链路当日极慢且不可断点续传（tarball 是服务端生成的流）；raw 可达但抖动大；长连接存活时间远小于大文件传输时间。
- **解法（三级降级）**：① `git clone --depth 1`（当日链路正常时首选）；② 慢则改 `https://codeload.github.com/<org>/<repo>/tar.gz/refs/heads/<branch>`——**允许超时截断后整档重试**（脚本循环 `curl -o … && gzip -t … && break`，完整校验通过才算数）；截断的 tar.gz **不要直接扔**：`tar xzf` 在截断流上仍能解出**截断点之前的全部文件**（本次靠它先拿到 benchmark CSV 清单与部分数据，确认"数据集直接提交在代码仓库里"这一关键事实，为下载策略决策赢得时间）；③ 单个小文件（源码/CSV）用 raw.githubusercontent.com 逐文件 + 外层重试循环（每文件 3–5 次 × 45–60s 超时），文件多时挂后台 while 循环拉清单。`api.github.com` 匿名限流（60 req/h/IP），仓库元数据查询不要建立在它上。
- **判定要点**：`gzip -t` 通过=完整可用；unexpected end of file=截断（可部分解压抢救，但抢救产物不可当完整档用）；clone/codeload 挂死 ≠ GitHub 全挂（raw 往往仍通）。**数据集先探明所在**（可能在代码仓库 tarball 里、可能在独立数据仓库、可能是 LFS media）再定整仓/逐文件策略。
- **配套模板**：`scripts/robust_download.sh.tmpl` 的 `fetch` 模式即 raw 逐文件重试循环（可后台 while 批量拉清单）。

## 91. 官方模型库后端枚举静默降级：cuda/cpu/mps 之外全被改写成 cpu（MatterSim CPT 实证，NPU 迁移第一坑）
- **症状**：模型已 `.to('npu')`、参数确认在 NPU，前向却报 `F.linear ... Expected all tensors to be on the same device ... tensors on cpu`（数据全在 CPU）；或更隐蔽——不报错、直接在 CPU 上慢慢跑。
- **根因**：官方代码用 `torch.cuda.is_available()` 判断设备且只枚举 cuda/cpu/mps 三后端，典型模式 `if not torch.cuda.is_available() and device != "cpu": if not mps: device = "cpu"`——NPU 机器上 cuda 不可用 → device="npu" 被**静默改写**为 "cpu"（MatterSim `potential.py batch_to_dict` 实例）。与 #40（+cpu build 判 NPU）同族的行为变体。
- **解法**：patch 设备探测分支补 `import torch_npu; torch.npu.is_available()`（NPU 探测成功则不改写）。**静默降级比报错更危险**——不崩、慢、或下游 device mismatch 才暴露。排查手法：怀疑时 dump 输入 dict 逐 key 的 `tensor.device`（官方模型的输入转换函数 `batch_to_dict`/`prepare_inputs` 类是高发区）。
- **判定要点**：device mismatch 报错 + 模型参数确在 NPU → grep 官方源码里的 `cuda.is_available`/`mps` 分支；逐个补丁而非等崩。

## 92. 输出为导数的模型（MLIP 力场等）评估禁用 @torch.no_grad()（MatterSim CPT 实证）
- **症状**：给评估/推理函数加 `@torch.no_grad()` 后，模型内部 `torch.autograd.grad` 报 `element 0 of tensors does not require grad and does not have a grad_fn`。
- **根因**：力 = -∂E/∂x 由 forward 内部对坐标求导得出（MLIP 标准范式，训练时 `create_graph=model.training` 保二阶图）；no_grad 上下文不构建前向图 → autograd.grad 无图可用。通用 ML 的"eval 必 no_grad"直觉对**输出是导数**的模型不成立。
- **解法**：评估循环不包 no_grad（官方 `predict_properties` 本就不用）；eval 模式下 `create_graph=False` 无图泄漏、无内存累积，安全。适用范围：所有 MLIP（MatterSim/MACE/NequIP/DeepMD）、扩散 ODE 求解、敏感度分析等任何"内部调 autograd.grad"的模型。
- **判定要点**：报 "does not have a grad_fn" + 模型前向里有 `autograd.grad`/`requires_grad_` → 先摘掉自己的 no_grad 包装再查别的。

## 93. 能量基准差与 scaling 动静设计：回归迁移只重拟合 shift、保留 scale（MatterSim CPT 实证，MLIP 微调关键）
- **症状**：跨口径/跨泛函数据微调，re_normalize 全量重拟合（`scale_key='per_species_forces_rms'`）后 base 力 MAE 0.448→1.515 eV/Å **劣化 3×**；能量差 ~151.6 eV/atom（全电子 vs PAW-PBE）又必须对齐否则能量 loss 无意义。
- **根因**：`E = scale·raw + shift` → `F = -scale·∂raw/∂x`——**重设 scale 会整体改变力的比例**（原模型 raw 输出是对着原 scale 训练的）；而 shift 是常数，∂shift/∂x=0，**对力零影响**。
- **解法**：分布偏移对齐用 **shift-only**：`shift_key='per_species_energy_mean_linear_reg'`（训练集线性回归拟合每元素偏移，吸收口径差）+ `scale_key=None` + `init_scale=原模型 normalizer.scale`——能量口径对齐、力基线不动、base/CPT 指标直接可比。配套：先查 per-atom 能量量级判断口径（全电子 vs PAW-PBE 差 ~150 eV/atom 是物理事实不是模型 bug）；**力不受能量平移影响，是跨口径唯一可靠的对比指标**。
- **判定要点**：换 scaling 后力指标整体偏移一个比例因子 → scale 被动了；凡回归类迁移先问"哪些归一化参数必须动、哪些必须冻结"。

## 94. 官方示例数据/资产跨平台不同步：GitHub 仓库 ≠ ModelScope/HF 镜像（MatterSim CPT 实证）
- **症状**：用户指定的官方示例数据（如 `high_level_water.xyz`）全网按名搜索 404（本地全盘 + Web + grep.app + Zenodo + HF + GitHub 仓库都没有），几近判定"不存在"。
- **根因**：同一项目在不同托管平台的发布物**不同步**——ModelScope 官方镜像 `OneScience/Mattersim` 的 `data/` 目录独有该文件（还有 finetune.py/finetune_config.yaml），GitHub `microsoft/mattersim` 仓库反而只有 `data/benchmarks/*`。
- **解法**：①找官方示例数据/权重，**递归列出全平台镜像目录树**再下结论（ModelScope：`/api/v1/models/<ns>/<name>/repo/files?Revision=master&Root=<dir>` 逐目录）；②**官方 config/脚本的相对路径引用（`train_data_path: ../data/xxx`）是资产位置的最强线索**——顺着它查镜像目录；③注意 ModelScope API 给 **sha256** 不是 md5（校验工具要匹配，纯 md5 校验器传 sha256 会误报失败）。
- **判定要点**：全网按名搜索失败 ≠ 资产不存在——换平台、换目录、顺着官方示例配置找；空 `__init__.py`（0 字节）会被 `[ -s ]` 判空误报"缺失"，文件"存在"≠"非空"。

## 95. 官方训练栈在 NPU 上死锁/OOM：MINREPRO 前置，禁止盲调参试错（EquiformerV2 CPT 实证，执行方法论）
- **症状**：官方 trainer 栈（如 fairchem OCPTrainer）启动后 HBM 涨满、AICore 归零、进程静默挂死（无 traceback 无 plog）；或换 batch/换卡后同症状复发。
- **反模式（实测浪费 25min）**：batch 16 OOM → batch 8 → 换卡 → batch 4 → pin_memory patch → 再死——5 轮盲试；#79 的"插桩→单批复现"方法论存在但**执行顺序错了**。
- **解法**：官方训练栈**首次**异常死锁/OOM → 立即写 20 行 MINREPRO：模型+官方 collater+单 batch 前向反向+显存打印（EquiformerV2 实测 10 分钟定位"模型直训仅 0.5GB@batch4，64GB 全是 trainer 栈吃的"）→ 直接转**自管轻量循环**（复用官方模型/collater/loss 语义，~30 行）。官方栈在非官方硬件上整体不可用时，拆组件自管往往最快。
- **判定要点**：`npu-smi` HBM 满 + AICore 0 + 无 plog 错误 = 栈级死锁（不是模型显存需求）；此时任何 batch 调参都是盲试。

## 96. 训练中评估成本预计算 + base 评估缓存（EquiformerV2 CPT 实证）
- **症状**：正式训练 60min 里评估吃掉 30min——EVAL_EVERY=250 步 × 每次 1000 帧评估 ≈ 8min，评估成本≈训练成本；跑了一个 epoch 才发现，杀掉重启损失已训进度。
- **解法**：①训练脚本启动前先跑 10 帧评估计时，`评估单次成本 × (总步数/间隔)` 算出评估开销占比，**>20% 先调大间隔/调小评估帧数再开跑**（经验值：中期评估 ≤ 总时长 15%，如每 1000 步评 200-500 帧）；②base 基线评估结果落盘缓存（`base_eval.json`），进程重启/评估脚本重跑时直接复用不重算。
- **判定要点**：写训练脚本时把"评估"当成与训练同权重的成本项预计算，而不是跑起来再说。

## 97. CPT 产出三份 ckpt 语义固化 + EMA 窗口污染（EquiformerV2 CPT 实证）
- **症状**：训练结束用 `cpt_model.pt` 评估，力指标比训练中同权重评估差 5×（0.0215→0.107）——final 保存时 `with ema.average_parameters()` 用 EMA 权重覆盖，而 decay 0.999 × 2000 步的 EMA 平均窗口**含 ~25% 早期未收敛权重**；评估又默认拿了被污染的文件。
- **解法**：①三份 ckpt 命名与语义写死：`cpt_best_model.pt`（**非 EMA**，held 指标最优步，评估默认用它）/ `cpt_final_model.pt`（EMA 终态，注明 decay 与步数）/ `ckpt_latest.pt`（含优化器，续训用）；②**短程训练（<5×半衰期步数）慎用 EMA**——平均窗口内早期权重大比例污染，EMA 反而劣于当前权重；③评估脚本默认加载 best 并打印其 step 与是否 EMA。
- **判定要点**：EMA 半衰期 = 1/(1-decay) 步（0.999→~700 步）；总训练步数 < 3×半衰期时 EMA 不可信。

## 98. 长任务硬超时 + 进展心跳：2× 预期时长无输出即杀（EquiformerV2 CPT 实证）
- **症状**：500 帧口径对比实验预期 8min，实际挂死——挂着轮询等了 8 轮（~25min）才被外层 timeout 杀死，单点最大浪费；期间无 stdout 进展。
- **解法**：①任何预期 >5min 的实验/脚本，启动时显式 `timeout <2×预估>`；②脚本内按已处理样本数打进度（每 20-50 帧一行）；③**监控方纪律**：等待循环 2× 预期时长无新输出 → 杀掉换方案，不无限等；④大计算量 NPU 任务先跑 20 帧测实际单帧耗时再外推总时长，预期与实测差 3×+ 立即怀疑挂死（变长 batch + empty_cache 可使实际远慢于外推）。
- **判定要点**：进程 CPU% 高≠在推进（可能是 O(n²) 退化）；必须有"已处理数/总数"类输出才算活着。

## 99. 科研包（fairchem 等）生态断代兼容链：no-deps + 精确注册 + 数据链替换（EquiformerV2 CPT 实证）
- **症状**：`pip install fairchem-core` ResolutionImpossible（pin `torch~=2.4.0` 与 torch 2.10 冲突）；旧 ckpt 的 trainer 名在注册表不存在；`setup_imports` 连锁要求 torch_sparse/torch_scatter C++ 扩展；`ase_read_multi` 数据集 16k 帧必死。
- **根因**：科研包（vs HF 生态）特性——依赖 pin 死、版本断代快（v1/v2 模型不兼容）、代码/模型/数据三分离、数据格式自创且带 bug。
- **解法（全链实测）**：①`pip install --no-deps` + 按 import 链手动补依赖（wandb/tensorboard/submitit/lmdb...），双 pin 防 torch 升级；②**精确注册**（只 import 需要的 trainer/dataset/model 模块）替代 setup_imports，C++ 扩展用最小 shim；③断代名强制映射（`equiformerv2_forces`→`'ocp'`）；④数据链：**ase 读 xz 多帧是 O(n²)**（xz 不可 seek 逐帧反复解压，先 `xz -dc` 解压再读，100×加速）；ase_read_multi 双 bug（get_atoms 每次访问 read 整个文件 + index_file 模式 ids 覆盖）→ 注册**内存数据集**（继承官方 Dataset 基类，一次读入直接索引，~10 行）；⑤裸 python float 标签在 NPU 崩（aclnn 不支持 float64）→ patch `torch.tensor(x, dtype=torch.float32)`。
- **判定要点**：ResolutionImpossible 提及版本 pin → no-deps 是标准解；注册表 KeyError → 找新名或强制统一名；数据集越跑越慢/CPU 99% 无输出 → 检查是否每样本重复读全文件。

## 100. MLIP 能量 per-element 参考口径：误差 ∝ 原子数是指纹，最小二乘反解参考能表（EquiformerV2 CPT 实证）
- **症状**：base 模型能量误差 168~540 eV 且**随原子数单调增长**（err/natoms 随元素组成波动 2.9-6.3）；官方 calculator 同样错（排除自身代码）；CPU=NPU 数值一致（排除硬件）；力不受影响。
- **根因**：checkpoint 的能量输出是"去 per-element 参考"口径（OC20 All+MD 训练数据语义），extxyz 标签是 raw DFT 总能量，差 Σ N_el×ref_el（数百 eV 量级）。
- **解法（定位三步）**：①逐帧打印 pred/true，发现 err∝natoms 且 err/natoms 随元素波动 → per-element 偏移指纹；②**最小二乘反解**：`E_raw − E_pred = A·ref`（A=每帧元素计数矩阵，≥元素数个帧）——残差骤降（368→2 eV）即证实；③训练 target 减 Σref、评估预测加回，统一 raw 口径。更精 ref 表（≥500 帧或官方 fit_references 脚本）可把残差压到 0.2 eV 级。
- **通用**：跨口径（去参考 vs raw）能量差可达数百 eV，先查口径再谈模型精度；**力不受能量平移影响，是跨口径唯一可靠的先验对比指标**（MatterSim #93 同结论）；MLIP 力指标聚合口径必须写明（原子加权 vs 帧级可差 5×，EquiformerV2 实测 CPT 后两口径方向相反）。

## 101. CPT 前必扫权重 NaN：safetensors 比特损坏尺寸校验无法发现（Qwen3-1.7B + OLMoE CPT 实证）
- **症状**：训练第一步 loss=NaN；纯 fp32 前向也 NaN（与 autocast/NPU 无关）；`safetensors.torch.load_file` 加载不报错（文件结构完整，个别 tensor 内部有 NaN/Inf）。
- **根因**：大文件下载过程中镜像 CDN/网络抖动导致**比特级静默损坏**——文件尺寸完全正确（`stat -c%s` 与 API 声称一致），但个别 tensor 的部分元素被改写为 NaN 或 1e38 级异常值。Qwen3-1.7B 的 `lm_head.weight` 有 80/311M 个 NaN + max=2.5e38；OLMoE 两个分片共 1065 个 NaN（分散在 `mlp.experts.*` 的 down/gate/up_proj）。
- **铁律**：CPT 启动前（smoke 之前）**必须**对所有 `.safetensors` 做全量 NaN 扫描：
  ```python
  from safetensors.torch import load_file
  import torch, glob
  for f in sorted(glob.glob(f"{MODEL_DIR}/*.safetensors")):
      for k, v in load_file(f).items():
          n = int(torch.isnan(v).sum())
          if n: print(f"CORRUPT {f} {k}: {n} NaN")
  ```
  耗时：2B 模型 ~30s，6.9B ~3min（CPU 即可，不占 NPU）。
- **诊断顺序**：smoke 出 NaN → 先 CPU 前向（排除 NPU 算子问题）→ CPU 也 NaN → 扫权重 → 发现 NaN 即确认是权重问题（不是环境/autocast/attention impl）。
- **修复**：删损坏分片后从可靠源（ModelScope 或 hf-mirror 恢复期）重下；重下后再扫一次确认 0 NaN。
- **判定要点**：文件尺寸正确 ≠ 内容正确；`from_pretrained` 不报错 ≠ 权重干净（NaN 在 tensor 内部，safetensors header 完整）。

## 102. FSDP2 模板 getattr 急切求值：对无 transformer 属性的模型直接 AttributeError（OLMoE CPT 实证）
- **症状**：`cpt_fsdp.py` 在 `OlmoeForCausalLM` 上 `AttributeError: 'OlmoeForCausalLM' object has no attribute 'transformer'`，FSDP2 4 卡 smoke 直接崩溃。
- **根因**：模板原写 `getattr(model.model,'layers',model.transformer.h)`——Python 的 `getattr(obj, name, default)` 中 **default 参数是急切求值的**：即使 `model.model.layers` 存在，`model.transformer.h` 也会被先求值作为 default 值；对没有 `transformer` 属性的模型（OLMoE 用 `model.model.layers`，无 `model.transformer`），`model.transformer` 直接 AttributeError。
- **解法**：改用 `hasattr` 短路（模板已修复）：
  ```python
  inner = model.model if hasattr(model, 'model') else model.transformer
  layers = inner.layers if hasattr(inner, 'layers') else inner.h
  ```
- **通用**：`getattr(obj, name, default_expr)` 的 `default_expr` **总是会被求值**（不是惰性的）；当 default 是属性访问链且可能不存在时，务必用 `hasattr` 或 `try/except` 替代。
- **判定要点**：FSDP2 启动阶段 AttributeError 且属性名是 `transformer`/`h` → 检查 getattr default 是否急切求值。

## 103. 大词表 CE OOM：Qwen3(151936 vocab) × fp32 logits 显存爆炸（Qwen3-1.7B CPT 实证）
- **症状**：Qwen3-1.7B（vocab=151936, seq=2048, bs=8）单卡 64GB OOM——`cross_entropy_loss` 尝试分配 9.28GB，已占 56GB 后仅剩 4.5GB free。
- **根因**：CE loss 的 logits 张量 = `bs × seq × vocab × 4bytes(fp32)` = `8 × 2048 × 151936 × 4 ≈ 9.3GB`；加上 log_softmax 中间态 ×2 ≈ 28GB 仅 CE 部分；64GB 卡放不下权重(4GB fp32) + 优化器(16GB) + 激活 + CE 中间态。
- **解法（梯度累积回退阶梯）**：①bs 8→4 + GRAD_ACCUM=2（保持有效 batch=8）；②仍 OOM → bs 2 + GRAD_ACCUM=4；③仍 OOM → 降 SEQ_LEN 2048→1024；④终极：用 `LigerKernel` 或手写 chunked CE（分段算 log_softmax+gather，不实例化完整 logits）；⑤**优先降 bs + 开梯度检查点**，不要降 SEQ_LEN（短序列损害长程依赖学习）。
- **经验阈值**：`vocab > 100K` 的模型（Qwen 系 151936、LLaMA3 128256）在 64GB 单卡上 bs×seq > 8192 就要警惕 CE OOM；`vocab < 50K`（OLMoE 50304、SmolLM2 49152）几乎不会 CE OOM。
- **判定要点**：OOM 报错中 `cross_entropy_loss` / `Tried to allocate X GiB` 且 X 与 `bs×seq×vocab×4` 同量级 → CE OOM，降 bs+梯度累积。

## 104. eval_cpt.py 不支持独立验证集：只有 held-out split，无法用预先准备的验证文件（4模型 CPT 实证）
- **症状**：用户预先采样了 10 条验证集到 `val_sample.jsonl`，但 `eval_cpt.py` 模板只从 `DATA_FILE` 做 held-out split（`idx[n_tr:]`），不支持读独立的 `VAL_FILE`；强行把 `DATA_FILE` 指向验证文件会导致 held-out 逻辑错乱（total=10, n_tr=1, held=9 条全用）。
- **解法**：模板已加 `VAL_FILE` 环境变量（优先级 > held-out split）：
  ```bash
  export VAL_FILE=$WS_DIR/val_sample.jsonl  # 独立验证集（10条，训练未使用）
  # 或不设 VAL_FILE，自动从 DATA_FILE held-out split（原行为不变）
  ```
- **通用**：评估脚本应支持"独立验证集"和"held-out split"两种模式，独立验证集优先——它保证验证数据**绝对未被训练使用**（held-out split 依赖种子一致性，数据预处理改了种子就漏）。
- **判定要点**：用户提供了独立验证文件但评估结果异常 → 检查脚本是否支持 VAL_FILE。

## 105. prepare_data 全量 tokenize 浪费 + smoke 首步耗时不可外推（4模型 CPT 实证）
- **症状 A（数据浪费）**：Qwen2.5-Coder 的 codeparrot 3 万条样本全量 tokenize 耗时 10min+，但训练 200 步只需 1600 块（~3.3M tokens）；OLMoE 的 wikitext 11 万行更久。
- **解法 A**：`prepare_data.py` 已加 `CAP_TOKENS` 环境变量——tokenize 到指定上限即停：
  ```bash
  export CAP_TOKENS=15000000  # ~15M tokens 足够 200 步 × bs 8 × seq 2048 = 3.3M 块
  ```
  耗时从 10min 降到 2min。设 0 = 不限制（原行为不变）。
- **症状 B（首步虚高）**：Qwen3-1.7B smoke 首步 12s，稳态 1.04s/步——首步含 NpuFusedAdamW 优化器状态初始化（ fused kernel 编译 + buffer 分配），10×+ 虚高。
- **解法 B**：smoke 取**第 2 步**的 s/step 外推总时长；或 smoke ≥3 步取后 2 步均值。已在 SKILL.md 阶段 6 标注（`首 import ~90s 摊进前几步虚高，取稳态步`），此处补充"NpuFusedAdamW 首步初始化"这一具体根因。
- **判定要点**：smoke 第 1 步 s/step > 第 2 步 3×+ → 优化器初始化开销，取稳态步外推。

## 106. ASCEND_RT_VISIBLE_DEVICES 映射物理卡到逻辑 0：set_device(N) 致 Invalid device ID（5模型 CPT 实证）
- **症状**：设 `ASCEND_RT_VISIBLE_DEVICES=2` 后 `torch.npu.set_device(2)` → `RuntimeError: Invalid device ID, open device 2 failed, error code 107001`。
- **根因**：`ASCEND_RT_VISIBLE_DEVICES=N` 使 NPU 驱动**仅暴露 1 张物理卡**，该卡被重映射为**逻辑设备 0**；`set_device(N)` 找不到逻辑设备 N。
- **解法**：单卡脚本**始终 `torch.npu.set_device(0)`**（DDP 用 `set_device(local_rank)`，因为 DDP 设 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` 时逻辑 ID 与物理 ID 一致）。模板 `cpt_mlm.py.tmpl` / `cpt_seq2seq.py.tmpl` 已按此修复。
- **判定要点**：`ExchangeDevice` / `SetDevice` + `error code 107001` → 检查 set_device 参数是否等于 VISIBLE_DEVICES 值（应改为 0）。

## 107. DataCollatorForLanguageModeling 等长序列不返回 attention_mask（bge-m3 CPT 实证）
- **症状**：`KeyError: 'attention_mask'` — `collator(batch_ids)` 返回的 dict 只有 `input_ids` 和 `labels`，没有 `attention_mask`。
- **根因**：当批次内所有序列**等长**（如 prepare_data 打包的定长块），collator 不需要 padding，因此不生成 `attention_mask`。
- **解法**：用 `batch.get('attention_mask', torch.ones_like(input_ids))` 兜底（等长=全 1 mask）。模板已修复。
- **判定要点**：MLM 训练 KeyError attention_mask → 检查是否等长定长块输入。

## 108. BERT/XLMR 系 eos_token_id=None：prepare_data TypeError（distilbert/bert-NER CPT 实证）
- **症状**：`TypeError: 'NoneType' object cannot be interpreted as an integer` — `to_text_tokens` 末尾 `+[tok.eos_token_id]` 时 BERT 系 eos_token_id=None。
- **根因**：BERT/DistilBERT/XLM-RoBERTa 不使用 EOS token（用 `[SEP]` / `</s>` 代替），`eos_token_id` 属性为 None。
- **解法**：fallback 链 `eos_token_id → sep_token_id → pad_token_id`：
  ```python
  eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id if tok.sep_token_id is not None else tok.pad_token_id
  ```
  模板 `cpt_mlm.py.tmpl` 的 tokenizer 初始化已含同样 fallback（`tok.pad_token=tok.eos_token or tok.unk_token or tok.sep_token`）。
- **判定要点**：prepare_data TypeError NoneType → 检查 tokenizer.eos_token_id 是否 None（BERT 系必现）。

## 109. Encoder/Seq2Seq 模型不能用 AutoModelForCausalLM：范式判定必须区分（5模型 CPT 实证）
- **症状**：用 `cpt_train.py.tmpl`（AutoModelForCausalLM）加载 BERT/XLMR/NLLB → AttributeError 或 loss=NaN 或无 causal LM head。
- **根因**：BERT/XLMR 是 **Encoder-only**（双向 attention，无 causal mask），NLLB 是 **Encoder-Decoder**（seq2seq）；`AutoModelForCausalLM` 只支持 Decoder-only 模型（GPT/Qwen/Llama）。
- **解法（范式判定 → 模板选择）**：
  | config.model_type | 范式 | 加载类 | 模板 | 损失 |
  |---|---|---|---|---|
  | bert, xlm-roberta, distilbert, roberta | Encoder MLM | AutoModelForMaskedLM | cpt_mlm.py.tmpl | DataCollatorForLanguageModeling 15% mask CE |
  | m2m_100, t5, bart, marian | Seq2Seq | AutoModelForSeq2SeqLM | cpt_seq2seq.py.tmpl | 翻译 CE（labels pad→-100） |
  | qwen, llama, gemma, mistral | CausalLM | AutoModelForCausalLM | cpt_train.py.tmpl | next-token CE |
  - **数据准备**：MLM 用 `prepare_data.py.tmpl`（打包定长块，与 CausalLM 共用）；Seq2Seq 用 `prepare_data_seq2seq.py.tmpl`（保持 src-tgt pair，分别 tokenize）。
  - **评估**：MLM 用 `eval_mlm.py.tmpl`（MLM loss/PPL/masked acc）；Seq2Seq 用 `eval_seq2seq.py.tmpl`（翻译 CE/PPL）。
- **判定要点**：`AutoModelForCausalLM` 加载报错或 loss 异常 → 检查 `config.model_type` 是否为 encoder/seq2seq 架构。

## 110. ViT/MAE 模型 num_frames 不匹配：checkpoint 的 positional embedding shape 依赖 num_frames（Prithvi CPT 实证）
- **症状**：`RuntimeError: Error(s) in loading state_dict for PrithviMAE` — key 完全匹配(0 missing, 0 unexpected)，但 `pos_embed` shape 不一致（checkpoint `[784, 1024]` vs model `[196, 1024]`）。
- **根因**：Prithvi 的 `num_frames` 参数控制时间帧数，直接影响 positional embedding 的 patch 数（`num_frames × (img_size//patch_h) × (img_size//patch_w)` = `4×14×14=784` vs `1×14×14=196`）；checkpoint 用 `num_frames=4` 训练，若创建模型时设 `num_frames=1` 则 pos_embed shape 不匹配。
- **解法**：①读 config.json 取 `num_frames`（如 4），创建模型时用同样的值；②数据只有单帧时，沿时间维 repeat：`x.unsqueeze(1).repeat(1, num_frames, 1, 1)` 生成 `[C, T, H, W]`。
- **判定要点**：state_dict key 完全匹配但 load 失败 → 检查 pos_embed/positional_embedding shape → 确认 num_frames 一致。

## 111. GeoTIFF tar.gz 逐文件读取极慢：3+ 分钟仍未完成数据加载（Prithvi CPT 实证）
- **症状**：从 2.65GB tar.gz 中逐个 `extractfile` + rasterio 读 GeoTIFF，3+ 分钟仍在 "loading GeoTIFFs..."，NPU 空闲等待。
- **根因**：tar.gz 是流式压缩，访问任意文件都要从头解压到目标位置（O(n) per file）；70 个文件 × ~2.65GB 解压流 = 极慢。
- **解法**：**先批量预提取到磁盘**（`tarfile.extract` 一次性提取所有需要的 .tif 文件到本地目录，~1min 完成），再用 rasterio 从磁盘读（每个文件 <1s）：
  ```python
  import tarfile
  t = tarfile.open(tar_path, 'r:*')
  for name in t.getnames():
      if name.endswith('.tif') and '/._' not in name:
          t.extract(name, 'tif_data')  # 批量提取
  t.close()
  # 然后用 rasterio.open(disk_path) 读
  ```
- **判定要点**：数据加载时间 >> 训练时间 → 检查是否从 tar.gz 逐文件读取 → 预提取到磁盘。

## 112. Science 模型用自定义代码加载：prithvi_mae.py 非 AutoModel 可加载（Prithvi CPT 实证）
- **症状**：`AutoConfig.from_pretrained` 报 `TimmWrapperConfig requires timm` 或 config 字段全 None；`AutoModel.from_pretrained` 找不到对应类。
- **根因**：Science/科研模型常把自定义实现代码（如 `prithvi_mae.py`）放在模型目录里，config.json 是 timm 风格（`{"architecture":"prithvi_eo_v2_300", ...}`），不是标准 transformers `architectures` 字段。
- **解法**：`sys.path.insert(0, MODEL_DIR)` + 直接 import 自定义类 + 手动构造 + `load_state_dict`：
  ```python
  import sys; sys.path.insert(0, MODEL_DIR)
  from prithvi_mae import PrithviMAE
  model = PrithviMAE(img_size=224, patch_size=(1,16,16), num_frames=4, ...)
  ckpt = torch.load(os.path.join(MODEL_DIR, "Prithvi_EO_V2_300M.pt"), map_location="cpu", weights_only=False)
  if "model" in ckpt: ckpt = ckpt["model"]
  model.load_state_dict(ckpt, strict=False)
  ```
- **判定要点**：`AutoConfig` 报 timm/None → 检查模型目录是否有 `*.py` 实现文件 → sys.path + 直接 import。

## 113. 数据集嵌套 dict 字段：PubMedQA context 是 dict 不是 str（ClinicalBERT CPT 实证）
- **症状**：`TypeError: can only concatenate str (not "dict") to str` — 采样脚本 `r.get('context','')` 返回 dict 而非 str。
- **根因**：部分 HF 数据集的 parquet 列是嵌套 dict（PubMedQA 的 `context` = `{"contexts": ["..."], "labels": ["..."], "meshes": ["..."]}`），不是扁平 str。
- **解法**：采样脚本需检测字段类型，dict 则取内部 list 拼接：
  ```python
  ctx = r.get('context', {})
  ctx_list = ctx.get('contexts', []) if isinstance(ctx, dict) else [str(ctx)]
  text = r.get('question','') + ' ' + ' '.join(ctx_list) + ' ' + r.get('long_answer','')
  ```
- **判定要点**：采样 TypeError → 检查 parquet 列值类型（`type(r[key])`）→ dict 则取内部字段。

## 114. timm install 拉入 CUDA torch 破坏 torch_npu 环境（Prithvi CPT 实证）
- **症状**：`pip install timm` 成功后 `import torch_npu` 报错或 torch 版本变为 CUDA 版（2.14.0），NPU 不可用。
- **根因**：timm 的 setup.py pin `torch>=2.0`，pip 会拉入最新 CUDA torch + nvidia-cuda-* 包，覆盖已有的 torch_npu。
- **解法**：**用 `--no-deps` 安装**（timm 纯 Python，只依赖 torch/torchvision 已有）：
  ```bash
  pip install timm --no-deps  # 不拉 torch/CUDA 依赖
  ```
- **判定要点**：`import timm` 后 `torch.__version__` 变为 CUDA 版 → 用 `--no-deps` 重装；system python 被污染需 `pip uninstall torch torchvision` 清理。

## 115. VLM 模型不能用 AutoModelForCausalLM：需用特定类加载（Qwen2.5-VL CPT 实证）
- **症状**：`ValueError: Unrecognized configuration class Qwen2_5_VLConfig for AutoModelForCausalLM`。
- **根因**：VLM（如 Qwen2.5-VL）的 `model_type`（如 `qwen2_5_vl`）不在 `AutoModelForCausalLM` 的 CONFIG_MAPPING 中；VLM 有独立的模型类。
- **解法**：用 VLM 专用类加载，文本头 CPT 只喂文本（无图像），forward 与 CausalLM 相同（`input_ids + labels` → next-token CE）：
  ```python
  from transformers import Qwen2_5_VLForConditionalGeneration
  model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_DIR, torch_dtype=...)
  out = model(input_ids=batch, attention_mask=attn, labels=batch)  # 文本头 CE
  ```
- **判定要点**：`AutoModelForCausalLM` 报 `Unrecognized configuration class` → 检查 `config.model_type` 是否为 VLM 类型 → 用对应的 `*ForConditionalGeneration` 类。

## 116. 大模型(>3B) fp32+NpuFusedAdamW 单卡 OOM：改 bf16 权重 + plain AdamW（Qwen2.5-VL CPT 实证）
- **症状**：3.755B 模型 fp32(15GB)+NpuFusedAdamW 优化器(30GB)+梯度(15GB)=60GB，64GB 卡 OOM；即使 bs=1+seq=1024 也不行。
- **根因**：fp32 主权重 + NpuFusedAdamW 的 fp32 优化器状态 + fp32 梯度 = 3×params 显存，3.75B × 3 × 4 bytes = 45GB 仅权重+优化器+梯度，CE 激活另需 ~15GB。
- **解法**：①模型 `torch_dtype=torch.bfloat16`（权重 7.5GB + 梯度 7.5GB + 优化器 15GB = 30GB）；②优化器用 `torch.optim.AdamW`（NpuFusedAdamW **不支持 bf16**，报 `Fused optimizer's parameters must be either float32 or float16, but received torch.bfloat16`）：
  ```python
  model = ModelClass.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, ...)
  optim = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9,0.95), ...)  # 不是 NpuFusedAdamW
  ```
- **代价**：bf16 主权重精度低于 fp32（#4），短程 CPT（200步）可接受；长训练或精度敏感场景仍需 FSDP2 分片。
- **判定要点**：>3B 模型 fp32 单卡 OOM + NpuFusedAdamW 报 bf16 不支持 → 改 bf16 + plain AdamW。

## 117. diffusers --no-deps 后 pipeline 加载失败：直接加载组件（SDXL CPT 实证）
- **症状**：`StableDiffusionXLPipeline.from_pretrained()` 报 `ImportError: cannot import name 'get_cached_repo_tree' from 'huggingface_hub'`。
- **根因**：`pip install diffusers --no-deps`（#114 避免拉 CUDA torch）不安装 huggingface_hub 的新函数，pipeline 加载路径依赖这些函数。
- **解法**：跳过 pipeline，**直接加载组件**（UNet/VAE/text_encoder 独立 from_pretrained）：
  ```python
  from diffusers.models import UNet2DConditionModel, AutoencoderKL
  from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
  unet = UNet2DConditionModel.from_pretrained(f"{MODEL_DIR}/unet", variant="fp16")
  vae = AutoencoderKL.from_pretrained(f"{MODEL_DIR}/vae", variant="fp16")
  te1 = CLIPTextModel.from_pretrained(f"{MODEL_DIR}/text_encoder", variant="fp16")
  ```
- **判定要点**：pipeline from_pretrained 报 huggingface_hub import 错 → 用组件直接加载。

## 118. SDXL UNet forward 需要 added_cond_kwargs：text_embeds + time_ids（SDXL CPT 实证）
- **症状**：UNet forward `TypeError: argument of type 'NoneType' is not iterable`。
- **根因**：SDXL UNet 的 forward **强制要求** `added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}`（微条件），缺则 `text_embeds` 为 None → 检查 `if x in text_embeds` 崩溃。
- **解法**：
  ```python
  pooled = te2(ids2, output_hidden_states=True).text_embeds  # [B, 1280]
  time_ids = torch.tensor([[0,0,1024,1024,0,0]]).repeat(B,1)  # 原始尺寸+裁剪+目标尺寸
  pred = unet(noisy, ts, encoder_hidden_states=emb,
              added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids}).sample
  ```
- **判定要点**：SDXL UNet forward TypeError NoneType → 检查 added_cond_kwargs。

## 119. diffusers 版本不匹配：checkpoint 与库版本架构不同 → shape-based key remap（Wan2.1 CPT 实证）
- **症状**：`WanTransformer3DModel.from_pretrained()` 报 `patch_embedding.bias expected shape [5120], but got [1536]`；或 825 个 key 名称几乎全不同（0 匹配）。
- **根因**：checkpoint 用 diffusers 0.30.0 创建（`_diffusers_version: "0.30.0"`），库版本 0.40.0 改了默认参数（`num_attention_heads` 40→12 导致 dim 5120→1536）和 key 命名约定。
- **解法（shape-based key remap，通用）**：
  ```python
  from collections import defaultdict
  # 1. 构造模型（用 checkpoint config 的正确参数，不是库默认值）
  model = ModelClass(num_attention_heads=12, attention_head_dim=128, ...)  # dim=12*128=1536
  # 2. 按 tensor shape 自动匹配 key
  model_sd = model.state_dict()
  m_by_s = defaultdict(list); c_by_s = defaultdict(list)
  for k,v in model_sd.items(): m_by_s[tuple(v.shape)].append(k)
  for k,v in ckpt_sd.items(): c_by_s[tuple(v.shape)].append(k)
  remapped = {}
  for shape, mkeys in m_by_s.items():
      ckeys = c_by_s.get(shape, [])
      if len(mkeys)==1 and len(ckeys)==1: remapped[mkeys[0]]=ckpt_sd[ckeys[0]]
      elif len(mkeys)==len(ckeys) and len(mkeys)>0:
          for mk,ck in zip(sorted(mkeys),sorted(ckeys)): remapped[mk]=ckpt_sd[ck]
  model.load_state_dict(remapped, strict=False)  # 825/825 mapped, 0 missing
  ```
- **通用**：此方法适用于**任何**版本不匹配的 checkpoint 加载（DiT/VAE/任意模型），只要架构相同（参数数和 shape 一致），key 名称不同可自动映射。
- **判定要点**：from_pretrained 报 shape mismatch 或 key 不匹配 → 检查 `_diffusers_version` → 用 shape-based remap。

## 120. 大型 text encoder 跳过：T5 11.4GB 太大 → zero embeddings 兜底（Wan2.1 CPT 实证）
- **症状**：Wan2.1 的 T5 (UMT5-XXL) bf16 权重 11.4GB，单卡放不下 DiT(1.4B)+T5(11.4GB)+VAE(0.5GB)+优化器。
- **根因**：视频生成模型的 text encoder 常为超大型 T5/CLIP，CPT 只需训 DiT/UNet，text encoder 冻结但仍需加载用于编码。
- **解法**：跳过 text encoder，用 **zero embeddings** 作为 cross-attention 输入：
  ```python
  text_emb = torch.zeros(B, text_len, text_dim, device=device, dtype=torch.bfloat16)
  out = dit(latents, timesteps, encoder_hidden_states=text_emb)
  ```
- **代价**：模型不学习文本条件 → 生成质量受限；但 CPT 的核心目标（噪声预测/去噪能力）仍有效。
- **判定要点**：text encoder 显存 > 模型+优化器 → 用 zero embeddings 跳过。

## 121. NPU embedding 不支持 float 索引：所有 index tensor 必须 torch.long（layoutlmv3/dinov2 CPT 实证）
- **症状**：`RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor` 或 `aclnnEmbedding failed, error code 161002, Tensor indices not implemented for DT_FLOAT`。
- **根因**：NPU 的 embedding kernel（`aclnnEmbedding`）**不支持 float 索引**，只支持 INT32/INT64；CPU embedding 支持 float→int 自动转换，但 NPU 不会。
- **影响范围**：所有含 embedding 层的模型（word_embedding、position_embedding、token_type_embedding、coordinate_embedding）。
- **解法**：确保**所有** index tensor 显式为 `torch.long`：
  ```python
  input_ids = input_ids.long().to(device)        # 不是 .float()
  bbox = bbox.long()                            # coordinate embedding 需要 int 坐标
  position_ids = torch.arange(L, dtype=torch.long, device=device)  # 显式 long
  token_type_ids = torch.zeros(B, L, dtype=torch.long, device=device)
  ```
- **通用**：任何 NPU 上的 embedding 查找（input_ids、bbox、position_ids、token_type_ids）都必须是 long/int 类型。模型内部自动创建的 position_ids 可能是 float → 需显式传入 long 版本。
- **判定要点**：embedding/embed 报错 + "got FloatTensor" 或 "DT_FLOAT" → 检查所有 index tensor dtype。

## 122. LayoutLMv3 tokenizer __call__ 要求 bbox：用 backend_tokenizer 绕过（layoutlmv3 CPT 实证）
- **症状**：`ValueError: You must provide corresponding bounding boxes` — LayoutLMv3Tokenizer 的 `__call__()` 方法强制检查 bbox 参数。
- **根因**：LayoutLM 系列 tokenizer 设计为多模态（文本+bbox），`__call__()` 内部校验 bbox 非空；纯文本 MLM CPT 无 bbox 数据时无法直接用。
- **解法**：用 `backend_tokenizer.encode_batch()` 绕过 `__call__` 的 bbox 检查：
  ```python
  tok = AutoTokenizer.from_pretrained(MODEL_DIR)  # 加载正常
  # 不用 tok(texts, ...) — 会报 bbox 错误
  enc = tok.backend_tokenizer.encode_batch(texts)  # 绕过 bbox 检查
  input_ids = [e.ids for e in enc]
  # 手动 pad
  ```
- **通用**：任何 LayoutLM 系列模型（LayoutLMv1/v2/v3）在纯文本 CPT 场景都适用。
- **判定要点**：LayoutLM tokenizer `ValueError: bounding boxes` → 用 `backend_tokenizer.encode_batch()`。

## 123. TimesFM 输出是对象不是 tensor：用 full_predictions 取中位数分位数（timesfm CPT 实证）
- **症状**：`AttributeError: 'TimesFmOutputForPrediction' object has no attribute 'dim'` — 模型输出不是 tensor，而是自定义对象。
- **根因**：TimesFmModelForPrediction 返回 `TimesFmOutputForPrediction` 对象，不是 tensor；直接做 `pred[:,-32:]` 会报错。
- **解法**：访问 `full_predictions` 属性（shape `[B, horizon, num_quantiles]`），取中位数分位数：
  ```python
  out = model(past_values=ctx_tensor)  # 输入用 past_values，不是 input_ids
  pred = out.full_predictions  # [B, 128, 10] (horizon=128, 10 quantiles)
  pred = pred[:, :32, 5]      # 取前32步, 中位数分位数 → [B, 32]
  loss = F.mse_loss(pred, target)
  ```
- **通用**：任何返回自定义对象（非 tensor）的模型，先检查 `type(out)` 和 `dir(out)`，找到正确的 tensor 属性。
- **判定要点**：模型输出 `hasattr(out, 'shape')` 为 False → 检查 `type(out)` → 找 tensor 属性。

## 124. 音频模型 CPT 数据预处理：采样率不匹配 + dtype 转换（AST/Whisper CPT 实证）
- **症状**：`ASTFeatureExtractor` 报错或静默失败（0 samples processed）；数据加载后 samples 列表为空。
- **根因**：①音频数据集的采样率可能与模型期望不同（ESC-50 是 44100Hz，AST 期望 16000Hz）；②WAV 读取的 dtype 可能是 float64（processor 不支持，需 float32）；③processor 给 warning 但训练脚本的 `except: continue` 吞了实际错误。
- **解法**：
  ```python
  import torchaudio.functional as TF
  wav, sr = sf.read(io.BytesIO(data))  # sr 可能是 44100
  wav = wav[:, 0] if wav.ndim > 1 else wav  # 立体声转单声道
  wav = wav.astype(np.float32)  # float64 → float32
  if sr != target_sr:
      wav = TF.resample(torch.from_numpy(wav).float(), sr, target_sr).numpy()
      sr = target_sr
  feat = processor(wav, sampling_rate=sr, return_tensors='pt')
  ```
- **调试技巧**：把 `except: continue` 改成 `except Exception as e: print(f"ERR: {e}"); continue` 看到实际错误。
- **通用**：任何音频模型 CPT 都需检查 `sr` 和 `dtype`；`torchaudio.functional.resample` 是 NPU 兼容的重采样方案。
- **判定要点**：音频 CPT 0 samples → 检查 sr 和 dtype → 用 resample + float32 转换。

## 125. SpeechT5 NPU 兼容性：decoder addmm INT64 + encoder-only 训练绕过（SpeechT5 CPT 实证）
- **症状**：`RuntimeError: addmm: NPU function error, Tensor mat1 not implemented for DT_INT64, should be in [DT_FLOAT,DT_FLOAT16,DT_BFLOAT16]` — decoder 的线性层接收 INT64 输入。
- **根因**：SpeechT5 的 decoder 内部有位置编码（`encode_positions.pe`）产生 INT64 tensor，直接传入后续线性层（addmm），NPU 不支持 INT64 matmul。
- **解法：encoder-only MLM 绕过**：
  1. 提取 encoder：`encoder = model.speecht5.encoder`（不是 `model.encoder` 或 `model.text_encoder`）
  2. forward 用 `input_values`（不是 `input_ids`）：`encoder(input_values=masked_ids, attention_mask=attn)`
  3. 加 MLM head：`mlm_head = nn.Linear(hidden_size, vocab_size)`
  4. 跳过 decoder（不调用 `model.forward()`），只训 encoder + MLM head
- **SpeechT5 processor 限制**：`SpeechT5Processor.__call__()` 不支持同时传 `text` 和 `audio`（报 "Cannot process both"）；用 `audio_target` 或分开调用 tokenizer/feature_extractor。
- **通用**：任何 seq2seq 模型如果 decoder 在 NPU 上有 dtype 兼容问题，可提取 encoder 单独训练（encoder-only CPT，类似 BERT MLM）。
- **判定要点**：SpeechT5/seq2seq decoder addmm INT64 → 提取 encoder → encoder-only MLM。

## 126. FSDP2：优化器在 fully_shard 之前构建 → step 静默无效（无报错、loss 平坦、ckpt=base）
- **症状**：训练全程 loss 几乎不动且各次运行 loss 逐 step 完全一致（仅随 lr 缩放系数变化）；backward 正常、梯度存在（DTensor 非 None）、`optim.step()` 无任何报错；训完 `full_tensor()` 聚合保存的 ckpt 与 base 权重 diff=0。
- **根因**：`fully_shard` 会**替换模块的 Parameter 对象**（并非原地把 .data 换成 DTensor）。在此之前用 `model.named_parameters()`/`parameters()` 收集的参数（含参数组 dict）全部是死引用；优化器每步更新的是被换掉的旧 tensor，模型里的新 DTensor 从未被更新。CPU/gloo 上同样复现 → 与 NPU 无关，是 FSDP2 通用语义。
- **危险点**：无任何报错/警告，loss 也不会 NaN，只有"ckpt==base"或"不同 lr 下 loss 完全一致"能暴露；且 pre-shard 全量 abs sum 与 post-shard 分片 abs sum 数值不同（差 N 倍），极易把"数值变了"误判为"权重更新了"（验证权重更新必须用同一对象前后对比，或直接 diff ckpt vs base）。
- **解法**：**优化器（以及任何参数列表/参数组）必须在所有 `fully_shard` 调用之后构建**：
  ```python
  for layer in layers: fully_shard(layer, mp_policy=mp, reshard_after_forward=True)
  fully_shard(model, mp_policy=mp, reshard_after_forward=True)
  optim = torch.optim.AdamW(model.parameters(), ...)   # 之后!
  ```
- **验收动作**：正式训练前先用大 lr（如 1e-3）跑 2-3 步 smoke，确认 loss 明显变化（或 ckpt diff≠0），再换正式 lr；小 lr 短 smoke 无法区分"没更新"和"更新慢"。
- （实测：torch 2.10.0 / transformers 5.14.1，Qwen3_5ForConditionalGeneration 图片 CPT 4×Ascend910）

## 127. FSDP2 + hccl：`dist.all_gather_object` 保存阶段死锁（两次实证）
- **症状**：训练 100 步正常完成，进入 ckpt 保存阶段后整体卡死——部分 rank 已打印 mem 统计并存活、其余 rank 消失（4 进程只剩 2-3 个，存活者 CPU 空转或 100%+ 自旋），无任何报错/Traceback/OOM；`HCCL_CONNECT_TIMEOUT=7200` 使僵局持续数小时。
- **根因**：`dist.all_gather_object`（对象集合通信）在该 torch 2.10.0+cpu / torch_npu 2.10.0.post2 / hccl 组合上不可靠；且此时某 rank 若先退出（或进入异常状态），其余 rank 在 collective 中无限等待。张量集合通信（all_gather/broadcast on plain tensors）与 `full_tensor()` 均正常，仅 object 版本出事。
- **解法**：保存/收尾阶段**不要用 object 集合通信**。各 rank 独立 `json.dump` 自己的统计到文件（`mem_rank{r}.json`），rank0 需要汇总时直接读文件；同步只靠 `dist.barrier()` + 张量版 `full_tensor()`（该路径多次验证可靠）。
- **识别**：训练日志最后几行是各 rank 的统计打印但无 "[done]"；进程数 < nproc 且无 CPU 活动的 rank 消失。
- （实测：NuExtract3 4.54B 图片 CPT 4×Ascend910，两次卡死 → 改独立落盘后成功）

## 128. 数据字段是 list（flickr 类一图多 caption）→ tokenize 全空 → 打包 while 死循环
- **症状**：prepare 阶段 99% CPU 十几分钟无输出；py-spy dump 显示卡在 `while len(blocks)<need: blocks.extend(base)`（base 为空列表）。
- **根因**：HF 数据集 caption/text 字段可能是 **list**（flickr30k 每图 5 条 caption）。`isinstance(rec['text'], str)` 检查不过 → 走"最长字符串字段" fallback 也无候选 → 该条 tokenize 为 None；全部为 None 时 `blocks=[]`，补块 while 循环空转死循环。
- **解法**：① 抽取层做 `isinstance(cap, list): cap=" ".join(map(str, cap))`；② prepare 打包前加空保护 `if not blocks and need>0: raise SystemExit("0 blocks — 检查字段类型")`；③ 卡死定位用 py-spy：`pip install py-spy && py-spy dump --pid <pid>` 直接看死循环行号。
- （实测：flickr30k→Qwen3-VL 文本头 CPT，2026-09）

## 129. Qwen3-ASR 类新音频模型四坑：原生 repo 不兼容 / 特征 100 倍数 / input_features_mask / prompt 掩码
- **坑①（repo 格式）**：Qwen 原生 release repo 与 transformers 权重键不兼容（audio projector 键错位 → `inputs_embeds[mask].numel() != audio_features.numel()`，错误信息误报 "tokens: N, features: N" 数量相等）。**必须用官方 `-hf` 后缀 repo**（如 `Qwen/Qwen3-ASR-1.7B-hf`）。
- **坑②（特征对齐）**：Encoder 要求 `padded_feature_length` 为 `n_window*2`（=100）的倍数。**最稳解法：波形级补零到整秒**（`np.pad(arr, (0, -len(arr) % 16000))`，16000 采样=100 帧），处理器自动产出合法特征且 audio token 对应关系不变；事后 pad 特征会破坏 token↔feature 数量对应。
- **坑③（mask 必传）**：forward 必须传 `input_features_mask`（处理器原生输出该键），缺失报 `'NoneType' object has no attribute 'sum'`。
- **坑④（label 掩码）**：掩 prompt 用 **prompt-only 模板**（`apply_chat_template(..., add_generation_prompt=True)`）tokenize 后的长度；直接 `labels[:, :attn.sum()] = -100` 会把全序列掩掉 → loss=nan 且全部 step 被 skip。
- （实测：librispeech CPT，transformers 5.16.1，第 7 次修复才全通）

## 130. SD3.5 双坑：ModelScope 非递归下载只剩单文件 + context 仅 T5 维 4096
- **坑①（下载）**：ModelScope tree API `Root=` **不递归子目录**——SD3.5 官方 repo 抓完只有 `sd3.5_medium.safetensors` 单文件（ComfyUI 格式）+ 根元数据，transformer/vae/text_encoder/tokenizer 子目录全缺。diffusers 组件需逐子目录递归补齐；本地路径加载报 `HFValidationError: Repo id must be in the form...` 时先怀疑目录结构不完整。
- **坑②（context 维度）**：SD3.5-M `joint_attention_dim=4096`——`encoder_hidden_states` 是**单张量 [B,77,4096]（仅 T5 维）**，不是 CLIP+T5 的 6144 拼接；喂 6144 报 `k-axis of the two inputs are different`。pooled_projections 才是 cat(clip_L 768, clip_G 1280)=2048。
- （实测：diffusiondb 流匹配 CPT；同坑复用于任何"单文件+目录"双格式发布的模型）

## 131. DepthPro：NpuFusedAdamW.step 崩（aclnnInplaceAdd 广播错）+ 输入必须 processor 1536
- **坑①（优化器）**：`NpuFusedAdamW.step()` 在 DepthPro 上报 `EZ1001: 647141441 and 646551617 cannot broadcast`（aclnnInplaceAdd）。前向/反向均正常，仅融合优化器 step 崩——**换 plain `torch.optim.AdamW`** 即通。
- **坑②（输入）**：DepthPro 必须走 `DepthProImageProcessor`（内部 resize 1536×1536 + fov 处理）；手工 resize 的 pixel_values 直喂会触发内部多尺度 patch 拼接广播错。GT depth 同步 resize 到 1536。
- （实测：nyu-depth-v2 CPT；同类多尺度 patch 融合架构（fov/bbox fusion）都可能踩①）

## 132. NPU cross_entropy 不做标签越界检查 → 假 loss 0.0（标签范围≠头维度）
- **症状**：训练 loss 恒为 0.0/-0.0 或异常小；评估 loss 同样 0.0；acc 却为 0——loss 与 acc 互相矛盾。
- **根因**：标签值超出 logits 类数（如 200 类标签喂 10 类头），NPU 的 CE kernel **不报越界错**（CPU 会报 `Target N is out of bounds`），直接输出垃圾值 0。实测 dinov3：imagenette 目录实为 tiny-imagenet **200 类**，10 类头全称假 loss。
- **解法/验收**：**loss 出现精确 0.0 时第一反应查 `max(label) < logits.shape[-1]`**；数据集名与实际类数不强绑定（imagenette≈10、tiny-imagenet=200，镜像目录可能混用），先 `len(set(labels))` 核对。

## 133. 回归/分类头模型走 MLM CPT：base 对照无意义（MLM 头随机初始化）
- **场景**：原生为回归（ChemBERTa-MTR）、检测、分类输出的模型做 MLM 范式 CPT——checkpoint 无 MLM 头，`AutoModelForMaskedLM` 随机初始化 `cls.predictions.*`。
- **后果**：base 评估 loss 是随机头输出（~14.5，比均匀分布还差），base vs cpt 对比无意义；新头 + 少样本（200 步×bs）训练极易过拟合（train 3.6 / val 17.5）。
- **口径**：此类模型**不做 base MLM 对照**，如实记录"头随机初始化、口径不适用"，以训练收敛曲线 + 域内下游指标佐证；或改训其原生头任务。

## 134. 原生格式 TTS 模型（CosyVoice3）：llm.pt 即 Qwen 骨架，键前缀 remap 文本 CPT
- **结构**：CosyVoice3 发布为原生格式（llm.pt/flow.pt/hift.pt/yaml），无 transformers 类。`llm.pt` 的 LLM 部分 = **Qwen2-0.5B 骨架**：键 `llm.model.model.*` → Qwen2ForCausalLM 的 `model.*`（`llm.model.lm_head.weight`→`lm_head.weight`）；speech_embedding/llm_decoder 弃用。
- **词表**：以 **embedding weight shape 为准**（实测 128011），tokenizer vocab_size 与之不符时改 `cfg.vocab_size=emb.shape[0]`。
- **范式**：remap 后按普通文本 LM CE 训（ljspeech 转写文本），flow/hift 不动。

## 135. 旧命名 config 的 checkpoint（GOT-OCR：model_type "GOT"）→ AutoModel 不认
- **症状**：`AutoModelForCausalLM.from_pretrained` 报 `Model type should be one of ... GotOcr2Config ...`——列举里明明有该家族的新注册名。
- **根因**：下载的旧 checkpoint config.json 用旧命名（`model_type: "GOT"`, `architectures: ["GOTQwenForCausalLM"]`），transformers 新版注册名是 `got_ocr2`/`GotOcr2ForConditionalGeneration`。
- **解法**：patch config.json 的 `model_type`/`architectures` 为新注册名（元数据修正，权重不动）+ 代码显式 `from transformers import GotOcr2ForConditionalGeneration`。GOT 还需 `pip install verovio`。

## 136. chronos-2 类时序基础模型：chronos-forecasting 包 + 训练 API
- **加载**：`from chronos import Chronos2Model`（非 transformers AutoModel；config 注册为 t5 但类在独立包）。用 `m.base_model` 做训练模块。
- **forward**：`m(context=[B,T], context_mask=bool, group_ids=long, num_output_patches=H//16, future_target=[B,H], future_target_mask=bool)` → 返回 `.loss`（quantile/CRPS）+ `.quantile_preds [B,21,H]`；**H 必须是 16 的倍数**（patch=16）。
- **数据**：每条记录一条完整序列，训练时随机窗口切 context/future；评估固定窗口 + 中位数分位数 MSE。

## 137. FSDP2 (torch 2.10)：fully_shard 无 device_id → init_device_mesh；大模型加载偏斜撞 HCCL 120s
- **坑①（API 版本差异）**：torch 2.10 的 `fully_shard` 签名**没有 device_id 参数**（更新版本才有），传了报 `unexpected keyword argument`。正确做法：`mesh = init_device_mesh("npu", (world,))` 后 `fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)`——mesh 同时承担分片落卡。
- **坑②（连接超时）**：160GB 级模型 per-rank `from_pretrained` 加载耗时不一，最快 rank 发起集合通信时最慢 rank 还在加载 → `Get_Socket_Timeout`/`hcclCommInitRootInfoConfig error 1`。**必设 `HCCL_CONNECT_TIMEOUT=1800`（默认仅 120s）+ `HCCL_EXEC_TIMEOUT=3600`**，并在加载完、fully_shard 前加 `dist.barrier()` 对齐。
- （实测：80B MoE 8×910，9 次失败定位；36B 不设也可通是侥幸——加载快偏斜小）

## 138. Adafactor 与 FSDP2 DTensor 不兼容（in-place pow_）→ 超大模型用"冻结下半层 + AdamW"
- **症状**：Adafactor.step() 报 `aten.pow_.Scalar: in-place operations that require placement changes are not supported... (_NormPartial → Replicate)`——其内部 `torch.norm(grad).square_().div_()` 对 DTensor 梯度做 in-place。
- **背景**：Adafactor 本是为省显存（80B 全训 AdamW 状态 ~80GB/卡装不下）而选，但与 FSDP2 互斥。
- **解法**：**冻结前 N 层缩小可训练参数**（80B 冻下 36 层→20.4B 可训练，AdamW 全套 ~35GB/卡 ✓），`optim = AdamW([p for p in model.parameters() if p.requires_grad], ...)`。部分层 CPT 是显存受限下的正当策略；裁剪对 DTensor 的 in-place 同样会崩（wrap try/except 兜底）。

## 139. FP8 块状 checkpoint 反量化：scale 键名是"替换"不是"拼接"；残留 quantization_config 会炸加载
- **键名**：`X.weight` 的 scale 键是 **`X.weight_scale_inv`**（把 `.weight` 替换为 `.weight_scale_inv`），**不是** `X.weight` + `.weight_scale_inv` 拼接——拼错则全部 WARN "no scale" 且权重以原始 fp8 数值直接落盘（尺寸对、内容全错，加载不报错）。
- **反量化**：Qwen FP8 为 128×128 块状：`w_bf16 = w.to(bf16) * scale.repeat_interleave(128,0).repeat_interleave(128,1)[:N,:K]`。
- **残留配置**：反量化产物 config.json 必须删 `quantization_config`，否则 transformers 走 fp8 quantizer 路径直接崩（`update_tp_plan` NoneType）。
- **验收**：反量化后抽 1-2 个 tensor 人工乘 scale 对拍，再全量加载。

## 140. FSDP2 保存阶段死锁的保险姿势 + kill -9 后 NPU 显存残留
- **坑①（保存死锁）**：训完逐 tensor `full_tensor()` 聚合全量 ckpt 可能挂死（#127 变体，36B 实测 30min+ 无产出；同脚本另一次却成功——间歇性）。**保险顺序：训练完立即写 train_summary（从 step_loss 日志即可）→ 做 in-process held-out 评估（FSDP 前向直接跑 val）→ 最后才尝试聚合保存**——保存挂死也不丢指标。
- **坑②（显存残留）**：kill -9 大模型多进程后 NPU 显存不立即回收（npu-smi 仍显示 60GB+），立即重启新任务报 `TsdOpen failed`。**等 1-2 分钟至 `npu-smi` 归零再启**；清理用脚本文件匹配进程（防 pkill 自匹配误杀自身 shell）。
- （实测：36B 两次保存一成一挂；kill -9 后 90s 内重启必 TsdOpen failed）

## 141. 梯度累积 × zero_grad 位置：zero_grad 放在 per-micro-batch 循环内 → GRAD_ACCUM>1 静默丢梯度（Qwen2.5-Coder-7B CPT 开发自查实证）
- **症状**：GRAD_ACCUM>1 训练不报错、loss 正常下降、无 NaN——极难察觉。实际每步只用了**最后一个 micro-batch** 的 `(loss/N).backward()` 梯度，等效 batch 从 `bs×world×N` 缩水成 `bs×world`，且梯度被系统性缩为 1/N（Adam 对尺度不敏感，更新方向只来自 1/N 数据 → 噪声更大）。
- **根因**：`optim.zero_grad()` 写在训练循环体内、每次 forward/backward 前执行；而 `optim.step()` 用 `(step+1)%GRAD_ACCUM==0` 门控。两者节奏不一致 → 累积窗口内第 2..N 个 micro-batch 的 backward 前，前一 micro-batch 已累积的梯度被清零。
- **判定要点**：审查训练循环——**zero_grad 的调用次数必须 = optimizer.step() 的次数**（即每累积窗口一次），不是 micro-batch 次数。`zero_grad` 与 `step()` 节奏不一致即此坑。
- **解法**（窗口重构，cpt_train.py.tmpl/cpt_fsdp.py.tmpl 已修）：
  ```python
  _micro=0
  for step in range(start_step,NUM_STEPS):
      optim.zero_grad(set_to_none=False)      # 窗口开头清零，一次
      for _ga in range(GRAD_ACCUM):           # 窗口内循环 micro-batch
          batch=...; loss=model(...).loss
          (loss/GRAD_ACCUM).backward()
      clip_grad_norm_(...); optim.step()      # 窗口尾 step，无门控
  ```
- **注意**：重构后 `step` 语义从"micro-batch 序号"变为"优化器步序号"，每步消费 GRAD_ACCUM 个 batch（`_micro % nb` 回绕复采样）；旧 RESUME ckpt 的 step 跨语义不兼容。
- （实测：Qwen2.5-Coder-7B CPT 8×Ascend910，2026-09-10；开发期自查发现，两模板同病）

## 142. transformers ≥5.0 `from_pretrained` 用 `dtype=`，`torch_dtype=` 已 deprecation（版本敏感）
- **症状**：`from_pretrained(..., torch_dtype=torch.float32)` 在 5.x 功能上仍通（BC shim：`modeling_utils.py` pop torch_dtype 并 `warning_once("`torch_dtype` is deprecated! Use `dtype` instead!")`），但每次加载刷 deprecation 告警；新写法是 `dtype=`。
- **解法**：统一 `from_pretrained(..., dtype=torch.float32)`。本机 transformers 5.14.1 实测 `dtype=` 通过（gemma-4-31B / Qwen2.5-Coder-7B 两轮 CPT）。8 个模板的 from_pretrained 已批量迁移（2026-09-10）。
- **注意**：`Model.from_config(cfg, torch_dtype=...)` 是另一条路径（diffusion 模板 #54 fallback 用），5.14.1 未验证，保持原样勿盲改。
- **归档条件**：环境不再出现 transformers <5 时本条可归档。

## 143. transformers 5.x `AutoTokenizer` 对 Llama/SP 模型把空格编成 `<unk>`（版本敏感, 2026-09-10）
- **症状**：CPT 起始 loss 异常高（Llama-2-7B 在 wikitext 上 NLL 9.4 而非 ~1.8）；pack 后语料 33% token 是 id 0；`decode` 出现大量 `<unk>`。单句短文本可能正常，多句/文章级文本大面积 unk——极具迷惑性，权重加载无任何告警（291 keys 全匹配）。
- **实证**：tulu-2-dpo-7b（tokenizer_class=LlamaTokenizer, tokenizer.model sha256=9e556afd…为官方原版）在 transformers 5.1.0 + tokenizers 0.22.2 下：`AutoTokenizer`（fast/slow/legacy=False 三路一致）把 " Robert" 编为 `<unk>`+`Ro`+`bert`；sentencepiece `sp.encode` 与显式 `LlamaTokenizerFast.from_pretrained` 输出逐 id 一致且正确（▁Robert=4755）。base NLL 修复前 9.35 → 修复后 1.64（PPL 5.2，锚定文献）。
- **解法**：Llama/SP 系（Llama/Qwen-base-SP/Tulu 等 tokenizer_class=LlamaTokenizer）一律显式 `from transformers import LlamaTokenizerFast; tok=LlamaTokenizerFast.from_pretrained(MD)`，不用 AutoTokenizer。已修 prepare_data/eval_cpt（本工作区）。
- **回归检查**：训练/打包后 `assert (ids==unk_id).float().mean() < 1e-3`，或先 `sp.encode` 与 tok 输出对拍 1 条样本；CPT 起始 loss 与 base 探针 NLL 差 >2 即红旗。
- **归档条件**：transformers 升级后 AutoTokenizer 恢复正确可归档（对拍脚本见 training-ws/tulu-2-dpo-7b-cpt/）。

## 144. H2D 时 ND→NZ 内部格式转换假 OOM（torch_npu 默认 allow_internal_format=True）
- **症状**：`model.to("npu")` 加载 fp32 大模型，在 torch allocated 仅 ~6.3GB 时报 `NPU out of memory ... 15MiB free`；但 npu-smi 显示该卡仅 ~6GB used、`torch.npu.mem_get_info()` 显示 free ~60GB。预检时逐块 `torch.empty` 分配 30GB 完全正常——"分配没问题、一拷贝就炸"。
- **根因**：torch_npu 默认 `allow_internal_format=True`，`Module.to` 劫持后在 H2D 时把 4D/5D 权重转 NZ 分形内部格式；fp32 大权重下转换峰值约为目标张量的 ~10×，driver 层申请失败报 OOM（2026-09-11 EVO2 7B 实测：设 False 后 24.47GiB fp32 一次 H2D 成功）。
- **解法**：`import torch_npu` 之后立即 `torch.npu.config.allow_internal_format = False`（训练/评估脚本统一放加载器入口）。ND 格式 matmul 在 CANN 9.0 已足够优化，代价可忽略。
- **回归检查**：大模型上卡前打 `mem_get_info` 基线；凡 OOM 消息里 `already allocated ≪ 卡容量且 npu-smi used 也小`，先疑假 OOM 再疑真不足。

## 145. FSDP2 + CPU 构建的正确序列：CPU 上 fully_shard、之后禁止显式 model.to(dev)
- **症状**：CPU 上 build+load → `fully_shard(...)` → `model.to(dev)` 后训练，unshard 阶段 `aclnnMatmul`/`aclnnLinalgVectorNorm` 报 207001（driver out of memory），torch allocated 仅 ~5.5GB；与 seq_len/优化器/加载方式无关（多轮 smoke 数字完全复现）。
- **根因**：对 DTensor 参数做显式 `.to()` 会破坏 FSDPParamGroup 内部状态（其期望在 pre_forward 里自行 `_move_states_to_device` 流式搬运 local shard）；显式搬运会绕过该机制。
- **解法**：`build on CPU(fp32) → for blk in blocks: fully_shard(blk, mesh, mp_policy) → fully_shard(model)`，**到此为止**，直接进训练循环；每 rank 只有 ~3.5GB shard 会经 FSDP2 上卡。优化器用 plain `torch.optim.AdamW`（NpuFusedAdamW 无 DTensor fake-impl，与 FSDP2 不兼容，见 #18）。
- **回归检查**：FSDP2 训练首步 fwd/bwd/step 三点打 `memory_allocated`；shard 字节数应为 full/8 量级。

## 146. FSDP2 拒绝非连续参数：permute 后直接赋 weight.data
- **症状**：`NotImplementedError: FSDP does not support non-contiguous parameters yet: param.shape=torch.Size([12288, 4096]) param.stride()=(1, 12288)`，发生在 fully_shard 初始化。
- **根因**：checkpoint 后处理里 `W = W.permute(1,0)`（如 vortex 的 Wqkv column-split 重排）后直接 `param.data = W`，参数以转置 stride 存储。
- **解法**：转置赋值处一律 `.contiguous().to(device)`；加载完成后可断言 `all(p.is_contiguous() for p in model.parameters())`。
- **波及面**：任何"加载后做键重排/重映射"的自定义 checkpoint（多模态 remap、旧命名 remap）都可能踩。

## 147. transformers Adafactor：beta1≠None 会建全量 exp_avg，"factorized 省显存"名存实亡
- **症状**：单卡 bf16 7B（权重+梯度 24GB）配 `Adafactor(beta1=0.9)`，第 1 步正常、第 2 步起 allocated 冲到 ~57GB OOM；探针显示 optimizer states ~12GB（全量）而非预期 ~0.2GB。
- **根因**：`_get_options()` 的 `use_first_moment = beta1 is not None`；beta1=0.9 时对每个参数建 `zeros_like(grad)` 全量一阶矩，只有 row/col 是 factored。
- **解法**：要真 factored 状态（~0.2GB）用 **`beta1=None`**（Adafactor/T5 官方配方，无一阶矩可正常收敛）；需要一阶矩就选 AdamW 并接受 2×param 状态显存。此坑在单卡（非 DTensor）路径无 #138 的 pow_ 冲突，两者互不覆盖。
- **回归检查**：step1 后 `sum(t.numel()*t.element_size() for st in opt.state.values() for t in st.values())` 与预期对账。

## 148. "改了配置没生效"：重构硬编码覆盖分支 → 训练脚本必须打印 param_bytes 对账
- **症状**：连续多轮显存优化（换优化器/换 checkpoint 模式/降 seq_len）后 `memory_allocated` 数字纹丝不动，所有优化"看起来都无效"。
- **根因**：中间某次重构把 `dtype="bfloat16" if args.single_bf16 else "float32"` 硬编码成 `"float32"`，bf16+Adafactor 路径从未生效——后续所有优化都在给 fp32 底座（24GB param + 24GB grad）做无效功（EVO2 2026-09-11 实证，浪费 6 轮 smoke）。
- **解法**：训练脚本启动后在 fwd/bwd/step 三点打探针：`param_bytes=sum(p.numel()*p.element_size())` + dtype 分布 + `grad_bytes`，与配置预期**对账后再谈调优**；三个探针合计 <10 行，能把"优化无效"类问题从小时级降到分钟级。

## 149. HCCL die 掉线后任意 world_size 建链全挂：npu-smi die 数对不上即降级单卡
- **症状**：`init_process_group("hccl")` + barrier 在 2/4/8 rank 全部挂起（>300s 无输出、timeout 杀掉），昨日同机同拓扑 FSDP2×8 正常。
- **判据**：`npu-smi info` 显示的 die 数与基线不符（本机 16 → 14，die 14/15 = 物理卡 7 整卡离线）——拓扑残缺后 HCCL 全互联域建链失败。
- **解法**：立即降级单 die 训练（bf16+Adafactor+grad-ckpt 的 7B 单卡配方见 #147/#145 注），勿在 HCCL 上反复试错烧时间；多卡脚本保留双路径（`--single-bf16` 开关），硬件恢复后直接切回。选型前先跑 `npu-smi info | grep -c "/ 65536"` 与历史基线核对。

## 150. NpuFusedAdamW EZ1001 固定形状 broadcast 崩 → 非标准 HF 结构一律 plain AdamW
- **症状**：fused step 报 `AclNN_Parameter_Error(EZ1001): N and M cannot broadcast`，两个数字**跨运行完全不变**（wavlm-base-plus: 87344220/87293532；Sam3Model: 376919840/376868384），与 batch 数据、变长、attention_mask 均无关（逐项排除后仍复现）；单模型 fwd+bwd 正常，一进 fused optimizer.step 即崩。
- **根因**：fused step 对模型中非常规形状参数（WavLM 的 `gru_rel_pos_linear` 类相对位置参数、SAM3 的 DETR 头）做批量广播时 NPU kernel 尺寸不齐。MINREPRO 二分法：先裸模型 fwd+bwd（通过）→ 换 plain AdamW（通过）→ 即锁定 fused step。
- **解法**：这类模型直接 `torch.optim.AdamW`。**选型规则扩展**（与 SKILL.md 阶段 5 的"<100M 融合无收益"例外并列）：非标准 HF 序列模型（CNN 前端语音模型、DETR 检测器、自定义包模型）或首次接触的模型，smoke 时若见**数字固定的 EZ1001** 直接换 plain AdamW，不要在 fused 路径上反复试错。fused 收益本就集中在标准 transformer 大模型上。
- **家族谱系**：#131（DepthPro）为同族首例（EZ1001 数字固定 647141441/646551617）；本条为家族性总结——凡 fused step 报**跨运行不变**的 EZ1001 broadcast，一律归此族。
- **回归检查**：smoke 第 1 步 fwd+bwd+step 全通过；EZ1001 数字逐字节复现 = fused kernel 问题而非数据问题。
- （2026-09-11 wavlm-base-plus + Sam3Model 双实证，8 模型批量）

## 151. Qwen3-ASR 四坑补遗：-hf repo 缺 projector 指纹 / 手动 prompt 占位 / 变长 audio batch 必崩 / 采样点域 mask
- **坑①（checkpoint 缺组件的指纹）**：modelimage 抓的原生 release repo **整个缺失 audio projector**（safetensors 无任何 `multi_modal_projector` 键）。症状链：加载时 `MISSING: newly initialized` 警告 → forward 报 `Audio features and audio tokens do not match, tokens: N, features: N`（**N 相等但 numel 不等**——projector 未把 audio hidden 投到 text hidden）。**必须换官方 `-hf` 后缀 repo**（#129 坑①的强化：不是键错位而是整块缺失，用 grep checkpoint 键名确认）。
- **坑②（processor 不产占位）**：transformers 5.16 的 `Qwen3ASRProcessor(text, audio)` 输出**纯转写 input_ids**（无 chat 模板、无 audio 占位 token）；audio 占位必须**手动构造 prompt**：`<|im_start|>system\n...<|audio_start|>` + `audio_token × N` + `<|audio_end|>...<|assistant|>\n`，N = 秒数×13（`_get_audio_token_length` 的 n_window=50 公式，rem=0 时 13 token/秒）。`apply_transcription_request` 在 5.16.1 有 chat-template prefill bug（continue_final_message 吞 assistant 段），不可用。
- **坑③（变长 audio batch 必崩）**：模型 forward 里 `placeholder 数 == 特征 token 数` 做 `torch._check` 严格全等校验——batch 内 pad 到最长帧后 pad 帧也产出 embed，占位与特征数必不等。**解法：统一固定时长**（30s：<30s 补零、>30s 丢弃，占位恒 390），不用变长 collate。
- **坑④（mask 域陷阱）**：`WhisperFeatureExtractor` 的 `attention_mask` 是**采样点域**（全 1 长 112000），不是模型要的帧域 `input_features_mask`；且默认 padding 到 3000 帧（whisper 30s 窗口）——要传 `padding="longest"`，帧域 mask 自建（整秒补零后全 1）。
- **labels 口径**：裸 processor 模式下 input_ids 即纯转写 → labels=全量 ids；手动 chat prompt 模式则掩 prompt 段，监督 `language English<asr_text>` + 转写 + eos。
- （2026-09-11 librispeech CPT 实证，5 次修复全通；WER 19.2%→4.9%）

## 152. 强预训练 backbone + 小数据全参微调 = 灾难性遗忘（三连实证与负结果判定规则）
- **实证三连**：InceptionResnetV1/VGGFace2 被 LFW 158 类 1e-4×200 步训练 → 分类 acc 0→84% 但 LFW verification **96.95→92.78（-4.2pp）**；chronos-2 在 414 条 m4_hourly 上 200 步 → 训练 loss 4.2→2.35 但尾窗口 median MSE **+18.6%**；dslim/bert-NER 在 CoNLL train（已饱和）混入 WNUT → CoNLL test 持平、WNUT test **-9.1pp**。
- **判定规则**：**任务头指标涨 + 通用/独立验证指标跌 = 遗忘**（不是训练 bug，是配方错误）。smoke 阶段 loss≈0（任务饱和）或数据 <1K 样本时，全参 1e-4 级别 lr 是危险信号。
- **解法阶梯**：①冻结 backbone 只训头/adapter；②lr 降 10 倍（1e-5）；③域数据下采样到 ~10% 与原任务数据混合；④强 backbone 的 head 无关指标（如 LFW verification、held-out PPL）必须在评估清单里，只有任务头 acc 的评估发现不了遗忘。
- （2026-09-11/12 三案例；head 无关评估口径——如 LFW pairs verification——可安全用于替代权重场景）

## 153. modelimage 类模型目录可能是不可训格式（GGUF / ONNX 工具集 / 空目录）→ 先验权重再定范式
- **症状**：目录里只有 `.gguf`（如 qwen3-tts 的 4 个 Q8_0 文件）、或只有工具描述+空子目录（如 20_Face_Recognition 只有 insightface 的 `face_encoding/` 空目录 + README）、或只有 onnx/ 子目录。GGUF/ONNX **不可用 PyTorch 直接训练**（#47 已提音频 GGUF，此处扩展为通用目录判定）。
- **解法**：开工前先 `ls` 权重文件形态（safetensors/bin/pt = 可训；gguf/onnx/空 = 不可训），不可训时的替代阶梯：①同源 HF 官方 repo（qwen3-tts → Qwen3-TTS-src PyTorch 源）；②标准社区 checkpoint（insightface 人脸 → facenet-pytorch VGGFace2.pt，github release 直链用 `https://api.github.com/repos/.../releases` 列资产名防 404）；③诚实降级报告（附执行路线）。
- **波及面**：任何"给定权重路径做 CPT"的批量任务；README/config 只是元数据，唯一可信的是权重文件本身。
- （2026-09-11 双实证：18_qwen3-tts、20_Face_Recognition）

## 154. 大词表 CE 的 `logits.float()` upcast OOM → bf16 直接算 CE（#103 的第二解法）
- **症状**：151K vocab × 6K seq × bs 时 `logits.float()` 要求 14.6GB 单次分配（NPU 61GB die 上 55GB 已用即炸）；#103 的"降 bs+梯度累积"不总是可行（bs 已为 1 时）。
- **解法**：跳过 fp32 upcast，**bf16 logits 直接 `F.cross_entropy`**（NPU CE kernel 内部处理 bf16，精度损失可忽略），自己算 loss 而不用 `model(labels=)` 的内部 loss（其固定做 fp32 upcast）。
- **回归检查**：`vocab × seq × bs × 4B` 超过 4GB 就该走此路径。
- （2026-09-11 GLM-OCR 实证：bs=4 OOM → bs=1 + bf16 CE 后 0.34s/step 稳定）

## 155. 非 transformers 生态模型包（chronos/facenet/qwen_tts）的隔离加载模式
- **症状**：模型类不在 transformers 里（`Chronos2Model` 在 chronos-forecasting 包、`InceptionResnetV1` 在 facenet-pytorch、`Qwen3TTSModel` 在 qwen_tts 源码 repo）；直接 pip install 会拉 CUDA torch 覆盖 torch_npu（#114 同族）；旧 venv 加载新 config 报 `KeyError: 'dtype'`（config 的 `dtype` 键是新版命名，旧版 transformers 只认 `torch_dtype`）。
- **解法**：①`pip install --target <ws>/pylibs --no-deps <pkg>` + `PYTHONPATH=<ws>/pylibs:...` 前置（不动共享 venv）；依赖缺什么补什么（soundfile/librosa 等）；②共享 venv 里找不到依赖时，**先查工作区有没有自带 .venv**（qwen3-tts 案例：librosa 在 `qwen3-tts-cpt/.venv` 里，直接用它的 python 跑）；③`KeyError: 'dtype'` 递归把 config.json 的 `dtype` 键改名 `torch_dtype`（含嵌套子 config）；④非 HF 模型无 `save_pretrained` → `torch.save(state_dict)`，eval 侧对应 `load_state_dict(strict=False)` 并 drop 旧分类头键。
- **回归检查**：import 模型类成功 + 一次假数据 forward 通过再谈训练。
- （2026-09-11 chronos-2 / facenet / qwen_tts 三例）

## 156. PyPI `flash-linear-attention[npu]` 会降级 torch / 无 py312 triton-ascend → 用 `flash-linear-attention-npu-a2`（2026-12-01，Qwen3.5-0.8B 实战）

**症状**：`pip install "flash-linear-attention[npu]"` 试图把 torch 降到 2.10.0、torch_npu 降到
2.10.0.post7，并安装 `triton-ascend==3.6.0`；华为镜像的 triton-ascend 只有 cp310/311/39，
**Python 3.12 无轮子**，安装失败或被迫降级已验证的 torch 2.11。
**根因**：`fla-core[npu]` 的 extra 是固定版本矩阵，不兼容本机 CANN 9.0.1 + torch 2.11。
**解法**：改用 TestPyPI 的 AscendC 预编译包（不锁 torch）：
```bash
source /data/cann9/Ascend/cann/set_env.sh
.venv/bin/pip install --no-deps \
  -i https://test.pypi.org/simple/ flash-linear-attention-npu-a2==26.9.0
.venv/bin/pip install protobuf expecttest
python -c "import fla_npu; from fla_npu.ops import ascendc; print('ok')"
```
其他库同理：优先 `*-npu` 预编译包 / gitcode AscendC 仓，不装 CUDA 源码包。

## 157. `fla_npu` 已装但 CPT 训练仍走 torch fallback → 需要 `fla` / `causal_conv1d` 包名 shim（2026-12-01）

**症状**：`import fla_npu` 成功，但 CPT 训练日志仍打印
`chunk_gated_delta_rule is falling back ... flash-linear-attention is not installed`。
**根因**：transformers 5.x 的 `use_kernel_func_from_hub_with_fallback` 按**包名**找
`fla` / `causal_conv1d`，而 AscendC 包名是 `fla_npu`。
**解法**：在 `training-ws/<模型>-cpt/ascend_shims/` 提供同名模块（`fla/ops/gated_delta_rule`、
`causal_conv1d.py`）转发到 `fla_npu.ops.ascendc`，`run_env.sh` 加
`export PYTHONPATH=${WS_DIR}/ascend_shims:${PYTHONPATH}`；用
`scripts/check_ascend_kernels.py` 验证（退出码 0）。注意 `python -I` 会忽略 PYTHONPATH。

## 158. fla_npu 26.9.0 wheel 缺 combined GDN backward → `use_composite_core=False` 走 stage-wise（2026-12-01）

**症状**：按官方 main 分支 example 导入时报 `cannot import name 'causal_conv1d_fn' /
'chunk_gated_delta_rule_bwd' from fla_npu.ops.ascendc`；或 combined bwd 未实现。
**根因**：wheel 26.9.0 暴露的是 `npu_*` 分步算子（fwd_h / fwd_o / dhu / dqkwg / dv_local /
prepare_wy / recompute_w_u），没有 combined `chunk_gated_delta_rule_bwd`；main 分支 example
对应更新版本的 API。
**解法**：① 给 `ascendc` 补别名（`causal_conv1d_fn`→`npu_causal_conv1d` 等）；② combined bwd
用 stub 占位；③ 调用 `flash_gated_delta_rule(..., use_composite_core=False)`，全部走 wheel
已有的分步 AscendC 算子。实测前向 cosine 0.99998、反向梯度 cosine≈1.0。

## 159. AscendC causal_conv1d 的 head layout：head_dim=128、head_num=D//128；head_num=D 报 561002（2026-12-01）

**症状**：`aclnnCausalConv1dGetWorkspaceSize failed with aclnnStatus=561002`。
**根因**：AscendC conv 输出是 `[B, head_num, T, head_dim]`，要求 head_dim 为受支持的
64/128/256；直接传 `head_num=D` 会得到 head_dim=1，触发参数错误。
**解法**：`head_dim=128`（D%128==0 时）、`head_num=D//128`；输出
`permute(0,2,1,3).reshape(B,T,D)` 还原。实测 D=128（head_num=1）vs `F.conv1d`
cosine 0.999998（silu 0.999995）。

## 160. `python -I` 忽略 PYTHONPATH，shim 导入/预检误报 ModuleNotFoundError（2026-12-01）

**症状**：已 `export PYTHONPATH=.../ascend_shims`，但 `python -I` 下仍
`ModuleNotFoundError: No module named 'fla'`。
**根因**：`-I` 隔离环境变量与用户 site，PYTHONPATH 不生效。
**解法**：测试脚本内 `sys.path.insert(0, shim_dir)`，或用不带 `-I` 的解释器；CPT 的
`run_env.sh` / 训练脚本不要加 `-I`。

## 161. AscendC 与 fallback 的 loss 漂移：用首步 loss/梯度门槛判定正确性，CPT 全参需实测收益（2026-12-01）

**症状**：AscendC 训练更快，但末步 loss/评估略差（LoRA 实测末步 0.9925→1.0308，
30 步验证 ROUGE-L 0.3222→0.2645）。
**根因**：bf16 下不同 kernel 的累加顺序/规约方式不同；CPT 全参更新对微小梯度差异更敏感，
轨迹会逐步分叉。首步 loss 几乎一致（差 5e-4），反向梯度 cosine≈1.0，说明实现正确。
**解法**：数值门用 **前向 cosine、反向梯度 cosine、首步 loss**；末步差异只作为“优化轨迹差异”
报告，不作为实现错误。CPT 需在同一任务上实测步时/显存/域内评估（PPL/acc/F1），质量敏感
场景增加步数或使用 fallback；报告同时给出速度与质量两组数据。

## 162. `fla_npu` 版本门禁警告：CANN 9.0.1 + torch 2.11 “支持范围内但非发布验证矩阵”（2026-12-01）

**症状**：`import fla_npu` 时 RuntimeWarning：
`environment (CANN 9.0.1, torch 2.11.0+cpu) is inside the supported range but not in the
release-validated matrix`。
**根因**：wheel 的 `_guard.py` 版本矩阵未收录该组合。
**解法**：非致命；先跑小算子数值测试（前向/反向/conv），通过即可用。若需严格验证矩阵，
按官方要求对齐 CANN/torch_npu 版本，不要为了消警告降级已验证的 torch 2.11。

## 163. 官方 PyPI 裸装 + CUDA 依赖 = 30 min 白等：镜像测速 + CPU wheel + `--no-deps`（2026-12-02）

**症状**：`pip install torch==2.11.0 torch_npu==2.11.0 transformers ...` 从官方 PyPI 安装耗时
31 min，大头是 `cuda-toolkit` / `nvidia-cudnn-cu13` 等 ~2.8 GB wheel。
**根因**：① 官方源国内实测 0.03–4.3 MB/s，完整镜像（清华 TUNA）可达 6.8–49.8 MB/s；
② PyPI 默认 aarch64 `torch` 是 CUDA build（420 MB），METADATA 强依赖整套 CUDA；**只加
`--no-deps` 不行**——`import torch` 会 `_preload_cuda_deps` 找 `libcublasLt.so` 直接 `ValueError`。
**解法**：
1. `scripts/env_setup.py` 对镜像做 16 MB Range **实测测速**（不是 ping），选最快完整源，官方兜底；
2. torch 装 **PyTorch 官方 CPU wheel** `torch==X+cpu`
   （`-i https://download.pytorch.org/whl/cpu --no-deps`；2.10/2.11/2.12 均有 cp312 aarch64），
   `torch_npu` 仍从 fast mirror 装；`+cpu` 不影响 NPU（#40/#43）；
3. `peft`/`accelerate` 也 `--no-deps`（否则会顺带解析 torch 依赖把 nvidia 拉回来），
   再补 `filelock typing-extensions "setuptools<82" sympy networkx jinja2 fsspec numpy pillow`；
   **CPT 模板默认 `import torchaudio/torchvision`**，还需装 ABI 匹配的
   `torchvision==0.26.0 torchaudio==2.11.0`（torch 2.11，见 #43；同样 `--no-deps`）；
4. `--save-wheels` 落 wheelhouse，后续 `--offline` 秒装。
实测 31 min → 冷装 3.7 min / 离线 1.6 min；venv 1.4 GB（原 5.0 GB、零 nvidia 包）。
详见 references/fast-env-setup.md。
