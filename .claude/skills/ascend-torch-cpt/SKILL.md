---
name: ascend-torch-cpt
description: 在华为昇腾 NPU（Ascend 910/910B/910C/950 等）上，用 PyTorch + torch_npu 对任意 HuggingFace 模型做继续预训练（Continued Pre-Training, CPT）的端到端技能。用户只需给出【模型权重路径】+【训练数据集路径】即可启动：自动探测环境/依赖、（按需下载模型与语料）、语料格式自动转换、训练脚本自动生成、单卡/DDP/FSDP2 自动选型、torch_npu 融合路径（NpuFusedAdamW、SDPA→npu fusion attention、TASK_QUEUE）、**transformers 5.x 库级 kernel（fla/causal_conv1d/mamba-ssm）优先接昇腾 AscendC（fla_npu 等）并用包名 shim 接入，最后才 fallback**、超参自动择优、默认产出 loss 曲线图+公网可访问直链（catbox.moe/0x0.st/uguu.se 顺序尝试，外网全不通则降级表格展示）、概要总结、训练前后 PPL/acc/F1 评估。只要用户要在昇腾上“继续预训练/二次预训练/CPT/再喂点领域语料训一轮 某模型”，或提到 NPU 训练 + 模型 + 语料 + DDP/FSDP/融合算子/loss 曲线/评估，就应使用本技能——即使用户没明说“skill”。也用于“评估继续预训练效果”“NPU 上 DDP 训练”“昇腾 CPT 踩坑”等。本技能基于 PyTorch 与 torch_npu（不是 CUDA/megatron/deepspeed）。
---

# Ascend NPU 继续预训练（CPT）技能

## 这是什么

把一个 HF 模型 + 一个语料，在昇腾 NPU 上端到端跑一遍继续预训练，并产出：训练脚本、loss 曲线（含公网直链）、概要总结、训练前后域内评估。全程在保证精度与正确性前提下尽量提效降时。

**这是通用 CPT 技能，不止文本 LM**——按模型类型自动选范式（文本 LM / diffusers 生成式 / 音频-LLM / Keras→PyTorch 权重迁移 / MLIP 力场，见核心原则 10 与「自动选型速查」）。核心方法论通用：①判定模型类型与格式 → ②拆出可训练 backbone + 冻结编解码器/条件编码器 → ③按范式构造数据流水线 → ④用原生损失训练 backbone → ⑤按范式选评估指标。

## 维护与治理（本 skill 的自我纪律）

- **分层加载**：本文每次触发全量加载（**红线 ≤350 行**）；细节只活在 `references/`（按需读）与 `scripts/`（按需复制，从不进上下文）。**加坑 = pitfalls.md 加完整条目 + 本文至多一行"触发特征一句话 + #编号"**，禁止把细节内联进本文。
- **检索约定**：遇到症状**按关键词 grep `references/pitfalls.md` 取相关 1–2 条**，勿通读（94+ 条通读既慢又稀释注意力）。
- **坑集生命周期**：同类合并（废弃条目标"并入 #N"）；版本敏感条目标注适用版本（CANN/torch 升级后归档）；**编号永不复用**（防引用漂移）；≥120 条触发一次整备。
- **瘦身触发**：本文 >350 行或字符数 >28K → 执行一轮"内联细节压回 references"瘦身（回归验证：骨架完整 + 编号引用有效 + 被删细节在 references 有家）。

## 输入（用户给路径即可启动）

- **模型权重路径**（必填）+ **训练数据集路径**（必填，jsonl/json/parquet/csv/xyz 均可）——缺失则按需从 modelscope / hf-mirror / Zenodo / GitHub 下载（阶段 2 源探测）。
- 可选：seq_len、batch_size、步数、并行方式（单卡/DDP/FSDP2）、语料比例、是否评估。未指定者由技能自动择优。
- 工作目录：`training-ws/<模型名>-cpt/`（模型名取权重路径最后一段），所有产物归档于此，不散落。

## 默认产出（loss 曲线 + 公网链接 为默认方式）

- loss 曲线 png + 逐 step 日志；上传顺序 catbox → 0x0 → uguu（校验 HTTP 200 后告知直链；外网全不通降级表格展示；uguu 临时链会过期，本地 png 为准）。
- 训练前后域内评估、`train_summary.json`、README 总结、`cpt_model_state.pt`（评估用）+ `ckpt_latest.pt`（含优化器，供续训）。

## 核心原则（务必内化）

1. **先 Eager 基线，再谈融合/图模式。** 任何融合路径只在 Eager 单卡能跑通、loss 正常后才上；没基线时不要归因到融合层。
2. **精度优先于速度。** 融合算子/图模式若改变数值，先用域内指标校验一致性再接受加速比（纯 bf16 前向会数值崩，见 pitfalls #4）。
3. **库级 kernel 优先 Ascend，fallback 最后。** flash-linear-attention / causal-conv1d / mamba-ssm 等不要先装 CUDA 源码包，也不要直接接受 torch fallback：先查 `torch.ops.npu` 原生算子 → AscendC 预编译包（如 `flash-linear-attention-npu-a2`）/ gitcode 接口 → 参考桥接 → 最后才 fallback。接入方式见 references/ascend-kernel-integration.md；三步排查法见 references/npu-op-discovery.md；torch_npu 自身融合路径仍见 references/fusion-api.md。
4. **每个产物本地预检再交付。** 脚本过 `ast.parse`；真跑前先 `--dry-run` 或 2 步 smoke。
5. **训练结束必须保存 ckpt**（`cpt_model_state.pt`），否则前后对比评估无 ckpt 可用。DDP 用 `model.module.state_dict()`；FSDP2 用 `DTensor.full_tensor()` 聚合（#20，否则只存 1/N 分片）。
6. **必须用昇腾 NPU 训练，禁止静默回退 CPU。** 因算子缺失/环境异常确实必须回退时，先向用户说明并征得确认。
7. **后台长跑要有心跳输出。** 训练/评估/下载最长 2–3 分钟必须打一次进度（按时间折算间隔，`print(..., flush=True)`）。
8. **所有产物统一归档到 `training-ws/<模型名>-cpt/` 子目录。**
9. **全程实时用时表（执行红线，不可省）**。用 `scripts/timing_table.py.tmpl` 维护（读写 `outputs/timing.json`），纪律是 **T1–T6 六个硬性刷新触发点**——每个触发点把整表（或长跑期间的 `⏳doing` 行+ETA）重印到对话，用户任何时刻看屏幕都知道"现在做到哪、还要多久"：
   - **T1 开工基线**：阶段 0–1 勘察完，给全程总预估 + 9 阶段各自 est，打印第一张完整表。
   - **T2 进入即标**：每进入一个阶段（含长跑子任务：下载/权重迁移/脚本开发/smoke）立即 `--doing` 置 ⏳ 并重印——**严禁实际在做而表上挂 pending**。
   - **T3 完成即结**：每完成一个阶段立即 `--set <id> actual <s>` 置 ✅ 并重印。
   - **T4 长跑心跳**：任何预计 >3min 的阶段（下载/权重迁移/训练/评估，不只训练！）每 1–2min 轮询并重印进度（已耗/百分比/ETA）。**"挂后台就埋头干活"是明确违规**；训练脚本自身另每 ~30s 调 `timing_table.py --doing 7 ...` 刷训练日志。
   - **T5 评估切换**：阶段 8 每切换一个模型重印整表。
   - **T6 收尾汇总（不可省）**：**最终答复与 README 都必须含完整用时表**（9 阶段预计/实际/说明 + 合计 + 预估偏差一句话解释）。只写 README 不上屏算未完成。
10. **按模型类型选训练范式（第一步，不可跳过）**，判定结果写进 `env_probe.json` 的 `model_type`/`train_paradigm`：
    - `ForCausalLM`/config+safetensors → **文本 LM**（CE loss，`cpt_train.py.tmpl`）；多模态文本头同路（references/multimodal-remap.md）。
    - **Encoder 模型**（BERT/XLMR/DistilBERT, config.model_type 含 bert/roberta/distilbert）→ **MLM**（15% mask CE，`cpt_mlm.py.tmpl`，#109）；数据用 `prepare_data.py.tmpl`（打包定长块，与 CausalLM 共用）。
    - **Seq2Seq 模型**（NLLB/T5/BART, config.model_type 含 m2m_100/t5/bart/marian）→ **翻译 CE**（`cpt_seq2seq.py.tmpl`，#109）；数据用 `prepare_data_seq2seq.py.tmpl`（保持 src-tgt pair）。
    - `model_index.json`+transformer/vae/text_encoder/scheduler → **diffusers 生成式**（流匹配 loss，references/generative-diffusion-cpt.md）。
    - `Qwen2Audio*`/audio-text-to-text → **音频-LLM**（转写 CE，references/audio-llm-cpt.md）。
    - **TTS talker / speech codec-token LM（Qwen3-TTS/CosyVoice 类，双轨 text+codec 流，talker 只预测 codec0）** → **全流 codec next-token CE + 多码本 sub-head CE**（references/speech-codec-lm-cpt.md，`cpt_speech_codec.py.tmpl`；GGUF 权重不可训须换官方 HF）。
    - MLX 格式 → 须换同源 PyTorch 基座（#47）。
    - Keras/TF `.pkl`/`.h5` → **PyTorch 复刻+权重迁移**（#84–#86）。
    - **MLIP 力场（能量+力输出，如 MatterSim/EquiformerV2/MACE）** → **能量+力联合回归**（力=-∂E/∂x autograd 或 direct force head；评估禁 no_grad #92、shift-only scaling #93、后端静默降级 patch #91、科研包兼容链 #99、能量 per-element 参考口径 #100）。
    - **ViT/MAE 视觉模型（自定义代码，如 Prithvi）** → **Masked Image Modeling**（自定义训练脚本，MAE 75% patch mask + MSE 重建）；模型用 `sys.path.insert + import` 加载自定义 `.py`（#112），数据用 rasterio 读 GeoTIFF。
    - **VLM（如 Qwen2.5-VL）** → **文本头 CE**（用 `*ForConditionalGeneration` 加载，#115；文本头 CPT 与 CausalLM 同路，只喂文本无图像）。
    - **diffusers 生成式（SDXL/Wan）** → **DDPM noise MSE**（直接加载 UNet/DiT 组件，#117；版本不匹配用 shape-based key remap，#119；SDXL 需 added_cond_kwargs #118）。
    - **视觉/时序/音频专用模型**（dinov2/rtdetr/depth/timesfm/layoutlmv3/whisper/ast/speecht5）→ 各自原生 loss（CE/检测CE/MSE），用对应 `*ForImageClassification` 等类加载。**NPU embedding 所有 index tensor 必须 `torch.long`**（#121）；LayoutLMv3 tokenizer 用 `backend_tokenizer`（#122）；TimesFM 输出取 `full_predictions[:,:,5]`（#123）；音频需 `torchaudio.resample`+float32（#124）；SpeechT5 decoder NPU 不兼容→encoder-only（#125）；**chronos-2** 用 chronos-forecasting 包、forward 带 future_target 返回 quantile loss、H 须 16 倍数（#136）。
11. **确定性 NPU 崩溃用"插桩→单批复现→二分"定位，变长 batch 必开 expandable_segments**（EE9999/507035 无 Python 堆栈；完整四步法 #79，多区域 checkpoint 反传 bug #78；s/step 渐进劣化特征 #80）。

12. **库级 kernel 训练前先过 readiness gate。** 训练脚本生成后、smoke 前运行 `python scripts/check_ascend_kernels.py --module <transformers modeling 模块> --funcs <装饰函数名>`；退出码 1 说明仍在 fallback，必须按原则 #3 处理。接入 AscendC 后先过前向/反向/首步 loss 数值门（见 references/ascend-kernel-integration.md），再跑正式训练。

## 工作流（9 阶段，每阶段都要在屏幕实时更新用时表）

### 阶段 0 · 意图确认与路径核对
- 核对模型/语料路径是否真实存在（`ls`）；不存在则搜本机可用副本并**显式告知**用户用了哪个、改了什么。
- 确认：模型 id/路径、语料、seq_len、batch_size、步数、并行方式、是否评估（未指定者自动择优）。
- **【范式判定，决定全局分支】** 按核心原则 10 判定并写入 `env_probe.json`；判定错则全盘错。

### 阶段 1 · 环境/依赖勘察（写进 `env_probe.json`）
- NPU：卡数、每卡显存（以实际分配测试为准，`mem_get_info` 的 free 可能为负 #29）、CANN 版本、`npu-smi`；**实测 `set_device`+一次 matmul**（+cpu build 不代表无 NPU #40；Ascend950 系列需新 torch_npu #42）。
- **容器 CPU 内存限制强制查**（cgroup，别信 free——remap/load 三份叠加可撞 32GB 被 SIGKILL #44/#46）；限制 < 加载峰值 → remap 搬 NPU 做。
- 卡间互联：`hccn_tool -i <id> -ip -g`（"no ip preset"=只能慢速 PCIe #23，影响并行选型）；真实核数用 `nproc --all`（#22）。
- torch/torch_npu/transformers 版本与解释器路径；torchvision/torchaudio 须与 torch ABI 匹配（对应版本表 #39/#43）；CANN env 条件 source 后以 `torch.npu.is_available()` 验证（#41）。
- 必设环境变量：`TORCH_DEVICE_BACKEND_AUTOLOAD=0`、`TASK_QUEUE_ENABLE=1`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（FSDP2 例外，见 #77，模板已内置守卫）。torchair 依赖清单见 references/fusion-api.md。
- **建 venv / 装依赖（推荐 `scripts/env_setup.py`，实测 31 min → 冷装 3.7 min / 离线 1.6 min）**：镜像 **16 MB Range 实测测速**选最快源 → torch 装 **官方 CPU wheel `torch==X+cpu`**（148 MB、零 nvidia；`+cpu` 不影响 NPU，见 #40/#43）→ `torch_npu` / `peft` / `accelerate` 按需 `--no-deps`（避免 pip 顺带拉回 nvidia）→ **默认按 torch 主版本自动装 ABI 匹配的 `torchvision` / `torchaudio`**（CPT 模板默认 import；2.10→0.25/2.10、2.11→0.26/2.11、2.12→0.27/2.11，可用 `--mm-packages` 覆盖）→ `--save-wheels` 落 wheelhouse 供后续 `--offline` 秒装。详见 references/fast-env-setup.md。
  ```bash
  python scripts/env_setup.py --venv .venv --torch 2.11.0 --torch-npu 2.11.0 \
      --packages "transformers==5.16.1 accelerate matplotlib sentencepiece protobuf decorator scipy attrs psutil" \
      --wheelhouse ../wheelhouse --save-wheels
  ```
- 用 `scripts/run_env.sh.tmpl` 生成统一入口。
- **库级 kernel 检查**：若模型使用 fla/causal_conv1d/mamba-ssm（Qwen3.5/GDN 等），先 `grep -i "falling back" logs/*.log` 并跑 readiness gate；按 references/ascend-kernel-integration.md 接 AscendC（预编译包 + 包名 shim + PYTHONPATH），不要只靠 grad-ckpt 压激活。

> ⏱ **T1**：阶段 0–1 完成后给全程总预估 + 9 阶段 est，写入 `outputs/timing.json` 并打印第一张完整表。

### 阶段 2 · 模型与数据集获取
- **第一步：源可达性矩阵探测（~30s，必做）**：`bash robust_download.sh probe`（从 `scripts/robust_download.sh.tmpl` 复制）探测**当日**可用性（hf-mirror/huggingface/modelscope/github/raw/codeload/zenodo），先建"当日可用源清单"再定路线，**不按历史经验盲试**（源逐日漂移 #89）。权重降级链：本地 → ModelScope → Zenodo（API 拿清单+md5）→ hf-mirror（禁 Xet #38）→ GitHub（三级降级+截断抢救 #90）。
- 大权重文件优先 ModelScope `resolve/master/<file>` 直链；**官方示例数据/权重可能只在某一平台镜像目录**（GitHub ≠ ModelScope 镜像；全网按名搜索失败 ≠ 不存在，递归列全平台目录树+官方 config 相对路径线索，#94）。**ModelScope tree API `Root=` 不递归子目录**——diffusers 类 pipeline 抓完只剩单文件+根元数据，组件子目录要逐个补（#130）；**FP8 块状 ckpt 反量化**时 scale 键名是替换（`X.weight`→`X.weight_scale_inv`）非拼接、产物须删 quantization_config（#139）。
- **大文件下载与开发并行**：下载挂后台后立刻用小子集推进阶段 3-6，勿干等；大文件用 `robust_download.sh get`（多路 Range+分块断点续传+size/md5 终检，`sha256:` 前缀支持），小文件用 `fetch`；GB 级 tarball 下完必须流级校验（`gzip -t`，#68）。**下载是长跑阶段**：按 T4 每 1–2min 刷进度。
- **开工先验权重可训性**（safetensors/bin/pt 可训；GGUF/ONNX/空目录不可训→同源 HF repo 或标准社区 checkpoint 替代, #153）。**CPT 前必扫权重 NaN**（#101）：safetensors 尺寸正确 ≠ 内容正确（比特级损坏致 lm_head 80 NaN）；smoke 前用 `load_file` 全量 `torch.isnan` 扫描（2B~30s, 7B~3min），出 NaN 先 CPU 前向确认再重下损坏分片。
- 非 PyTorch 原生权重（Keras `.pkl`/`.h5`）：pickle 纯 numpy 元组可直接解包（无需 TF），逐层复刻 PyTorch 架构后做**形状严格校验+同形交换消融+语义 sanity**三重验证（#84–#86）。
- **ViT/Science 模型需额外依赖**：`pip install timm --no-deps`（避免拉入 CUDA torch 覆盖 torch_npu, #114）；GeoTIFF 数据需 `pip install rasterio`；tar.gz 中批量读 GeoTIFF 极慢，先预提取到磁盘（#111）。**diffusers 生成式**也需 `pip install diffusers accelerate --no-deps`，pipeline 加载失败时直接加载组件（#117），fp16 权重需 `variant="fp16"`。
- 数据集只有 train 分割时用 seed 重建 held-out（references/eval-metrics.md）。

### 阶段 3 · 语料格式转换与打包（按范式分支）
- **A. 文本 LM**：读语料（jsonl/json/parquet/csv）→ 判定格式（chat `{"messages"}` 用 `apply_chat_template`；`{"text"}` 直接 tokenize；其它取可读字段）→ 打包 `seq_len` 定长块（不足步数则循环重采样，记录 epoch 数）→ `scripts/prepare_data.py.tmpl`，**务必打印**总样本/子集样本/总 token/块数/epoch 估计。大语料设 `CAP_TOKENS` 避免 tokenize 浪费（#105）；**Llama/SP 模型禁用 AutoTokenizer**（空格→unk 33%，显式 LlamaTokenizerFast 对拍 sp.encode，#143）。数据边界（去重/分块/混合/packing vs padding）见 references/data-prep.md。**caption/text 字段可能是 list**（flickr 一图多 caption）→ tokenize 全空 → 打包 while 死循环：抽取时 join + 空块保护 + py-spy 定位（#128）。**多卡必设 `WORLD_SIZE=N`**（否则 need 算少→内循环重复采样）。
- **B. diffusers 生成式**：解码→resize 到原生分辨率→VAE 编码（输入 `[B,C,T,H,W]` #48，编码上 NPU 规避 cgroup OOM #44/#46）→ 缓存 latent+text_emb（预计算-后训练模式）；text_encoder 巨大时可缓存 embedding 或退零嵌入兜底（#49）。用 `prepare_generative_data.py.tmpl`，全流程见 references/generative-diffusion-cpt.md。
- **C. 音频-LLM**：soundfile 读 16k → `AutoProcessor(text=, audio=)`（单数 kwarg #56）→ labels 掩 pad+prompt+audio 特殊 token（漏 mask 致 loss 虚高 ~8× #58）；forward 须传 input_features**和** feature_attention_mask（#57）；冻 audio_tower+projector 训 language_model。见 references/audio-llm-cpt.md + `cpt_audio_llm.py.tmpl`。
- **D. MLIP 力场**：ase 读 EXTXYZ（能量+力标签）→ 官方 GraphConverter 构图（cutoff/threebody_cutoff）；能量基准差对齐见阶段 8-D。
- **F. ViT/MAE 视觉**：rasterio 读 GeoTIFF → 归一化(config mean/std) → 裁剪/resize 到 img_size → `[C, T, H, W]`（单帧沿 T 维 repeat, #110）→ MAE forward(mask_ratio) → MSE 重建 loss。tar.gz 先预提取到磁盘（#111）。数据集嵌套 dict 字段需取内部 list（#113）。
- **E. Seq2Seq**：读语料 jsonl（`{"src":"en text","tgt":"zh text"}` 或自定义字段 SRC_KEY/TGT_KEY）→ 分别 tokenize src 和 tgt → 保存 `{src:[ids], tgt:[ids]}` → `prepare_data_seq2seq.py.tmpl`；NLLB 需设 SRC_LANG/TGT_LANG（如 eng_Latn/zho_Hans）。

### 阶段 4 · 训练方式自动选型（references/parallel-strategy.md）
```
卡间互联慢（RoCE 未配 / PCIe ~GB/s）？
├─ 是 → 大模型 → 模型并行 device_map="auto"（无 all-gather，实测 8× 加速）
└─ 否 → 单卡装得下(权重+优化器+激活)？
        ├─ 能 → 想多卡提速且步数>~150 → DDP(hccl)；否则单卡 Eager
        └─ 不能 → FSDP2（fully_shard）
```
经验阈值：权重占单卡 ≤~40% → 单卡；0.5–3B 常单卡/DDP；≥30B → FSDP2/模型并行；步数 <~150 不上图模式（torchair 首图编译 ~15min 摊销不了）；互联慢时大模型勿用 FSDP2（通信-bound，实测 97% 时间在通信）。**torch 2.10 fully_shard 无 device_id 参数**——用 `init_device_mesh("npu",(w,))` 传 mesh=；**超大模型 per-rank 加载偏斜撞 HCCL 120s 默认连接超时**——必设 `HCCL_CONNECT_TIMEOUT=1800` + 加载后 `dist.barrier()`（#137）。**FSDP2 加载唯一正确序列：CPU 上 build+load+fully_shard，之后永不显式 to(dev)**（FSDP2 在 pre_forward 自行流式搬 shard；显式 to 破坏内部状态致 ~5.5GB 假 OOM, #145）；**开工先核对 `npu-smi` die 数与基线——die 掉线后任意 rank 数 HCCL 建链全挂，直接降级单卡**（#149）。

### 阶段 5 · 超参自动择优（references/hyperparam-selection.md）
- **precision**：fp32 主权重 + bf16 autocast（**不要**纯 bf16 前向 #4）；**lr**：CPT 基线 1e-5（全局 batch 大按 sqrt 上调；短训练保守值；照抄基座从零训练的调度会发散 #82）；**warmup** ~10% 步数 cosine 到 0；**optimizer**：`NpuFusedAdamW` + betas(0.9,0.95) wd=0.01 eps=1e-8 clip=1.0——**例外**：分阶段重建优化器（freeze/unfreeze 切换）用 plain AdamW（#87 跨阶段 saved-tensor 崩溃），小模型(<100M)融合无收益；**Adafactor 与 FSDP2 DTensor 不兼容**（in-place pow_）——超大模型装不下 AdamW 时改"冻结下半层+AdamW"而非 Adafactor（#138）；**单卡 bf16 7B 底座装 AdamW states 不下时用 Adafactor(beta1=None)**——beta1≠None 会建全量 exp_avg，factorized 名存实亡（#147）；**batch_size** 按"激活显存预算"估上限+2 步 smoke 验不 OOM（优先开梯度检查点而非降 bs，`use_reentrant=False`）；**attention**：full_attention 走 SDPA（→NPU fusion 自动路由）。

### 阶段 6 · 生成训练脚本并 smoke
- 按范式选模板：文本 `cpt_train.py.tmpl`（单卡+DDP 自动检测）/`cpt_fsdp.py.tmpl`/`cpt_mp.py.tmpl`；**Encoder MLM** `cpt_mlm.py.tmpl`（单卡+DDP）；**Seq2Seq** `cpt_seq2seq.py.tmpl`（单卡+DDP）；扩散 `cpt_diffusion.py.tmpl`；音频 `cpt_audio_llm.py.tmpl`；语音 codec-token LM `cpt_speech_codec.py.tmpl`（TTS talker，配 references/speech-codec-lm-cpt.md）。模板已支持断点续训（`RESUME=1` 默认关）与梯度累积（references/resume.md）。**单卡 set_device(0) 不是 VISIBLE_DEVICES 值**（#106）；MLM 模型 pad_token fallback eos→unk→sep（#108）。
- 模板通用化：文本 `AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch.float32)`（transformers ≥5 统一 `dtype=`，#142）`；多模态走 remap；**VLM** 用 `*ForConditionalGeneration` 加载（#115）；**ViT/Science 自定义代码模型**用 `sys.path.insert(0, MODEL_DIR)` + 直接 import `*.py`（#112），checkpoint 的 `num_frames`/`img_size` 必须与 config 一致（#110）。**diffusers 版本不匹配**时用 shape-based key remap（#119，通用解法，按 tensor shape 自动匹配 825+ keys）；**SDXL UNet** forward 需 `added_cond_kwargs`（#118）；**大型 text encoder**（T5 11.4GB）可跳过用 zero embeddings（#120）。**>3B 模型 fp32+NpuFusedAdamW 单卡 OOM** → 改 bf16 权重 + `torch.optim.AdamW`（#116）。**非标准 HF 结构（CNN 前端语音/DETR/自定义包模型）遇数字固定的 EZ1001 broadcast 直接换 plain AdamW**（fused kernel 对非常规参数广播崩, #150）。**大模型 H2D 假 OOM（allocated≪卡容量）先设 `torch.npu.config.allow_internal_format=False`**（NZ 转换峰值 ~10×, #144）；**checkpoint 键重排/permute 后参数必须 `.contiguous()`**（FSDP2 拒绝非连续, #146）。**NPU embedding 所有 index tensor（input_ids/bbox/position_ids）必须 `torch.long`**（#121）；LayoutLMv3 tokenizer 用 `backend_tokenizer.encode_batch` 绕过 bbox（#122）。**NPU CE 不做标签越界检查**——标签≥头维度时输出假 loss 0.0，先查 `max(label)<n_cls`（#132）；**旧命名 config**（GOT "GOT"→"got_ocr2"）patch model_type+显式新类（#135）；**原生格式 TTS**（CosyVoice3 llm.pt=Qwen2 骨架）键前缀 remap 后按文本 LM 训（#134）；**DepthPro 必须 processor 1536 且禁 NpuFusedAdamW**（#131）；**Qwen3-ASR 类**须官方 -hf repo+波形整秒补零+input_features_mask+prompt-only 掩码（#129）；原生 release 可能整块缺 audio projector、audio 占位手动构造（秒×13）、**变长 audio batch 必崩须统一固定时长**（#151）。
- **smoke**：2 步确认前向+反向+优化器 step 全通过、loss 合理再上正式；扩散先对 backbone 与 VAE 分别单组件前向 smoke（抓 NPU 算子问题 #50）。**smoke 的 s/step 不可外推正式用时**（首 import ~90s + NpuFusedAdamW 首步状态初始化 ~10×虚高，取稳态第 2 步, #105）。**连续调优后显存纹丝不动 = 配置分支未生效**（重构硬编码覆盖），先打 `param_bytes/grad_bytes/dtype 分布` 探针与配置对账再调优（#148）。
- 踩坑先 grep references/pitfalls.md（模板已规避多数）。**大词表(>100K vocab) CE OOM** 先降 bs+梯度累积保持有效 batch，不降 seq_len（#103）；bs 已为 1 时 bf16 直接算 CE、跳过 logits.float() upcast（#154）。**FSDP2 取 transformer 层勿用 getattr 默认值**（急切求值致 AttributeError, #102，模板已修复）。**梯度累积 zero_grad 必须在累积窗口开头**，放 per-micro-batch 循环内会静默丢梯度（#141，模板已修复）。**自定义双头模型照抄官方 finetune 传参会双重错位**（ForCausalLMLoss 内部 shift，t→t+2；全长 inputs+own-position labels + 多头恒等配对）。
- **官方训练栈首次死锁/OOM → 立即 MINREPRO**（模型+collater+单批显存复现，~20 行）定位是模型需求还是栈问题，**禁止盲调 batch/换卡试错**（#95）；栈级不可用则拆组件自管轻量循环。

### 阶段 6b · 库级 kernel 加速（可选但优先）
- **触发**：训练日志出现 `falling back to its reference PyTorch implementation`（fla / causal_conv1d / mamba-ssm），或 CPT pitfalls #3 的线性注意力 fallback 显存爆炸。
- **顺序**：torch_npu 原生算子 → AscendC 预编译包（如 `flash-linear-attention-npu-a2`）/ gitcode → 参考桥接 → 最后 fallback；**禁止直接接受 fallback**。
- **接入**：在 `training-ws/<模型>-cpt/ascend_shims/` 提供 `fla` / `causal_conv1d` 同名模块，`run_env.sh` 加 `PYTHONPATH`；用 `scripts/check_ascend_kernels.py` 做 readiness gate（退出码 0 才继续）。
- **验证**：前向 cosine ≥0.999、反向梯度 cosine≈1.0、首步 loss 差 <1e-3；再对比全量步时/显存/域内评估。CPT 全参训练需在同一任务上实测收益。
- 详见 `references/ascend-kernel-integration.md`。

> **范围声明**：本 skill 覆盖单机多卡（1–8 卡）；多机需 `torchrun --nnodes` + RDMA/HCCL 跨机配置，不在本 skill 范围。

### 阶段 7 · 正式训练 + loss 曲线 + 公网直链
- 逐 step 记 `step, loss, lr, elapsed, s/step, tok/s` 到 `logs/step_loss.jsonl` + stdout（心跳按时间折算，屏幕 ≤2–3 分钟必有输出）；每 ~30s 外推剩余 ETA 并刷用时表（T4）。
- **中期评估成本预计算**（10 帧计时×次数，>总时长 20% 先调间隔/帧数；base 评估缓存复用 #96）；**三份 ckpt 语义**（best 非 EMA 评估默认 / final EMA / latest 续训；短程训练慎用 EMA #97）；长实验 `timeout 2×预估` 且监控方 2× 预期无输出即杀（#98）。
- 训完先出 `train_summary.json`（step_loss 日志即可算）并做完 held-out 评估，**之后**才尝试 FSDP2 全量聚合保存——`full_tensor()` 逐 tensor 聚合可能间歇性死锁（#140/#127）；保存 `cpt_model_state.pt`（评估用）+ `ckpt_latest.pt`（续训用，按时间基准周期保存 ≤5 次、间隔 ≥15min，训练结束总存一次，见 references/resume.md）。
- 画 loss 曲线（`plot_loss.py.tmpl`，EMA 平滑）并尝试上传公网直链（catbox→0x0→uguu）；外网全不通降级表格展示。产物全部存 `<模型名>-cpt/`。

### 阶段 8 · 训练前后域内评估（按范式分支；对比三原则见 references/eval-metrics.md）
**通用**：base vs CPT ①严格同条件（同种子一切随机源+确定性自检）②协议锚定（base 关键指标与论文/官方数字同量级才算协议对）③持平可能是正确结论（短程 CPT 域内收敛基座预期 ±1%）；**过拟合检查**：held-out 须独立 split；train loss 趋 0 + held-out 不改善=红旗；**强 backbone 小数据全参微调的遗忘判定：任务头指标涨+通用/held-out 指标跌=配方错误非 bug**（评估须含 head 无关指标, #152）；**回归/检测/分类头模型走 MLM 范式时 base 对照无意义**（MLM 头随机初始化，#133），如实记录口径以训练收敛佐证；**数据量是泛化关键杠杆**（非步数）。多卡训练后别立刻单卡评估（显存异步回收 #32）；评估载入前 `torch.npu.empty_cache()`。
- **A. 文本 LM**（`eval_cpt.py.tmpl`）：PPL/NLL（公式务必取负 #5）/next-token acc；chat 数据加末轮生成 F1；域内语料用域内指标，勿强行套 MMLU。支持 `VAL_FILE` 独立验证集（优先于 held-out split, #104），保证验证数据绝对未被训练使用。
- **E. Encoder MLM**（`eval_mlm.py.tmpl`）：MLM loss/PPL/masked token acc；collator 15% mask + attention_mask fallback（#107）；NaN 样本排除。
- **F. Seq2Seq**（`eval_seq2seq.py.tmpl`）：翻译 CE loss/PPL；labels pad→-100；NaN 样本排除；支持 SRC_LANG/TGT_LANG。
- **G. ViT/MAE 视觉**：masked patch MSE（Δ<0 改善）；MAE forward 返回 (loss, pred, mask)；归一化数据上 MSE 极小时可能持平（模型已饱和）。
- **H. diffusers 生成式**（SDXL/Wan）：DDPM noise MSE on VAE latents（Δ<0 改善）；预计算 VAE latents + text emb → 训练时只加载 UNet/DiT；base vs CPT 各跑 10 条 held-out。
- **I. 视觉/时序专用**：图像分类 CE acc、检测 CE+bbox loss、深度 MSE、时序 MSE、文档 MLM loss/PPL/acc；按模型原生指标评估。
- **B. diffusers**（`eval_diffusion.py.tmpl`）：固定 σ 算 velocity MSE（Δ<0 训练有效）+ 采样生成定性；勿套 PPL。
- **C. 音频-LLM**：held-out 转写 CE loss（base 全新 vs CPT `strict=False`，Δ<0 有效）；勿套文本 PPL/velocity MSE。
- **D. MLIP 力场**（#91–#93）：能量 MAE(eV 与 meV/atom)+力 MAE/RMSE(eV/Å)+力方向余弦；**评估循环禁 @torch.no_grad()**（力=-∂E/∂x 需 autograd 图 #92）；能量基准差用 **shift-only scaling** 对齐（shift 拟合自训练集、scale 保留原值保力基线 #93）；性能用单结构前向+力微分延迟。
- 出 `eval_results.json` + 结论表。ckpt 转 HF 目录可选（`from_pretrained` 直接加载）。

### 阶段 9 · 概要总结报告
输出（Markdown）含：任务/模型/语料、并行策略、融合 API、超参表、loss 收敛(first5→last5, min)、**完整用时表(预计/实际+合计+偏差解释)**、公网直链、关键修正记录、复跑命令。归档到 `${WS_DIR}/`。**最终答复必须同样携带完整用时表**（T6）。

## 自动选型速查

| 模型类型 | 范式/损失 | 脚本 | 评估 |
|---|---|---|---|
| 文本 LM / 多模态文本头 (CausalLM) | next-token CE | `cpt_train.py.tmpl` | PPL/acc/F1 |
| **Encoder MLM** (BERT/XLMR/DistilBERT) | MLM 15% mask CE | `cpt_mlm.py.tmpl` | MLM loss/PPL/acc |
| **Seq2Seq** (NLLB/T5/BART/Marian) | 翻译 CE (labels pad→-100) | `cpt_seq2seq.py.tmpl` | 翻译 CE/PPL |
| diffusers 生成式 | 流匹配 on VAE latent | `cpt_diffusion.py.tmpl` | velocity MSE+采样 |
| 音频-LLM | 转写 CE（mask audio token） | `cpt_audio_llm.py.tmpl` | 转写 CE loss/WER |
| TTS talker / speech codec-token LM | 全流 codec0 CE + 多码本 sub-head CE | `cpt_speech_codec.py.tmpl` | codec PPL / next-token acc / sub-head CE |
| MLIP 力场 | 能量(per-atom)+力（力=-∂E/∂x） | 按官方库复用+patch | E/F MAE（禁 no_grad） |
| **基因组 SSM 混合** (EVO2/StripedHyena2, 原生 .pt+vortex 源码) | next-token CE（字节级, eod 分隔） | 源码 sdist 提取+NPU patch（#144-146） | 字节 PPL/acc (held-out) |
| **语音/OCR/时序/分割专用** (ASR/TTS/wavlm/sam3/GLM-OCR/chronos-2) | 转写 CE / codec CE / 自蒸馏 / oracle-query focal+dice / OCR CE / quantile | HF 原生类或隔离 pylibs 包（#155） | WER·CER·IoU·masked-MSE·quantile MSE；**须含 head 无关指标防遗忘误判**（#152） |
| **ViT/MAE 视觉** (自定义代码, 如 Prithvi) | MIM 75% mask + MSE 重建 | 自定义脚本+`sys.path` import | masked patch MSE |
| **VLM 文本头** (Qwen2.5-VL 等) | next-token CE (文本头) | `*ForConditionalGeneration` 加载 (#115) | PPL/acc |
| **diffusers 生成式** (SDXL/Wan DiT) | DDPM noise MSE on VAE latent | 直接加载组件 (#117) + shape remap (#119) | noise MSE |
| **视觉/时序/音频专用** (dinov2/rtdetr/depth/timesfm/layoutlmv3/whisper/ast/speecht5) | 各自原生 loss (CE/检测CE/MSE) | 对应 `*ForImageClassification` 等类加载 | loss/acc/MSE |
| Keras/TF 权重 | 先复刻迁移（#84–86）再按原生范式 | 按范式 | 按范式 |

并行：小模型(<3B)单卡 Eager+NpuFusedAdamW；中模型+步数>150 → DDP；单卡装不下优化器 → FSDP2；互联慢+大模型 → 模型并行；短训练(<150步)勿图模式。

## 产物目录约定

```
<REPO_ROOT>/training-ws/<模型名>-cpt/
├── run_env.sh / env_probe.json / timing_table.py / README.md
├── prepare_data.py / cpt_train.py / eval_cpt.py / plot_loss.py
├── robust_download.sh        # 源探测/可靠下载（probe/fetch/get）
├── logs/{step_loss.jsonl, *_stdout.log}
└── outputs/{timing.json, input_ids.pt, losses/step jsonl,
            train_summary.json, loss_curve.png, public_links.json,
            cpt_*_state.pt, eval_results.json}
```

## 用时表（全程实时刷新）

工具 `scripts/timing_table.py.tmpl`（读 `outputs/timing.json`），触发点=核心原则 9 的 T1–T6。要求：整体预估（T1 后写入 `overall_estimate_s`）；进入即 `--doing`、完成即 `--set actual`；长跑阶段按速率外推 ETA 每 1–2min 刷新；**收尾汇总（T6）最终答复与 README 各带一份完整表**。格式（列：阶段/预计/实际/进度/状态/说明；doing 的 note 含 "N/M" 自动算阶段%，`--pct` 可显式指定；合计行=整体%+剩余 ETA+预计完成时刻）：

```
| 阶段 | 预计 | 实际 | 进度 | 状态 | 说明 |
|---|---|---|---|---|---|
| 0 意图确认与路径核对 | 1.0min | 0.5min | 100% | ✅done | 路径已核对 |
| 7 正式训练+曲线 | 6.0min | 2.9min | 50% | ⏳doing | 50/100步 loss2.3 |
| **合计** | **~22min** | **10.5min** | **68%** | **进行中** | 剩余 ~7min 预计完成 14:35 |
```

长跑期间可只追加 `⏳doing` 行（带已耗/百分比/ETA）；合计行始终显示"已实际/整体预估/整体% /剩余/预计完成时刻"。

## references（按需读）
- `references/pitfalls.md` — 踩坑清单（**按症状 grep 取相关条目，勿通读**）
- `references/fast-env-setup.md` — 快速建 venv：镜像实测测速 + CPU torch wheel + `--no-deps` + wheelhouse 离线复用（31 min → 3.7 / 1.6 min）
- `references/fusion-api.md` — torch_npu 融合 API + torchair 图模式
- `references/ascend-kernel-integration.md` — 库级 kernel（fla/causal_conv1d/mamba-ssm）昇腾优先接入：torch_npu 盘点 → AscendC 包/gitcode → 包名 shim → 数值门 → 全量对比
- `references/npu-op-discovery.md` — 三步算子发现法（本机 CANN/torch_npu → gitcode/AscendC → 文档案例；fallback 最后）
- `references/parallel-strategy.md` — 单卡/DDP/FSDP2/模型并行选型与骨架 + 互联探测
- `references/hyperparam-selection.md` — 超参择优 + OOM 回退阶梯 + 梯度累积
- `references/data-prep.md` / `references/resume.md` / `references/eval-metrics.md` — 数据边界 / 断点续训 / 评估指标与对比三原则
- `references/multimodal-remap.md` — 多模态 checkpoint 文本头重映射
- `references/generative-diffusion-cpt.md` — 扩散 DiT CPT 全流程（+可选 RL 后训练）
- `references/audio-llm-cpt.md` — 音频-LLM CPT
- `references/text-lm-rl.md` — 文本 LM/音频 LLM RL 后训练（RLHF/GRPO，可选）

## scripts（标准模板）
见 `scripts/*.tmpl`，复制到 `${WS_DIR}/` 按当前模型/语料替换占位。模板已规避多数踩坑（set_to_none=False、gradient_as_bucket_view=False、expandable_segments、autocast、grad-ckpt）。`run_env.sh.tmpl` 的 `WS_DIR` 已自动指向 `training-ws/<模型名>-cpt/`；`timing_table.py.tmpl` 用于用时表（核心原则 9）；`robust_download.sh.tmpl` 用于阶段 2 源探测/可靠下载（#88–#90）；`check_ascend_kernels.py.tmpl` 用于库级 kernel readiness gate（检查 fla/causal_conv1d/mamba-ssm 是否解析到 Ascend 实现，核心原则 12）。

按范式选模板：文本 LM → `prepare_data.py.tmpl`+`cpt_train.py.tmpl`(+fsdp/mp)；**Encoder MLM** → `prepare_data.py.tmpl`+`cpt_mlm.py.tmpl`+`eval_mlm.py.tmpl`；**Seq2Seq** → `prepare_data_seq2seq.py.tmpl`+`cpt_seq2seq.py.tmpl`+`eval_seq2seq.py.tmpl`；扩散 → `prepare_generative_data.py.tmpl`+`cpt_diffusion.py.tmpl`；音频 → `cpt_audio_llm.py.tmpl`。
