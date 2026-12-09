# 自定义算子结构化验收契约

每个自定义算子必须在 `adaptations/<model>/operators/<operator>/acceptance.json` 保存验收证据。布尔值只能来自实际命令结果，不能由 Agent 根据文字描述推断。

```json
{
  "contract_version": 1,
  "operator": "example_op",
  "search": {
    "torch_npu_native_interface_found": false,
    "torch_npu_native_evidence": "已检查的 torch_npu 版本、API 和源码位置",
    "torch_npu_composed_implementation_used": false,
    "community_existing_implementation_found": false,
    "community_candidates_reviewed": true,
    "community_report": "operators/example_op/community_search.json"
  },
  "reference": {
    "implementation_source": "operators/example_op/reference/upstream.cu",
    "golden_implementation": "operators/example_op/scripts/golden.py"
  },
  "build": {
    "shared_library": "operators/example_op/build/libexample_op.so",
    "registered_op": "torch.ops.npu.example_op",
    "load_passed": true,
    "registration_passed": true
  },
  "validation": {
    "pretrained_weights": true,
    "sample_count": 50,
    "golden_passed": true,
    "dtype_coverage_passed": true,
    "shape_coverage_passed": true,
    "non_contiguous_passed": true,
    "stream_consistency_passed": true,
    "thresholds_passed": true,
    "dtypes": ["float32"],
    "shapes": ["[2, 16, 128]", "[1, 1, 128]"],
    "repeat_calls": 50,
    "metrics": {
      "max_abs_error": 0.00001,
      "mere": 0.00001,
      "mare": 0.0001
    }
  },
  "integration": {
    "enabled": true,
    "fallback_used": false,
    "invocation_count": 50
  }
}
```

社区报告必须由下面的全量搜索命令生成：

```bash
python scripts/search_operator_communities.py \
  --verify-sources \
  --source-progress \
  --operator example_op \
  --query aten::example_op \
  --query example_op \
  --query "example reduction" \
  --output adaptations/<model>/operators/example_op/community_search.json
```

默认搜索用于快速获取候选。`--verify-sources` 枚举 [Ascend](https://gitcode.com/Ascend) 和 [CANN](https://gitcode.com/cann) 的公开仓库，固定每仓默认分支提交，逐页核对 Git 目录树和 blob 哈希，对全部 Git 跟踪文件应用同一组关键词。扫描范围以清单和固定提交为准。Git 子模块指针单独记录，Git LFS 跟踪的文件按仓库内的指针内容扫描。子模块和 LFS 指向的外部内容须另有覆盖证据。归档内容以其 Git blob 原始字节为扫描范围。

`--verify-repositories` 保留索引查询和 HEAD 差异核验，适合发现候选。自研入口要求 `--verify-sources` 的完整报告，并逐项排除可复用候选。文件、目录树或仓库枚举失败时保留 `search_incomplete`。

如已配置进程级 `GITCODE_TOKEN`，仓库清单和版本查询走 GitCode 授权的 OpenAPI，代码搜索仍走独立的索引接口。默认同一主机每秒至多启动一次请求，多个 worker 共用间隔。HTTP 429 按 `Retry-After` 退避，服务端未给出有效时间时使用指数退避。较长的冷却会记入本轮审计，待配额恢复后续跑。

每轮 `--verify-sources` 重新枚举公开仓库并读取默认分支 HEAD，报告记录各仓的提交和核对时间。新版 HEAD 按其目录树扫描，哈希相同的子树和文件可以跨提交、仓库和算子复用。短语指纹能证明关键词未出现时直接记录未命中，可能命中时读取固定版本的文件精确确认。新增仓库、变更对象和证据不足的查询都由本轮处理。

证据默认保存在 `.cache/operator-source-scan.sqlite3`，也可用 `--source-checkpoint` 指定共享路径。库中保存目录元数据、短语指纹和匹配证据。匹配证据按匹配算法和 Python Unicode 数据版本复用。续跑同一算子时保留相同模式及查询，加 `--resume-report <上轮报告>`，脚本核对 HEAD 和匹配版本后复用完整的仓库记录。报告分别统计目录对象、文件读取、指纹排除和复用数量。

### 构建和复用紧凑索引

在独立构建机准备固定提交的浅层或裸 Git 仓库。构建命令通过 Git 批量读取并校验对象，每个 Git 哈希只建一次索引。重复提供 `--snapshot` 可合并多个仓库。发布目录中包含清单和按哈希前缀划分的压缩分片，适合用作开源仓库的 Release 附件。

```bash
python scripts/build_gitcode_source_index.py \
  --snapshot https://gitcode.com/cann/ops-cv "$INDEXED_COMMIT" "$SNAPSHOT_REPO" \
  --output "$INDEX_PACKAGE_DIR"
```

首次覆盖两个社区时，依次固定清单、逐仓构建与全量合并。保留清单和逐仓分片，用同一份清单重跑采集可续用已完成仓库。合并必须覆盖清单中的每一仓，并跨仓按 Git 对象去重。此流程在独立构建机运行。

```bash
python scripts/pin_gitcode_source_inventory.py --output "$BUILD_DIR/inventory.json"
python scripts/collect_gitcode_source_indexes.py \
  --inventory "$BUILD_DIR/inventory.json" --packages "$BUILD_DIR/repositories" \
  --scratch-dir "$BUILD_SCRATCH" --workers 8
python scripts/merge_gitcode_source_indexes.py \
  --inventory "$BUILD_DIR/inventory.json" --packages "$BUILD_DIR/repositories" \
  --scratch-dir "$BUILD_SCRATCH" --output "$INDEX_PACKAGE_DIR" --prefix-chars 1
```

下载并解包 Release 分片后，从可信发布渠道取得 `manifest.json` 的 SHA-256，再导入本地检查点。导入会核对清单摘要、分片摘要、匹配版本和 Git 树对象。一份包成功导入后，后续模型任务直接使用同一个检查点。

```bash
python scripts/import_gitcode_source_index.py \
  --package "$INDEX_PACKAGE_DIR" \
  --manifest-sha256 "$TRUSTED_MANIFEST_SHA256" \
  --source-checkpoint .cache/operator-source-scan.sqlite3
```

也可以在 `--verify-sources` 命令中同时传入 `--source-index "$INDEX_PACKAGE_DIR"` 和 `--source-index-sha256 "$TRUSTED_MANIFEST_SHA256"`。已导入的清单会跳过重装。若无 `GITCODE_TOKEN`、遭遇匿名 API 429 限流或处于离线环境，可追加 `--offline-index`，直接基于已校验 SHA-256 的索引包清单和固定提交完成全仓扫描，无需访问 GitCode 仓库枚举与 HEAD 接口。适配机可用 `--source-checkpoint` 将 SQLite 放在本地盘，减少共享文件系统上的随机读取。新版指纹优先压缩小文件，并覆盖更大的 Git blob。常用短别名有额外的精确出现标记。可能命中、指纹不可用或新哈希仍按固定提交读取源码。联网模式每轮照常枚举仓库并核对 HEAD。

最终验收

```bash
python scripts/check_operator_acceptance.py --adapt adaptations/<model>
```

检查失败时不得进入 benchmark，也不得回报 `operator_gap_fixed`。

## 从复现到回传

新任务按算子目录记录 `operator_gap.json`。只在真实 NPU 调用或最小复现确认缺口后写入正式工件。待确认的线索可以留在 profiling 报告里。

```json
{
  "contract_version": 1,
  "operator": "example_op",
  "model_id": "org/model",
  "stage": "adaptation",
  "kind": "unsupported",
  "callsite": "model.py:58",
  "command": "uv run --no-sync --extra ascend python repro_example_op.py",
  "device": "npu:0",
  "inputs": [{"dtype": "float32", "shape": [2, 16], "layout": "contiguous"}],
  "environment": {"profile": "ascend-910c-current", "python": "3.11.14", "torch": "2.10.0", "torch_npu": "2.10.0", "cann": "9.0.0"},
  "evidence": ["operators/example_op/before.log"]
}
```

性能缺口使用 `stage=optimization` 以及 `kind=cpu_fallback` 或 `kind=performance`，同时记录指向本地 JSON 测量结果的 `baseline.artifact` 和 `baseline.wall_clock_s`。派发前运行：

```bash
python scripts/check_operator_gap.py --adapt adaptations/<model> --operator example_op
```

### 生成前检查

所有算子缺口任务都先完成原生和社区判定。只在确认需要自研时，把以下证据写入 `operators/<op>/generation_ready.json`，并在同步 CANNBot 和启动 Architect 前运行同一检查。

```bash
python3 scripts/check_operator_generation.py --adapt adaptations/<model> \
  --operator example_op --model-id org/model --stage adaptation
```

| 字段 | 内容 |
| --- | --- |
| `contract_version`, `model_id`, `operator`, `stage` | 版本为 `1`。模型、阶段和算子须与派发任务及 `operator_gap.json` 一致。 |
| `gap_sha256`, `community_report_sha256` | `operator_gap.json` 和同目录 `community_search.json` 的文件 SHA-256。报告更新后需复核受影响的证据。 |
| `reproduction_artifact` | 本次复现 JSON 的路径。记录 `contract_version=1`、`model_id`、`operator`、`stage`、`gap_sha256` 及原缺口的 `command`、`callsite`、`device`。`outcome` 对应原缺口的 `kind`。`exit_code` 和 `log` 来自实际执行。硬缺口需记录目标调用实际返回的不支持错误 `operator_error`。复现脚本捕获该错误后正常退出时，额外写 `failure_captured=true`。性能复测以零退出记录，并保存 `trace`。CPU 回退另填实测 `fallback_tag`，值为 `explicit_cpu_fallback` 或 `npu_to_cpu_and_cpu_compute`。 |
| `native_probes` | `torch_native` 和 `torch_npu` 各一项，记录所查 `api`、`disposition="rejected"`、排除 `reason` 和本地 `log`。没有等价 API 时，`api` 记录实际查过的接口或系列。 |
| `community_candidates` | 完整 `--verify-sources` 报告中每个不同的 `(repository, revision, path, blob_sha)` 对应一项。记录同样的四个定位字段及 `disposition="rejected"`、`reason`、本地 `evidence`。同一文件的多个关键词命中合并为一项。完整报告零命中时填 `[]`。多项可以共用一份包含逐项结论的核查记录。 |
| `reference` | `implementation_source`、`golden_implementation`、`call_contract` 分别指向原实现、精度对照实现和模型的实际调用契约。 |

生成准备工件的引用均相对 adaptation 目录，并位于对应的 `operators/<op>/` 下。性能缺口的 `baseline.artifact` 沿用原缺口字段，可放在该 adaptation 内其他目录。基线 JSON 必须记录同一模型和算子，并与缺口报告的实测 `wall_clock_s` 一致。检查器校验提交的工件，复现和探测命令由 adaptation 的 Ascend 环境执行。

生成前检查通过后才能同步 CANNBot。适配阶段的硬缺口以 `blocked_by_operator_gap` 进入排查，原 adapter 集成补丁后必须重跑原 NPU 调用、通过验收并完成 Adaptation，流程才会进入 Benchmark。

### 原模型验收

每个新缺口要有同目录的 `acceptance.json`，其中 `contract_version=1`，并与缺口报告的 `model_id`、`operator`、`stage` 一致。所有工件路径均相对于 adaptation 目录。原 caller 完成验证后记录以下字段：

| 字段 | 内容 |
| --- | --- |
| `method` | `torch_native`、`torch_npu`、`gitcode_community`、`ascend_community` 或 `cannbot`。 |
| `resolution` | `implementation` 记录实际 API 或实现。社区复用额外记录源码 `revision`。 |
| `validation` | `artifact` 指向实际测量 JSON。JSON 包含 `model_id`、`operator`、`command`、`log` 与 `metrics`。`thresholds` 为按指标名索引的边界，例如 `{"max_abs_error":{"max":0.0001}}`。 |
| `integration` | `artifact` 指向原模型调用证据 JSON，包含 `model_id`、`operator`、`command`、`log`、`backend="npu"`、`implementation`、`invocation_count` 和 `fallback_count=0`。性能缺口和 CANNBot 自研需要至少 50 次实测调用。 |
| `integration.baseline_artifact` | 性能缺口必填，指向独立基线 JSON。两路证据包含相同的 `model_id`、`operator`、`comparison_id`、`sample_count`（至少 50）和 `pretrained_weights=true`，分别记录 `replacement_enabled=false/true`、NPU 后端、执行命令、日志及实测 `wall_clock_s`。 |

CANNBot 自研沿用前文的搜索、参考实现、构建和覆盖字段，另外记录 `build.cannbot_commit` 和 `build.command`。社区搜索失败时保留缺口工件，等待恢复。正式完成检查可以使用 `--stage adaptation|benchmark|optimization`，并通过 `--model-id` 校对工件归属。单算子回报前可追加 `--operator <op>`，看板完成检查会覆盖阶段相关的全部算子。仅含社区搜索报告的目录无需生产自研算子清单。
