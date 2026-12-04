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

续跑时保留相同的模式、`--operator` 和 `--query` 参数，加上 `--resume-report <上轮报告>`，并把 `--output` 指向本轮报告。脚本重新枚举仓库、核对默认分支 HEAD，只复用版本一致且证据完整的记录。`--verify-sources` 默认共用 `.cache/operator-source-scan.sqlite3` 中的已验证匹配证据，同一 blob 在不同仓库出现时复用已有结果。可用 `--source-checkpoint` 指定其他位置。检查点只保存匹配结果，源码按需读取。报告包含仓库复用数、文件覆盖数、blob 实际读取数和缓存命中数。

进入自研前先校验搜索报告。

```bash
python scripts/check_operator_acceptance.py --adapt adaptations/<model> --operator example_op \
  --community-report operators/example_op/community_search.json
```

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

每个新缺口要有同目录的 `acceptance.json`，其中 `contract_version=1`，并与缺口报告的 `model_id`、`operator`、`stage` 一致。所有工件路径均相对于 adaptation 目录。原 caller 完成验证后记录以下字段：

| 字段 | 内容 |
| --- | --- |
| `method` | `torch_native`、`torch_npu`、`gitcode_community`、`ascend_community` 或 `cannbot`。 |
| `resolution` | `implementation` 记录实际 API 或实现。社区复用额外记录源码 `revision`。 |
| `validation` | `artifact` 指向实际测量 JSON。JSON 包含 `model_id`、`operator`、`command`、`log` 与 `metrics`。`thresholds` 为按指标名索引的边界，例如 `{"max_abs_error":{"max":0.0001}}`。 |
| `integration` | `artifact` 指向原模型调用证据 JSON，包含 `model_id`、`operator`、`command`、`log`、`backend="npu"`、`implementation`、`invocation_count` 和 `fallback_count=0`。性能缺口和 CANNBot 自研需要至少 50 次实测调用。 |
| `integration.baseline_artifact` | 性能缺口必填，指向独立基线 JSON。两路证据包含相同的 `model_id`、`operator`、`comparison_id`、`sample_count`（至少 50）和 `pretrained_weights=true`，分别记录 `replacement_enabled=false/true`、NPU 后端、执行命令、日志及实测 `wall_clock_s`。 |

CANNBot 自研沿用前文的搜索、参考实现、构建和覆盖字段，另外记录 `build.cannbot_commit` 和 `build.command`。社区搜索失败时保留缺口工件，等待恢复。正式完成检查可以使用 `--stage adaptation|benchmark|optimization`，并通过 `--model-id` 校对工件归属。单算子回报前可追加 `--operator <op>`，看板完成检查会覆盖阶段相关的全部算子。仅含社区搜索报告的目录无需生产自研算子清单。
