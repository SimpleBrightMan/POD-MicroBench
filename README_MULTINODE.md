# POD-MicroBench 多机测试交接

在共享盘的主节点依次跑 **2 机 EP16、4 机 EP32、8 机 EP64**，每机 8 卡。交付每个 EP、每种传输方式下的**单卡上行有效带宽（GB/s）**。EP64 需要在相同负载下分别比较 MTE 和 URMA 的分组与不分组。每个 EP 的正式测试用一个作业提交所有模式和 case，复用同一批链路。

**本轮交付只接受新版本结果。** 更新 main 后重新构建原生扩展，记录提交号。使用新的输出目录，检查每份 `run.json` 的 `peer_round_abi == 2`、`submission == "npu-graph"` 和 `end_barrier == "syncall-mte-epoch-syncall"`。旧版的带宽分母未包含每次通信的全 EP 结束屏障。接手会话负责以下三种多机规模并合并为一张表格文件。

## 1. 测什么

| 节点数 / EP | 默认模式 | URMA 每 rank 的通信 AIV | 首轮 case 数 |
|---|---|---:|---:|
| 2 / 16 | `mte`、`urma` | 15 | 1,485 |
| 4 / 32 | `mte`、`urma` | 31 | 1,485 |
| 8 / 64 | 首轮 MTE、MTE 分组、URMA 不分组、URMA 单核排空；后续按条件加单 rank 和半区同步 | 32 | 1,188 |

数量假设队列深度支持所选门限。EP64 的 URMA 各模式固定每 **16 WQE/commit**（尾批照常提交）；EP16/32 默认扫 8、16、32、64。EP64 由 31 个 AIV 各管两个 peer，一个 AIV 管一个；7 个机内 peer 用 fullmesh，56 个机外 peer 按 42/14 分到 6/2 口 CLOS。

- **每卡 BS** 取 1、8、16、32、64、**2048、4096**，每个 BS 均覆盖 TopK 6、8、12、16。
- **单次远端写入量**取 1、1.5、2、3、3.5、4、5、6、8、10、12 KiB，1 KiB = 1024 B。命令行 `--bytes` 的单位是字节。
- **每卡分派数 T = BS × TopK**。原有 20 个 T 为 `6 8 12 16 48 64 96 128 192 256 384 512 768 1024 12288 16384 24576 32768 49152 65536`。再加入下表各 EP 的 7 个补点。相同 T 复用同一个整数路由，`cases.jsonl` 的 `aliases` 保留原始组合。

| 大 BS | TopK 6 | TopK 8 | TopK 12 | TopK 16 |
|---|---:|---:|---:|---:|
| 2048 | 12288 | 16384 | 24576 | 32768 |
| 4096 | 24576 | 32768 | 49152 | 65536 |

### 1k～12k 次单卡发送补点

k = 1024 次。固定 TopK8，选择最接近目标出卡次数的整数 BS。目标为 1k、2k、4k、6k、8k、10k、12k；计算依据为 T × (EP−1)/EP。以下各列为实际传给 `--total` 的 T，默认全量运行已包含。

| EP | 1k | 2k | 4k | 6k | 8k | 10k | 12k |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1096 | 2184 | 4368 | 6552 | 8736 | 10920 | 13104 |
| 32 | 1056 | 2112 | 4232 | 6344 | 8456 | 10568 | 12688 |
| 64 | 1040 | 2080 | 4160 | 6240 | 8320 | 10400 | 12480 |

各 EP 均测 27 个不同乘积。验收时对每份 `cases.jsonl` 检查这 7 个 T 与全部 11 个包长，并以每 rank 的 `sum(core_calls)` 核对实际次数（同一负载下 rank 间相差至多一次）。单机独立 QP 双核和纯 6 口模式由单机入口覆盖，多机继续使用机内 mesh、机间 6/2 口。

### 自适应条件与实际屏障

指标取每个 case 的实测 `mean_card_payload_GBs`。默认阈值 **3%**，通过 `--plateau-pct` 调整。一次建链，最多三轮性能 sweep。每轮结束后 rank 0 根据实测带宽选择下一轮并广播名单，避免各 rank 排入不同的同步 kernel。

每档 MTE 槽位内部依次尝试连续写 8、16、32 次后轮转 peer，合并发送顺序相同的档位。各 rank 共用同一个获胜粒度，按全体 rank 平均带宽选优，再做槽位复测决策。EP64 分组时先轮转完组内 peer，排空后再轮转组外 peer。Excel 中每个槽位只展示最快实测值。复核粒度及各 rank 计时可查看 `cases.jsonl` 的 `mte_rotation` 和 `rotation_trials`。

- **MTE**：按全体 rank 的最小 UB 容量，按单次写字节数选择能容纳的最大 6/4/2 槽。首轮对每个点分别找「同发射次数、小包长」和「同包长、少发射次数」的已测候选，取带宽最高的候选作参考。大点增益 ≤3%（含下降）才降低一档重测。若四槽相对同一 case 六槽仍未提升超过 3%，再测两槽。最小点没有更小参照时保留首轮结果。两种 MTE 调度分别判定。手工只测一档可用 `--mte-slots 2|4|6`。
- **EP64 URMA**：0–31 和 32–63 各为一个半区。首轮对同一 T、包长测 `urma`（两条 SQ 交错提交）和 `urma-group32`（单核先排空半区内的 CQ）。二者相对带宽差的**绝对值** ≤3% 时，才测 `urma-rank-group32`；若它与前一档单核排空也相差 ≤3%，再测 `urma-half-group32`。增幅或降幅超出阈值都停止升级。单独点名一种模式即可直接测该模式。
- **rank 软同步**：同半区的本核数据排空后，所有 32 个 AIV 各做一次 atomicAdd，空负载的核也参加。计数初值为 1，第 e 次屏障等待条件为 `counter <= e × 32`，每次未满足等待 64 个 SystemCycle 再读。第一次到 33 释放，整段运行复用单调递增计数。
- **半区同步**：完成上述 rank 内到齐后，每 rank 的一个 AIV 通过 MTE3 向本半区另外 31 个 rank 的独立缓存行发送该轮 epoch。它等到本地 31 个入站槽均达到本轮 epoch 后，发布本 rank 的放行标记，各核才开始跨半区发送。控制区和 payload 分开，flag 流量只计入耗时。

## 2. 从共享目录启动

首次测试重新编译扩展（本次改变了 kernel ABI）。检查 `run.json.urma_sq_policy` 为 `ub-batch-tail-so`。所有 URMA 对照共用 owner、EID、QP、WQE/CQE 策略和 payload 布局。每种模式都需要全 EP 的 MTE 映射来交换结束 flag，torch_npu 需要支持 `torch.npu.NPUGraph`。

在节点 0 的**宿主机**打开 Bash，进入所有主机及目标容器都能以相同绝对路径读写的工程根目录，使用带 `urma-group32` 的版本。记录 `git rev-parse HEAD`。每台机器需要兼容的 Ascend950 POD、CANN、torch/torch_npu、PyBind11、带 MegaMoE 的 DeepEP，控制面使用 Gloo，前置 all-reduce 使用 HCCL。主节点需能免密 SSH 到其余节点。

```bash
# 在共享仓库根目录设置。路径按实际宿主机或容器内环境填写。
PY_BIN=/home/tpr/envs/deepep/bin/python
COMMON=(--python "$PY_BIN" --cann /home/tpr/cann)
REPORT_PY=("$PY_BIN")
# 容器运行时设置 CONTAINER_NAME（如 deepep_test），同时用于离线合并。
if [[ -n ${CONTAINER_NAME:-} ]]; then
    COMMON+=(--container "$CONTAINER_NAME")
    REPORT_PY=(docker exec -w "$PWD" "$CONTAINER_NAME" "$PY_BIN")
fi
# wheel 使用外部 SHMEM SDK 时，在这里指定与 wheel 匹配的 SDK：
# export SHMEM_ROOT=/path/to/shmem-sdk

bash run_multinode.sh --help
git rev-parse HEAD
```

启动器默认按其 `hosts` 数组取前 N 台，第一台应为当前机器。换集群时给每条命令追加对应节点数的 `--hosts` 和各节点可访问的 `--master-addr`，放在分隔符 `--` 前。例如二机用 `--hosts root@node0,root@node1 --master-addr 10.0.0.10`。Python 可填可执行文件或环境目录，CANN 可填安装目录或实际的 `set_env.sh`。容器模式在所有机器（含节点 0）用 `docker exec`。

默认 torchrun 占 29600，SHMEM 占 29630 和 29632；可用 `--master-port`、`--shmem-port` 更改。启动器默认设置 HCCL 设备端口范围 34000–34127、主机端口范围 34200–34327、`HCCL_OP_EXPANSION_MODE=AIV`。遇到端口冲突，选择各节点可用的范围。建议记录开跑时及测试期间的 `npu-smi info`，标记同卡其他任务。

最大 case 每卡发送与接收各预留 768 MiB，payload 窗口合计 **1.5 GiB**。所有模式额外预留 2 MiB 控制区。全 EP 的结束轮次和入站 flag 与 EP64 的半区屏障各用独立缓存行。超过 1 GiB 时使用通用 MTE SHMEM Runtime。前置 Exp 另需两块 20000 × 30000 的 FP32 张量，合计 4.8 GB。

## 3. 先校验，再跑性能

在同一个 Bash 中使用上节的 `COMMON`。第一次执行会在节点 0 构建原生扩展。更新过代码、CANN 或 Python 后重新构建；旧扩展无法执行 `urma-group32`。

```bash
# 开启失败即停；使用默认节点顺序时可直接执行本段。
set -e
SMOKE=(--verify-only --total 6 12288 65536 --bytes 1536 12288 --batch 16)
bash run_multinode.sh 2 "${COMMON[@]}" -- "${SMOKE[@]}"
bash run_multinode.sh 4 "${COMMON[@]}" --skip-build -- "${SMOKE[@]}"
bash run_multinode.sh 8 "${COMMON[@]}" --skip-build -- "${SMOKE[@]}"

# 把本次 3 份性能结果放在一个新的共享目录，避免混入历史重复作业。
combined=$(mktemp -d "$PWD/results/suite-XXXXXXXX")
for nodes in 2 4 8; do
    bash run_multinode.sh "$nodes" "${COMMON[@]}" --skip-build -- --output "$combined"
done
"${REPORT_PY[@]}" report_xlsx.py "$combined"/ep*-* -o "$combined/EP16-EP32-EP64.xlsx"
```

正确性作业不按带宽筛选，逐字检查所有可执行的候选深度与同步模式。上例覆盖稀疏边、两档大 BS 和最大窗口。六槽及队列均可用时，EP16/32/64 应分别验证 24、24、60 个变体。

每个性能 sweep 提前录制通信图，执行一次 HCCL all-reduce、一次 `torch.npu.synchronize()` 和 20 次 Exp 后异步回放整张图。每个候选连续 20 次通信，前 10 次预热，后 10 次计时。每次通信结束前在设备端执行 SyncAll、全 EP 互发 flag、等待本地收齐、SyncAll。屏障计入耗时，flag 字节不计入 payload。整图结束后才回读控制区。检查 `run.json.passes` 中每轮的 `end_epoch` 等于截至该轮的累计 `trials × 20`，逻辑 case 数仍按 `count` 统计。

单独复查 EP64 大 BS 对照可执行：
```bash
bash run_multinode.sh 8 "${COMMON[@]}" --skip-build -- \
  --mode urma urma-group32 urma-rank-group32 urma-half-group32 --total 12288 16384 24576 32768 49152 65536 --bytes 4096 --batch 16
```

可在有 Python 的节点离线核对计划：
```bash
python bench.py --plan --ep 64 --rank 0 --total 65536 --bytes 12288 --batch 16
```
此时每卡有 63 × 1024 = **64,512** 次远端写。不分组与分组的 `phase_calls` 分别为 `[64512]`、`[31744, 32768]`，均有 4,032 个满 16 条的 SQ 门铃。离线计划标注首轮或条件候选，实际测量清单以 `run.json.order` 为准。

## 4. 验收与最终交付

每次性能作业都会由 rank 0 在本次 `ep*-时间戳/` 下自动生成 `bandwidth.xlsx`；正确性作业在 `verify-ep*-时间戳/` 下生成 `verification.xlsx`。实际运行测试的 Python 环境需要 openpyxl（`python -m pip install -r requirements-report.txt`）。

三个 EP 都完成后，在共享工程根目录用以下命令生成合并交付版。三个变量填写本次选定的性能结果子目录（含 `run.json` 和 `cases.jsonl`），合并不占用 NPU：

```bash
python report_xlsx.py "$EP16_RUN" "$EP32_RUN" "$EP64_RUN" -o results/EP16-EP32-EP64.xlsx
```

合并版在「分组对比」「不分组对比」中提供四项输入、最快配置、红蓝胜负色和缺测近邻参考。参考行列明实际来源的 EP、分组、乘积、字节及链路；计算分组收益时选标为「实测」的配对点。

「MTE槽位汇总」将三个 EP 的 MTE 最快实测带宽收在一张表里，按单卡发射次数和单次写入量查值。EP64 分组与不分组独立比较。各格以颜色和文字标出最快槽位，展开行可查各档带宽与未测项。

记录启动器打印的节点日志目录和 Workbook 路径。上面全量批次的结果位于 `$combined/ep*-时间戳/`，含 `bandwidth.xlsx`、`COMPLETE`、`run.json`、`cases.jsonl`、`summary.csv`。失败时从报错节点的日志定位。正确性作业以所有节点成功退出及 `node0.log` 的校验通过行验收。

按 `run.json.passes` 检查各轮实测数量，`order` 中每项依次是模式、T、字节数、门限、槽数（URMA 槽数字段为 0）。`candidates` 是容量筛选后的全集，`unmeasured` 记录未触发复测的候选及原因。逐轮复测的前项、参考项、实测带宽和变化百分比在 `cases.jsonl.trigger`。Excel 的 MTE 数据格按六槽紫、四槽绿、两槽橙着色，S 列注明同点最快的实测 MTE 槽数。EP64 分组页按单核排空、rank 同步、半区同步分行；未触发的同步档若借用其他模式作参考，会在来源分组列标明。只有标为实测的行可用于归因。

1. 对每个完整性能作业核对 `COMPLETE` 的 case 数、`run.json.order` 的长度及两份结果的数据行数。3 个 EP 首轮都要覆盖上表的相应基础模式和新增单卡发射次数补点、两档大 BS、四种 TopK、11 种包长。门限因队列容量被跳过时记录 `run.json.skipped` 及 `min_sq_cq`。EP32/64 的指定 URMA 分工分别要求至少 31/32 个 AIC，缺少的模式标为未测。
2. 每个 case 应有 EP 个 rank，每个 rank 有 10 个正的有限耗时。EP64 的分组与不分组按 `(T, bytes_per_call, doorbell_batch)` 配对，在每个 rank 对比 `core_calls`、`path_bytes`、`wqes_per_doorbell`，这三项应相等。队列深度不足时，两种 URMA 模式复用相同通道，支持的配对门限也应相同。
3. **单卡上行 GB/s**直接取 `summary.csv` 的 `mean_card_payload_GBs`。可从 `cases.jsonl` 独立复算：每卡的 `sum(path_bytes.values()) / (1000 × mean(times_us))`，然后取各卡算术平均。每轮 rank 极差和 10 轮极差均值分别见 `round_range_us` 和 `mean_range_us`。`aggregate_payload_GBs` 使用所有发送字节及最慢 rank 的耗时，是另一项指标。
4. 交付一份 **xlsx**：EP16、EP32、EP64 各两张表（MTE / URMA）。行放单卡实际发射次数（每 rank 的 `sum(core_calls)`），列放每次载荷 KiB，值放单卡上行 GB/s。小 T 时各卡发射数可能相差 1，在行标签显示实测范围，同时保留 BS × TopK。URMA 按门铃门限分块，EP64 的 MTE 和 URMA 各自将分组与不分组并列对照；相同 T 的 BS/TopK 别名随结果保留。按同一包长、次数和门铃比较，并附各 EP 原始结果目录及运行版本。
