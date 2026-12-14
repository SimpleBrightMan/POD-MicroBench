# POD-MicroBench 多机测试交接

在共享盘的主节点依次跑 **2 机 EP16、4 机 EP32、8 机 EP64**，每机 8 卡。交付每个 EP、每种传输方式下的**单卡上行有效带宽（GB/s）**。EP64 需要在相同负载下分别比较 MTE 和 URMA 的分组与不分组。每个 EP 的正式测试用一个作业提交所有模式和 case，复用同一批链路。

## 1. 测什么

| 节点数 / EP | 默认模式 | URMA 每 rank 的通信 AIV | 全量 case 数 |
|---|---|---:|---:|
| 2 / 16 | `mte`、`urma` | 15 | 1,100 |
| 4 / 32 | `mte`、`urma` | 31 | 1,100 |
| 8 / 64 | `mte`、`mte-group32`、`urma`、`urma-group32` | 32 | 2,200 |

数量按所有 SQ/CQ 均支持门铃门限计算。MTE 每个参与的 AIC 使用一个 AIV，外发使用四个 UB 槽。URMA 在 EP64 由 31 个 AIV 各管两个 peer，一个 AIV 管一个 peer；机内 7 个 peer 用 fullmesh，机外 56 个按 42/14 分到 6 口和 2 口 CLOS。每种 URMA 模式都扫每 8、16、32、64 条 WQE 敲一次 SQ doorbell。

- **每卡 BS** 取 1、8、16、32、64、**2048、4096**，每个 BS 均覆盖 TopK 6、8、12、16。
- **单次远端写入量**取 1、1.5、2、3、3.5、4、5、6、8、10、12 KiB，1 KiB = 1024 B。命令行 `--bytes` 的单位是字节。
- **每卡分派数 T = BS × TopK**。多机默认的 20 个 T 为 `6 8 12 16 48 64 96 128 192 256 384 512 768 1024 12288 16384 24576 32768 49152 65536`。相同 T 复用同一个整数路由，`cases.jsonl` 的 `aliases` 保留原始组合。

| 大 BS | TopK 6 | TopK 8 | TopK 12 | TopK 16 |
|---|---:|---:|---:|---:|
| 2048 | 12288 | 16384 | 24576 | 32768 |
| 4096 | 24576 | 32768 | 49152 | 65536 |

**EP64 分组的含义**：rank 0–31 与 32–63 各为一个调度组，每组含四台机器。`urma` 在一个 AIV 上交错准备其负责的 SQ，同批敲门铃，最后排空。`urma-group32` 先把同组 peer 的数据提交完，包括不足一批的尾部，等本核这部分 CQ 完成后才向跨组 peer 写 WQE。只有跨组任务的核可直接开始。两项使用相同 owner、EID、QP、行区间、载荷、门铃门限和 CQE 策略。MTE 对照使用相同的两组，阶段交界处排空本核四槽。两种传输都没有组间全核或全 rank 屏障。

## 2. 从共享目录启动

首次测试先重新编译原生扩展。当前 URMA 实现将一批 WQE 在 UB 中组好，用 MTE3 发布到 SQ，仅队列本阶段最后一条 WQE 使用 SO，途中仍按原频率请求 CQE。检查性能作业的 `run.json.urma_sq_policy` 为 `ub-batch-tail-so`，分组与不分组对照使用同一份构建。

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

最大 case 每卡发送与接收各预留 768 MiB，对称窗口合计 **1.5 GiB**。超过 1 GiB 时使用通用 MTE SHMEM Runtime，用同一窗口完成全部测试。前置 Exp 另需两块 20000 × 30000 的 FP32 张量，合计 4.8 GB。各节点还需留出 profiler 的临时目录空间。

## 3. 先校验，再跑性能

在同一个 Bash 中使用上节的 `COMMON`。第一次执行会在节点 0 构建原生扩展。更新过代码、CANN 或 Python 后重新构建；旧扩展无法执行 `urma-group32`。

```bash
# 开启失败即停；使用默认节点顺序时可直接执行本段。
set -e
SMOKE=(--verify-only --total 6 12288 65536 --bytes 1536 12288 --batch 8 64)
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

正确性作业对每个 case 执行一次真实通信，逐字检查接收数据及未使用区域。上面的小测覆盖稀疏边、BS2048 × TopK6、BS4096 × TopK16 和最大窗口。容量支持时，EP16 和 EP32 的节点 0 日志应包含 `Verified all 18 selected cases`，EP64 应包含 `Verified all 36 selected cases`。

正式作业的顺序为一次 HCCL all-reduce、一次 `torch.npu.synchronize()`、20 次 Exp，然后每个 case 连续 20 次通信。前 10 次预热，后 10 次计入结果。建链和任务表 H2D 在整批提交前完成，轮间和 case 间没有显式 H2D、D2H、计时 event 或设备同步。

单独复查 EP64 大 BS 对照可执行：
```bash
bash run_multinode.sh 8 "${COMMON[@]}" --skip-build -- \
  --mode urma urma-group32 --total 12288 16384 24576 32768 49152 65536 --bytes 4096 --batch 8 16 32 64
```

可在有 Python 的节点离线核对计划：
```bash
python bench.py --plan --ep 64 --rank 0 --mode urma urma-group32 --total 65536 --bytes 12288 --batch 64
```
此时每卡有 63 × 1024 = **64,512** 次远端写。`phase_calls` 应分别为 `[64512]`、`[31744, 32768]`，两种模式均有 1,008 个满 64 条的 SQ 门铃。小负载如 T=1024 时每 peer 仅 16 条 WQE，解读门限效果时查看实际批长。

## 4. 验收与最终交付

每次性能作业都会由 rank 0 在本次 `ep*-时间戳/` 下自动生成 `bandwidth.xlsx`；正确性作业在 `verify-ep*-时间戳/` 下生成 `verification.xlsx`。实际运行测试的 Python 环境需要 openpyxl（`python -m pip install -r requirements-report.txt`）。

三个 EP 都完成后，在共享工程根目录用以下命令生成合并交付版。三个变量填写本次选定的性能结果子目录（含 `run.json` 和 `cases.jsonl`），合并不占用 NPU：

```bash
python report_xlsx.py "$EP16_RUN" "$EP32_RUN" "$EP64_RUN" -o results/EP16-EP32-EP64.xlsx
```

合并版在「分组对比」「不分组对比」中提供四项输入、最快配置、红蓝胜负色和缺测近邻参考。参考行列明实际来源的 EP、分组、乘积、字节及链路；计算分组收益时选标为「实测」的配对点。

记录启动器打印的节点日志目录和 Workbook 路径。上面全量批次的结果位于 `$combined/ep*-时间戳/`，含 `bandwidth.xlsx`、`COMPLETE`、`run.json`、`cases.jsonl`、`summary.csv`。失败时从报错节点的日志定位。正确性作业以所有节点成功退出及 `node0.log` 的校验通过行验收。

1. 对每个完整性能作业核对 `COMPLETE` 的 case 数、`run.json.order` 的长度及两份结果的数据行数。3 个 EP 都要覆盖上表的相应模式、两档大 BS、四种 TopK、11 种包长。门限因队列容量被跳过时记录 `run.json.skipped` 及 `min_sq_cq`。EP32/64 的指定 URMA 分工分别要求至少 31/32 个 AIC，缺少的模式标为未测。
2. 每个 case 应有 EP 个 rank，每个 rank 有 10 个正的有限耗时。EP64 的分组与不分组按 `(T, bytes_per_call, doorbell_batch)` 配对，在每个 rank 对比 `core_calls`、`path_bytes`、`wqes_per_doorbell`，这三项应相等。队列深度不足时，两种 URMA 模式复用相同通道，支持的配对门限也应相同。
3. **单卡上行 GB/s**直接取 `summary.csv` 的 `mean_card_payload_GBs`。可从 `cases.jsonl` 独立复算：每卡的 `sum(path_bytes.values()) / (1000 × mean(times_us))`，然后取各卡算术平均。每轮 rank 极差和 10 轮极差均值分别见 `round_range_us` 和 `mean_range_us`。`aggregate_payload_GBs` 使用所有发送字节及最慢 rank 的耗时，是另一项指标。
4. 交付一份 **xlsx**：EP16、EP32、EP64 各两张表（MTE / URMA）。行放单卡实际发射次数（每 rank 的 `sum(core_calls)`），列放每次载荷 KiB，值放单卡上行 GB/s。小 T 时各卡发射数可能相差 1，在行标签显示实测范围，同时保留 BS × TopK。URMA 按门铃门限分块，EP64 的 MTE 和 URMA 各自将分组与不分组并列对照；相同 T 的 BS/TopK 别名随结果保留。按同一包长、次数和门铃比较，并附各 EP 原始结果目录及运行版本。
