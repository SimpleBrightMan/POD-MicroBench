# POD-MicroBench

Ascend950 POD 上的 MegaMoE **均衡路由通信微基准**。每个 rank 从本地 GM 向其他 rank 写数据，MTE 走 GM → UB → peer GM，URMA 由 AIV 写 Hcomm SQ 的 WRITE WQE。每次远端 DataCopy 或每条 WQE 的有效载荷恰好等于所选字节数。测试范围是通信提交与完成，未包含路由计算、GEMM、量化、接收方消费或 combine 归约。

## 测试矩阵

对比页的 T、U 列显示一次调用中每对不同 rank 的单向写次数和有效字节。每个源 rank 有 T = BS × TopK 份分派，每个目的 rank 分得 ⌊T/EP⌋ 或 ⌈T/EP⌉ 份，每份对应一次所选字节数的远端写。本卡分派排除在上行统计之外。多条链路或多个通信核共同分担同一份外发数据总量。

| 项 | 默认取值 |
| --- | --- |
| 每 rank 的 BS | EP4/8 覆盖至 4096。所有 EP 均覆盖 BS 2048、4096 各自的四种 TopK |
| TopK | 6、8、12、16 |
| 每次写的 KiB（1024 B） | 1、1.5、2、3、3.5、4、5、6、8、10、12 |
| EP | 4、8、16、32、64，EP4 在单机选 4 卡，其余每机 8 卡 |
| URMA 每 peer 每轮 WQE | EP64 固定 16，其他 EP 扫 8、16、32、64。单机按路径权重和独立 QP 数量分摊，每 QP 每轮敲一次门铃，尾批按实际条数提交 |
| 每个 case | 连续提交 20 次通信 kernel，前 10 次预热，后 10 次用于统计 |

保留原负载及 BS/TopK 别名，并按单卡实际出卡写次数在 1k、2k、4k、6k、8k、10k、12k 附近补点（k=1024，取 TopK8 下最近的整数 BS）。EP4/8 分别有 21/23 个 T，多机各 27 个。EP4/8 的三种物理链路独立启动，在各自作业中同时测 MTE、基础及双倍 URMA owner，MTE 复测仍按 6/4/2 自适应。

| 模式 | 建链与核分工 |
| --- | --- |
| `mte` | SHMEM 自动选择机内 fullmesh、机间 CLOS。每核按本次包长分配 6/4/2 个 UB 槽，跨 peer 轮转，复用单槽前等待对应 MTE3 完成。每个核的写次数相差至多 1。 |
| `mte-group32`（仅 EP64） | 与 `mte` 使用相同的核分工和链路。每核先处理同一 32-rank 组的 peer，排空自己的 MTE 流水，再处理跨组 peer。组内含跨机器通信，物理路径仍由 SHMEM 选择。 |
| `urma-mesh` / `urma-mesh-x2`（EP4/8） | 仅为 URMA 建 fullmesh 通道。每 peer 一或两条独立 QP，对应一或两个 AIV；双核每个 SQ 的门铃粒度减半。 |
| `urma-clos6` / `urma-clos6-x2`（EP4/8） | 纯 6-port CLOS，单独建链；核数、QP 数与纯 mesh 相同。 |
| `urma-hybrid` / `urma-hybrid-x2`（EP4/8） | 每个 peer 基础 2 个 owner（mesh、CLOS6 各一），双倍 4 个 owner（每路径两个）。EP4 的 mesh:CLOS6 写次数约 1:2，EP8 为 1:1。 |
| `urma`（EP16/32/64） | 机内逐 peer 匹配直接 mesh 边。机间按 rootinfo 中声明的 6 口和 2 口 EID 选择两组 CLOS 端点。每个远端八卡节点分配 6/2 个 peer，双端映射一致。EP64 每 rank 对机外 56 个 peer 的分配为 42/14。 |
| `urma-rank-group32`（仅 EP64） | 本核排空同组 CQ 后，32 个 AIV 在本 rank 做 atomicAdd 软同步，轮询间隔 64 SystemCycle。 |
| `urma-half-group32`（仅 EP64） | 本 rank 的 AIV 到齐后，各半区内的 32 个 rank 通过 MTE 交换本轮 epoch；收齐才放行跨组写。 |
| `urma-group32`（仅 EP64） | 复用 `urma` 的 owner、通道、字节量和门铃策略。每个 AIV 先提交本 32-rank 组的写，等待对应完成项，再向另一组提交。 |

设备 kernel 使用 `__mix__(1, 2)`，只有 subblock 1 通信。单机纯路径基础/双倍在 EP4 为 3/6 核，在 EP8 为 7/14 核；混合在 EP4 为 6/12 核，在 EP8 为 14/28 核。URMA 在 EP16/32 分别使用 15/31 个 AIC，在 EP64 使用 32 个 AIC（31 核各处理两个 peer，一核处理一个）。程序在建链前查询可用物理核数。比如只有 28 个 AIC 时，EP32 和 EP64 的指定 URMA 分工无法成立；这时可用 `--mode mte` 单测 MTE，EP64 可再加 `mte-group32`。MTE 默认用全部 AIC。对比相同核预算时可通过 `--aics` 指定，例如 EP8 取 7。

MTE 默认从每个包长能容纳的最大深度开始。包长或发射次数增加后，带宽相对同轴较小点的最佳值提升不超过 3%，才降一档复测；四槽相对六槽仍未明显变好时再测两槽。`--plateau-pct` 可调阈值，`--mte-slots` 可固定深度。Excel 用紫色标六槽、绿色标四槽、橙色标两槽，交互表选择同一 case 的最佳实测 MTE 槽位。

每个 MTE 槽位内部试验每核连续写 8、16、32 次再轮转 peer。单个 peer 剩余不足一批时写完尾批，EP64 分组模式在各半区内独立轮转。每种不同的发送顺序都连续测 20 次。若每核对每个 peer 的任务已能在一个批次内完成，跳过等价的更大粒度。用全体 rank 的单卡带宽均值选出一个共同的最快粒度，用这一档的完整计时计算极差、筛选后续槽位并生成 Excel。轮转粒度只记录在原始结果中。

## 构建与运行

离线列矩阵只需 Python 3.9+。运行测试及生成报表时，先在对应 Python 环境安装仓库声明的报表依赖。

```bash
python -m pip install -r requirements-report.txt
python -m unittest -v
python bench.py --plan --ep 64 --rank 0 --total 1024 --bytes 3584 --batch 16
```

真机需要 Linux、Ascend950 POD、匹配的 CANN 9.2 工具链、PyTorch/torch_npu、Gloo、pybind11 和包含 MegaMoE 的 ascend-deepep wheel。通过参考实现构建一次 wheel 后，微基准只编译一个设备 kernel 库和一个 Python 原生扩展。DirectUrmaLane 使用该版本的 ChannelEntity、SQ/CQ 和 WQE 布局。各节点使用相同的 SDK、wheel 和本工程版本。[上游源码与构建入口](https://github.com/lueelu/DeepEP/tree/f5cb965cd07b982cf3b0b55b8ca9cc4cb0409e21/experiments/megamoe)

```bash
# 已有对应 wheel 时，从构建本工程这一步开始。
git clone https://github.com/lueelu/DeepEP.git DeepEP
git -C DeepEP checkout f5cb965cd07b982cf3b0b55b8ca9cc4cb0409e21
# 先在当前 shell 加载本机 CANN set_env.sh，并激活安装 torch_npu 的 Python 环境
bash DeepEP/experiments/megamoe/scripts/build.sh

git clone https://github.com/SimpleBrightMan/POD-MicroBench.git
cd POD-MicroBench
python build.py
```

若 wheel 使用 dynamic SHMEM metadata，构建时设置 `SHMEM_ROOT` 指向同版本 SDK（含 `lib/libshmem_device.a`）；运行时使用 DeepEP wheel 自带的 SHMEM。原生扩展在创建对称窗口前加载。

在单机上运行正确性检查和性能测试。下面的 EP8 小测每条边有 128 个写单元。更新原生扩展后需重新运行 `python build.py`。

```bash
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29630
export HCCL_NPU_SOCKET_PORT_RANGE=34000-34127
export HCCL_HOST_SOCKET_PORT_RANGE=34200-34327
# 本次 EP8 实测的前置 HCCL all-reduce 后端
export HCCL_OP_EXPANSION_MODE=AICPU_TS
torchrun --standalone --nproc-per-node=8 bench.py --ep 8 --total 1024 --bytes 4096 --verify-only
torchrun --standalone --nproc-per-node=8 bench.py --ep 8 --total 1024 --bytes 4096
```

### 单机正式测试

重新构建后在同一 shell 运行 `bash run_single_node.sh`（可用 `PYTHON` 指定解释器，`POD_EP4_DEVICES` 指定 EP4 的四张卡）。先按上文设置 SHMEM / HCCL 环境。脚本对 EP4/8 的纯 mesh、纯 CLOS6 和混合分别建链，各作业带自己的 MTE 基线，先做尾批、大负载校验，再测全部 case。脚本最后生成 `EP4-EP8.xlsx`；作业日志和源记录都在打印的同一个 suite 目录中。

批量参数 8/16/32/64 表示一个 peer 在一个逻辑轮中的总 WQE 数。单 QP 承担整批；同路径双 QP 均摊。混合先按路径分，再按该路径 QP 数均分，整数余数跨轮轮转，尾批按实际数据截断。各 AIV 独立写自己的 SQ 并敲一次门铃，逻辑轮之间没有跨核屏障。例：EP4 每轮 600 份时基础混合每个 mesh/CLOS 核各发 200/400，双倍后为 100/100/200/200；EP8 对应 300/300 与 150/150/150/150。600 用于解释比例，正式测试保持上面的四档。实际每路径 WQE/门铃直方图在 `cases.jsonl.ranks[].rail_batches`，Excel 明细列出所有 rank 汇总。建链后检查各 owner 的设备 SQ 和 CQ 地址独立。

### 多机测试

在共享盘的主节点执行。2/4/8 机的环境设置、正确性小测、全量命令、EP64 分组对照、验收和 Excel 交付口径集中在[多机测试 README](README_MULTINODE.md)。

可用 `--mode`、`--total`（BS × TopK）、`--bytes`、`--batch` 缩小矩阵，例如 `--mode urma --total 512 1024 --bytes 2048 4096 --batch 16`。默认从 `/etc/hccl_rootinfo.json` 和它引用的拓扑文件解析物理设备、peer 直连端口和 EID。支持用 `--rootinfo` 指定实际文件。缺少能唯一匹配的 UBC_CTP 端点时会报错。可从 `run.json` 核对各 rank 的实际建链 EID 和端口。

## 统计与校验

单机完整运行用 `torchrun --standalone --nproc-per-node=4 bench.py --ep 4`，EP8 将两处 4 改为 8。HCCL 与 Hcomm 可在相同设备 EID 上建链，示例用独立的 HCCL 监听端口范围，供多作业环境按实际空闲端口调整。若已安装的 MegaMoE wheel 需要外部 SHMEM，将匹配的 SDK 设为 `SHMEM_ROOT`，把 `$SHMEM_ROOT/lib` 加入 `LD_LIBRARY_PATH`。要采集设备流水占用，在单独的小矩阵运行中附加 `--mode mte --pipe-profile traces`，这会为每个 rank 保留 Level1 PipeUtilization 导出。

默认性能测试先准备所有任务表、地址表、初始 payload 和 Exp 张量。每轮 sweep 在计时前将通信序列录入一张 NPU 图。要求 torch_npu 支持 `torch.npu.NPUGraph`，需重新编译 ABI 2 原生扩展。每个 rank 用 HCCL 做一次单元素 FP32 all-reduce，在同一计算流提交 Exp 和整张通信图。Exp 的输入输出各为 20000 × 30000 个 FP32 元素，共 4.8 GB。

```python
# 计时前录图，每种候选调度连续发射 20 次
with record_graph(torch) as (graph, stream):
    for case in prepared_trials:
        for _ in range(20):
            _pod.enqueue(stream, *case)

dist.all_reduce(token, group=hccl_group)
torch.npu.synchronize()
for _ in range(20):
    torch.exp(exp_input, out=exp_output)
graph.replay()
torch.npu.synchronize()
```

每次 `pod_transfer` 先排空本核 MTE 流水或 URMA CQ，再由所有 AIV 执行 `SyncAll<true>()`。AIV1 分担向全部其他 rank 写入本轮 epoch 的任务，每个发送 rank 在接收方独占一条缓存行，每条 flag 为 32 B。各核等待本地对应入站 flag 达标，再次 SyncAll 后结束。没有 payload 的核和 rank 也参加。结束屏障使用独立于 EP64 半区同步的控制区。屏障耗时计入带宽分母，分子仅统计 payload。

图内相邻调用间没有主机同步、拷贝或逐次下发。整图完成后，核对本地和所有入站 epoch，再从各 rank 的 `kernel_details*.csv` 中读取 `pod_transfer` 设备时长，按顺序每 20 条取后 10 条。Gloo 收集、筛选和广播发生在 sweep 之间。独立的 `--verify-only` 将逐字校验与接收区重置也录入图，校验后额外交换一次 flag；整图完成后统一回读错误记录。

URMA 在每个 AIV 的 4 KiB UB 中按门铃批次组装 64 B 描述符，MTE3 连续写入 SQ，跨环尾时拆成两次 DataCopy。MTE3 写完成后才敲 SQ doorbell。每 8 条 WQE 及每批尾部请求 CQE，每条队列在本阶段的最后一条 WQE 带 SO，其余带 RO。建链阶段探测各条 SQ/CQ 的深度，容量不足的门限记录为跳过。结果元数据的 `urma_sq_policy` 为 `ub-batch-tail-so`。

默认输出到 rank 0 的 `results/ep*-*/`。

| 文件 | 内容 |
| --- | --- |
| `run.json` | 每轮的逻辑 case 数 `count`、实测候选数 `trials`、累计结束轮次 `end_epoch`，以及拓扑、门限和 case 顺序 |
| `cases.jsonl` | 各 rank 的 10 个原始时长、通信核调用次数、各路径 payload 字节、各批条数、逐轮最大值和极差。MTE 保存入选的 `mte_rotation` 和全部 `rotation_trials`，每档时长按 rank、轮次排列 |
| `summary.csv` | 每个 case 一行，包括 `mean_card_payload_GBs` 单卡上行带宽、`aggregate_payload_GBs` 聚合带宽、逐轮最慢 rank 时间和极差的均值、门铃数与满批数。 |
| `COMPLETE` | 本次入选矩阵已结束，列出完成 case 数及因队列容量跳过的模式/门限数 |

令 `t[i,r]` 为第 i 轮 rank r 的设备耗时（µs）。`mean_slowest_us = mean_i(max_r t[i,r])`，`mean_range_us = mean_i(max_r t[i,r] - min_r t[i,r])`。聚合有效带宽为各发送 rank 的有效字节和除以 `1000 × mean_slowest_us`（十进制 GB/s）。分子只计出卡 payload 一次。该分母使用逐轮最慢 rank 的本地耗时，不能解析实际跨卡启动偏移。路径字节和门铃直方图来自已提交的工作描述，物理端口利用率需要设备计数器交叉验证。

## 自动 Excel 报表

打开含 MTE 结果的工作簿，首页「MTE槽位汇总」按 EP、分组和作业分别展示同一负载的最快实测带宽。行是单卡发射次数，列是单次写入量。每格保留 GB/s 数值并标出获胜槽数，紫色为 6 槽、绿色为 4 槽、橙色为 2 槽，灰色为并列。星号表示只测了部分槽位。展开行左侧的 + 可看该点 6、4、2 槽的各自实测值。

在测试使用的 Python 环境中执行一次 `python -m pip install -r requirements-report.txt`。性能作业释放通信资源后，rank 0 自动将 `bandwidth.xlsx` 写入本次结果目录，然后生成 `COMPLETE`。`--verify-only` 在 `verify-ep*-*/verification.xlsx` 记录校验通过项和跳过设置。`--plan` 仅输出 CPU 计划。

在「不分组对比」或「分组对比」修改黄色的 EP、BS、TopK 和单次发送量（字节）。每行对应一条 URMA 链路和一个 WQE/commit 门限。红底是本行较快方，蓝底是较慢方。顶部显示最匹配场景中的最快配置。Excel / WPS 打开时重算查询公式，各 EP 的 MTE / URMA 明细矩阵保存实测带宽、负载别名、各卡均时与逐轮 rank 极差。

优先使用同一作业内 MTE 与 URMA 均有数据的点。保持门铃门限，在可用包长中就近取值，再优先同 EP、同分组。同范围内选取 `|实测 BS×TopK − 输入 BS×TopK|` 最小的负载，等距优先较小乘积，再取较近 EP。「测量状态」和来源列标出近邻、跨 EP 和跨分组参考。只测一种方式时可在明细页查看全部结果，单侧数据不参与胜负排名。

历史结果也可重建或跨 EP 合并：

```bash
python report_xlsx.py "$EP4_RUN" "$EP8_RUN" -o results/EP4-EP8.xlsx
```

每个变量指向含 `run.json` 和 `cases.jsonl` 的具体性能结果目录。导出校验 case 顺序、rank 数、采样轮数和有效字节。合并时遇到相同 EP、模式、乘积、载荷和门限的重复记录会报错（不同链路作业各自配套的 MTE 基线分开保留），需从重复实验中选定一份。单卡带宽从各 rank 的原始耗时复算，支持早期缺少 `mean_card_payload_GBs` 字段的结果。

## 这组实验能回答什么

- **均衡模型的边界。** 每 rank 有 T = BS × TopK 个专家分派，一个分派对应一个写单元。每个源和每个目的都有 T 个整数分派，全局自发自收恰有 T 个，全局出卡恰有 T × (EP−1) 个。每 rank 的出卡数与 T × (EP−1)/EP 相差小于 1。真实 dispatch 若对同一 token 落到同一 rank 的多个专家去重，或专家负载有热点，需要用实际的 token→peer 计数重新解释结果。
- **包长与总字节量耦合。** 固定 BS/TopK 扫包长时，出卡总字节随之增长。要观察同等流量下的粒度成本，可取同一 EP 的 T=512、4 KiB 与 T=1024、2 KiB 配对，两者每个 peer 的总字节一致。默认矩阵已包含这两个点。
- **门铃门限的有效范围。** EP64 的四种 URMA 调度固定门限 16。T=1024 时每 peer 恰有一满批，T=65536 时每 peer 有 64 满批。对比时看 `wqes_per_doorbell` 和 `full_batches`。
- **EP64 的两种 MTE 排序。** 32-rank 组是软件调度组，内部仍包含四台八卡机器。两项共用相同的物理链路、字节数、每核任务和 UB 槽数，差异来自 peer 访问顺序和单核阶段边界。
- **延迟和带宽的适用范围。** 这组均值适合看稳态趋势。正式轮仅 10 次，不能据此估算 P99。若均值差异和逐轮波动接近，可换 seed 重跑整组，保留原始轮次和最慢 rank 身份。生产 MegaMoE 的通信计算重叠、热点拥塞及端口线速需要独立观测。

使用 `--pipe-profile traces` 保留设备时间线时，每轮每个 rank 应看到一次通信图异步执行，图内 `pod_transfer` 数量等于 `trials × 20`。检查首末通信 kernel 之间的同步和内存拷贝事件。单元测试另覆盖路由守恒、核分工与时序。WQE 代码来自 [MegaMoE transport](https://github.com/lueelu/DeepEP/blob/f5cb965cd07b982cf3b0b55b8ca9cc4cb0409e21/experiments/megamoe/csrc/kernels/mega_moe_urma/common/mega_moe_transport.hpp)，遵循仓内 LICENSE。
