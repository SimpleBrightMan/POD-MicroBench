"""Export POD-MicroBench runs to an interactive Excel report (no NPU imports)."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule, ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as letter
from openpyxl.worksheet.datavalidation import DataValidation

from plan import BATCHES, EPS, HALF_SYNC, RANK_SYNC, MTE_SLOTS, SIZES, modes, round_stats

PAGES = ("不分组对比", "分组对比")
SLOT_COLORS = {6: "DAC8F1", 4: "A8DCCC", 2: "FFD7A1"}
SLOT_SUMMARY = "MTE槽位汇总"
TIE_COLOR = "DCE2E7"
SYNC_COLORS = {"urma": "E1E9EF", "urma-group32": "B7D9F3", RANK_SYNC: "D6D2F4", HALF_SYNC: "FFE5B5"}
ROUTES = {"mte": "MTE", "mte-group32": "MTE 分组",
          RANK_SYNC: "分组 / 单 rank 软同步", HALF_SYNC: "分组 / 半区 32 rank 同步",
          "urma": "机内 mesh / 机间 CLOS", "urma-group32": "机内 mesh / 机间 CLOS",
          "urma-mesh": "纯 fullmesh", "urma-clos6": "纯 CLOS6", "urma-hybrid": "fullmesh + CLOS6",
          "urma-mesh-x2": "纯 fullmesh ×2 核", "urma-clos6-x2": "纯 CLOS6 ×2 核",
          "urma-hybrid-x2": "fullmesh + CLOS6 ×2 核"}
EXTRA_ROUTES = ("urma-clos6", "urma-mesh-x2", "urma-clos6-x2", "urma-hybrid-x2")


@dataclass
class Point:
    run: str
    policy: str
    ep: int
    mode: str
    total: int
    size: int
    batch: int
    aliases: list
    calls: list
    core_range: tuple
    rank_us: list
    stats: dict
    slots: int
    pass_no: int
    trigger: dict
    fabric: str
    owners: int
    rail_batches: str
    version: int


def read_run(directory):
    meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    ep, order, repeats = meta["ep"], meta["order"], meta["repeats"]
    if ep not in EPS or not order or repeats <= 0:
        raise ValueError(f"{directory}: invalid run metadata")
    points = []
    with (directory / "cases.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            c = json.loads(line)
            mode, t, size, batch = (c[k] for k in ("mode", "total", "bytes_per_call", "doorbell_batch"))
            slots = c.get("mte_slots", meta.get("mte_ub_slots", 4) if mode.startswith("mte") else 0)
            signature = [mode, t, size, batch]
            if "mte_slots" in c:
                signature.append(slots)
            if (i >= len(order) or order[i] != signature or c["ep"] != ep
                    or slots not in (MTE_SLOTS if mode.startswith("mte") else (0,))
                    or mode not in modes(ep) or len(c["ranks"]) != ep or size not in SIZES
                    or batch not in (BATCHES if mode.startswith("urma") else (0,))):
                raise ValueError(f"{directory}: unexpected case or rank count at line {i+1}")
            calls, sent, times, core_counts = [], [], [], []
            for rank in c["ranks"]:
                ts = rank["times_us"]
                if len(ts) != repeats or any(not isfinite(v) or v <= 0 for v in ts):
                    raise ValueError(f"{directory}: invalid device timing at line {i+1}")
                n = sum(rank["core_calls"])
                payload = sum(rank["path_bytes"].values())
                if payload != n * size or not rank["core_calls"]:
                    raise ValueError(f"{directory}: byte count mismatch at line {i+1}")
                calls.append(n)
                core_counts.extend(rank["core_calls"])
                sent.append(payload)
                times.append(ts)
            stats = round_stats(list(zip(*times)), sent)
            hist = defaultdict(Counter)
            for rank in c["ranks"]:
                for rail, counts in rank.get("rail_batches", {}).items():
                    hist[rail].update(counts)
            points.append(Point(str(directory), meta.get("urma_sq_policy") or "未记录",
                                ep, mode, t, size, batch, c["aliases"], calls,
                                (min(core_counts), max(core_counts)), list(map(mean, times)), stats,
                                slots, c.get("pass_no", 0), c.get("trigger") or {},
                                "+".join(meta.get("payload_rails", [])), len(c["ranks"][0]["core_calls"]),
                                json.dumps(hist) if hist else "", meta.get("peer_round_abi", 0)))
    if len(points) != len(order):
        raise ValueError(f"{directory}: expected {len(order)} cases, found {len(points)}")
    return points


def fill(color):
    return PatternFill("solid", fgColor=color)


def heading(ws, row, labels, start=2, color="E6EDF1"):
    for col, label in enumerate(labels, start):
        c = ws.cell(row, col, label)
        c.fill = fill(color)
        c.font = Font(name="Microsoft YaHei", bold=True, size=10, color="233B50")
        c.alignment = Alignment(horizontal="center", vertical="center")


def sheet(wb, name, title, widths):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 3
    for i, width in enumerate(widths, 2):
        ws.column_dimensions[letter(i)].width = width
    ws["B2"] = title
    ws["B2"].font = Font(name="Microsoft YaHei", bold=True, size=14, color="233B50")
    ws.row_dimensions[2].height = 25
    return ws


def number_range(a, b):
    return a if a == b else f"{a}–{b}"


def slot_summary(wb, points):
    blocks = defaultdict(lambda: defaultdict(dict))
    for p in points:
        if p.slots:
            blocks[p.ep, p.mode, p.fabric, p.run][p.total, p.size][p.slots] = p
    if not blocks:
        return
    sizes = sorted({size for block in blocks.values() for _, size in block})
    ws = sheet(wb, SLOT_SUMMARY, "MTE 最优实测槽位与单卡上行带宽（GB/s）",
               [18, 20, 18] + [21] * len(sizes))
    ws["B3"] = "每格显示最高实测带宽和对应槽数。左侧 + 可展开该负载的 6、4、2 槽带宽。"
    ws["B4"] = "＊ 表示仅测了部分槽位。按原始带宽判定，并列时列出全部同值槽位。"
    if points[0].version >= 2:
        ws["B5"] = "每档槽数取跨 rank 平均带宽最高的轮转方式。耗时包含全 EP 结束屏障。"
    for col, slots in enumerate(MTE_SLOTS, 2):
        heading(ws, 6, [f"{slots} 槽最快"], start=col, color=SLOT_COLORS[slots])
    heading(ws, 6, ["并列最快"], start=5, color=TIE_COLOR)
    heading(ws, 7, ["BS × TopK", "单卡远端写次数", "槽位"] + [f"{s/1024:g} KiB" for s in sizes])
    ws.freeze_panes = "E8"
    ws.sheet_properties.outlinePr.summaryBelow = False
    row = 8
    rail_names = {"mesh": "fullmesh", "clos6": "CLOS6", "clos2": "CLOS2"}
    for (ep, mode, fabric, run), block in sorted(blocks.items()):
        group = "分组 32" if mode == "mte-group32" else "不分组"
        label = f"EP{ep}  ·  {group}"
        if fabric:
            label += "  ·  同作业 URMA " + " + ".join(rail_names.get(r, r) for r in fabric.split("+"))
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=4)
        heading(ws, row, [label], color="D4E3EE")
        ws.cell(row, 2).alignment = Alignment(horizontal="left", vertical="center")
        ws.cell(row, 5, Path(run).name)
        row += 1
        for total in sorted({t for t, _ in block}):
            present = [block[total, size] for size in sizes if (total, size) in block]
            sample = next(iter(present[0].values()))
            ws.cell(row, 2, total)
            ws.cell(row, 3, number_range(min(sample.calls), max(sample.calls)))
            ws.cell(row, 4, "实测最快")
            for offset, slots in enumerate(MTE_SLOTS, 1):
                ws.cell(row + offset, 4, f"{slots} 槽")
            for col, size in enumerate(sizes, 5):
                rates = {slots: p.stats["mean_card_payload_GBs"]
                         for slots, p in block.get((total, size), {}).items()}
                for offset, slots in enumerate(MTE_SLOTS, 1):
                    detail = ws.cell(row + offset, col, rates.get(slots, "未测"))
                    detail.number_format = "0.00"
                if not rates:
                    ws.cell(row, col, "未测")
                    continue
                best = max(rates.values())
                winners = [s for s in MTE_SLOTS if rates.get(s) == best]
                name = "/".join(map(str, winners)) + "槽"
                marker = "＊" if len(rates) < len(MTE_SLOTS) else ""
                cell = ws.cell(row, col, best)
                cell.number_format = f'0.00" · {name}{marker}"'
                cell.fill = fill(SLOT_COLORS[winners[0]] if len(winners) == 1 else TIE_COLOR)
            ws.row_dimensions.group(row+1, row+len(MTE_SLOTS), hidden=True)
            ws.row_dimensions[row].collapsed = True
            row += 1 + len(MTE_SLOTS)
        row += 1
    wb.active = ws


def detail_sheet(wb, points, ep, transport):
    sizes = sorted({p.size for p in points})
    ws = sheet(wb, f"EP{ep}-{transport}", f"EP{ep}  {transport} 单卡上行带宽（GB/s）",
               [25, 23, 20] + [14]*max(len(sizes), 9))
    ws["B3"] = "每卡有效发送字节 ÷ 该卡正式轮平均耗时，再取各卡均值。每个分组、门铃设置单列一块。"
    ws["B4"] = "空白为未测。每卡／每 AIV 发射次数显示实测范围。"
    if points[0].version >= 2:
        ws["B5"] = "计时包含每次通信结束时的全 EP 屏障。带宽只计实际外发的有效数据。"
    blocks = defaultdict(dict)
    for p in points:
        blocks[p.mode, p.batch, p.slots, p.run].setdefault(p.total, {})[p.size] = p
    locations = {}
    row = 6
    for mode, batch, slots, run in sorted(blocks, key=lambda k: (k[0], k[1], -k[2], k[3])):
        block = blocks[mode, batch, slots, run]
        sample = next(iter(next(iter(block.values())).values()))
        heading(ws, row, [ROUTES[mode], "分组 32" if mode.endswith("group32") else "不分组",
                          f"每 peer 每轮 {batch}" if batch else f"{slots} 槽",
                          f"{sample.owners} 通信 AIV", sample.fabric],
                color=SLOT_COLORS.get(slots, SYNC_COLORS.get(mode, "E6EDF1")))
        heading(ws, row+1, ["单卡远端写次数", "每 AIV 发射次数", "BS × TopK"] +
                [f"{s/1024:g} KiB" for s in sizes])
        row += 2
        first = row
        for total, by_size in sorted(block.items()):
            p = next(iter(by_size.values()))
            ws.cell(row, 2, number_range(min(p.calls), max(p.calls)))
            ws.cell(row, 3, number_range(*p.core_range))
            ws.cell(row, 4, total)
            for j, size in enumerate(sizes, 5):
                if size in by_size:
                    cell = ws.cell(row, j, by_size[size].stats["mean_card_payload_GBs"])
                    cell.number_format = "0.00"
                    locations[run, ep, total, size, mode, batch, slots] = f"'{ws.title}'!{cell.coordinate}"
                    if slots:
                        cell.fill = fill(SLOT_COLORS[slots])
            row += 1
        if not slots:
            ws.conditional_formatting.add(f"E{first}:{letter(4+len(sizes))}{row-1}",
                                          ColorScaleRule(start_type="min", start_color="FFFFFF",
                                                         end_type="max", end_color="86C3B5"))
        row += 1
    ws.cell(row, 2, "逐 case 计时、负载别名与来源")
    heading(ws, row+1, ["模式", "每 peer 每轮 WQE", "单次写 B", "BS × TopK", "BS × TopK 别名",
                        "单卡 GB/s", "平均极差 µs", "各轮极差 µs", "运行目录", "URMA SQ 策略"] +
                        ["MTE 槽数", "测试轮次", "触发条件（前项相对参考 %）", "通信 AIV",
                         "各路径每门铃 WQE 数:频次（所有 rank）"] + [f"Rank {r} 均时 µs" for r in range(ep)])
    for i, p in enumerate(points, row+2):
        values = [p.mode, p.batch or None, p.size, p.total, ", ".join(f"{b}×{k}" for b,k in p.aliases),
                  p.stats["mean_card_payload_GBs"], p.stats["mean_range_us"],
                  ", ".join(f"{v:.3f}" for v in p.stats["round_range_us"]), p.run, p.policy,
                  p.slots or None, p.pass_no or None, p.trigger.get("change_pct"), p.owners, p.rail_batches, *p.rank_us]
        for j, v in enumerate(values, 2):
            cell = ws.cell(i, j, v)
            if isinstance(v, float):
                cell.number_format = "#,##0.000"
    ws.freeze_panes = "E8"
    return locations


def index_sheet(wb, points, locations):
    # Keep both sides of every comparison in the same run and physical scenario.
    rows = defaultdict(dict)
    seen = set()
    for p in points:
        group = int(p.mode.endswith("group32"))
        key = (p.ep, p.total, p.size, p.mode, p.batch, p.slots)
        identity = (key, p.fabric if p.slots else "")
        if identity in seen:
            raise ValueError(f"overlapping test results {key}; select one run for this point")
        seen.add(identity)
        if p.slots:
            col = 17 + MTE_SLOTS.index(p.slots)
        elif p.mode in (RANK_SYNC, HALF_SYNC):
            col = 15 if p.mode == RANK_SYNC else 16
        elif p.mode in EXTRA_ROUTES:
            col = 21 + 4*EXTRA_ROUTES.index(p.mode) + BATCHES.index(p.batch)
        else:
            col = 7 + BATCHES.index(p.batch) + 4*(p.mode == "urma-hybrid")
        rows[p.run, group, p.ep, p.total, p.size][col] = "=" + locations[(p.run, *key)]
    ws = wb.create_sheet("实测索引")
    keys = sorted(rows, key=lambda k: (k[1], k[2], k[3], k[4], k[0]))
    ws.append(["运行目录", "分组标志", "EP", "T", "字节", "MTE",
               *[f"主链路 {b}" for b in BATCHES], *[f"混合 {b}" for b in BATCHES],
               "rank 同步 16", "半区同步 16", "6 槽", "4 槽", "2 槽", "最优实测槽数",
               *[f"{m} / {b}" for m in EXTRA_ROUTES for b in BATCHES]])
    for i, key in enumerate(keys, 2):
        ws.append([*key, f"=MAX(Q{i}:S{i})", *[rows[key].get(j) for j in range(7, 20)],
                   f'=IF(F{i}=0,"",IF(Q{i}=F{i},6,IF(R{i}=F{i},4,2)))',
                   *[rows[key].get(j) for j in range(21,37)]])
    ws.sheet_state = "hidden"
    return keys


def comparison(wb, points, keys, grouped):
    ws = sheet(wb, PAGES[grouped], ("32-rank 分组" if grouped else "不分组") + "单卡上行带宽对比",
               [26, 17, 16, 18, 17, 18, 23, 13, 14, 18, 16, 18, 28, 19])
    calc = wb.create_sheet("匹配_" + ws.title)
    calc.sheet_state = "hidden"
    page = f"'{ws.title}'!"
    helper = f"'{calc.title}'!"
    src = "'实测索引'!"
    adaptive_report = any(p.pass_no for p in points)
    legacy64_batches = {p.batch for p in points if p.ep == 64 and not p.pass_no and p.batch}
    variants = [("main", b) for b in BATCHES]
    if grouped:
        if adaptive_report:
            variants = [("main", b) for b in BATCHES if b == 16 or b in legacy64_batches]
            variants.extend([("rank", 16), ("half", 16)])
    else:
        variants.extend(("hybrid", b) for b in BATCHES)
        variants.extend((m,b) for m in EXTRA_ROUTES if any(p.mode == m for p in points) for b in BATCHES)
    n = len(variants)
    end = 13+n
    hi = len(keys)+1
    # Select a real load to open on, preferring a matched pair when available.
    pairs = {(p.run, p.mode.endswith("group32"), p.total, p.size) for p in points if p.mode.startswith("mte")}
    default = max(points, key=lambda p: (p.mode.startswith("urma") and
                  (p.run, p.mode.endswith("group32"), p.total, p.size) in pairs,
                  p.mode.endswith("group32") == grouped, p.size == 4096, p.total, p.ep))
    bs, topk = default.aliases[-1]
    heading(ws, 5, ["EP", "BS / 卡", "TopK", "单次发送量（B）", "BS × TopK", "目标单卡写次数", "实测 / 参考配置"])
    for i, v in enumerate([64 if grouped else default.ep, bs, topk, default.size], 2):
        cell = ws.cell(6, i, v)
        cell.fill = fill("FFEDB0")
        cell.alignment = Alignment(horizontal="center")
        dv = (DataValidation(type="list", formula1='"4,8,16,32,64"') if i == 2 else
              DataValidation(type="whole", operator="greaterThan", formula1="0"))
        dv.showErrorMessage = True
        ws.add_data_validation(dv)
        dv.add(cell)
    ws["B3"] = "红底较快，蓝底较慢。未测行显示最近的实测场景，来源列给出具体参数。"
    ws["F6"] = '=IF(COUNT(B6:E6)=4,C6*D6,"")'
    ws["G6"] = '=IF($P$6,IF(MOD(F6,B6)=0,F6*(B6-1)/B6,INT(F6*(B6-1)/B6)&"–"&ROUNDUP(F6*(B6-1)/B6,0)),"")'
    ws["H6"] = f'=COUNTIF(H14:H{end},"实测")&" / "&COUNTIF(H14:H{end},"未测*")'
    ws["B8"] = "当前最匹配场景的最快 URMA"
    cols = ["URMA 链路 / 核分工", "每 peer 每轮 WQE", "MTE（GB/s）", "URMA（GB/s）", "URMA / MTE", "较快方",
            "测量状态", "来源 EP", "来源分组", "实测 BS × TopK", "负载差 ΔT", "实测字节", "实测 URMA 链路",
            "URMA − MTE（GB/s）"]
    heading(ws, 9, cols)
    heading(ws, 13, cols)
    # Clamp only for ranking: above the largest measured value all distances
    # preserve their order. The fields below fit the exact integer range of Excel.
    top_t = max(p.total for p in points)
    top_size = max(p.size for p in points)
    query_ep, t, size = [page+'$'+c+'$6' for c in ('B','F','E')]
    for i, (_, group, ep, _, _) in enumerate(keys, 2):
        tier = f"({2*int(bool(group)!=grouped)}+IF({src}C{i}={query_ep},0,1))"
        calc.cell(i, 1, f"=ABS({src}E{i}-MIN({size},{top_size}))*1000000000+{tier}*100000000"
                  f"+ABS({src}D{i}-MIN({t},{top_t}))*1024+IF({src}D{i}>{t},128,0)+ABS({src}C{i}-{query_ep})")
        for j, (variant, batch) in enumerate(variants):
            # In a multi-node lookup, the small-EP mixed route is the proxy.
            main = f"{src}{letter(7+BATCHES.index(batch))}{i}"
            hybrid = f"{src}{letter(11+BATCHES.index(batch))}{i}"
            if ep > 8:
                rate = main if variant != "hybrid" else "0"
            elif grouped or variant == "hybrid":
                rate = hybrid
            else:
                rate = f"IF({query_ep}>8,{hybrid},{main})"
            rate_col = letter(2+j)
            if variant in EXTRA_ROUTES:
                rate = f"{src}{letter(21+4*EXTRA_ROUTES.index(variant)+BATCHES.index(batch))}{i}"
            priority = f"A{i}"
            if variant in ("rank", "half"):
                special = f"{src}{'O' if variant == 'rank' else 'P'}{i}"
                rate = f"IF({special}>0,{special},{rate})"
                priority += f"+IF({special}>0,0,500000000)"
            calc.cell(i, 2+j, "="+rate)
            # Pairs win over single-transport measurements. If there are no pairs,
            # still show the available side without a ranking or filled comparison.
            calc.cell(i, 2+n+j, f'=IF(AND({src}F{i}>0,{rate_col}{i}>0),{priority},'
                      f'IF(OR({src}F{i}>0,{rate_col}{i}>0),100000000000000+{priority},""))')
    valid = 'IFERROR(AND(COUNT(B6:E6)=4,MIN(B6:E6)>0,INT(C6)=C6,INT(D6)=D6,INT(E6)=E6,' + \
            'OR(B6=4,B6=8,B6=16,B6=32,B6=64)),FALSE)'
    ws["P6"] = "="+valid
    # Alias coverage is part of exactness; a request with a new (BS,TopK)
    # combination and a known product can still be a useful reference.
    alias_keys = sorted({f"{p.ep}/{bs}/{k}" for p in points for bs,k in p.aliases})
    for i, key in enumerate(alias_keys, 2):
        calc.cell(i, 56, key)
    ws["Q6"] = f'=COUNTIF({helper}$BD$2:$BD${len(alias_keys)+1},B6&"/"&C6&"/"&D6)>0'
    ws["S9"] = ws["S13"] = "MTE 最佳实测槽数"
    ws.column_dimensions["S"].width = 22
    for row in (9, 13):
        heading(ws, row, ["每对 rank 单向写次数", "每对 rank 单向有效字节"], start=20)
    ws.column_dimensions["T"].width = ws.column_dimensions["U"].width = 24
    for j, (variant, batch) in enumerate(variants):
        r = 14+j
        if variant in ("rank", "half"):
            route = ROUTES[RANK_SYNC if variant == "rank" else HALF_SYNC]
        elif variant in EXTRA_ROUTES:
            route = ROUTES[variant]
        elif variant == "hybrid":
            route = "fullmesh + CLOS6"
        elif grouped:
            route = "分组 / 单核排空"
        else:
            route = '=IF($B$6<=8,"纯 fullmesh","机内 mesh / 机间 CLOS")'
        ws.cell(r, 2, route)
        ws.cell(r, 3, batch)
        c = letter(2+n+j)
        scores = f"{helper}${c}$2:${c}${hi}"
        eligible = "AND($P$6,$B$6<=8)" if variant == "hybrid" or variant in EXTRA_ROUTES else "$P$6"
        if adaptive_report and not grouped and batch != 16 and batch not in legacy64_batches:
            eligible = f"AND({eligible},$B$6<>64)"
        ws[f"Q{r}"] = f'=IF(AND({eligible},COUNT({scores})>0),MIN({scores}),"")'
        ws[f"P{r}"] = f'=IF(COUNT(Q{r})=1,MATCH(Q{r},{scores},0),0)'
        def index(tab, col):
            return f"INDEX({tab}${col}$2:${col}${hi},$P{r})"
        mte = index(src, "F")
        urma = index(helper, letter(2+j))
        for dest, expr in (("D",mte),("E",urma)):
            ws[f"{dest}{r}"] = f'=IF($P{r}=0,"",IF({expr}>0,{expr},""))'
        for dest, col in (("I","C"),("K","D"),("M","E")):
            ws[f"{dest}{r}"] = f'=IF($P{r}=0,"",{index(src,col)})'
        ws[f"J{r}"] = f'=IF($P{r}=0,"",IF({index(src,"B")}=1,"分组","不分组"))'
        if variant in ("rank", "half"):
            real = index(src, "O" if variant == "rank" else "P")
            ws[f"J{r}"] = f'=IF($P{r}=0,"",IF({real}>0,"{route}",IF({index(src,"B")}=1,"分组","不分组")))'
        ws[f"S{r}"] = f'=IF(COUNT(D{r})=1,{index(src,"T")},"")'
        # A balanced directed edge gets floor(T/EP) or ceil(T/EP) full payloads.
        for col, unit in (("T","1"), ("U",f"M{r}")):
            lo = f"INT(K{r}/I{r})*{unit}"
            hi_value = f"ROUNDUP(K{r}/I{r},0)*{unit}"
            ws[f"{col}{r}"] = f'=IF(P{r}=0,"",IF(MOD(K{r},I{r})=0,{lo},{lo}&"–"&{hi_value}))'
            ws[f"{col}{r}"].number_format = "#,##0"
        ws[f"L{r}"] = f'=IF($P{r}>0,K{r}-$F$6,"")'
        small_route = '"fullmesh + CLOS6"' if grouped or variant == "hybrid" else 'IF($B$6>8,"fullmesh + CLOS6","纯 fullmesh")'
        if variant in EXTRA_ROUTES:
            small_route = f'"{ROUTES[variant]}"'
        ws[f"N{r}"] = f'=IF($P{r}=0,"",IF(I{r}>8,"机内 mesh / 机间 CLOS",{small_route}))'
        group_name = route if variant in ("rank","half") else ("分组" if grouped else "不分组")
        fallback = f'IF(J{r}="分组","未测·单核排空参考","未测·跨分组参考")' if variant in ("rank","half") else '"未测·跨分组参考"'
        ws[f"H{r}"] = (f'=IF(NOT($P$6),"请填写正整数",IF(NOT({eligible}),"不适用",IF(P{r}=0,"无可用实测",'
                        f'IF(COUNT(D{r}:E{r})<2,"缺少配对实测",IF(J{r}<>"{group_name}",{fallback},'
                        f'IF(I{r}<>$B$6,"未测·跨 EP 参考",IF(L{r}<>0,"未测·最近负载",IF(M{r}<>$E$6,'
                        f'"未测·最近包长",IF($Q$6,"实测","未测·同乘积参考")))))))))')
        ws[f"R{r}"] = f'=IF(AND(COUNT(D{r}:E{r})=2,Q{r}=MIN(Q$14:Q${end})),E{r},"")'
    ws["P10"] = f'=IF(COUNT(R14:R{end})=0,0,MATCH(MAX(R14:R{end}),R14:R{end},0))'
    for c in "BCDEHIJKLMNSTU":
        ws[f"{c}10"] = f'=IF($P10=0,"",INDEX({c}14:{c}{end},$P10))'
    ws["B11"] = '=IF(P10=0,"无可用配对；见下方实测列",H10&"。采用 EP"&I10&" / "&J10&" / T="&K10&" / "&M10&" B")'
    for r in [10,*range(14,end+1)]:
        ws[f"F{r}"] = f'=IF(COUNT(D{r}:E{r})=2,E{r}/D{r},"")'
        ws[f"O{r}"] = f'=IF(COUNT(D{r}:E{r})=2,E{r}-D{r},"")'
        ws[f"O{r}"].number_format = "+0.00;-0.00;0.00"
        ws[f"G{r}"] = f'=IF(COUNT(D{r}:E{r})<>2,"",IF(ROUND(D{r},2)=ROUND(E{r},2),"持平",IF(E{r}>D{r},"URMA","MTE")))'
        for c in "DE":
            ws[f"{c}{r}"].number_format = "0.00"
        ws[f"F{r}"].number_format = '0.00"×"'
        for c in "GIJKLM":
            ws[f"{c}{r}"].alignment = Alignment(horizontal="center")
    for lo, hi_row in ((10,10),(14,end)):
        for slots, color in SLOT_COLORS.items():
            ws.conditional_formatting.add(f"S{lo}:S{hi_row}", FormulaRule(
                formula=[f'S{lo}={slots}'], fill=fill(color)))
        ws.conditional_formatting.add(f"H{lo}:H{hi_row}", FormulaRule(
            formula=[f'LEFT($H{lo},2)="未测"'], fill=fill("FFF0D1")))
        for c, other in (("D","E"),("E","D")):
            for op,color in ((">","FFD2D1"),("<","D2E7FB")):
                ws.conditional_formatting.add(f"{c}{lo}:{c}{hi_row}", FormulaRule(
                    formula=[f'IF(COUNT($D{lo}:$E{lo})=2,ROUND(${c}{lo},2){op}ROUND(${other}{lo},2),FALSE)'],
                    fill=fill(color)))
    foot = max(24,end+3)
    ws[f"B{foot}"] = "优先同包长、同 EP 同分组；无配对时先同分组跨 EP，再跨分组。跨范围的数值为参考实测。"
    ws[f"B{foot+1}"] = "同范围按 |实测 T − 输入 T| 取最近值；名义门限按 peer。双核均摊门限，混合按路径权重分配。"
    ws[f"B{foot+2}"] = "每行 MTE 来自同一作业。不同链路单独建链测试时，MTE 实测基线也可能不同。"
    ws[f"B{foot+3}"] = "MTE 取同点实测的最高带宽；槽数在右侧 S 列。紫色 6 槽、绿色 4 槽、橙色 2 槽。"
    ws[f"B{foot+4}"] = "T/U 列按来源配置计算一次通信中一个 rank 发给另一个 rank 的有效负载。混合路径合计，整数路由有余数时显示范围。"
    for c in "PQR":
        ws.column_dimensions[c].hidden = True
    ws.freeze_panes = "D7"


def save(wb, output):
    output = Path(output)
    if output.suffix.lower() != ".xlsx":
        raise ValueError("report output must have the .xlsx extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        # Let the process umask set normal shared-file permissions on the XLSX.
        tmp = Path(scratch) / "report.xlsx"
        wb.save(tmp)
        tmp.replace(output)


def export_runs(directories, output):
    points = [p for d in directories for p in read_run(Path(d))]
    if not points:
        raise ValueError("no measured cases")
    if len({p.version for p in points}) != 1:
        raise ValueError("discard older results: peer-round ABI differs between runs")
    wb = Workbook()
    wb.remove(wb.active)
    locations = {}
    for ep in sorted({p.ep for p in points}):
        for kind in ("MTE", "URMA"):
            subset = [p for p in points if p.ep == ep and p.mode.startswith(kind.lower())]
            if subset:
                locations.update(detail_sheet(wb, subset, ep, kind))
    keys = index_sheet(wb, points, locations)
    for grouped in (False, True):
        comparison(wb, points, keys, grouped)
        wb.move_sheet(PAGES[grouped], offset=int(grouped)-wb.sheetnames.index(PAGES[grouped]))
    wb.active = wb["不分组对比"]
    slot_summary(wb, points)
    wb.calculation.fullCalcOnLoad = True
    save(wb, output)


def verify_report(ep, grid, skipped, output):
    wb = Workbook()
    wb.remove(wb.active)
    ws = sheet(wb, "正确性校验", f"EP{ep} 通信正确性校验", [25,18,18,16,17,30])
    ws["B3"] = "通过项已完成所有 rank 的接收数据与填充区校验。"
    heading(ws, 5, ["模式", "BS × TopK", "单次发送量（B）", "每 peer 每轮 WQE", "状态", "说明", "MTE 槽数"])
    for i,case in enumerate(grid, 6):
        mode,t,size,batch = case[:4]
        slots = case[4] if len(case) == 5 else (4 if mode.startswith("mte") else 0)
        for j,v in enumerate((mode,t,size,batch,"通过",None,slots or None), 2):
            ws.cell(i,j,v)
        if slots:
            ws.cell(i,8).fill = fill(SLOT_COLORS[slots])
    for name, reason in skipped.items():
        ws.append([None,name,None,None,None,"跳过",reason["reason"]])
    save(wb, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories containing run.json and cases.jsonl")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    export_runs(args.runs, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
