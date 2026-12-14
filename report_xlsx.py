"""Export POD-MicroBench runs to an interactive Excel report (no NPU imports)."""
import argparse
import json
from collections import defaultdict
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

from plan import BATCHES, EPS, SIZES, modes, round_stats

PAGES = ("不分组对比", "分组对比")
ROUTES = {"mte": "四槽 MTE", "mte-group32": "四槽 MTE 分组",
          "urma": "机内 mesh / 机间 CLOS", "urma-group32": "机内 mesh / 机间 CLOS",
          "urma-mesh": "纯 fullmesh", "urma-hybrid": "fullmesh + CLOS6"}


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
            if (i >= len(order) or order[i] != [mode, t, size, batch] or c["ep"] != ep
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
            points.append(Point(str(directory), meta.get("urma_sq_policy") or "未记录",
                                ep, mode, t, size, batch, c["aliases"], calls,
                                (min(core_counts), max(core_counts)), list(map(mean, times)), stats))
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


def detail_sheet(wb, points, ep, transport):
    sizes = sorted({p.size for p in points})
    ws = sheet(wb, f"EP{ep}-{transport}", f"EP{ep}  {transport} 单卡上行带宽（GB/s）",
               [25, 23, 20] + [14]*max(len(sizes), 9))
    ws["B3"] = "每卡有效发送字节 ÷ 该卡正式轮平均耗时，再取各卡均值。每个分组、门铃设置单列一块。"
    ws["B4"] = "空白为未测。每卡／每 AIV 发射次数显示实测范围。"
    blocks = defaultdict(dict)
    for p in points:
        blocks[p.mode, p.batch].setdefault(p.total, {})[p.size] = p
    locations = {}
    row = 6
    for (mode, batch), block in sorted(blocks.items()):
        heading(ws, row, [ROUTES[mode], "分组 32" if mode.endswith("group32") else "不分组",
                          f"{batch} WQE / 门铃" if batch else "四槽"])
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
                    locations[ep, total, size, mode, batch] = f"='{ws.title}'!{cell.coordinate}"
            row += 1
        ws.conditional_formatting.add(f"E{first}:{letter(4+len(sizes))}{row-1}",
                                      ColorScaleRule(start_type="min", start_color="FFFFFF",
                                                     end_type="max", end_color="86C3B5"))
        row += 1
    ws.cell(row, 2, "逐 case 计时、负载别名与来源")
    heading(ws, row+1, ["模式", "WQE / 门铃", "单次写 B", "BS × TopK", "BS × TopK 别名",
                        "单卡 GB/s", "平均极差 µs", "各轮极差 µs", "运行目录", "URMA SQ 策略"] +
                        [f"Rank {r} 均时 µs" for r in range(ep)])
    for i, p in enumerate(points, row+2):
        values = [p.mode, p.batch or None, p.size, p.total, ", ".join(f"{b}×{k}" for b,k in p.aliases),
                  p.stats["mean_card_payload_GBs"], p.stats["mean_range_us"],
                  ", ".join(f"{v:.3f}" for v in p.stats["round_range_us"]), p.run, p.policy, *p.rank_us]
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
        key = (p.ep, p.total, p.size, p.mode, p.batch)
        if key in seen:
            raise ValueError(f"overlapping test results {key}; select one run for this point")
        seen.add(key)
        col = 6  # F = MTE, G:J = main rail, K:N = hybrid.
        if p.mode.startswith("urma"):
            col = 7 + BATCHES.index(p.batch) + 4*(p.mode == "urma-hybrid")
        rows[p.run, group, p.ep, p.total, p.size][col] = locations[key]
    ws = wb.create_sheet("实测索引")
    keys = sorted(rows, key=lambda k: (k[1], k[2], k[3], k[4], k[0]))
    ws.append(["运行目录", "分组标志", "EP", "T", "字节", "MTE",
               *[f"主链路 {b}" for b in BATCHES], *[f"混合 {b}" for b in BATCHES]])
    for key in keys:
        ws.append([*key, *[rows[key].get(j) for j in range(6, 15)]])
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
    n = 4 if grouped else 8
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
    cols = ["URMA 链路", "WQE / commit", "MTE（GB/s）", "URMA（GB/s）", "URMA / MTE", "较快方",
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
        for j in range(n):
            # In a multi-node lookup, the small-EP mixed route is the proxy.
            main = f"{src}{letter(7+j%4)}{i}"
            hybrid = f"{src}{letter(11+j%4)}{i}"
            if ep > 8:
                rate = main if j < 4 else "0"
            elif grouped or j >= 4:
                rate = hybrid
            else:
                rate = f"IF({query_ep}>8,{hybrid},{main})"
            rate_col = letter(2+j)
            calc.cell(i, 2+j, "="+rate)
            # Pairs win over single-transport measurements. If there are no pairs,
            # still show the available side without a ranking or filled comparison.
            calc.cell(i, 2+n+j, f'=IF(AND({src}F{i}>0,{rate_col}{i}>0),A{i},'
                      f'IF(OR({src}F{i}>0,{rate_col}{i}>0),100000000000000+A{i},""))')
    valid = 'IFERROR(AND(COUNT(B6:E6)=4,MIN(B6:E6)>0,INT(C6)=C6,INT(D6)=D6,INT(E6)=E6,' + \
            'OR(B6=4,B6=8,B6=16,B6=32,B6=64)),FALSE)'
    ws["P6"] = "="+valid
    # Alias coverage is part of exactness; a request with a new (BS,TopK)
    # combination and a known product can still be a useful reference.
    alias_keys = sorted({f"{p.ep}/{bs}/{k}" for p in points for bs,k in p.aliases})
    for i, key in enumerate(alias_keys, 2):
        calc.cell(i, 22, key)
    ws["Q6"] = f'=COUNTIF({helper}$V$2:$V${len(alias_keys)+1},B6&"/"&C6&"/"&D6)>0'
    for j in range(n):
        r = 14+j
        if j >= 4:
            route = "fullmesh + CLOS6"
        elif grouped:
            route = "机内 mesh / 机间 CLOS"
        else:
            route = '=IF($B$6<=8,"纯 fullmesh","机内 mesh / 机间 CLOS")'
        ws.cell(r, 2, route)
        ws.cell(r, 3, BATCHES[j%4])
        c = letter(2+n+j)
        scores = f"{helper}${c}$2:${c}${hi}"
        eligible = "$P$6" if j<4 else "AND($P$6,$B$6<=8)"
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
        ws[f"L{r}"] = f'=IF($P{r}>0,K{r}-$F$6,"")'
        small_route = '"fullmesh + CLOS6"' if grouped or j>=4 else 'IF($B$6>8,"fullmesh + CLOS6","纯 fullmesh")'
        ws[f"N{r}"] = f'=IF($P{r}=0,"",IF(I{r}>8,"机内 mesh / 机间 CLOS",{small_route}))'
        group_name = "分组" if grouped else "不分组"
        ws[f"H{r}"] = (f'=IF(NOT($P$6),"请填写正整数",IF(NOT({eligible}),"不适用",IF(P{r}=0,"无可用实测",'
                        f'IF(COUNT(D{r}:E{r})<2,"缺少配对实测",IF(J{r}<>"{group_name}","未测·跨分组参考",'
                        f'IF(I{r}<>$B$6,"未测·跨 EP 参考",IF(L{r}<>0,"未测·最近负载",IF(M{r}<>$E$6,'
                        f'"未测·最近包长",IF($Q$6,"实测","未测·同乘积参考")))))))))')
        ws[f"R{r}"] = f'=IF(AND(COUNT(D{r}:E{r})=2,Q{r}=MIN(Q$14:Q${end})),E{r},"")'
    ws["P10"] = f'=IF(COUNT(R14:R{end})=0,0,MATCH(MAX(R14:R{end}),R14:R{end},0))'
    for c in "BCDEHIJKLMN":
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
        ws.conditional_formatting.add(f"H{lo}:H{hi_row}", FormulaRule(
            formula=[f'LEFT($H{lo},2)="未测"'], fill=fill("FFF0D1")))
        for c, other in (("D","E"),("E","D")):
            for op,color in ((">","FFD2D1"),("<","D2E7FB")):
                ws.conditional_formatting.add(f"{c}{lo}:{c}{hi_row}", FormulaRule(
                    formula=[f'IF(COUNT($D{lo}:$E{lo})=2,ROUND(${c}{lo},2){op}ROUND(${other}{lo},2),FALSE)'],
                    fill=fill(color)))
    ws["B24"] = "优先同包长、同 EP 同分组；无配对时先同分组跨 EP，再跨分组。跨范围的数值为参考实测。"
    ws["B25"] = "候选中选取最小 |实测 T − 输入 T|，等距取较小 T，再取最近 EP。T = BS × TopK。门铃门限固定。"
    ws["B26"] = "表内带宽为单卡上行 GB/s。单卡计一次有效发送；红蓝色和排名只比较同一作业中的配对结果。"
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
    wb.calculation.fullCalcOnLoad = True
    save(wb, output)


def verify_report(ep, grid, skipped, output):
    wb = Workbook()
    wb.remove(wb.active)
    ws = sheet(wb, "正确性校验", f"EP{ep} 通信正确性校验", [25,18,18,16,17,30])
    ws["B3"] = "通过项已完成所有 rank 的接收数据与填充区校验。"
    heading(ws, 5, ["模式", "BS × TopK", "单次发送量（B）", "WQE / commit", "状态", "说明"])
    for i,(mode,t,size,batch) in enumerate(grid, 6):
        for j,v in enumerate((mode,t,size,batch,"通过"), 2):
            ws.cell(i,j,v)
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
