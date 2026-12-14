import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import load_workbook

from report_xlsx import SLOT_COLORS, SLOT_SUMMARY, TIE_COLOR, export_runs, read_run, verify_report
from plan import HALF_SYNC, RANK_SYNC


def fixture(root, ep, modes):
    directory = root / f"ep{ep}"
    directory.mkdir()
    order, cases = [], []
    for mode in modes:
        batch = 32 if mode.startswith("urma") else 0
        order.append([mode, 2*ep, 4096, batch])
        ranks = [dict(core_calls=[2*(ep-1)], path_bytes={"mesh": 2*(ep-1)*4096},
                      times_us=[i+1, 2*(i+1)]) for i in range(ep)]
        cases.append(dict(ep=ep, mode=mode, total=2*ep, bytes_per_call=4096, doorbell_batch=batch,
                          aliases=[[ep//4, 8]], ranks=ranks))
    (directory / "run.json").write_text(json.dumps(dict(ep=ep, repeats=2, order=order)))
    (directory / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    return directory


class ReportTests(unittest.TestCase):
    def test_rank_metric_and_merged_layout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep4 = fixture(root, 4, ["mte", "urma-mesh"])
            ep64 = fixture(root, 64, ["mte", "urma", "mte-group32", "urma-group32"])
            point = read_run(ep4)[0]
            expected = sum(6*4096/(1000*1.5*(r+1)) for r in range(4))/4
            self.assertAlmostEqual(point.stats["mean_card_payload_GBs"], expected)
            self.assertEqual(point.stats["round_range_us"], [3, 6])
            path = root / "merged.xlsx"
            export_runs([ep4, ep64], path)
            wb = load_workbook(path)
            self.addCleanup(wb.close)
            self.assertEqual([s.title for s in wb if s.sheet_state == "visible"],
                             ["不分组对比", "分组对比", "EP4-MTE", "EP4-URMA", "EP64-MTE", "EP64-URMA", SLOT_SUMMARY])
            summary = wb[SLOT_SUMMARY]
            self.assertEqual(wb.active, summary)
            self.assertAlmostEqual(summary["E9"].value, expected)
            self.assertIn("4槽＊", summary["E9"].number_format)
            self.assertEqual(summary["E9"].fill.fgColor.rgb[-6:], SLOT_COLORS[4])
            self.assertEqual(summary["E10"].value, "未测")
            self.assertAlmostEqual(summary["E11"].value, expected)
            self.assertTrue(summary.row_dimensions[11].hidden)
            source = list(wb["实测索引"].values)
            self.assertEqual([r[1:3] for r in source[1:]], [(0,4), (0,64), (1,64)])
            self.assertAlmostEqual(wb["EP4-MTE"]["E8"].value, expected)
            for page in ["分组对比", "不分组对比"]:
                ws = wb[page]
                self.assertEqual(len(ws.data_validations.dataValidation), 4)
                self.assertEqual(ws["E14"].data_type, "f")
                self.assertIn("INT(K14/I14)", ws["T14"].value)
                self.assertIn("*M14", ws["U14"].value)
                self.assertIn("跨分组参考", ws["H14"].value)
                self.assertGreater(len(ws.conditional_formatting), 0)

    def test_incomplete_or_ambiguous_input_preserves_previous_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = fixture(root, 8, ["mte", "urma-hybrid"])
            path = root / "report.xlsx"
            path.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                export_runs([run, run], path)
            cases = run / "cases.jsonl"
            cases.write_text(cases.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(ValueError, "expected 2 cases"):
                export_runs([run], path)
            self.assertEqual(path.read_bytes(), b"previous")

    def test_adaptive_slot_colors_and_ep64_sync_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = fixture(root, 64, ["mte-group32", "urma-group32", RANK_SYNC, HALF_SYNC])
            original = [json.loads(line) for line in (run/"cases.jsonl").read_text().splitlines()]
            records = []
            for c in original:
                for slots in ([6,4,2] if c["mode"].startswith("mte") else [0]):
                    records.append(dict(c, pass_no=1, mte_slots=slots, doorbell_batch=0 if slots else 16))
            meta = json.loads((run/"run.json").read_text())
            meta["order"] = [[c[k] for k in ("mode","total","bytes_per_call","doorbell_batch","mte_slots")] for c in records]
            (run/"run.json").write_text(json.dumps(meta))
            (run/"cases.jsonl").write_text("".join(json.dumps(c)+"\n" for c in records))
            export_runs([run], root/"report.xlsx")
            wb = load_workbook(root/"report.xlsx")
            self.addCleanup(wb.close)
            ws = wb["分组对比"]
            self.assertEqual([ws[f"C{i}"].value for i in (14,15,16)], [16]*3)
            self.assertIn("单核", ws["B14"].value)
            self.assertIn("rank", ws["B15"].value)
            self.assertIn("半区", ws["B16"].value)
            self.assertIn("MAX(Q2:S2)", wb["实测索引"]["F2"].value)
            for col in "HOPQRS":
                self.assertEqual(wb["实测索引"][col+"2"].data_type, "f")
            mte = wb["EP64-MTE"]
            self.assertEqual(len({mte[f"E{i}"].fill.fgColor.rgb for i in (8,12,16)}), 3)
            winner = wb[SLOT_SUMMARY]["E9"]
            self.assertEqual(winner.fill.fgColor.rgb[-6:], TIE_COLOR)
            self.assertIn("6/4/2槽", winner.number_format)
            self.assertNotIn("＊", winner.number_format)

    def test_verification_only_reports_outcome_and_skips(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "verification.xlsx"
            verify_report(8, [("mte", 256, 4096, 0)],
                          {"urma-hybrid/64": {"reason": "insufficient queue depth"}}, out)
            wb = load_workbook(out)
            self.addCleanup(wb.close)
            self.assertEqual(wb.sheetnames, ["正确性校验"])
            self.assertEqual(wb.active["F6"].value, "通过")
            self.assertEqual(wb.active["G7"].value, "insufficient queue depth")
