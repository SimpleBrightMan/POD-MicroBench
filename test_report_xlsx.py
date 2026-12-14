import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openpyxl import load_workbook

from report_xlsx import export_runs, read_run, verify_report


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
                             ["不分组对比", "分组对比", "EP4-MTE", "EP4-URMA", "EP64-MTE", "EP64-URMA"])
            source = list(wb["实测索引"].values)
            self.assertEqual([r[1:3] for r in source[1:]], [(0,4), (0,64), (1,64)])
            self.assertAlmostEqual(wb["EP4-MTE"]["E8"].value, expected)
            for page in ["分组对比", "不分组对比"]:
                ws = wb[page]
                self.assertEqual(len(ws.data_validations.dataValidation), 4)
                self.assertEqual(ws["E14"].data_type, "f")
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
