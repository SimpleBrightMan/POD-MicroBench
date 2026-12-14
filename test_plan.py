import unittest
import tempfile
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from bench import accounting, cases, create_window, doorbells, encode, payload_stride, qualify, read_samples, submit_sweep, validate_hosts
from plan import BATCHES, BS, EPS, POD_TOTALS, RAILS, SIZES, TOPK, count, loads, modes, paths, round_stats, schedule
from topology import resolve


class TrafficTests(unittest.TestCase):
    def test_submission_order(self):
        calls = []
        torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: calls.append("sync")),
                                exp=lambda x, out: calls.append(("exp", x, out)))
        dist = SimpleNamespace(all_reduce=lambda x, group: calls.append(("reduce", x, group)))
        submit_sweep(torch, dist, "hccl", "token", "src", "dst", [(1,), (2,)], calls.append)
        self.assertEqual(calls, [("reduce", "token", "hccl"), "sync"] +
                         [("exp", "src", "dst")] * 20 + [1] * 20 + [2] * 20)

    def test_profile_round_mapping(self):
        with tempfile.TemporaryDirectory() as trace:
            path = Path(trace) / "kernel_details.csv"
            header = "Name,Start Time(us),Duration(us),Stream ID,Device_id\n"
            rows = [f"pod_transfer,{100+i}.001,{i+1},2,0\n" for i in range(40)]
            path.write_text(header + "Exp,12,200,2,0\n" + "".join(reversed(rows)))
            self.assertEqual(read_samples(trace, 2), [list(range(11, 21)), list(range(31, 41))])
            for bad in (rows[:-1], rows[:-1] + rows[:1], rows[:-1] + [rows[-1].replace(",2,0", ",3,0")]):
                path.write_text(header + "".join(bad))
                with self.assertRaises((ValueError, RuntimeError)):
                    read_samples(trace, 2)

    def test_grid(self):
        aliases = [pair for group in loads(16).values() for pair in group]
        self.assertCountEqual(aliases, [(b, k) for b in (*BS, 2048, 4096) for k in TOPK])
        args = SimpleNamespace(mode=None, total=None, sizes=None, batch=None, seed=17)
        grids = [cases(args, ep) for ep in EPS]
        self.assertEqual(list(map(len, grids)), [1287, 1287, 1100, 1100, 1320])
        self.assertEqual({b for m, _, _, b in grids[-1] if m.startswith("urma")}, {16})
        with self.assertRaises(ValueError):
            cases(SimpleNamespace(mode=["urma"], total=[1024], sizes=[4096], batch=[32], seed=17), 64)
        for ep, grid in zip(EPS[2:], grids[2:]):
            for mode in modes(ep):
                self.assertEqual({t for m, t, _, _ in grid if m == mode}, set(loads(ep)))
                for bs in (2048, 4096):
                    for k in TOPK:
                        self.assertIn((bs, k), loads(ep)[bs*k])
        for grid in grids[:2]:
            self.assertEqual({total for _, total, _, _ in grid}, set(POD_TOTALS))
        for grid in grids:
            self.assertEqual(len(set(grid)), len(grid))
            self.assertEqual({size for _, _, size, _ in grid}, set(SIZES))

    def test_integer_traffic(self):
        for ep in EPS:
            for total in loads(ep):
                rows = [[count(ep, total, src, dst) for dst in range(ep)] for src in range(ep)]
                self.assertTrue(all(sum(row) == total for row in rows))
                self.assertTrue(all(sum(col) == total for col in zip(*rows)))
                self.assertEqual(sum(rows[i][i] for i in range(ep)), total)
                sent = [total - rows[i][i] for i in range(ep)]
                self.assertLessEqual(max(sent) - min(sent), 1)

    def test_exact_window_coverage(self):
        for ep in EPS:
            for mode in modes(ep):
                urma = mode.startswith("urma")
                for rank in range(ep):
                    for total in loads(ep):
                        work = schedule(ep, total, rank, 32, mode)
                        edges = [[] for _ in range(ep)]
                        owners = [set() for _ in range(ep)]
                        for core, spans in enumerate(work):
                            if urma:
                                self.assertLessEqual(len(spans), 2 if ep in (4, 8, 64) else 1)
                                self.assertLessEqual(len({s.peer for s in spans}), 2 if ep == 64 else 1)
                            self.assertEqual([s.phase for s in spans], sorted(s.phase for s in spans))
                            for s in spans:
                                owners[s.peer].add(core)
                                edges[s.peer].append((s.first, s.count))
                                if mode.endswith("-group32"):
                                    self.assertEqual(s.phase, int(rank // 32 != s.peer // 32))
                        for p, spans in enumerate(edges):
                            row = 0
                            for first, n in sorted(spans):
                                self.assertGreater(n, 0)
                                self.assertEqual(first, row)
                                row += n
                            self.assertEqual(row, count(ep, total, rank, p) if p != rank else 0)
                            if urma:
                                self.assertLessEqual(len(owners[p]), 1)
                        per_core, _ = accounting(work, urma)
                        if not urma:
                            self.assertLessEqual(max(per_core) - min(per_core), 1)
                        packed = encode(work)
                        self.assertEqual(len(packed), len(work)+1 + packed[len(work)]*5)

    def test_reciprocal_rails(self):
        for ep in EPS:
            for mode in modes(ep):
                for src in range(ep):
                    for dst in range(ep):
                        if src != dst:
                            self.assertEqual(paths(mode, src, dst), paths(mode, dst, src))
                    if mode == "urma":
                        remote = [paths(mode, src, dst)[0] for dst in range(ep) if src//8 != dst//8]
                        self.assertEqual(remote.count("clos6"), 3 * remote.count("clos2"))
        work = schedule(8, 1024, 3, 32, "urma-hybrid")
        for spans in work:
            self.assertEqual({RAILS[s.rail]: s.count for s in spans}, dict(mesh=64, clos6=64))
        for spans in schedule(4, 768, 2, 32, "urma-hybrid"):
            self.assertEqual({RAILS[s.rail]: s.count for s in spans}, dict(mesh=64, clos6=128))
        work = schedule(64, 1024, 3, 32, "urma")
        self.assertEqual(doorbells(work, 8), {8: 126})
        for batch in (16, 32, 64):
            self.assertEqual(doorbells(work, batch), {16: 63})
        with self.assertRaises(ValueError):
            schedule(64, 1024, 0, 31, "urma")

    def test_queue_depth(self):
        grid = [("urma", 1024, 2048, b) for b in BATCHES] + [("mte", 1024, 2048, 0)]
        for caps in ((68, 9), (69, 8)):
            accepted, skipped = qualify(grid, {"urma": caps})
            self.assertEqual(set(skipped), {"urma/64"})
            self.assertEqual(len(accepted), 4)
        self.assertEqual(qualify(grid, {"urma": (69, 9)}), (grid, {}))

    def test_group32_changes_only_urma_phase(self):
        for rank in range(64):
            for total in loads(64):
                baseline = schedule(64, total, rank, 32, "urma")
                grouped = schedule(64, total, rank, 32, "urma-group32")
                self.assertEqual([[replace(s, phase=0) for s in worker] for worker in grouped], baseline)
                for worker in grouped:
                    self.assertEqual([s.phase for s in worker],
                                     sorted(int(s.peer // 32 != rank // 32) for s in worker))
        grouped = schedule(64, 65536, 63, 32, "urma-group32")
        self.assertEqual([[s.phase for s in worker] for worker in grouped], [[0, 1]] * 31 + [[1]])
        for ep in (4, 8, 16, 32):
            with self.assertRaises(ValueError):
                schedule(ep, 1024, 0, 32, "urma-group32")

    def test_large_window(self):
        core = Mock()
        for ep in (16, 32, 64):
            capacity = 2 * ep * payload_stride(4096 * 16, 12 * 1024, ep)
            self.assertEqual(capacity, 1536 << 20)
            create_window(core, 0, ep, capacity, "tcp://127.0.0.1:29630", 300)
            core.Runtime.assert_called_with(0, ep, capacity, "tcp://127.0.0.1:29630", 300, False)
        core.create_megamoe_runtime.assert_not_called()
        create_window(core, 0, 16, 1 << 30, "tcp://127.0.0.1:29630", 300)
        core.create_megamoe_runtime.assert_called_once()

    def test_rank_ranges(self):
        # The slow rank changes between rounds; averaging ranks first loses the range.
        r = round_stats([[1, 3], [5, 1]], [2000, 2000])
        self.assertEqual(r["round_range_us"], [2, 4])
        self.assertEqual(r["mean_range_us"], 3)
        self.assertEqual(r["mean_slowest_us"], 4)
        self.assertEqual(r["aggregate_payload_GBs"], 1)
        self.assertAlmostEqual(r["mean_card_payload_GBs"], 5/6)

    def test_eid_selection(self):
        def entry(n, ports):
            return dict(addr_type="EID", addr=f"{n:032x}", ports=ports)
        device = dict(local_id=9, level_list=[
            dict(net_type="MESH", rank_addr_list=[entry(1, ["0/1"]), entry(2, ["0/2"])]),
            dict(net_type="CLOS", rank_addr_list=[entry(3, ["c0", "c1"]), entry(4, list("abcdef"))])])
        edges = [dict(local_a=4, local_b=9, local_a_ports=["1/7"], local_b_ports=["0/2"])]
        for p, n in zip(RAILS, [2, 4, 3]):
            self.assertEqual(resolve(device, edges, p, 4)["eid"], f"{n:032x}")
        with self.assertRaises(ValueError):
            resolve(device, edges, "mesh", 8)
        inv = [dict(boot=i//8, physical=i%8) for i in range(64)]
        validate_hosts(inv)
        validate_hosts(inv[:4])
        inv[8] = inv[0]
        with self.assertRaises(ValueError):
            validate_hosts(inv)


if __name__ == "__main__":
    unittest.main()
