import unittest
import tempfile
from contextlib import nullcontext
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from bench import accounting, cases, create_window, doorbells, encode, payload_stride, qualify, read_samples, submit_sweep, validate_hosts
from bench import capture_sweep, select_trial
from plan import BATCHES, BS, EPS, POD_TOTALS, RAILS, SIZES, TOPK, WRITE_TARGETS, count, extra_batches, loads, modes, paths, round_stats, schedule
from plan import MTE_ROTATIONS, Span, rotate_mte, rotation_steps
from topology import resolve


class TrafficTests(unittest.TestCase):
    def test_rotate_mte(self):
        spans = [[Span(1, 3, 19, 0), Span(2, 0, 10, 0), Span(32, 4, 1, 1)], []]
        self.assertEqual(rotate_mte(spans, 8), [[Span(1, 3, 8, 0), Span(2, 0, 8, 0),
                                                Span(1, 11, 8, 0), Span(2, 8, 2, 0),
                                                Span(1, 19, 3, 0), Span(32, 4, 1, 1)], []])
        self.assertEqual(list(rotation_steps(8, 2048, 32)), [8])
        self.assertEqual(list(rotation_steps(8, 2049, 32)), [8, 16])
        self.assertEqual(list(rotation_steps(8, 4097, 32)), [8, 16, 32])
        for ep in EPS:
            for mode in ("mte", "mte-group32") if ep == 64 else ("mte",):
                original = schedule(ep, 65536, ep-1, 32, mode)
                for step in MTE_ROTATIONS:
                    rotated = rotate_mte(original, step)
                    self.assertEqual(accounting(rotated, False), accounting(original, False))
                    for before, after in zip(original, rotated):
                        self.assertEqual([s.phase for s in after], sorted(s.phase for s in after))
                        self.assertTrue(all(0 < s.count <= step for s in after))
                        for span in before:
                            chunks = [s for s in after if s.peer == span.peer]
                            self.assertEqual([s.first for s in chunks],
                                             list(range(span.first, span.first+span.count, step)))
                            self.assertEqual(sum(s.count for s in chunks), span.count)

    def test_one_rotation_for_the_entire_case(self):
        results = [dict(path_bytes={"auto": 1000}, trial_times_us=times)
                   for times in ([[1, 1], [2, 2], [5, 5]], [[10, 10], [2, 2], [1, 1]])]
        stats, step, trials = select_trial(results, MTE_ROTATIONS)
        self.assertEqual(step, 32)
        self.assertEqual([r["times_us"] for r in results], [[5, 5], [1, 1]])
        self.assertAlmostEqual(stats["mean_card_payload_GBs"], 0.6)
        self.assertEqual(stats["round_range_us"], [4, 4])
        self.assertEqual(len(trials), 3)

    def test_submission_order(self):
        calls = []
        graph = SimpleNamespace(capture_begin=lambda: calls.append("begin"),
                                capture_end=lambda: calls.append("end"),
                                replay=lambda: calls.append("replay"))
        npu = SimpleNamespace(synchronize=lambda: calls.append("sync"), NPUGraph=lambda: graph,
                              Stream=lambda: SimpleNamespace(npu_stream=7), stream=nullcontext)
        torch = SimpleNamespace(npu=npu, exp=lambda x, out: calls.append(("exp", x, out)))
        dist = SimpleNamespace(all_reduce=lambda x, group: calls.append(("reduce", x, group)))
        captured = capture_sweep(torch, [(1,), (2,)], lambda *args: calls.append(args))
        self.assertEqual(calls, ["begin"] + [(7, 1)]*20 + [(7, 2)]*20 + ["end"])
        calls.clear()
        submit_sweep(torch, dist, "hccl", "token", "src", "dst", captured)
        self.assertEqual(calls, [("reduce", "token", "hccl"), "sync"] +
                         [("exp", "src", "dst")] * 20 + ["replay"])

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
        self.assertCountEqual(aliases, {(b, k) for b in (*BS, 2048, 4096) for k in TOPK} | set(extra_batches(16)))
        args = SimpleNamespace(mode=None, total=None, sizes=None, batch=None, seed=17)
        grids = [cases(args, ep) for ep in EPS]
        self.assertEqual(list(map(len, grids)), [5775, 6325, 1485, 1485, 1782])
        self.assertEqual({b for m, _, _, b in grids[-1] if m.startswith("urma")}, {16})
        with self.assertRaises(ValueError):
            cases(SimpleNamespace(mode=["urma"], total=[1024], sizes=[4096], batch=[32], seed=17), 64)
        for ep, grid in zip(EPS[2:], grids[2:]):
            for mode in modes(ep):
                self.assertEqual({t for m, t, _, _ in grid if m == mode}, set(loads(ep)))
                for bs in (2048, 4096):
                    for k in TOPK:
                        self.assertIn((bs, k), loads(ep)[bs*k])
        for ep, grid in zip(EPS, grids):
            measured = {t for _, t, _, _ in grid}
            for bs in (2048, 4096):
                for k in TOPK:
                    self.assertIn(bs*k, measured)
                    self.assertIn((bs,k), loads(ep)[bs*k])
            expected = {bs*k for bs,k in extra_batches(ep)}
            self.assertTrue(expected.issubset({t for _,t,_,_ in grid}))
            for target, (bs,k) in zip(WRITE_TARGETS, extra_batches(ep)):
                self.assertLessEqual(abs(bs*k*(ep-1)/ep-target), 4)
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
                        owners = {}
                        for core, spans in enumerate(work):
                            if urma:
                                self.assertLessEqual(len(spans), 2 if ep in (4, 8, 64) else 1)
                                self.assertLessEqual(len({s.peer for s in spans}), 2 if ep == 64 else 1)
                            self.assertEqual([s.phase for s in spans], sorted(s.phase for s in spans))
                            for s in spans:
                                owners.setdefault((s.peer,s.rail,s.replica),set()).add(core)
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
                            self.assertTrue(all(len(v)==1 for v in owners.values()))
                        per_core, _ = accounting(work, urma)
                        if not urma:
                            self.assertLessEqual(max(per_core) - min(per_core), 1)
                        packed = encode(work)
                        self.assertEqual(len(packed), len(work)+1 + packed[len(work)]*8)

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
        self.assertEqual([w[0].count for w in work], [64,64]*7)
        self.assertEqual([w[0].count for w in schedule(4,768,2,32,"urma-hybrid")], [64,128]*3)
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

    def test_qp_rounds_and_tail_conservation(self):
        for ep in (4,8):
            for rank in range(ep):
                for mode in modes(ep)[1:]:
                    copies = 2 if mode.endswith("-x2") else 1
                    rails = paths(mode,rank,rank^1)
                    for batch in (*BATCHES,600):
                        n = 6000 if batch==600 else 1003
                        work = schedule(ep,ep*n,rank,32,mode,batch)
                        self.assertEqual(len(work),(ep-1)*len(rails)*copies)
                        lanes = [w[0] for w in work if w[0].peer == rank^1]
                        remaining = [s.count for s in lanes]
                        for round_no, start in enumerate(range(0,n,batch)):
                            actual = [min(left,s.quotas[round_no%3]) for left,s in zip(remaining,lanes)]
                            self.assertEqual(sum(actual), min(batch,n-start))
                            remaining = [left-k for left,k in zip(remaining,actual)]
                            if batch==600 and len(rails)==2:
                                mesh = 200 if ep==4 else 300
                                self.assertEqual(actual,[mesh//copies]*copies+[(600-mesh)//copies]*copies)
                        hist = doorbells(work,batch)
                        self.assertEqual(sum(k*v for k,v in hist.items()),n*(ep-1))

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
