import unittest

from adaptive import candidates, first_pass, followups
from plan import HALF_SYNC, RANK_SYNC


class AdaptiveTests(unittest.TestCase):
    def test_mte_plateau_and_remaining_subset(self):
        grid = [("mte", t, s, 0) for t in (64, 128) for s in (1024, 4096)]
        pool = candidates(grid, 256 << 10)
        first = first_pass(pool)
        rates = dict(zip(first, (100, 150, 102, 149)))
        second = followups(pool, first, rates, 3)
        self.assertEqual(set(second), {(*grid[2], 4), (*grid[3], 4)})
        rates.update({(*grid[2], 4): 120, (*grid[3], 4): 150})
        third = followups(pool, first, rates, 3)
        self.assertEqual(list(third), [(*grid[3], 2)])
        self.assertEqual(third[(*grid[3], 2)]["reference"], (*grid[3], 6))
        rates[(*grid[3], 2)] = 155
        unmeasured = []
        self.assertFalse(followups(pool, first, rates, 3, unmeasured))
        self.assertEqual({item["case"] for item in unmeasured}, set(pool)-rates.keys())

    def test_capacity_and_fixed_override(self):
        grid = [("mte", 256, 4096, 0)]
        for capacity, depth in [(24576,6), (24575,4), (8192,2)]:
            self.assertEqual(first_pass(candidates(grid, capacity)), [(*grid[0], depth)])
        with self.assertRaises(ValueError):
            candidates(grid, 8191)
        self.assertEqual(candidates(grid, 24576, 4), [(*grid[0], 4)])

    def test_sync_escalates_only_for_near_equal_rates(self):
        pool = [(m,t,4096,16,0) for t in (256,512,1024) for m in ("urma","urma-group32",RANK_SYNC,HALF_SYNC)]
        first = first_pass(pool)
        rates = dict(zip(first, [100,103,100,94,100,97]))
        second = followups(pool, first, rates, 3)
        self.assertEqual(set(second), {(RANK_SYNC,t,4096,16,0) for t in (256,1024)})
        rates.update({(RANK_SYNC,256,4096,16,0): 104, (RANK_SYNC,1024,4096,16,0): 110})
        self.assertEqual(list(followups(pool, first, rates, 3)), [(HALF_SYNC,256,4096,16,0)])
        self.assertEqual(first_pass([pool[-1]]), [pool[-1]])
