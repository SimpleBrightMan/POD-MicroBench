"""Select the next profiling pass from measured single-card GB/s only.

Keys are (mode, assignments, bytes_per_write, WQEs_per_commit, MTE_slots).
"""
from plan import HALF_SYNC, MTE_SLOTS, RANK_SYNC


def candidates(grid, ub_bytes, fixed_slots=None):
    result = []
    for mode, total, size, batch in grid:
        depths = (fixed_slots,) if fixed_slots else MTE_SLOTS
        slots = [s for s in depths if s*size <= ub_bytes] if mode.startswith("mte") else [0]
        if not slots:
            raise ValueError(f"{mode}: UB {ub_bytes} cannot fit requested slots for {size} bytes")
        result.extend((mode, total, size, batch, s) for s in slots)
    return result


def first_pass(all_cases):
    available = set(all_cases)
    initial = []
    for case in all_cases:
        mode, t, size, b, slots = case
        if slots and any((*case[:4], larger) in available for larger in MTE_SLOTS if larger > slots):
            continue
        if mode == RANK_SYNC and all((m,t,size,b,0) in available for m in ("urma", "urma-group32")):
            continue
        if mode == HALF_SYNC and all((m,t,size,b,0) in available for m in (RANK_SYNC, "urma-group32")):
            continue
        initial.append(case)
    return initial


def followups(all_cases, first, rates, pct, unmeasured=None):
    """Return unmeasured eligible cases and the measured reference for each decision."""
    threshold = pct / 100
    next_cases = {}
    initial = set(first)

    def withheld(case, reason, **evidence):
        if unmeasured is not None:
            unmeasured.append(dict(case=case, reason=reason, **evidence))

    for case in all_cases:
        if case in rates:
            continue
        mode, t, size, b, slots = case
        if slots:
            parent = (*case[:4], slots + 2)
            if parent not in rates:
                withheld(case, "previous depth not measured")
                continue
            if parent in initial:
                # Grow only one axis at a time, holding the other fixed.
                smaller = [p for p in first if p[0] == mode and p in rates and
                           ((p[1] == t and p[2] < size) or (p[2] == size and p[1] < t))]
                if not smaller:
                    withheld(case, "no smaller same-axis measurement")
                    continue
                ref = max(smaller, key=rates.__getitem__)
            else:
                ref = (*case[:4], slots + 4)
                if ref not in rates:
                    withheld(case, "reference depth not measured")
                    continue
            gain = rates[parent] / rates[ref] - 1
            trigger = gain <= threshold + 1e-12
        elif mode in (RANK_SYNC, HALF_SYNC):
            previous, baseline = (("urma-group32", "urma") if mode == RANK_SYNC
                                  else (RANK_SYNC, "urma-group32"))
            parent, ref = (previous,t,size,b,0), (baseline,t,size,b,0)
            if parent not in rates or ref not in rates:
                withheld(case, "previous sync stage not measured")
                continue
            gain = rates[parent] / rates[ref] - 1
            trigger = abs(gain) <= threshold + 1e-12
        else:
            continue
        evidence = dict(previous=parent, reference=ref, previous_GBs=rates[parent],
                        reference_GBs=rates[ref], change_pct=100*gain)
        if trigger:
            next_cases[case] = evidence
        else:
            withheld(case, "outside retry threshold", **evidence)
    return next_cases
