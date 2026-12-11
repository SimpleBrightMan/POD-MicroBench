"""Integer traffic model and per-AIC schedules. No accelerator dependencies."""
from collections import defaultdict
from dataclasses import dataclass

EPS = (8, 16, 32, 64)
SIZES = (1024, 1536, 2048, 3072, 3584, 4096, 5120, 6144, 8192, 10240, 12288)
BS = (1, 8, 16, 32, 64)
TOPK = (6, 8, 12, 16)
BATCHES = (8, 16, 32, 64)
CQ_INTERVAL = 8


def loads():
    products = defaultdict(list)
    for bs in BS:
        for k in TOPK:
            products[bs * k].append((bs, k))
    return dict(sorted(products.items()))


def count(ep, total, src, dst):
    # Multiply src by x in GF(2^n). Both x and x+1 permute the field:
    # extra cells balance every row/column and exactly rem diagonal cells.
    polynomial = {8: 0b1011, 16: 0b10011, 32: 0b100101, 64: 0b1000011}[ep]
    pivot = src << 1
    if pivot & ep:
        pivot ^= polynomial
    q, rem = divmod(total, ep)
    return q + ((dst ^ pivot) < rem)


def modes(ep):
    if ep == 8:
        return ("mte", "urma-mesh", "urma-hybrid")
    return ("mte", "mte-group32", "urma") if ep == 64 else ("mte", "urma")


RAILS = ("mesh", "clos6", "clos2")


def paths(mode, src, dst):
    delta = src ^ dst
    if mode.startswith("mte"):
        return ("auto",)
    if mode == "urma-mesh" or (delta < 8 and mode != "urma-hybrid"):
        return ("mesh",)
    if mode == "urma-hybrid":
        return RAILS
    return ("clos2" if delta % 4 == 0 else "clos6",)


def split_hybrid(n, src, dst):
    # Eight units make four mesh writes, three wide-Clos and one narrow-Clos.
    # Rotate short tails to avoid always assigning one-row edges to mesh.
    cycle = (0, 1, 0, 2, 1, 0, 1, 0)
    offset = (3 * src + dst) % len(cycle)
    sizes = [4 * (n // 8), 3 * (n // 8), n // 8]
    for i in range(n % 8):
        sizes[cycle[(offset + i) % 8]] += 1
    if n >= 3:
        for rail in range(3):
            if sizes[rail] == 0:
                largest = max(range(3), key=sizes.__getitem__)
                sizes[largest] -= 1
                sizes[rail] += 1
    return sizes


@dataclass(frozen=True)
class Span:
    peer: int
    first: int
    count: int
    phase: int
    rail: int = 0


def schedule(ep, total, rank, cores, mode):
    """Return contiguous row spans per core. The kernel consumes them in order."""
    if mode not in modes(ep) or total <= 0 or not 0 <= rank < ep or cores <= 0:
        raise ValueError("invalid mode, load, rank or AIC count")
    urma = mode.startswith("urma")
    lanes = ep // 2 if ep == 64 else ep - 1
    if urma and cores < lanes:
        raise ValueError(f"EP{ep} URMA needs {lanes} physical AICs, available {cores}")
    work = [[] for _ in range(lanes if urma else cores)]
    cursor = rank % cores
    for delta in range(1, ep):
        peer = rank ^ delta
        n = count(ep, total, rank, peer)
        if urma:
            rails = paths(mode, rank, peer)
            sizes = split_hybrid(n, rank, peer) if len(rails) == 3 else [n]
            first = 0
            for rail, size in zip(rails, sizes):
                if size:
                    work[(delta - 1) % lanes].append(Span(peer, first, size, 0, RAILS.index(rail)))
                first += size
            continue
        q, rem = divmod(n, cores)
        first = 0
        for offset in range(cores):
            length = q + (offset < rem)
            if length:
                phase = int(mode == "mte-group32" and delta >= 32)
                work[(cursor + offset) % cores].append(Span(peer, first, length, phase))
            first += length
        cursor = (cursor + rem) % cores
    if not urma:
        # Odd multiplier permutes peer offsets modulo the power-of-two EP.
        for core, spans in enumerate(work):
            spans.sort(key=lambda s: (s.phase, (13 * (s.peer ^ rank) + core) % ep))
    return work


def round_stats(samples, sent):
    """Rows in samples are rounds, columns are ranks. sent is bytes per rank."""
    from statistics import mean
    if not samples or any(len(row) != len(sent) or min(row) <= 0 for row in samples):
        raise ValueError("invalid device samples")
    maxima = [max(row) for row in samples]
    ranges = [max(row) - min(row) for row in samples]
    return dict(mean_rank_us=mean(mean(row) for row in samples),
                mean_slowest_us=mean(maxima), mean_range_us=mean(ranges),
                round_range_us=ranges, round_max_us=maxima,
                aggregate_payload_GBs=sum(sent) / (1000 * mean(maxima)))
