"""Integer traffic model and per-AIC schedules. No accelerator dependencies."""
from collections import defaultdict
from dataclasses import dataclass

EPS = (4, 8, 16, 32, 64)
SIZES = (1024, 1536, 2048, 3072, 3584, 4096, 5120, 6144, 8192, 10240, 12288)
BS = (1, 8, 16, 32, 64)
LARGE_BS = (96, 128, 256, 512, 1024, 2048)
MULTINODE_LARGE_BS = (2048, 4096)
POD_TOTALS = (8, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 12288, 16384, 32768)
TOPK = (6, 8, 12, 16)
BATCHES = (8, 16, 32, 64)
CQ_INTERVAL = 8
RANK_SYNC = "urma-rank-group32"
HALF_SYNC = "urma-half-group32"
MTE_SLOTS = (6, 4, 2)


def loads(ep):
    products = defaultdict(list)
    for bs in BS + (LARGE_BS if ep in (4, 8) else MULTINODE_LARGE_BS):
        for k in TOPK:
            products[bs * k].append((bs, k))
    return dict(sorted(products.items()))


def count(ep, total, src, dst):
    # Multiply src by x in GF(2^n). Both x and x+1 permute the field:
    # extra cells balance every row/column and exactly rem diagonal cells.
    polynomial = {4: 0b111, 8: 0b1011, 16: 0b10011, 32: 0b100101, 64: 0b1000011}[ep]
    pivot = src << 1
    if pivot & ep:
        pivot ^= polynomial
    q, rem = divmod(total, ep)
    return q + ((dst ^ pivot) < rem)


def modes(ep):
    if ep in (4, 8):
        return ("mte", "urma-mesh", "urma-hybrid")
    return ("mte", "mte-group32", "urma", "urma-group32", RANK_SYNC, HALF_SYNC) if ep == 64 else ("mte", "urma")


RAILS = ("mesh", "clos6", "clos2")


def paths(mode, src, dst):
    delta = src ^ dst
    if mode.startswith("mte"):
        return ("auto",)
    if mode == "urma-mesh" or (delta < 8 and mode != "urma-hybrid"):
        return ("mesh",)
    if mode == "urma-hybrid":
        return ("mesh", "clos6")
    return ("clos2" if delta % 4 == 0 else "clos6",)


def split_hybrid(n, ep, src, dst):
    # One mesh share per peer. A single six-port Clos EID serves all peers.
    denominator = 3 if ep == 4 else 2
    mesh, tail = divmod(n, denominator)
    mesh += (src + dst) % denominator < tail
    return [mesh, n - mesh]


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
        # XOR distances 1..31 stay in this rank's half. Ascending delta
        # also places each URMA owner's intra-group span before its inter-group span.
        phase = int(mode.endswith("-group32") and delta >= 32)
        if urma:
            rails = paths(mode, rank, peer)
            sizes = split_hybrid(n, ep, rank, peer) if mode == "urma-hybrid" else [n]
            first = 0
            for rail, size in zip(rails, sizes):
                if size:
                    work[(delta - 1) % lanes].append(Span(peer, first, size, phase, RAILS.index(rail)))
                first += size
            continue
        q, rem = divmod(n, cores)
        first = 0
        for offset in range(cores):
            length = q + (offset < rem)
            if length:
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
    card_rates = [nbytes / (1000 * mean(times)) for nbytes, times in zip(sent, zip(*samples))]
    return dict(mean_rank_us=mean(mean(row) for row in samples),
                mean_slowest_us=mean(maxima), mean_range_us=mean(ranges),
                round_range_us=ranges, round_max_us=maxima,
                mean_card_payload_GBs=mean(card_rates), aggregate_payload_GBs=sum(sent) / (1000 * mean(maxima)))
