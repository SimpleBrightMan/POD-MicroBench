"""Run once per EP with torchrun, or inspect an offline schedule with --plan."""
import argparse
import csv
import json
import os
import random
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive import candidates, first_pass, followups
from plan import (BATCHES, CQ_INTERVAL, EPS, HALF_SYNC, MTE_ROTATIONS, MTE_SLOTS, POD_TOTALS,
                  RAILS, RANK_SYNC, SIZES, count, extra_batches, loads, modes, paths, rotate_mte,
                  rotation_steps, round_stats, schedule)
from topology import read_device, resolve


def cases(args, ep):
    selected = args.mode or modes(ep)
    if any(m not in modes(ep) for m in selected):
        raise ValueError(f"EP{ep} supports {modes(ep)}")
    aliases = loads(ep)
    totals = args.total or (set(POD_TOTALS) | {bs*k for bs,k in extra_batches(ep)} if ep <= 8 else aliases)
    if set(totals) - aliases.keys():
        raise ValueError(f"supported BS × TopK products: {list(aliases)}")
    batches = sorted(set(args.batch or BATCHES))
    if ep == 64 and any(m.startswith("urma") for m in selected):
        if args.batch and batches != [16]:
            raise ValueError("EP64 URMA synchronization experiment requires --batch 16")
        batches = [16]
    grid = [(mode, total, size, batch)
            for mode in dict.fromkeys(selected) for total in sorted(set(totals))
            for size in sorted(set(args.sizes or SIZES))
            for batch in (batches if mode.startswith("urma") else [0])]
    random.Random(args.seed).shuffle(grid)
    return grid


def channel_index(peer, rail, replica):
    return (peer * len(RAILS) + rail)*2 + replica


def encode(work):
    offsets = [0]
    records = []
    for spans in work:
        offsets.append(offsets[-1] + len(spans))
        for s in spans:
            records.extend((s.peer, s.first, s.count, s.phase, channel_index(s.peer, s.rail, s.replica), *s.quotas))
    return offsets + records


def accounting(work, urma):
    by_path = {p: 0 for p in (RAILS if urma else ("auto",))}
    per_core = []
    for spans in work:
        per_core.append(sum(s.count for s in spans))
        for s in spans:
            by_path[RAILS[s.rail] if urma else "auto"] += s.count
    return per_core, by_path


def gather(value):
    import torch.distributed as dist
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, value)
    return result


def select_trial(results, steps):
    """Choose one schedule for all ranks, retaining complete paired samples."""
    sent = [sum(r["path_bytes"].values()) for r in results]
    timings = [r.pop("trial_times_us") for r in results]
    trials = []
    for i, step in enumerate(steps):
        times = [rank[i] for rank in timings]
        stats = round_stats(list(zip(*times)), sent)
        trials.append(dict(step=step, times_us=times, **stats))
    best = max(trials, key=lambda trial: trial["mean_card_payload_GBs"])
    for rank, times in zip(results, best["times_us"]):
        rank["times_us"] = times
    stats = {k: v for k, v in best.items() if k not in ("times_us", "step")}
    return stats, best["step"], trials if best["step"] else []


def commit_stats(work, batch):
    hist = {}
    by_rail = {}
    full_batches = 0
    if batch:
        for spans in work:
            for s in spans:
                cycle = s.quotas if s.quotas[0] else (batch,)
                full, tail = divmod(s.count, sum(cycle))
                rail_hist = by_rail.setdefault(RAILS[s.rail], {})
                full_batches += full * len(cycle)
                for quota in cycle:
                    if full:
                        hist[quota] = hist.get(quota, 0) + full
                        rail_hist[quota] = rail_hist.get(quota, 0) + full
                    if tail:
                        n = min(tail, quota)
                        hist[n] = hist.get(n, 0) + 1
                        rail_hist[n] = rail_hist.get(n, 0) + 1
                        full_batches += int(n == quota)
                        tail -= n
    return hist, by_rail, full_batches


def doorbells(work, batch):
    return commit_stats(work, batch)[0]


def qp_limit(mode, ep, batch):
    copies = 2 if mode.endswith("-x2") else 1
    if mode.startswith("urma-hybrid"):
        rail_max = (2*batch+2)//3 if ep == 4 else (batch+1)//2
    else:
        rail_max = batch
    return (rail_max+copies-1)//copies


def qualify(grid, capabilities, ep=None):
    accepted, skipped = [], {}
    for mode, total, size, batch in grid:
        if batch:
            sq, cq = capabilities[mode]
            per_qp = qp_limit(mode, ep, batch) if ep else batch
            if sq < per_qp + 5 or cq <= (per_qp + CQ_INTERVAL - 1) // CQ_INTERVAL:
                skipped[f"{mode}/{batch}"] = dict(min_sq=sq, min_cq=cq, reason="insufficient queue depth")
                continue
        accepted.append((mode, total, size, batch))
    return accepted, skipped


def validate_hosts(inventory):
    width = min(len(inventory), 8)
    for first in range(0, len(inventory), 8):
        group = inventory[first:first+8]
        if len({r["boot"] for r in group}) != 1 or len({r["physical"] for r in group}) != width:
            raise ValueError(f"ranks {first}..{first+width-1} must be distinct NPUs on one host")
    if len({r["boot"] for r in inventory}) != len(inventory) // width:
        raise ValueError("each contiguous group of eight ranks requires its own host")


def connect(native, rank, ep, selected, inventory, device, edges, base, capacity, timeout):
    # Build the union of all requested peer/rail channels once, in XOR matching rounds.
    per_peer = {}
    endpoints = {}
    advertised = {}
    for delta in range(1, ep):
        peer = rank ^ delta
        rails = {p for m in selected for p in paths(m, rank, peer)} - {"auto"}
        per_peer[peer] = {}
        for rail in sorted(rails):
            link = resolve(device, edges, rail, inventory[peer]["local_id"])
            eid = link["eid"]
            if eid not in endpoints:
                endpoint = native.Endpoint()
                endpoint.open(bytes.fromhex(eid), base, capacity)
                endpoints[eid] = endpoint
            per_peer[peer][rail] = link
            advertised[peer, rail] = endpoints[eid].advertise()
    remote = gather(advertised)
    channels = [0] * (2 * len(RAILS) * ep)
    for peer, links in per_peer.items():
        for rail, link in links.items():
            endpoint = endpoints[link["eid"]]
            copies = 2 if any(m.endswith("-x2") and rail in paths(m, rank, peer) for m in selected) else 1
            link["qps"] = copies
            for q in range(copies):
                idx = channel_index(peer, RAILS.index(rail), q)
                channels[idx] = endpoint.connect(rank, peer, f"{rail}-{q}", remote[peer][rank, rail])
    for endpoint in endpoints.values():
        endpoint.ready(timeout)
    return endpoints, channels, per_peer


def payload_stride(total, size, ep):
    return ((total + ep - 1) // ep) * size


def create_window(core, rank, ep, capacity, endpoint, timeout):
    # MegaMoE's MTE factory caps its workspace at 1 GiB. The general MTE
    # runtime supports the same single SHMEM allocation for larger sweeps.
    if capacity > (1 << 30):
        return core.Runtime(rank, ep, capacity, endpoint, timeout, False)
    return core.create_megamoe_runtime(rank, ep, capacity, endpoint, timeout)


@contextmanager
def record_graph(torch):
    # Record on a side stream before timing. The arguments point to the persistent
    # workspace, channel handles and programs owned by run() for the entire sweep.
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        graph.capture_begin()
        try:
            yield graph, stream.npu_stream
        finally:
            graph.capture_end()


def capture_sweep(torch, launches, enqueue):
    with record_graph(torch) as (graph, stream):
        for launch in launches:
            for _ in range(20):
                enqueue(stream, *launch)
    return graph


def submit_sweep(torch, dist, hccl_group, token, exp_input, exp_output, graph):
    dist.all_reduce(token, group=hccl_group)
    torch.npu.synchronize()
    for _ in range(20):
        torch.exp(exp_input, out=exp_output)
    graph.replay()


def read_samples(directory, case_count):
    records = []
    for path in Path(directory).rglob("kernel_details*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = " ".join(row.get(k, "") for k in ("Name", "Type", "Kernel Name"))
                if "pod_transfer" in name:
                    start = Decimal(row["Start Time(us)"].strip())
                    duration = float(row["Duration(us)"])
                    if not start.is_finite() or not isfinite(duration) or duration <= 0:
                        raise ValueError(f"invalid pod_transfer timing in {path}")
                    records.append((start, duration, row.get("Stream ID"), row.get("Device_id")))
    if len(records) != case_count * 20:
        raise RuntimeError(f"expected {case_count * 20} pod_transfer records, found {len(records)} in {directory}")
    if len({r[2:] for r in records}) != 1 or len({r[0] for r in records}) != len(records):
        raise ValueError("ambiguous stream/device or duplicate pod_transfer timestamps")
    records.sort()
    return [[r[1] for r in records[i + 10:i + 20]] for i in range(0, len(records), 20)]


def profile_pass(profiler, torch, dist, args, ep, rank, pass_no, hccl_group, token, exp_input, exp_output, launches, enqueue):
    graph = capture_sweep(torch, launches, enqueue)
    if args.pipe_profile:
        trace_path = Path(args.pipe_profile) / f"ep{ep}-rank{rank}-{os.getpid()}-pass{pass_no}"
        trace_path.mkdir(parents=True)
        trace_dir = nullcontext(str(trace_path))
    else:
        trace_dir = TemporaryDirectory(prefix=f"pod-profile-r{rank}-")
    with trace_dir as trace:
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(trace),
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1 if args.pipe_profile else profiler.ProfilerLevel.Level0,
                **({"aic_metrics": profiler.AiCMetrics.PipeUtilization} if args.pipe_profile else {}),
                export_type=profiler.ExportType.Text),
        ):
            submit_sweep(torch, dist, hccl_group, token, exp_input, exp_output, graph)
            # The final case has been enqueued. Flush once before profile export.
            torch.npu.synchronize()
        return read_samples(trace, len(launches))


def run(args):
    # Preflight the report dependency before acquiring devices or entering collectives.
    from report_xlsx import export_runs, verify_report
    # Native launches enter ACL directly. Dispatch torch.exp on this same host
    # thread, so a framework task-queue worker cannot enqueue it after the kernel.
    os.environ["TASK_QUEUE_ENABLE"] = "0"
    if os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
        raise ValueError("unset ASCEND_LAUNCH_BLOCKING for asynchronous submission")
    import torch
    import torch_npu
    import torch.distributed as dist
    from deep_ep import _machine
    from deep_ep._native import require_native
    from deep_ep._runtime import endpoint as shmem_endpoint

    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    dist.init_process_group("gloo", timeout=timedelta(seconds=args.timeout))
    rank, ep = dist.get_rank(), dist.get_world_size()
    if ep not in EPS or args.ep not in (None, ep):
        raise ValueError("torchrun WORLD_SIZE must match a supported EP")
    grid = cases(args, ep)
    selected = sorted({c[0] for c in grid})
    core = require_native("POD-MicroBench")
    import _pod

    if getattr(_pod, "peer_round_abi", 0) != 2:
        raise RuntimeError("the device end barrier requires rebuilding the native extension")
    sq_policy = getattr(_pod, "urma_sq_policy", None)
    if any(m.startswith("urma") for m in selected) and sq_policy != "ub-batch-tail-so":
        raise RuntimeError("URMA needs the UB-batched native kernel; rebuild without --skip-build")

    torch.empty(1, device="npu")  # establish the ACL context before opening SHMEM
    physical = _machine.physical_device()
    detected = _machine.detect_physical(physical, args.rootinfo)
    if detected["machine_type"] != "mesh_clos":
        raise ValueError(f"expected POD mesh_clos, detected {detected}")
    device, edges = read_device(args.rootinfo, physical)
    available = _pod.aic_count()
    cores = available if args.aics is None else args.aics
    if not 1 <= cores <= available:
        raise ValueError(f"requested {cores} AICs, available {available}")
    for mode in selected:
        schedule(ep, 1, rank, cores, mode)  # check feasibility before opening any link
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    inventory = gather(dict(boot=boot, physical=physical, local_id=device["local_id"], aics=available, ub_bytes=_pod.ub_bytes(),
                            torch=str(torch.__version__), torch_npu=str(torch_npu.__version__), **detected))
    validate_hosts(inventory)
    endpoint = shmem_endpoint()
    config = (grid, cores, args.mte_slots, args.plateau_pct, endpoint, args.timeout, args.verify_only, bool(args.pipe_profile))
    if any(v != config for v in gather(config)):
        raise ValueError("rank arguments or AIC counts disagree")

    # Both the MTE mappings and the URMA registrations cover this single persistent window.
    # Each sender owns a fixed stripe on every receiver and a separate flag line.
    stride = max(payload_stride(t, s, ep) for _, t, s, _ in grid)
    max_span = ep * stride
    alignment = 2 << 20
    capacity = ((2 * max_span + alignment - 1) // alignment) * alignment
    half = capacity // 2
    capacity += ((_pod.control_bytes + alignment - 1) // alignment) * alignment
    session = create_window(core, rank, ep, capacity, endpoint, args.timeout)
    base = core.megamoe_workspace_address(session)
    stream = torch.npu.current_stream().npu_stream

    def tensor(values, dtype):
        return torch.tensor(values, dtype=dtype, device="npu")

    control_base = base + 2*half
    _pod.init_control(control_base)
    control = tensor([_pod.peer_base(control_base, p) for p in range(ep)], torch.int64)
    tables = {}
    links = {}
    endpoints = {}
    capabilities = {}
    if any(m.startswith("mte") for m in selected):
        tables[False] = tensor([_pod.peer_base(base, p) for p in range(ep)], torch.int64)
    if any(m.startswith("urma") for m in selected):
        endpoints, handles, links = connect(_pod, rank, ep, selected, inventory, device, edges, base, capacity, args.timeout)
        tables[True] = tensor(handles, torch.int64)
        depths = torch.zeros((len(handles), 4), device="npu", dtype=torch.int64)
        _pod.probe(stream, tables[True].data_ptr(), depths.data_ptr(), len(handles))
        local_depths = depths.cpu().tolist()
        for mode in selected:
            if not mode.startswith("urma"):
                continue
            used = [local_depths[channel_index(p, RAILS.index(rail), q)] for p in range(ep) if p != rank
                    for rail in paths(mode, rank, p) for q in range(2 if mode.endswith("-x2") else 1)]
            sq, cq, sq_va, cq_va = zip(*used)
            if 0 in sq_va or 0 in cq_va or len(set(sq_va)) != len(used) or len(set(cq_va)) != len(used):
                raise RuntimeError(f"{mode}: device SQ/CQ ownership is not exclusive")
            capabilities[mode] = [min(sq), min(cq)]
        all_caps = gather(capabilities)
        capabilities = {m: list(map(min, zip(*(caps[m] for caps in all_caps)))) for m in capabilities}
    grid, skipped = qualify(grid, capabilities, ep)
    all_links = gather(links)
    _pod.fill(base, max_span, rank)
    cache = {}
    ub_bytes = min(item["ub_bytes"] for item in inventory)
    all_cases = candidates(grid, ub_bytes, args.mte_slots)
    launches = {}
    for case in all_cases:
        mode, total, size, batch, slots = case
        key = mode, total, batch
        urma = mode.startswith("urma")
        if key not in cache:
            work = schedule(ep, total, rank, cores, mode, batch)
            counts, by_path = accounting(work, urma)
            if urma:
                programs = {0: tensor(encode(work), torch.int32)}
            else:
                programs = {step: tensor(encode(rotate_mte(work, step)), torch.int32)
                            for step in rotation_steps(ep, total, cores)}
            cache[key] = (programs, counts, by_path, work)
        programs, counts, _, _ = cache[key]
        sync = {RANK_SYNC: 1, HALF_SYNC: 2}.get(mode, 0)
        launches[case] = [(base, half, tables[urma].data_ptr(), program.data_ptr(), len(counts),
                           rank, stride, size, batch, urma, slots, sync, ep//2, control.data_ptr())
                          for program in programs.values()]
    if not grid:
        endpoints.clear()
        session.close()
        dist.destroy_process_group()
        raise RuntimeError(f"no requested setting fits the queue depths: {skipped}")

    if rank == 0:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        prefix = "verify-" if args.verify_only else ""
        directory = Path(args.output) / f"{prefix}ep{ep}-{stamp}"
        directory.mkdir(parents=True)
        print(directory, flush=True)

    if args.verify_only:
        checks = [(case, launch) for case, variants in launches.items() for launch in variants]
        valid = tensor([[count(ep, t, p, rank) * size // 4 if p != rank else 0 for p in range(ep)]
                        for (_, t, size, _, _), _ in checks], torch.int32)
        errors = torch.full((len(checks), cores * _pod.check_threads), -1, dtype=torch.int32, device="npu")
        _pod.poison(base + half, max_span)
        with record_graph(torch) as (graph, capture_stream):
            for i, (_, launch) in enumerate(checks):
                _pod.enqueue(capture_stream, *launch)
                _pod.check_async(capture_stream, base, half, rank, ep, cores, stride, control.data_ptr(),
                                 valid[i].data_ptr(), errors[i].data_ptr())
        torch.npu.synchronize()
        dist.barrier()
        graph.replay()
        # One host readback after the entire verification graph. The checker
        # also exchanges flags before any rank can reuse a poisoned stripe.
        result = errors.cpu()
        _pod.check_barrier(control_base, rank, ep, 2 * len(checks))
        failed = result.nonzero()
        if failed.numel():
            i, lane = failed[0].tolist()
            word = result[i, lane].item() - 1
            peer, offset = divmod(word * 4, stride)
            raise RuntimeError(f"check {i} {checks[i][0]} failed at receiver {rank}, sender {peer}, byte {offset}")
        dist.barrier()
        endpoints.clear()
        session.close()
        dist.destroy_process_group()
        if rank == 0:
            verify_report(ep, all_cases, skipped, directory / "verification.xlsx")
            print(f"Verified all {len(all_cases)} eligible variants ({len(checks)} launches); skipped settings: {skipped}", flush=True)
            print(directory / "verification.xlsx", flush=True)
        return

    hccl_group = dist.new_group(backend="hccl")
    token = torch.ones(1, dtype=torch.float32, device="npu")
    exp_input = torch.zeros((20000, 30000), dtype=torch.float32, device="npu")
    exp_output = torch.empty_like(exp_input)
    if rank == 0:
        metadata = dict(ep=ep, cores=cores, batch=args.batch, seed=args.seed, warmup=10, repeats=10,
                        timing="profiler pod_transfer duration (us)", exp_shape=[20000, 30000], exp_dtype="float32",
                        exp_repeats=20, stride=stride, selected=selected, mte_slot_depths=list(MTE_SLOTS),
                        forced_mte_slots=args.mte_slots, control_bytes=_pod.control_bytes,
                        end_barrier="syncall-mte-epoch-syncall", mte_rotations=MTE_ROTATIONS, submission="npu-graph",
                        ub_bytes=ub_bytes, plateau_pct=args.plateau_pct, candidates=all_cases, passes=[],
                        pipe_profile=bool(args.pipe_profile),
                        order=[], skipped=skipped, min_sq_cq=capabilities, cqe_interval=CQ_INTERVAL,
                        urma_sq_policy=sq_policy if True in tables else None, peer_round_abi=_pod.peer_round_abi,
                        payload_rails=sorted({rail for links_to_peer in links.values() for rail in links_to_peer}),
                        inventory=inventory, endpoints=all_links, capacity=capacity)
        (directory / "run.json").write_text(json.dumps(metadata, indent=2))
        raw = (directory / "cases.jsonl").open("w", buffering=1)
        summary = (directory / "summary.csv").open("w", newline="", buffering=1)
        writer = None
        if skipped:
            print("Skipped queue settings", skipped, flush=True)

    first = first_pass(all_cases)
    pending = first
    rates = {}
    reasons = {}
    pass_no = 0
    completed = 0
    while pending:
        pass_no += 1
        sweep = [launch for case in pending for launch in launches[case]]
        if rank == 0:
            metadata["passes"].append(dict(pass_no=pass_no, count=len(pending), trials=len(sweep)))
            metadata["order"].extend(pending)
            (directory / "run.json").write_text(json.dumps(metadata, indent=2))
            print(f"Profiling pass {pass_no}: {len(pending)} variants, {len(sweep)} trials", flush=True)
        local_times = profile_pass(torch_npu.profiler, torch, dist, args, ep, rank, pass_no, hccl_group,
                                   token, exp_input, exp_output, sweep, _pod.enqueue)
        completed += len(sweep) * 20
        _pod.check_barrier(control_base, rank, ep, completed)
        if rank == 0:
            metadata["passes"][-1]["end_epoch"] = completed
        offset = 0
        for case_key in pending:
            mode, total, size, batch, slots = case_key
            programs, counts, by_path, work = cache[mode, total, batch]
            times = local_times[offset:offset+len(programs)]
            offset += len(programs)
            # All device work and trace parsing have completed before host aggregation.
            hist, rail_hist, full_batches = commit_stats(work, batch)
            local_result = dict(trial_times_us=times, core_calls=counts, path_bytes={k: size*v for k, v in by_path.items()},
                                wqes_per_doorbell=hist, rail_batches=rail_hist, full_qp_batches=full_batches)
            results = gather(local_result)
            if rank == 0:
                stats, rotation, trials = select_trial(results, programs)
                sent = [sum(r["path_bytes"].values()) for r in results]
                rates[case_key] = stats["mean_card_payload_GBs"]
                case = dict(mode=mode, ep=ep, owner_aivs=len(counts), mte_slots=slots, pass_no=pass_no, trigger=reasons.get(case_key),
                            mte_rotation=rotation, rotation_trials=trials,
                            total=total, bytes_per_call=size, doorbell_batch=batch, aliases=loads(ep)[total],
                            ranks=results, **stats)
                raw.write(json.dumps(case) + "\n")
                row = dict(mode=mode, ep=ep, mte_slots=slots, pass_no=pass_no, assignments=total, bytes_per_call=size, doorbell_batch=batch,
                           mte_rotation=rotation,
                           doorbells=sum(sum(r["wqes_per_doorbell"].values()) for r in results),
                           full_batches=sum(r["full_qp_batches"] for r in results),
                           sum_payload_bytes=sum(sent), min_rank_bytes=min(sent), max_rank_bytes=max(sent),
                           **{k:v for k,v in stats.items() if not isinstance(v, list)})
                if writer is None:
                    writer = csv.DictWriter(summary, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
        # All ranks next enqueue exactly the same kernels and barrier epochs.
        decisions = [followups(all_cases, first, rates, args.plateau_pct) if rank == 0 else None]
        dist.broadcast_object_list(decisions, src=0)
        reasons = decisions[0]
        pending = list(reasons)
    dist.barrier()
    endpoints.clear()
    session.close()
    dist.destroy_process_group(hccl_group)
    dist.destroy_process_group()
    if rank == 0:
        raw.close()
        summary.close()
        metadata["unmeasured"] = []
        followups(all_cases, first, rates, args.plateau_pct, metadata["unmeasured"])
        (directory / "run.json").write_text(json.dumps(metadata, indent=2))
        export_runs([directory], directory / "bandwidth.xlsx")
        (directory / "COMPLETE").write_text(f"{len(rates)} measured variants in {pass_no} passes, {len(skipped)} skipped settings\n")
        print(directory / "bandwidth.xlsx", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true", help="CPU-only case list and rank-level accounting")
    p.add_argument("--verify-only", action="store_true", help="verify each payload in a separate correctness run")
    p.add_argument("--pipe-profile", metavar="DIR", help="collect pipe utilization and retain the per-rank traces")
    p.add_argument("--ep", type=int, choices=EPS)
    p.add_argument("--rank", type=int, default=0, help="rank to inspect with --plan")
    p.add_argument("--aics", type=int, help="MTE core budget; URMA uses only its peer owners")
    p.add_argument("--mode", nargs="+", choices=sorted(set(m for ep in EPS for m in modes(ep))))
    p.add_argument("--total", type=int, nargs="+", help="BS * TopK per source rank")
    p.add_argument("--bytes", dest="sizes", type=int, nargs="+", choices=SIZES)
    p.add_argument("--batch", type=int, nargs="+", choices=BATCHES, help="EP64 URMA is fixed to 16")
    p.add_argument("--plateau-pct", type=float, default=3.0, help="relative bandwidth threshold in percent")
    p.add_argument("--mte-slots", type=int, choices=MTE_SLOTS, help="force one MTE depth instead of adaptive retests")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--output", default="results")
    p.add_argument("--rootinfo", default="/etc/hccl_rootinfo.json")
    args = p.parse_args()
    if not 0 <= args.plateau_pct < 100:
        p.error("--plateau-pct must be in [0,100)")
    if not 1 <= args.timeout <= 3600:
        p.error("timeout must be in 1..3600")
    if args.plan:
        ep = args.ep or 8
        # Offline plan assumes six slots fit. Runtime probes the smallest UB across ranks.
        planned = candidates(cases(args, ep), 6 * max(SIZES), args.mte_slots)
        initial = set(first_pass(planned))
        for case in planned:
            mode, total, size, batch, slots = case
            work = schedule(ep, total, args.rank, args.aics if args.aics is not None else 32, mode, batch)
            calls, by_path = accounting(work, mode.startswith("urma"))
            phase_calls = [sum(s.count for spans in work for s in spans if s.phase == phase)
                           for phase in range(2 if mode.endswith("-group32") else 1)]
            print(json.dumps(dict(ep=ep, rank=args.rank, mode=mode, total=total, aliases=loads(ep)[total],
                                  mte_rotations=list(rotation_steps(ep, total, args.aics or 32)) if slots else [],
                                  bytes_per_call=size, core_calls=calls, phase_calls=phase_calls, doorbell_batch=batch,
                                  mte_slots=slots, selection="initial" if case in initial else "conditional",
                                  wqes_per_doorbell=doorbells(work, batch), path_bytes={p:n*size for p,n in by_path.items()})))
    else:
        run(args)


if __name__ == "__main__":
    main()
